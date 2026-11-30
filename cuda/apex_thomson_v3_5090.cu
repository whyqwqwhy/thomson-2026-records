// One persistent CUDA block per basin. Build with nvcc -O3 -std=c++17 -arch=sm_120.
#ifndef __CUDACC_RTC__
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#else
#define INFINITY (__longlong_as_double(0x7ff0000000000000LL))
#endif

namespace {
constexpr int history = 10;
using Vec = double3;
using Pair = double2;
#define HD __host__ __device__ inline
HD Vec add(Vec a, Vec b) { return {a.x+b.x, a.y+b.y, a.z+b.z}; }
HD Vec sub(Vec a, Vec b) { return {a.x-b.x, a.y-b.y, a.z-b.z}; }
HD Vec mul(Vec a, double k) { return {a.x*k, a.y*k, a.z*k}; }
HD double dot(Vec a, Vec b) { return a.x*b.x + a.y*b.y + a.z*b.z; }
HD Vec cross(Vec a, Vec b) {
    return {a.y*b.z-a.z*b.y, a.z*b.x-a.x*b.z, a.x*b.y-a.y*b.x};
}
HD Vec unit(Vec a) { return mul(a, 1.0/sqrt(dot(a,a))); }
HD double dot2(Pair a, Pair b) { return a.x*b.x + a.y*b.y; }
HD Pair axpy(Pair a, double k, Pair b) { return {a.x+k*b.x, a.y+k*b.y}; }

#ifndef __CUDACC_RTC__
void check(cudaError_t status, const char* call) {
    if (status != cudaSuccess)
        throw std::runtime_error(std::string(call) + ": " + cudaGetErrorString(status));
}
#define CU(call) check((call), #call)
template<class T> struct Buffer {
    T* p = nullptr;
    explicit Buffer(size_t count) { CU(cudaMalloc(reinterpret_cast<void**>(&p), count*sizeof(T))); }
    ~Buffer() { cudaFree(p); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
};
#endif
struct Score { double energy, grad; int accepted; };

// All callers use complete warps. The last barrier protects the broadcast
// value from a faster warp entering the next reduction.
template<bool Maximum = false>
__device__ double reduce(double v, double* scratch) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    for (int offset=16; offset; offset/=2) {
        double w = __shfl_down_sync(0xffffffffu, v, offset);
        v = Maximum ? fmax(v,w) : v+w;
    }
    if (blockDim.x == 32) return __shfl_sync(0xffffffffu,v,0);
    if (!lane) scratch[warp] = v;
    __syncthreads();
    if (!warp) {
        v = lane < int(blockDim.x/32) ? scratch[lane] : 0.0;
        for (int offset=16; offset; offset/=2) {
            double w = __shfl_down_sync(0xffffffffu, v, offset);
            v = Maximum ? fmax(v,w) : v+w;
        }
        if (!lane) scratch[0] = v;
    }
    __syncthreads();
    v = scratch[0];
    __syncthreads();
    return v;
}

// Each point has one writer. Positions are read from shared memory, and
// the tile of gradients belongs to the calling thread for the whole step.
template<int K>
__device__ double evaluate(const Vec* points, int n, Vec (&raw)[K], double* scratch) {
    double e = 0.0;
    for (int k=0; k<K; ++k) {
        int i = int(threadIdx.x) + k*int(blockDim.x);
        if (i >= n) break;
        Vec a = points[i], g{0,0,0};
        double local = 0.0;
        for (int j=0; j<n; ++j) {
            if (i == j) continue;
            Vec d = sub(a,points[j]);
            double d2 = dot(d,d);
            if (!(d2 > 0.0)) { local = INFINITY; continue; }
            double inv = 1.0/sqrt(d2);
            local += inv;
            g = sub(g,mul(d,inv*inv*inv));
        }
        raw[k] = g;
        e += local;
    }
    return 0.5 * reduce(e,scratch);
}

// Compare energies by rationalizing each 1/r change when the Armijo
// decrement is below the resolution of the total energy. Compute b-a from
// the tangent step directly, including its second-order radial component.
template<int K>
__device__ double energy_change(Vec* old, Vec* delta, int n, const Vec (&x)[K],
                                const Vec (&frame)[K], const Pair (&q)[K],
                                double step, double* scratch) {
    const int tid=threadIdx.x, stride=blockDim.x;
    for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
        Vec tangent=mul(add(mul(frame[k],q[k].x),mul(cross(x[k],frame[k]),q[k].y)),-step);
        double t2=dot(tangent,tangent), norm=sqrt(1.0+t2);
        delta[i]=mul(sub(tangent,mul(x[k],t2/(1.0+norm))),1.0/norm);
        old[i]=x[k];
    }
    __syncthreads();
    double change=0.0;
    for (int i=tid; i<n; i+=stride) for (int j=0; j<i; ++j) {
        Vec d=sub(old[i],old[j]), dv=sub(delta[i],delta[j]), b=add(d,dv);
        double r=sqrt(dot(d,d)), next=sqrt(dot(b,b));
        change-=(2.0*dot(d,dv)+dot(dv,dv))/(r*next*(r+next));
    }
    change=reduce(change,scratch);
    __syncthreads();
    return change;
}

// Coordinates of s and y are in a per-particle orthonormal frame. Parallel
// transport the FRAME after every accepted step. All ten old pairs are
// thereby transported isometrically without rewriting their global storage.
template<int K>
__global__ void quench(Vec* population, Vec* trial_global, Pair* s_hist, Pair* y_hist, Score* scores,
                       int n, int iterations) {
    extern __shared__ double position_storage[];
    Vec* trial = trial_global ? (trial_global + size_t(blockIdx.x) * n)
                              : reinterpret_cast<Vec*>(position_storage);
    __shared__ double scratch[32], rho[history], alpha[history];
    const int tid = threadIdx.x, stride = blockDim.x;
    const size_t base = size_t(blockIdx.x)*n;
    Vec x[K], frame[K], raw[K];
    Pair g[K], q[K];
    for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
        x[k] = unit(population[base+i]);
        trial[i] = x[k];
        Vec ref = fabs(x[k].z) < 0.8 ? Vec{0,0,1} : Vec{1,0,0};
        frame[k] = unit(cross(ref,x[k]));
    }
    __syncthreads();
    double energy = evaluate(trial,n,raw,scratch);
    double localmax = 0.0;
    for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
        g[k] = {dot(raw[k],frame[k]), dot(raw[k],cross(x[k],frame[k]))};
        localmax = fmax(localmax,dot2(g[k],g[k]));
    }
    double maxg2 = reduce<true>(localmax,scratch);
    int head=0, count=0, accepted=0;
    const double initial_scale = 1.0/(n*sqrt(double(n)));
    double scale = initial_scale;
    for (int it=0; it<iterations && maxg2>1e-22 && isfinite(energy); ++it) {
        for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) q[k]=g[k];
        for (int h=0; h<count; ++h) {
            int slot = (head+history-1-h)%history;
            size_t off = base*history+size_t(slot)*n;
            double partial=0.0;
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride)
                partial += dot2(s_hist[off+i],q[k]);
            double a = rho[slot]*reduce(partial,scratch);
            if (!tid) alpha[slot]=a;
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride)
                q[k]=axpy(q[k],-a,y_hist[off+i]);
        }
        __syncthreads();
        for (int k=0, i=tid; k<K && i<n; ++k, i+=stride)
            q[k]={scale*q[k].x,scale*q[k].y};
        for (int h=count-1; h>=0; --h) {
            int slot = (head+history-1-h)%history;
            size_t off = base*history+size_t(slot)*n;
            double partial=0.0;
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride)
                partial += dot2(y_hist[off+i],q[k]);
            double a = alpha[slot]-rho[slot]*reduce(partial,scratch);
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride)
                q[k]=axpy(q[k],a,s_hist[off+i]);
        }
        double partial=0.0;
        for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) partial-=dot2(g[k],q[k]);
        double slope=reduce(partial,scratch);
        if (!(slope<0.0) || !isfinite(slope)) {
            count=head=0;
            scale=initial_scale;
            partial=0.0;
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
                q[k]={scale*g[k].x,scale*g[k].y};
                partial-=dot2(g[k],q[k]);
            }
            slope=reduce(partial,scratch);
        }
        // q stores H*g. Retraction along -q stays in an open hemisphere.
        double step=1.0, next=energy;
        bool ok=false;
        for (int back=0; back<32; ++back, step*=0.5) {
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
                Vec d=add(mul(frame[k],q[k].x),mul(cross(x[k],frame[k]),q[k].y));
                trial[i]=unit(sub(x[k],mul(d,step)));
            }
            __syncthreads();
            next=evaluate(trial,n,raw,scratch);
            // A block barrier also protects the last position read on rejection.
            __syncthreads();
            double limit=1e-4*step*slope;
            double resolution=64.0*2.2204460492503131e-16*fmax(1.0,energy);
            if (isfinite(next) && fabs(next-energy)<=resolution && -step*slope<=resolution) {
                double diff=energy_change(population+base,trial,n,x,frame,q,step,scratch);
                ok=diff<=limit;
                // energy_change borrowed the trial buffer for stable increments.
                if (ok) for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
                    Vec d=add(mul(frame[k],q[k].x),mul(cross(x[k],frame[k]),q[k].y));
                    trial[i]=unit(sub(x[k],mul(d,step)));
                }
                __syncthreads();
            } else {
                ok=isfinite(next) && next<=energy+limit;
            }
            if (ok) break;
        }
        if (!ok) break;
        double sy=0.0, yy=0.0, ss=0.0;
        localmax=0.0;
        Pair y[K], s[K];
        for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
            Vec b=trial[i], a=x[k], u=frame[k];
            // Shortest-geodesic parallel transport from a to b.
            u=sub(u,mul(add(a,b),dot(u,b)/(1.0+dot(a,b))));
            u=unit(sub(u,mul(b,dot(u,b))));
            Pair ng{dot(raw[k],u),dot(raw[k],cross(b,u))};
            y[k]=axpy(ng,-1.0,g[k]);
            double length=sqrt(dot2(q[k],q[k]));
            double factor=length>0.0 ? -atan(step*length)/length : -step;
            s[k]={q[k].x*factor,q[k].y*factor}; // transported log_a(b)
            sy+=dot2(s[k],y[k]); yy+=dot2(y[k],y[k]); ss+=dot2(s[k],s[k]);
            x[k]=b; frame[k]=u; g[k]=ng;
            localmax=fmax(localmax,dot2(ng,ng));
        }
        sy=reduce(sy,scratch); yy=reduce(yy,scratch); ss=reduce(ss,scratch);
        if (sy>1e-10*sqrt(ss)*sqrt(yy) && yy>0.0 && isfinite(1.0/sy)) {
            size_t off=base*history+size_t(head)*n;
            for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) {
                s_hist[off+i]=s[k]; y_hist[off+i]=y[k];
            }
            if (!tid) rho[head]=1.0/sy;
            head=(head+1)%history;
            if (count<history) ++count;
            scale=sy/yy;
        }
        __syncthreads();
        maxg2=reduce<true>(localmax,scratch);
        energy=next;
        ++accepted;
    }
    for (int k=0, i=tid; k<K && i<n; ++k, i+=stride) population[base+i]=x[k];
    if (!tid) scores[blockIdx.x]={energy,sqrt(maxg2),accepted};
}

#ifndef __CUDACC_RTC__
constexpr double pi = 3.14159265358979323846;
using Points = std::vector<Vec>;
using Random = std::mt19937_64;
double noise(Random& rng) { return std::generate_canonical<double,53>(rng); }
int choose(Random& rng, int n) { return std::uniform_int_distribution<int>(0,n-1)(rng); }
Vec direction(Random& rng) {
    double z=2*noise(rng)-1, a=2*pi*noise(rng), r=std::sqrt((1-z)*(1+z));
    return {r*std::cos(a),r*std::sin(a),z};
}
Vec rotate(Vec x, Vec axis, double angle) {
    double c=std::cos(angle), s=std::sin(angle);
    return add(add(mul(x,c),mul(cross(axis,x),s)),mul(axis,(1-c)*dot(axis,x)));
}
Vec kick(Vec x, Random& rng, double amplitude) {
    Vec u=direction(rng);
    return unit(add(x,mul(sub(u,mul(x,dot(x,u))),amplitude)));
}
Points fresh(int n, int mode, Random& rng) {
    Points p;
    p.reserve(n);
    if (mode==0) {
        double phase=2*pi*noise(rng), amplitude=(0.05+0.8*noise(rng))/std::sqrt(n);
        for (int i=0; i<n; ++i) {
            double z=1-(2.0*i+1)/n, a=phase+i*pi*(3-std::sqrt(5.0));
            double r=std::sqrt((1-z)*(1+z));
            p.push_back(kick({r*std::cos(a),r*std::sin(a),z},rng,amplitude));
        }
    } else if (mode==1) {
        for (int i=0; i<n; ++i) p.push_back(direction(rng));
    } else {
        int orbit=mode==4 ? 3 : 2;
        for (int j=0; j<n/orbit; ++j) {
            Vec v=direction(rng);
            for (int k=0; k<orbit; ++k)
                p.push_back(mode==2 ? mul(v,k ? -1.0 : 1.0)
                                    : rotate(v,{0,0,1},2*pi*k/orbit));
        }
        if (n%orbit) p.push_back({0,0,1});
        if (n%orbit==2) p.push_back({0,0,-1});
    }
    return p;
}

struct Hotspot { int center; std::vector<int> neighbors; };
using Profile = std::vector<Hotspot>;
Profile strain(const Points& p) {
    const int n=int(p.size());
    std::vector<double> local(n,0);
    for (int i=0; i<n; ++i) for (int j=0; j<i; ++j) {
        Vec d=sub(p[i],p[j]);
        double d2=dot(d,d);
        if (!(d2>0)) throw std::runtime_error("coincident Thomson seed points");
        double inv=1/std::sqrt(d2);
        local[i]+=inv; local[j]+=inv;
    }
    std::vector<int> order(n);
    std::iota(order.begin(),order.end(),0);
    int top=(n+9)/10, knear=std::min(6,n-1);
    std::partial_sort(order.begin(),order.begin()+top,order.end(),
                      [&](int a,int b){return local[a]>local[b];});
    Profile result;
    for (int rank=0; rank<top; ++rank) {
        int i=order[rank];
        std::vector<std::pair<double,int>> neighbors;
        neighbors.reserve(n-1);
        for (int j=0; j<n; ++j) if (j!=i) {
            Vec d=sub(p[i],p[j]);
            neighbors.emplace_back(dot(d,d),j);
        }
        std::partial_sort(neighbors.begin(),neighbors.begin()+knear,neighbors.end());
        result.push_back({i,{}});
        for (int k=0; k<knear; ++k) result.back().neighbors.push_back(neighbors[k].second);
    }
    return result;
}
void perturb(Points& p, const Profile& profile, int mode, Random& rng) {
    const Hotspot& h=profile[choose(rng,int(profile.size()))];
    if (mode==0 && !h.neighbors.empty()) {
        int j=h.neighbors[choose(rng,std::min(3,int(h.neighbors.size())))];
        Vec axis=add(p[h.center],p[j]);
        if (dot(axis,axis)<1e-16) { p[j]=kick(p[j],rng,0.12); return; }
        axis=unit(axis);
        double angle=(pi/3+noise(rng)*pi/6)*(choose(rng,2) ? 1 : -1);
        p[h.center]=unit(rotate(p[h.center],axis,angle));
        p[j]=unit(rotate(p[j],axis,angle));
    } else if (mode==1) {
        double spacing=std::sqrt(4*pi/p.size());
        double amp=(0.3+noise(rng))*spacing;
        p[h.center]=kick(p[h.center],rng,amp);
        for (int j:h.neighbors) p[j]=kick(p[j],rng,amp*(0.2+0.6*noise(rng)));
    } else {
        Vec axis=direction(rng);
        double amplitude=(noise(rng)-0.5)*1.4;
        for (Vec& v:p) {
            double z=dot(axis,v);
            v=unit(rotate(v,axis,amplitude*(3*z*z-1)*0.5));
        }
    }
}
Points crossover(Points a, Points b, Random& rng) {
    // Unlabelled particles: splice spatial caps of equal cardinality.
    Vec axis=direction(rng), twist=direction(rng);
    double angle=2*pi*noise(rng);
    for (Vec& v:b) v=rotate(v,twist,angle);
    auto by_height=[&](Vec u,Vec v){return dot(u,axis)<dot(v,axis);};
    size_t cut=a.size()/2;
    std::nth_element(a.begin(),a.begin()+cut,a.end(),by_height);
    std::nth_element(b.begin(),b.begin()+cut,b.end(),by_height);
    std::copy(b.begin()+cut,b.end(),a.begin()+cut);
    return a;
}

bool number(const std::string& tok, double& x) {
    char* end=nullptr;
    x=std::strtod(tok.c_str(),&end);
    return end!=tok.c_str() && *end=='\0' && std::isfinite(x);
}
Points load_xyz(const std::string& path, int n) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error("cannot open XYZ: "+path);
    Points p;
    std::string line;
    bool first=true;
    while (std::getline(in,line)) {
        std::istringstream row(line);
        std::vector<std::string> tok;
        for (std::string t; row>>t;) tok.push_back(t);
        if (tok.empty() || tok[0][0]=='#') continue;
        if (first && tok.size()==1) {
            double count;
            if (!number(tok[0],count) || count!=n) throw std::runtime_error("XYZ count mismatch");
            std::getline(in,line);  // XYZ comment may itself contain numbers
            first=false; continue;
        }
        first=false;
        size_t k=tok.size()==4 ? 1 : 0;
        Vec v;
        if (tok.size()!=k+3 || !number(tok[k],v.x) || !number(tok[k+1],v.y) ||
            !number(tok[k+2],v.z)) throw std::runtime_error("invalid XYZ coordinate row");
        double norm=std::hypot(v.x,v.y,v.z);
        if (!(norm>0) || !std::isfinite(norm)) throw std::runtime_error("invalid XYZ radius");
        p.push_back({v.x/norm,v.y/norm,v.z/norm});
    }
    if (int(p.size())!=n) throw std::runtime_error("XYZ coordinate count differs from --N");
    return p;
}
struct Options {
    int n=32, batch=128, rounds=4, iters=1000;
    uint64_t seed=42;
    double target=-std::numeric_limits<double>::infinity();
    std::string init, out="thomson.json", batch_in, batch_out, scores_out;
};
int integer(const std::string& s, int high) {
    size_t used=0;
    long long x=std::stoll(s,&used);
    if (used!=s.size() || x<1 || x>high) throw std::runtime_error("invalid positive integer: "+s);
    return int(x);
}
uint64_t seed_number(const std::string& s) {
    size_t used=0;
    if (s.empty() || s[0]=='-') throw std::runtime_error("invalid seed");
    auto v=std::stoull(s,&used);
    if (used!=s.size()) throw std::runtime_error("invalid seed");
    return v;
}
Options parse(int argc, char** argv) {
    Options o;
    for (int k=1; k<argc; ++k) {
        std::string key=argv[k];
        if (key=="--help") {
            std::cout<<"--N 1..1600 --batch 1..512 --rounds R --lbfgs-iters I --seed S "
                        "[--init-xyz path] [--target-energy E] --out-json path\n";
            std::exit(0);
        }
        if (++k>=argc) throw std::runtime_error("missing value for "+key);
        std::string v=argv[k];
        if (key=="--N") o.n=integer(v,6144);
        else if (key=="--batch") o.batch=integer(v,512);
        else if (key=="--rounds") o.rounds=integer(v,1000000000);
        else if (key=="--lbfgs-iters") o.iters=integer(v,1000000000);
        else if (key=="--seed") o.seed=seed_number(v);
        else if (key=="--init-xyz") o.init=v;
        else if (key=="--out-json") o.out=v;
        else if (key=="--batch-in") o.batch_in=v;
        else if (key=="--batch-out") o.batch_out=v;
        else if (key=="--scores-out") o.scores_out=v;
        else if (key=="--target-energy") {
            if (!number(v,o.target)) throw std::runtime_error("invalid target energy");
        } else throw std::runtime_error("unknown option: "+key);
    }
    return o;
}
struct Basin { Score score; Points p; };
void write_best(const std::string& name, const Basin& best) {
    namespace fs=std::filesystem;
    fs::path path(name);
    if (path.has_parent_path()) fs::create_directories(path.parent_path());
    auto tmp=path; tmp += ".tmp."+std::to_string(std::random_device{}());
    try {
        std::ofstream out;
        out.exceptions(std::ios::failbit|std::ios::badbit);
        out.open(tmp);
        out<<std::setprecision(17)<<"{\"N\":"<<best.p.size()<<",\"energy\":"<<best.score.energy
           <<",\"max_tangent_grad\":"<<best.score.grad<<",\"coords\":[";
        for (size_t i=0; i<best.p.size(); ++i) {
            Vec v=best.p[i];
            out<<(i?",\n":"\n")<<'['<<v.x<<','<<v.y<<','<<v.z<<']';
        }
        out<<"]}\n"; out.close();
        fs::rename(tmp,path);
    } catch (...) { std::error_code ec; fs::remove(tmp,ec); throw; }
}
void launch_quench(Vec* pos, Vec* trial_global, Pair* sh, Pair* yh, Score* sc, int batch, int n, int iters) {
    int threads = n<=32 ? 32 : n<=64 ? 64 : n<=128 ? 128 : 256;
    bool use_smem = (size_t(n) * sizeof(Vec) <= 98304); // <= 96 KiB fits Blackwell sm_120 99 KiB opt-in shared mem (N <= 4096)
    size_t shared = use_smem ? size_t(n) * sizeof(Vec) : 0;
    Vec* tg = use_smem ? nullptr : trial_global;
    auto set_smem = [&](auto fn) {
        if (shared > 48000) CU(cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)));
    };
    if (n <= threads) { quench<1><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 512) { quench<2><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 1024) { quench<4><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 1792) { set_smem(quench<7>); quench<7><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 2560) { set_smem(quench<10>); quench<10><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 3072) { set_smem(quench<12>); quench<12><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 3584) { set_smem(quench<14>); quench<14><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 4096) { set_smem(quench<16>); quench<16><<<batch,threads,shared>>>(pos,tg,sh,yh,sc,n,iters); }
    else if (n <= 4608) { quench<18><<<batch,threads,0>>>(pos,tg,sh,yh,sc,n,iters); }
    else { quench<24><<<batch,threads,0>>>(pos,tg,sh,yh,sc,n,iters); }
    CU(cudaGetLastError());
}

int solve_batch_io(const Options& o) {
    const int n = o.n, batch = o.batch;
    const size_t total = size_t(n) * batch;
    Points population(total);
    {
        std::ifstream fin(o.batch_in, std::ios::binary);
        if (!fin) throw std::runtime_error("cannot open --batch-in: " + o.batch_in);
        fin.read(reinterpret_cast<char*>(population.data()), total * sizeof(Vec));
        if (!fin) throw std::runtime_error("short read on --batch-in");
    }
    Buffer<Vec> positions(total);
    Buffer<Vec> trial_buf(size_t(n) * sizeof(Vec) > 98304 ? total : 1);
    Buffer<Pair> sh(total * history), yh(total * history);
    Buffer<Score> device_scores(batch);
    std::vector<Score> scores(batch);
    CU(cudaMemcpy(positions.p, population.data(), total * sizeof(Vec), cudaMemcpyHostToDevice));
    launch_quench(positions.p, trial_buf.p, sh.p, yh.p, device_scores.p, batch, n, o.iters);
    CU(cudaMemcpy(scores.data(), device_scores.p, batch * sizeof(Score), cudaMemcpyDeviceToHost));
    CU(cudaMemcpy(population.data(), positions.p, total * sizeof(Vec), cudaMemcpyDeviceToHost));
    {
        std::ofstream fout(o.batch_out, std::ios::binary);
        if (!fout) throw std::runtime_error("cannot open --batch-out: " + o.batch_out);
        fout.write(reinterpret_cast<const char*>(population.data()), total * sizeof(Vec));
    }
    if (!o.scores_out.empty()) {
        std::ofstream sout(o.scores_out);
        sout << std::setprecision(17) << "[";
        for (int b = 0; b < batch; ++b) {
            if (b) sout << ",";
            double e = std::isfinite(scores[b].energy) ? scores[b].energy : 1e300;
            double g = std::isfinite(scores[b].grad) ? scores[b].grad : 1e300;
            sout << "{\"energy\":" << e << ",\"grad\":" << g << ",\"accepted\":" << scores[b].accepted << "}";
        }
        sout << "]\n";
    }
    return 0;
}

int solve(const Options& o) {
    if (!o.batch_in.empty()) return solve_batch_io(o);
    Random rng(o.seed);
    const int n=o.n, batch=o.batch;
    Points seed;
    Profile seed_profile;
    if (!o.init.empty()) { seed=load_xyz(o.init,n); seed_profile=strain(seed); }
    const size_t total=size_t(n)*batch;
    Buffer<Vec> positions(total);
    Buffer<Vec> trial_buf(size_t(n) * sizeof(Vec) > 98304 ? total : 1);
    Buffer<Pair> sh(total*history), yh(total*history);
    Buffer<Score> device_scores(batch);
    Points population(total);
    std::vector<Score> scores(batch);
    std::vector<Basin> archive;
    auto start=std::chrono::steady_clock::now();
    for (int r=0; r<o.rounds; ++r) {
        int warm=(3*batch+2)/5;
        std::vector<Profile> profiles(archive.size());
        for (int b=0; b<batch; ++b) {
            Points p;
            if (!r && !seed.empty() && b<warm) {
                p=seed;
                if (b) perturb(p,seed_profile,(b-1)%3,rng);
            } else if (r && (b==0 || b%10!=9)) {
                int parent=b==0 ? 0 : choose(rng,int(archive.size()));
                p=archive[parent].p;
                if (b && b%4==0 && archive.size()>1) {
                    int mate=(parent+1+choose(rng,int(archive.size())-1))%int(archive.size());
                    p=crossover(std::move(p),archive[mate].p,rng);
                } else if (b) {
                    if (profiles[parent].empty()) profiles[parent]=strain(p);
                    perturb(p,profiles[parent],(b-1)%3,rng);
                }
            } else {
                int idx=(!r && !seed.empty()) ? b-warm : b;
                p=fresh(n,(idx+r)%5,rng);
            }
            std::copy(p.begin(),p.end(),population.begin()+size_t(b)*n);
        }
        CU(cudaMemcpy(positions.p,population.data(),total*sizeof(Vec),cudaMemcpyHostToDevice));
        launch_quench(positions.p, trial_buf.p, sh.p, yh.p, device_scores.p, batch, n, o.iters);
        CU(cudaMemcpy(scores.data(),device_scores.p,batch*sizeof(Score),cudaMemcpyDeviceToHost));
        CU(cudaMemcpy(population.data(),positions.p,total*sizeof(Vec),cudaMemcpyDeviceToHost));
        size_t steps=0;
        for (int b=0; b<batch; ++b) {
            auto first=population.begin()+size_t(b)*n;
            if (std::isfinite(scores[b].energy) && std::isfinite(scores[b].grad))
                archive.push_back({scores[b],Points(first,first+n)});
            steps+=scores[b].accepted;
        }
        std::sort(archive.begin(),archive.end(),[](const Basin& a,const Basin& b){
            if (a.score.energy!=b.score.energy) return a.score.energy<b.score.energy;
            return a.score.grad<b.score.grad;
        });
        std::vector<Basin> distinct;
        for (auto& v:archive) {
            if (distinct.empty() || v.score.energy-distinct.back().score.energy>1e-5)
                distinct.push_back(std::move(v));
            else {
                auto& old=distinct.back();
                double ulps=8*std::numeric_limits<double>::epsilon()*std::max(1.0,old.score.energy);
                if (v.score.energy-old.score.energy<=ulps && v.score.grad<old.score.grad)
                    old=std::move(v);
            }
        }
        size_t unique=distinct.size();
        if (!unique) throw std::runtime_error("every trajectory had a non-finite score");
        if (unique>16) distinct.resize(16);
        archive=std::move(distinct);
        write_best(o.out,archive.front());
        auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        std::cout<<"[R"<<std::setfill('0')<<std::setw(2)<<r+1<<"] best_E="<<std::setprecision(17)
                 <<archive[0].score.energy<<" ||grad||="<<archive[0].score.grad
                 <<" unique_basins="<<unique<<" accepted_steps="<<steps
                 <<" elapsed="<<std::setprecision(5)<<elapsed<<"s"<<std::endl;
        if (archive[0].score.energy<=o.target) break;
    }
    return 0;
}
#endif
} // namespace
#ifndef __CUDACC_RTC__
int main(int argc, char** argv) {
    try { return solve(parse(argc,argv)); }
    catch (const std::exception& e) { std::cerr<<"apex_thomson: "<<e.what()<<'\n'; return 1; }
}
#endif
