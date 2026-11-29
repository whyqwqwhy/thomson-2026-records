# New Putative Global Minima for the Thomson Problem (s = 1) at N = 743 and N = 777

**Author:** Hanyu Wang  
**Date:** November 29, 2026  
**Benchmark Reference:** P. Amore & D. J. Wales, *"Efficient searches for low-energy structures in clusters with thousands of particles: Application to the Thomson problem,"* *J. Chem. Phys.* **165**, 164104 (2026) ([arXiv:2610.08122](https://arxiv.org/abs/2610.08122), [doi:10.1063/5.0355867](https://doi.org/10.1063/5.0355867)), and the [Cambridge Riesz Energy Database (`s = 1`, updated 2026-11-22)](https://www-wales.ch.cam.ac.uk/~wales/CCD/Thomson/site/s_1/index.html).

![Summary of Certified New Putative Minima for N = 743 and N = 777](figures/thomson_2026_records_summary.png)

---

## Key Results

Using a native double-precision CUDA Riemannian L-BFGS engine (`sm_120`, RTX 5090 D) combined with Spherical-Voronoi 12-defect-island surgical perturbations, **great-circle hemisphere slip (`surg_m5`)**, soft global thermal shakes (`surg_m6`), and Kabsch/Hungarian spatial patch recombination, we swept the `N ≤ 1000` entries of the November 2026 Cambridge Riesz `s = 1` database and discovered **two new putative global minima (lowest-known Coulomb energies to our knowledge)**:

| N | Earlier Literature | Amore & Wales (2026) / Cambridge `2026-11-22` | **This Work (50-digit `mp.iv` certified)** | **Energy Drop ΔE** | Point Group | Voronoi `(d=5, 6, 7)` | Smallest Internal Hessian `λ₄` |
|---:|---:|---:|---:|---:|:---:|:---|---:|
| **743** | `264837.70097130` *(Roshal et al., 2015)* | `264837.5858503621` | **`264837.4894859705`** | **`-0.09636439`** | `C₁` | `(25, 705, 13)` *(was `26, 703, 14`)* | **`+1.3922`** (`0` neg, `3` rot) |
| **777** | `289902.13212320` *(Altschuler & Pérez-Garrido, 2006)* | `289900.8082429849` | **`289900.6756719461`** | **`-0.13257104`** | **`C₂`** *(to `8.2 × 10⁻¹²`; was `C₁`)* | `(24, 741, 12)` *(Euler sum = 12)* | **`+4.0375`** (`0` neg, `3` rot) |

### Physical Highlights

1. **`N = 743` (`ΔE = -0.09636439`)**: A great-circle hemisphere slip (`surg_m5`) lowered the energy by nearly a tenth of a Coulomb unit while annihilating one excess `5–7` dislocation pair—reducing the Spherical Voronoi defect census from `{5: 26, 6: 703, 7: 14}` to `{5: 25, 6: 705, 7: 13}` (Euler sum `∑(6 − dᵢ) = 12`, invariant under `10⁻⁹` perturbations).
2. **`N = 777` (`ΔE = -0.13257104`, spontaneous `C₁ → C₂` transition)**: Without imposing any symmetry constraint, our Riemannian L-BFGS + hemisphere-slip search broke out of the asymmetric `C₁` basin (`289900.80824298`) into a clean **`C₂`-symmetric crystalline minimum** (1 fixed charge on the `C₂` axis and `388` symmetric pairs, rotational Hausdorff error `8.2 × 10⁻¹²`). Projecting and re-optimizing inside the exact `C₂` subspace confirms the energy is unchanged within `6 × 10⁻¹¹`.

| `N = 743` (3D Voronoi + Mollweide Scar Map) | `N = 777` (3D Voronoi + Mollweide Scar Map) |
| :---: | :---: |
| ![N=743](figures/record_N743.png) | ![N=777](figures/record_N777.png) |

---

## Independent Verification & Audit Trail

Every reported configuration passed a **three-layer verification gate** plus an **independent referee audit** ([`audit/CLAUDE_FABLE_52_INDEPENDENT_AUDIT.md`](audit/CLAUDE_FABLE_52_INDEPENDENT_AUDIT.md) and [`audit/AUDIT_CLOSURE_REPORT.md`](audit/AUDIT_CLOSURE_REPORT.md)):

1. **50-Digit Certified Interval Arithmetic (`mpmath.iv`, `dps = 50`)**: Every coordinate vector is read directly from the published `.dat` files, converted via exact `mp.mpf(float)`, strictly projected onto `‖rᵢ‖₂ = 1`, and summed over all `N(N-1)/2` pairs. Both upper bounds strictly beat the official Cambridge `.dat` lower bounds (`E_hi_new < E_lo_cambridge`, interval width `< 9 × 10⁻⁴¹`).
2. **Independent Second Implementation**: Cross-checked with `scipy.spatial.distance.pdist` + exact IEEE-754 compensated summation (`math.fsum`); agreement with 50-digit `mpmath` is `< 5 × 10⁻¹¹`.
3. **Strict Local Minimality (`2N × 2N` Riemannian Hessian)**: Exact tangent-space Riemannian Hessian diagonalization (including the Weingarten curvature correction `(Vᵢ/2) Pᵢ`) confirms **`0` negative eigenvalues**, **exact `3` zero `SO(3)` rotational modes** (`< 1.5 × 10⁻¹¹`), and strictly positive minimum internal vibrational eigenvalues (`λ₄ = +1.3922` for `N = 743`, `λ₄ = +4.0375` for `N = 777`).
4. **Prior-Art Cross-Check & Self-Caught Quarantine (`N = 534`)**: All breakthroughs were checked against (i) the Cambridge Riesz `s = 1` database (`2026-11-22`), (ii) the classic Cambridge Thomson table (`table.html`), and (iii) Wayne Deeter's `deetour.net/oppp/thomson/` (`N = 4..552`). Our sweep also lowered Cambridge's `N = 534` entry (`135762.9036990 → 135762.8632899`), but direct verification of Wayne Deeter's `e.534.txt` confirmed an already-lower `C₂` configuration at `135762.8145401`. Accordingly, `N = 534` was strictly excluded from our new-minimum claims.

---

## Certified Coordinate Files & SHA-256 Checksums

All coordinate files in [`cambridge_submission/`](cambridge_submission/) match the native numerical format of the Cambridge Riesz `s = 1` database (`%.18e` Cartesian `x y z` points and interleaved spherical colatitude/azimuth `(θ, φ)` radians):

| File | N | 50-Digit Exact Energy (`mp.mpf`) | SHA-256 |
|:---|---:|---:|:---|
| [`cambridge_submission/thomson_N743_s1_points.dat`](cambridge_submission/thomson_N743_s1_points.dat) | 743 | `264837.48948597050499` | `825e983dd49a66737599aaae5232ef4a007d4ac8b2d45d6ef5f2e3cfa8132605` |
| [`cambridge_submission/thomson_N743_s1_angles.dat`](cambridge_submission/thomson_N743_s1_angles.dat) | 743 | `264837.48948597050499` | `f2257c9a9db7471cf590ae200d7765842296697c57df512af76f01a88a112465` |
| [`cambridge_submission/thomson_N777_s1_points.dat`](cambridge_submission/thomson_N777_s1_points.dat) | 777 | `289900.67567194606336` | `19ce419931a41d1456ee4b3d97d66d1f954fabd5ac8fe1d2a30b04f265f9a1f2` |
| [`cambridge_submission/thomson_N777_s1_angles.dat`](cambridge_submission/thomson_N777_s1_angles.dat) | 777 | `289900.67567194606336` | `bf5516bd23b20b0a26cf2e12a5d0cf667e5a8443c339aed8b15c6905943f14d2` |

---

## Independent Reproduction

### 1. Independently verify the coordinates in 50-digit interval arithmetic (~25s per file)
```bash
pip install numpy scipy mpmath
python verifiers/verify_thomson.py --input cambridge_submission/thomson_N743_s1_points.dat --dps 50
python verifiers/verify_thomson.py --input cambridge_submission/thomson_N777_s1_points.dat --dps 50
```

### 2. Compile the native CUDA double-precision Riemannian L-BFGS engine
```bash
nvcc -O3 -std=c++17 -arch=sm_120 --fmad=false cuda/apex_thomson_v2_5090.cu -o apex_thomson_v2_5090.out
```

---

## Repository Structure

```text
thomson-2026-records/
├── cambridge_submission/
│   ├── EMAIL_DRAFT_PROF_WALES.md         # Ready-to-send submission to Prof. David J. Wales
│   ├── thomson_N743_s1_points.dat        # 19-digit Cartesian coordinates on S^2
│   ├── thomson_N743_s1_angles.dat        # Interleaved (theta, phi) radians
│   ├── thomson_N777_s1_points.dat
│   └── thomson_N777_s1_angles.dat
├── records/
│   ├── CERTIFIED_MANIFEST.json           # 50-digit mp.iv comparison vs Cambridge 2026-11-22
│   ├── HESSIAN_AND_ROUNDTRIP_CERT.json   # Exact 2N x 2N Riemannian Hessian spectra
│   ├── FABLE_7_CHECK_CLOSURE.json        # SHA-256, C2 subspace, Voronoi stability, fsum checks
│   └── certificates/                     # Full per-N certified JSON artifacts
├── audit/
│   ├── CLAUDE_FABLE_52_INDEPENDENT_AUDIT.md
│   └── AUDIT_CLOSURE_REPORT.md
├── cuda/
│   └── apex_thomson_v2_5090.cu           # Native FP64 CUDA Riemannian L-BFGS quencher
├── solvers/
│   └── thomson_patch_recomb_5090.py      # 12-defect surgery + hemisphere slip + patch recomb
├── verifiers/
│   ├── verify_thomson.py                 # 50-digit mpmath + mp.iv + Voronoi verifier
│   └── certify_and_bundle_thomson.py     # Multi-catalog gate & bundler
└── figures/
    ├── thomson_2026_records_summary.png
    ├── record_N743.png
    └── record_N777.png
```

## References & Attribution
- P. Amore & D. J. Wales, *J. Chem. Phys.* **165**, 164104 (2026), [arXiv:2610.08122](https://arxiv.org/abs/2610.08122).
- Cambridge University Wales Group Riesz Energy Database (`s = 1`, updated 2026-11-22): `https://www-wales.ch.cam.ac.uk/~wales/CCD/Thomson/site/s_1/index.html`.
- D. Roshal, A. Myasnikova, & S. Rochal, *Phys. Lett. A* **379**, 372–376 (2015).
- E. L. Altschuler & A. Pérez-Garrido, *Phys. Rev. E* **73**, 036108 (2006).
- W. Deeter, *Best known minima for the Thomson Problem*, `https://deetour.net/oppp/thomson/`.

## License
MIT License — Copyright (c) 2026 Hanyu Wang.
