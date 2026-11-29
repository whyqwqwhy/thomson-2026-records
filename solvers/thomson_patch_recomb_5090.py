# -*- coding: utf-8 -*-
"""
Thomson 2026 World-Record Hunter:
  12-Defect-Island Surgical Perturbations + Kabsch/Hungarian Geometric Patch Recombination
  accelerated by native RTX 5090 D CUDA double-precision Riemannian L-BFGS (`apex_thomson_v2_5090.out`).

Runs directly ON the RTX 5090 D Linux server (with 208 CPU cores for Voronoi/Kabsch/Hungarian!).
Zero paid LLM spend during high-throughput search!
"""
from __future__ import annotations

import argparse
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np
from scipy.optimize import linear_sum_assignment
from scipy.spatial import SphericalVoronoi, cKDTree


def load_coords(path: Path, n: int) -> np.ndarray:
    pts = []
    for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = ln.split()
        if len(parts) >= 3:
            try:
                v = [float(parts[-3]), float(parts[-2]), float(parts[-1])]
                if all(math.isfinite(x) for x in v):
                    pts.append(v)
            except ValueError:
                pass
    arr = np.asarray(pts[:n], dtype=np.float64)
    if arr.shape != (n, 3):
        raise ValueError(f"{path}: expected ({n},3), got {arr.shape}")
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def save_xyz(path: Path, coords: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [f"{r[0]:.17e} {r[1]:.17e} {r[2]:.17e}" for r in coords]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def gpu_quench_batch(
    cuda_bin: str,
    batch_coords: np.ndarray,
    iters: int,
    tmp_prefix: Path,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """Call native RTX 5090 D CUDA Riemannian L-BFGS quencher via raw float64 binary I/O."""
    B, N, _ = batch_coords.shape
    in_bin = tmp_prefix.with_suffix(".in.bin")
    out_bin = tmp_prefix.with_suffix(".out.bin")
    sc_json = tmp_prefix.with_suffix(".scores.json")
    arr = np.ascontiguousarray(batch_coords, dtype=np.float64)
    arr.tofile(in_bin)

    cmd = [
        cuda_bin,
        "--N", str(N),
        "--batch", str(B),
        "--lbfgs-iters", str(iters),
        "--batch-in", str(in_bin),
        "--batch-out", str(out_bin),
        "--scores-out", str(sc_json),
    ]
    p = subprocess.run(cmd, capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError(f"CUDA quench failed rc={p.returncode}: {p.stderr}\n{p.stdout}")
    out = np.fromfile(out_bin, dtype=np.float64).reshape(B, N, 3)
    scores = json.loads(sc_json.read_text(encoding="utf-8"))
    return out, scores


def find_defect_islands(coords: np.ndarray) -> Tuple[List[np.ndarray], np.ndarray, Dict[int, int]]:
    """
    Detect all non-6-coordinated Voronoi defect particles (d != 6) and cluster them into
    spatially distinct topological defect islands (the ~12 scars/rosettes on S^2).
    Returns: (island_centroids, defect_indices, degree_histogram)
    """
    N = len(coords)
    ell = math.sqrt(4.0 * math.pi / N)
    sv = SphericalVoronoi(coords, radius=1.0, center=np.zeros(3))
    hist: Dict[int, int] = {}
    defects = []
    for idx, reg in enumerate(sv.regions):
        d = len(reg)
        hist[d] = hist.get(d, 0) + 1
        if d != 6:
            defects.append(idx)
    defect_idx = np.asarray(defects, dtype=np.int64)
    if len(defect_idx) == 0:
        return [np.array([0.0, 0.0, 1.0])], defect_idx, hist

    # Connected-components clustering of defect particles within 2.6 * ell
    dpts = coords[defect_idx]
    tree = cKDTree(dpts)
    adj = tree.query_ball_point(dpts, r=2.6 * ell)
    visited = np.zeros(len(defect_idx), dtype=bool)
    centroids: List[np.ndarray] = []
    for i in range(len(defect_idx)):
        if visited[i]:
            continue
        stack = [i]
        comp = []
        visited[i] = True
        while stack:
            u = stack.pop()
            comp.append(u)
            for v in adj[u]:
                if not visited[v]:
                    visited[v] = True
                    stack.append(v)
        c = dpts[comp].mean(axis=0)
        cn = np.linalg.norm(c)
        if cn > 1e-9:
            centroids.append(c / cn)
    return centroids, defect_idx, hist


def rodrigues_rotate(pts: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    c, s = math.cos(angle), math.sin(angle)
    k = axis / np.linalg.norm(axis)
    cross = np.cross(k, pts)
    dot = (pts @ k)[:, None]
    out = pts * c + cross * s + k[None, :] * (dot * (1.0 - c))
    return out / np.linalg.norm(out, axis=1, keepdims=True)


def surgical_perturb(
    coords: np.ndarray,
    islands: List[np.ndarray],
    rng: np.random.Generator,
    mode: int,
) -> np.ndarray:
    """
    Localized defect-island surgical perturbation keeping >= 80% of the sphere UNTOUCHED
    so independent island improvements remain spatially disjoint for Patch Recombination!
    """
    N = len(coords)
    ell = math.sqrt(4.0 * math.pi / N)
    out = coords.copy()
    center = islands[int(rng.integers(len(islands)))] if (islands and rng.random() < 0.85) else rng.normal(size=3)
    center = center / np.linalg.norm(center)
    dots = out @ center  # cos(angular_dist)

    if mode == 0:
        # Small-cap patch twist + gentle local jitter (shears a single scar/rosette!)
        ang_deg = float(rng.uniform(11.0, 26.0))
        cos_cut = math.cos(math.radians(ang_deg))
        mask = dots >= cos_cut
        if mask.sum() >= 3:
            twist = float(rng.uniform(0.18, 0.95)) * (1.0 if rng.random() < 0.5 else -1.0)
            out[mask] = rodrigues_rotate(out[mask], center, twist)
            jit = float(rng.uniform(0.05, 0.25)) * ell
            noise = rng.normal(size=(int(mask.sum()), 3))
            noise -= (noise * out[mask]).sum(axis=1, keepdims=True) * out[mask]
            out[mask] += jit * noise
            out[mask] /= np.linalg.norm(out[mask], axis=1, keepdims=True)

    elif mode == 1:
        # Localized patch melt (re-crystallizes one defect island from hot tangent kick)
        k_melt = int(rng.integers(max(8, N // 110), max(22, N // 35)))
        idx = np.argsort(-dots)[:k_melt]
        amp = float(rng.uniform(0.28, 0.82)) * ell
        # Smooth Gaussian decay from center
        d_ang = np.arccos(np.clip(dots[idx], -1.0, 1.0))
        sigma = max(d_ang.max() * 0.65, ell)
        w = np.exp(-0.5 * (d_ang / sigma) ** 2)[:, None]
        noise = rng.normal(size=(k_melt, 3))
        noise -= (noise * out[idx]).sum(axis=1, keepdims=True) * out[idx]
        out[idx] += (amp * w) * noise
        out[idx] /= np.linalg.norm(out[idx], axis=1, keepdims=True)

    elif mode == 2:
        # Multi-bond Stone-Wales T1 90-degree flip inside one defect island
        k_loc = min(32, N)
        loc_idx = np.argsort(-dots)[:k_loc]
        sub = out[loc_idx]
        # Pairwise distances inside island
        diff = sub[:, None, :] - sub[None, :, :]
        d2 = (diff * diff).sum(axis=-1)
        np.fill_diagonal(d2, 99.0)
        n_flips = int(rng.integers(1, 5))
        used = set()
        for _ in range(n_flips):
            # Pick a close neighbor pair
            a = int(rng.integers(k_loc))
            b = int(np.argmin(d2[a]))
            ia, ib = int(loc_idx[a]), int(loc_idx[b])
            if ia in used or ib in used:
                continue
            used.add(ia); used.add(ib)
            mid = out[ia] + out[ib]
            mn = np.linalg.norm(mid)
            if mn < 1e-9:
                continue
            mid /= mn
            ang = float(rng.uniform(math.pi * 0.38, math.pi * 0.56)) * (1.0 if rng.random() < 0.5 else -1.0)
            pair = rodrigues_rotate(np.vstack([out[ia], out[ib]]), mid, ang)
            out[ia], out[ib] = pair[0], pair[1]

    elif mode == 3:
        # Dual-island simultaneous surgery (two distinct defect islands!)
        out = surgical_perturb(out, islands, rng, int(rng.integers(0, 3)))
        if len(islands) >= 2:
            # Pick an island far from `center`
            far_islands = [c for c in islands if float(c @ center) < 0.3]
            if far_islands:
                out = surgical_perturb(out, far_islands, rng, int(rng.integers(0, 3)))

    elif mode == 4:
        # Particle deletion-insertion glide inside one defect island (adds/removes 1 lattice step!)
        k_loc = min(24, N)
        loc_idx = np.argsort(-dots)[:k_loc]
        # Pick 1 particle in island, jump it across the island to an interstitial midpoint
        src_i = int(loc_idx[int(rng.integers(k_loc))])
        dst_pair = loc_idx[rng.choice(k_loc, size=3, replace=False)]
        new_pos = out[dst_pair].mean(axis=0) + 0.15 * ell * rng.normal(size=3)
        out[src_i] = new_pos / np.linalg.norm(new_pos)

    elif mode == 5:
        # Great-circle hemisphere slip (breaks chiral/lattice locking between opposite hemispheres!)
        axis = rng.normal(size=3)
        axis /= np.linalg.norm(axis)
        hemi = (out @ axis) >= float(rng.uniform(-0.15, 0.15))
        if 3 <= hemi.sum() <= N - 3:
            slip = float(rng.uniform(0.35, 1.45)) * ell * (1.0 if rng.random() < 0.5 else -1.0)
            out[hemi] = rodrigues_rotate(out[hemi], axis, slip)

    else:
        # Soft global thermal shake (allows multi-island coordinated barrier crossing!)
        amp = float(rng.uniform(0.14, 0.38)) * ell
        noise = rng.normal(size=(N, 3))
        noise -= (noise * out).sum(axis=1, keepdims=True) * out
        out += amp * noise
        out /= np.linalg.norm(out, axis=1, keepdims=True)

    return out


def align_to_reference(cand: np.ndarray, ref: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """
    Match cand particles 1-to-1 to ref particles (Hungarian assignment on local Euclidean distance)
    and apply exact SO(3) Kabsch rotation so global rigid-body drift is zero!
    Returns: (aligned_cand_matched_to_ref_order, per_particle_displacement_norms)
    """
    # Step 1: Nearest-neighbor / Hungarian matching in current frame
    # (Localized patch perturbations keep >80% of sphere unrotated, so direct distance cost is already aligned!)
    diff_dots = np.clip(ref @ cand.T, -1.0, 1.0)
    cost = 2.0 - 2.0 * diff_dots  # exact squared chordal distance on S^2!
    _, col_ind = linear_sum_assignment(cost)
    matched = cand[col_ind]

    # Step 2: Weighted Kabsch SO(3) alignment using the stationary core (bottom 60% displacements)
    d0 = np.linalg.norm(matched - ref, axis=1)
    core = np.argsort(d0)[: max(20, int(0.60 * len(ref)))]
    H = matched[core].T @ ref[core]
    U, _, Vt = np.linalg.svd(H)
    R = Vt.T @ U.T
    if np.linalg.det(R) < 0:
        Vt[-1, :] *= -1.0
        R = Vt.T @ U.T
    aligned = matched @ R.T
    aligned /= np.linalg.norm(aligned, axis=1, keepdims=True)
    disp = np.linalg.norm(aligned - ref, axis=1)
    return aligned, disp


def generate_patch_recombinations(
    ref: np.ndarray,
    pool: List[Dict[str, Any]],
    max_hybrids: int,
    rng: np.random.Generator,
) -> List[np.ndarray]:
    """
    True Spatial Patch Recombination (2026 N=2502 breakthrough technique!):
    For pairs (A, B) in elite pool whose rearranged patches relative to `ref` are
    spatially disjoint, splice B's rearranged patch onto A (both direct region copy
    and displacement-field superposition)!
    """
    N = len(ref)
    ell = math.sqrt(4.0 * math.pi / N)
    thresh = 0.08 * ell
    hybrids: List[np.ndarray] = []

    # Prepare masks for all pool entries that differ non-trivially from ref
    valid = [p for p in pool if p["moved_count"] >= 3 and p["moved_count"] <= int(0.45 * N)]
    if len(valid) < 2:
        return hybrids

    pairs = []
    for i in range(len(valid)):
        for j in range(i + 1, len(valid)):
            ma, mb = valid[i]["mask"], valid[j]["mask"]
            inter = int((ma & mb).sum())
            min_sz = min(int(ma.sum()), int(mb.sum()))
            overlap_frac = inter / max(1, min_sz)
            if overlap_frac <= 0.20:
                # Score pair by sum of energies (lower is better!) + disjointness
                pairs.append((valid[i]["energy"] + valid[j]["energy"], overlap_frac, i, j))
    pairs.sort(key=lambda t: t[0])

    for _, ovf, i, j in pairs:
        if len(hybrids) >= max_hybrids:
            break
        pa, pb = valid[i]["aligned"], valid[j]["aligned"]
        ma, mb = valid[i]["mask"], valid[j]["mask"]

        # Splice 1: Direct spatial region copy (keep A everywhere except B's moved patch!)
        h1 = pa.copy()
        h1[mb] = pb[mb]
        h1 /= np.linalg.norm(h1, axis=1, keepdims=True)
        hybrids.append(h1)

        # Splice 2: Displacement field superposition on S^2
        if len(hybrids) < max_hybrids:
            h2 = ref + (pa - ref) + (pb - ref)
            h2 /= np.linalg.norm(h2, axis=1, keepdims=True)
            hybrids.append(h2)

    return hybrids


def main() -> None:
    ap = argparse.ArgumentParser(description="RTX 5090 D Thomson Patch-Recombination 2026 Record Hunter")
    ap.add_argument("--N", type=int, required=True)
    ap.add_argument("--sota", type=float, required=True, help="Exact Nov-2026 world record energy")
    ap.add_argument("--seed-file", required=True, help="Current 2026 world-record .dat/.xyz coordinate file")
    ap.add_argument("--cuda-bin", default="./cuda/apex_thomson_v2_5090.out")
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=12)
    ap.add_argument("--lbfgs-iters", type=int, default=1400)
    ap.add_argument("--seed", type=int, default=20261129)
    ap.add_argument("--out-dir", default="runs/recomb")
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed + args.N)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_prefix = out_dir / f"tmp_N{args.N}"

    ref = load_coords(Path(args.seed_file), args.N)
    # Quench seed once cleanly to establish exact float64 baseline
    ref_out, ref_sc = gpu_quench_batch(args.cuda_bin, ref[None, :, :], max(2000, args.lbfgs_iters), tmp_prefix)
    ref = ref_out[0]
    ref_e = float(ref_sc[0]["energy"])
    ref_g = float(ref_sc[0]["grad"])
    islands, defects, hist = find_defect_islands(ref)
    print(
        f"=== [PATCH-RECOMB N={args.N}] true_2026_SOTA={args.sota:.10f} | "
        f"seed_E={ref_e:.10f} (delta={ref_e - args.sota:+.3e}, ||g||={ref_g:.2e}) | "
        f"defect_islands={len(islands)} hist={hist} ===",
        flush=True,
    )

    best_e = ref_e
    best_g = ref_g
    best_coords = ref.copy()
    ell = math.sqrt(4.0 * math.pi / args.N)
    move_thresh = 0.08 * ell

    # Pool stores aligned low-energy distinct basins for spatial patch recombination
    pool: List[Dict[str, Any]] = []
    t_start = time.time()

    for rnd in range(1, args.rounds + 1):
        t0 = time.time()
        # Generate batch:
        #   - Up to 35% spatial patch recombinations from current elite pool (once pool >= 2)
        #   - Remaining: localized defect-island surgeries around best_coords & top pool basins
        hybrids = generate_patch_recombinations(ref, pool, max_hybrids=int(0.35 * args.batch), rng=rng)
        n_hyb = len(hybrids)

        batch_arr = np.zeros((args.batch, args.N, 3), dtype=np.float64)
        tags: List[str] = []
        for idx, h in enumerate(hybrids):
            batch_arr[idx] = h
            tags.append("patch_recomb")

        # Refresh defect islands on current best every 3 rounds or when best improves
        cur_islands = islands
        for b in range(n_hyb, args.batch):
            # 60% mutate current global best, 40% mutate random elite from pool (replica-exchange diversity!)
            if pool and (b - n_hyb) % 5 >= 3:
                parent = pool[int(rng.integers(min(12, len(pool))))]["aligned"]
            else:
                parent = best_coords
            mode = (b - n_hyb) % 7
            batch_arr[b] = surgical_perturb(parent, cur_islands, rng, mode)
            tags.append(f"surg_m{mode}")

        relaxed, scores = gpu_quench_batch(args.cuda_bin, batch_arr, args.lbfgs_iters, tmp_prefix)

        # Ingest all finite distinct low-energy structures into pool & check for NEW RECORD!
        n_new_pool = 0
        improved_this_round = False
        recomb_wins = 0
        best_round_e = float("inf")
        best_round_tag = ""

        # Accept structures within +0.25 of current best into pool for recombination!
        pool_cutoff = best_e + max(0.08, 0.0002 * args.N)
        order = np.argsort([s["energy"] if math.isfinite(s["energy"]) else 1e30 for s in scores])

        for idx in order:
            sc = scores[int(idx)]
            e = float(sc["energy"])
            g = float(sc["grad"])
            if not (math.isfinite(e) and math.isfinite(g)):
                continue
            if e < best_round_e:
                best_round_e = e
                best_round_tag = tags[int(idx)]
            if e < best_e - 1e-7:
                best_e = e
                best_g = g
                best_coords = relaxed[int(idx)].copy()
                improved_this_round = True
                if tags[int(idx)] == "patch_recomb":
                    recomb_wins += 1
            if e <= pool_cutoff and len(pool) < 64:
                # Deduplicate by energy
                if not any(abs(e - p["energy"]) < 1e-5 for p in pool):
                    al, disp = align_to_reference(relaxed[int(idx)], ref)
                    mask = disp > move_thresh
                    pool.append({
                        "energy": e,
                        "grad": g,
                        "tag": tags[int(idx)],
                        "aligned": al,
                        "mask": mask,
                        "moved_count": int(mask.sum()),
                    })
                    n_new_pool += 1

        # Keep top 36 lowest-energy distinct structures in pool (prioritizing localized rearrangements!)
        pool.sort(key=lambda d: d["energy"])
        pool = pool[:36]

        if improved_this_round:
            islands, defects, hist = find_defect_islands(best_coords)
            # Also rebase `ref`? Keep original ref OR update ref when big gain? Keeping `ref` preserves aligned patch library,
            # while mutating `best_coords` explores around the new winner!

        dt = time.time() - t0
        delta_sota = best_e - args.sota
        flag = " *** NEW_2026_RECORD! ***" if delta_sota < -1e-6 else ""
        print(
            f"[R{rnd:02d}/{args.rounds}] best_E={best_e:.10f} (vs_2026_SOTA={delta_sota:+.6f}) "
            f"rnd_best={best_round_e:.7f}({best_round_tag}) hyb={n_hyb} pool={len(pool)}(+{n_new_pool}) "
            f"dt={dt:.1f}s{flag}",
            flush=True,
        )

    # Final ultra-deep polish (4000 L-BFGS iters) on the winner!
    pol_out, pol_sc = gpu_quench_batch(args.cuda_bin, best_coords[None, :, :], 4000, tmp_prefix)
    best_coords = pol_out[0]
    best_e = float(pol_sc[0]["energy"])
    best_g = float(pol_sc[0]["grad"])
    delta_sota = best_e - args.sota
    beat = delta_sota < -1e-6

    res_obj = {
        "N": args.N,
        "true_2026_sota": args.sota,
        "seed_file": args.seed_file,
        "seed_energy": ref_e,
        "best_energy": best_e,
        "delta_vs_2026_sota": delta_sota,
        "beat_2026_sota": beat,
        "max_tangent_grad": best_g,
        "pool_size": len(pool),
        "total_elapsed_s": round(time.time() - t_start, 2),
        "coords": best_coords.tolist(),
    }
    tag_prefix = "BREAKTHROUGH_" if beat else "result_"
    out_json = out_dir / f"{tag_prefix}N{args.N}.json"
    out_json.write_text(json.dumps(res_obj, indent=2), encoding="utf-8")
    save_xyz(out_dir / f"{tag_prefix}N{args.N}.xyz", best_coords)
    print(
        f"=== [FINAL N={args.N}] BEAT_2026_SOTA={beat}  E={best_e:.10f}  "
        f"vs_SOTA={delta_sota:+.7f}  ||g||={best_g:.2e}  saved={out_json} ===",
        flush=True,
    )


if __name__ == "__main__":
    main()
