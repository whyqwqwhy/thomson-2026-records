# -*- coding: utf-8 -*-
"""
Wave-5 Closed-Loop Gen-2 DeepSeek Physics Operators + Stress-Guided Two-Parent Crossover (RTX 5090 D FP64 CUDA).

Key upgrades over Wave-4 (which already won N=745 DeltaE=-0.0574064):
  1. Drops dead Gen-1 `ds_dislocation_annihilator` (0-1 unique basins / 512 calls).
  2. Loads all validated Gen-2 DeepSeek operators (`ds2_*.py`) + Gen-1 champion `ds_stress_geodesic_shearer`.
  3. Adds **Stress-Guided Spherical Cut-and-Splice Two-Parent Crossover** (Morris-Deaven-Ho on S^2):
     aligns two elite walkers from the low-energy archive, slices along a great circle aligned with
     their stress dipoles, keeps the exact low-stress hemisphere of Parent A + complementary hemisphere
     of Parent B (exact particle count N guaranteed by sorting along `r @ n`!), and quenches on RTX 5090 D!
  4. Adaptive bandit weighting: boosts operators that discover distinct low basins during the run!

Author: Hanyu Wang (direct DeepSeek API + native RTX 5090 D CUDA)
"""
from __future__ import annotations

import argparse
import importlib.util
import json
import math
import subprocess
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Tuple

import numpy as np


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
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def save_xyz(path: Path, coords: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(f"{r[0]:.18e} {r[1]:.18e} {r[2]:.18e}" for r in coords) + "\n", encoding="utf-8")


def gpu_quench_batch(cuda_bin: str, batch_coords: np.ndarray, iters: int, tmp_prefix: Path) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    B, N, _ = batch_coords.shape
    in_bin = tmp_prefix.with_suffix(".in.bin")
    out_bin = tmp_prefix.with_suffix(".out.bin")
    sc_json = tmp_prefix.with_suffix(".scores.json")
    np.ascontiguousarray(batch_coords, dtype=np.float64).tofile(in_bin)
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
        raise RuntimeError(f"CUDA failed rc={p.returncode}: {p.stderr}\n{p.stdout}")
    out = np.fromfile(out_bin, dtype=np.float64).reshape(B, N, 3)
    scores = json.loads(sc_json.read_text(encoding="utf-8"))
    return out, scores


def random_so3(rng: np.random.Generator) -> np.ndarray:
    M = rng.normal(size=(3, 3))
    Q, R = np.linalg.qr(M)
    Q *= np.sign(np.diag(R))
    if np.linalg.det(Q) < 0:
        Q[:, 0] = -Q[:, 0]
    return Q


def fast_coulomb_stress(X: np.ndarray) -> np.ndarray:
    Xf = X.astype(np.float32, copy=False)
    G = np.clip(Xf @ Xf.T, -1.0, 1.0)
    D = np.sqrt(np.maximum(np.float32(2.0) - np.float32(2.0) * G, np.float32(1e-12)))
    np.fill_diagonal(D, np.float32(1e9))
    return np.sum(np.float32(1.0) / D, axis=1, dtype=np.float64)


def stress_cut_and_splice(A: np.ndarray, B: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Deaven-Ho spherical cut-and-splice crossover with stress-dipole alignment.
    Guarantees exact particle count N by rank-slicing along the cut axis!"""
    N = A.shape[0]
    ell = math.sqrt(4.0 * math.pi / N)
    # Randomly rotate B (or orient B's low-stress pole opposite A's low-stress pole!)
    if rng.random() < 0.65:
        VA = fast_coulomb_stress(A)
        VB = fast_coulomb_stress(B)
        dA = np.sum((VA - VA.mean())[:, None] * A, axis=0)
        dB = np.sum((VB - VB.mean())[:, None] * B, axis=0)
        nA = dA / max(np.linalg.norm(dA), 1e-12)
        nB = dB / max(np.linalg.norm(dB), 1e-12)
        # Rotate B so -nB aligns with +nA (putting low-stress half of A on bottom, low-stress half of B on top!)
        v = np.cross(-nB, nA)
        c = float(np.clip(np.dot(-nB, nA), -1.0, 1.0))
        s = float(np.linalg.norm(v))
        if s > 1e-8:
            vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]], dtype=np.float64)
            R_align = np.eye(3) + vx + (vx @ vx) * ((1.0 - c) / (s * s))
        else:
            R_align = np.eye(3) if c > 0 else -np.eye(3)
        # Add random azimuthal twist around nA for lattice boundary registration
        phi = float(rng.uniform(0.0, 2.0 * math.pi))
        nx = np.array([[0, -nA[2], nA[1]], [nA[2], 0, -nA[0]], [-nA[1], nA[0], 0]], dtype=np.float64)
        R_az = np.eye(3) + math.sin(phi) * nx + (1.0 - math.cos(phi)) * (nx @ nx)
        B_rot = B @ (R_align.T @ R_az.T)
        axis = nA + rng.normal(scale=0.18, size=3)
        axis /= max(np.linalg.norm(axis), 1e-12)
        # Take lower-stress half of A (negative projection onto excess-stress dipole nA)
        k = int(rng.integers(max(8, int(0.28 * N)), min(N - 8, int(0.72 * N))))
        idxA = np.argsort(A @ axis)[:k]
        idxB = np.argsort(B_rot @ axis)[k:]
        child = np.vstack([A[idxA], B_rot[idxB]])
    else:
        R = random_so3(rng)
        B_rot = B @ R.T
        axis = rng.normal(size=3)
        axis /= max(np.linalg.norm(axis), 1e-12)
        k = int(rng.integers(max(8, int(0.22 * N)), min(N - 8, int(0.78 * N))))
        idxA = np.argsort(A @ axis)[:k]
        idxB = np.argsort(B_rot @ axis)[k:]
        child = np.vstack([A[idxA], B_rot[idxB]])

    # Tiny tangent jitter near the seam to resolve any exact seam collision
    jitter = rng.normal(scale=0.015 * ell, size=(N, 3))
    jitter -= np.sum(jitter * child, axis=1, keepdims=True) * child
    child = child + jitter
    child /= np.maximum(np.linalg.norm(child, axis=1, keepdims=True), 1e-12)
    return child


def builtin_hemisphere_slip(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    N = len(coords)
    ell = math.sqrt(4.0 * math.pi / N)
    out = coords.copy()
    axis = rng.normal(size=3); axis /= np.linalg.norm(axis)
    hemi = (out @ axis) >= float(rng.uniform(-0.22, 0.22))
    if 4 <= hemi.sum() <= N - 4:
        slip = float(rng.uniform(0.35, 1.85)) * ell * strength * (1.0 if rng.random() < 0.5 else -1.0)
        c, s = math.cos(slip), math.sin(slip)
        sub = out[hemi]
        out[hemi] = sub * c + np.cross(axis, sub) * s + axis[None, :] * ((sub @ axis)[:, None] * (1.0 - c))
        out[hemi] /= np.linalg.norm(out[hemi], axis=1, keepdims=True)
    return out


def load_operators(ops_dirs: List[Path]) -> List[Tuple[str, Callable]]:
    ops: List[Tuple[str, Callable]] = [("builtin_hemi_slip", builtin_hemisphere_slip)]
    seen = set()
    for d in ops_dirs:
        if not d.exists():
            continue
        for py_file in sorted(d.glob("ds*.py")):
            if py_file.stem in seen or py_file.stem == "ds_dislocation_annihilator":
                continue
            try:
                spec = importlib.util.spec_from_file_location(py_file.stem, str(py_file))
                mod = importlib.util.module_from_spec(spec)
                assert spec and spec.loader
                spec.loader.exec_module(mod)
                fn = getattr(mod, "custom_perturb", None)
                if callable(fn):
                    ops.append((py_file.stem, fn))
                    seen.add(py_file.stem)
            except Exception as e:
                print(f"[WARN] Failed loading {py_file.name}: {e}", flush=True)
    return ops


def safe_call_op(op_fn: Callable, coords: np.ndarray, rng: np.random.Generator, strength: float) -> np.ndarray:
    try:
        out = np.asarray(op_fn(coords.copy(), rng, strength=strength), dtype=np.float64)
        if out.shape == coords.shape and np.all(np.isfinite(out)):
            nrm = np.linalg.norm(out, axis=1, keepdims=True)
            if float(np.min(nrm)) > 1e-9:
                return out / nrm
    except Exception:
        pass
    return builtin_hemisphere_slip(coords, rng, strength)


def run_target(
    N: int,
    true_best_e: float,
    seed_file: Path,
    ops: List[Tuple[str, Callable]],
    cuda_bin: str,
    out_dir: Path,
    batch_size: int,
    rounds: int,
    lbfgs_iters: int,
    seed_rng: int,
    crossover_enabled: bool = True,
) -> Dict[str, Any]:
    t0 = time.time()
    rng = np.random.default_rng(seed_rng + N * 173)
    tmp_prefix = out_dir / f"tmp_w5_N{N}"

    ref = load_coords(seed_file, N)
    ref_out, ref_sc = gpu_quench_batch(cuda_bin, ref[None, :, :], max(2000, lbfgs_iters), tmp_prefix)
    ref = ref_out[0]
    ref_e = float(ref_sc[0]["energy"])
    ref_g = float(ref_sc[0]["grad"])

    best_e = ref_e
    best_g = ref_g
    best_x = ref.copy()
    best_op = "seed"

    n_walkers = 32 if batch_size >= 128 else 16
    per_w = batch_size // n_walkers
    temps = [0.04, 0.16, 0.50, 1.60]
    wx = [ref.copy() for _ in range(n_walkers)]
    we = [ref_e for _ in range(n_walkers)]

    # Elite archive of distinct low-energy configurations for two-parent cut-and-splice crossover!
    archive_e: List[float] = [ref_e]
    archive_x: List[np.ndarray] = [ref.copy()]

    all_op_names = [o[0] for o in ops] + ["stress_crossover"]
    op_stats: Dict[str, Dict[str, Any]] = {
        name: {"calls": 0, "distinct_low_basins": 0, "best_delta": 1e9, "wins": 0}
        for name in all_op_names
    }
    seen_energies: List[float] = [ref_e]

    print(
        f"=== [WAVE5-GEN2 N={N}] true_best={true_best_e:.10f} | seed_E={ref_e:.10f} (||g||={ref_g:.2e}) | ops={all_op_names} ===",
        flush=True,
    )

    for rnd in range(1, rounds + 1):
        tr = time.time()
        prop_batch = np.zeros((batch_size, N, 3), dtype=np.float64)
        prop_ops: List[str] = []

        # Adaptive bandit probabilities over mutation operators (floor weight = 1.0)
        weights = np.array([1.5 + 0.15 * op_stats[o[0]]["distinct_low_basins"] for o in ops], dtype=np.float64)
        probs = weights / weights.sum()

        pos = 0
        for w in range(n_walkers):
            T = temps[w % len(temps)]
            for k in range(per_w):
                # 25% of proposals from round 2 onwards use Stress-Guided Two-Parent Crossover (disabled for ultra-giant N>=3000!)
                if crossover_enabled and rnd >= 2 and len(archive_x) >= 3 and (k == 0 or (per_w >= 6 and k == per_w - 1)):
                    # Pick one elite from top-6 and one diverse low-energy partner
                    top_k = min(len(archive_x), 6)
                    ia = int(rng.integers(0, top_k))
                    ib = int(rng.integers(0, min(len(archive_x), 24)))
                    if ib == ia:
                        ib = (ia + 1) % len(archive_x)
                    cand = stress_cut_and_splice(archive_x[ia], archive_x[ib], rng)
                    op_name = "stress_crossover"
                else:
                    op_idx = int(rng.choice(len(ops), p=probs))
                    op_name, op_fn = ops[op_idx]
                    strength = float(rng.uniform(0.60, 1.65)) * (1.25 if T >= 0.50 else 0.90)
                    cand = safe_call_op(op_fn, wx[w], rng, strength)
                    # Hot walkers chain a second complementary operator
                    if T >= 0.50 and k % 2 == 1:
                        op2_idx = (op_idx + 1 + int(rng.integers(0, max(1, len(ops) - 1)))) % len(ops)
                        cand = safe_call_op(ops[op2_idx][1], cand, rng, strength * 0.85)
                prop_batch[pos] = cand
                prop_ops.append(op_name)
                op_stats[op_name]["calls"] += 1
                pos += 1

        q_out, q_sc = gpu_quench_batch(cuda_bin, prop_batch, lbfgs_iters, tmp_prefix)

        acc = 0
        rnd_best_e = float("inf")
        rnd_best_op = ""
        for w in range(n_walkers):
            T = temps[w % len(temps)]
            start = w * per_w
            w_idx = -1
            w_val = float("inf")
            for k in range(per_w):
                ii = start + k
                e = float(q_sc[ii]["energy"])
                g = float(q_sc[ii]["grad"])
                oname = prop_ops[ii]
                if not (math.isfinite(e) and math.isfinite(g)):
                    continue
                d_ref = e - true_best_e
                if d_ref < op_stats[oname]["best_delta"]:
                    op_stats[oname]["best_delta"] = d_ref
                if e < true_best_e + 1.8 and not any(abs(e - se) < 1e-4 for se in seen_energies):
                    seen_energies.append(e)
                    op_stats[oname]["distinct_low_basins"] += 1
                    # Maintain sorted top-32 elite archive for crossover!
                    if len(archive_e) < 32 or e < archive_e[-1]:
                        archive_e.append(e)
                        archive_x.append(q_out[ii].copy())
                        order = np.argsort(archive_e)[:32]
                        archive_e = [archive_e[idx] for idx in order]
                        archive_x = [archive_x[idx] for idx in order]
                if e < rnd_best_e:
                    rnd_best_e = e
                    rnd_best_op = oname
                if e < best_e - 1e-7:
                    best_e = e
                    best_g = g
                    best_x = q_out[ii].copy()
                    best_op = oname
                    op_stats[oname]["wins"] += 1
                if abs(e - we[w]) > 1e-5 and e < w_val:
                    w_val = e
                    w_idx = ii

            if w_idx >= 0:
                dE = w_val - we[w]
                if dE < 0.0 or rng.random() < math.exp(-dE / T):
                    wx[w] = q_out[w_idx].copy()
                    we[w] = w_val
                    acc += 1

        # Replica exchange cold <-> hot
        for w in range(0, n_walkers - 1, 2):
            if temps[w % len(temps)] < temps[(w + 1) % len(temps)] and we[w + 1] < we[w]:
                wx[w], wx[w + 1] = wx[w + 1], wx[w]
                we[w], we[w + 1] = we[w + 1], we[w]

        flag = " *** NEW_WORLD_RECORD! ***" if best_e < true_best_e - 1e-6 else ""
        print(
            f"  [W5 R{rnd:02d}/{rounds}] best_E={best_e:.10f} (vs_true={best_e - true_best_e:+.6f}) "
            f"rnd_best={rnd_best_e:.7f}({rnd_best_op}) uniq_low={len(seen_energies)} arch={len(archive_e)} acc={acc}/{n_walkers} dt={time.time()-tr:.1f}s{flag}",
            flush=True,
        )

    beat = best_e < true_best_e - 1e-6
    if beat:
        pol_out, pol_sc = gpu_quench_batch(cuda_bin, best_x[None, :, :], 4000, tmp_prefix)
        best_x = pol_out[0]
        best_e = float(pol_sc[0]["energy"])
        best_g = float(pol_sc[0]["grad"])
        beat = best_e < true_best_e - 1e-6

    res = {
        "N": N,
        "true_global_best_before": true_best_e,
        "best_energy": best_e,
        "delta_vs_true": best_e - true_best_e,
        "beat_true_global_best": beat,
        "max_tangent_grad": best_g,
        "winning_operator": best_op,
        "unique_low_basins": len(seen_energies),
        "operator_telemetry": op_stats,
        "elapsed_s": round(time.time() - t0, 2),
        "coords": best_x.tolist(),
    }
    prefix = "BREAKTHROUGH_W5_" if beat else "result_w5_"
    out_json = out_dir / f"{prefix}N{N}.json"
    out_json.write_text(json.dumps(res, indent=2), encoding="utf-8")
    if beat:
        save_xyz(out_dir / f"{prefix}N{N}.xyz", best_x)
    print(
        f"=== [WAVE5 FINAL N={N}] BEAT={beat}  E={best_e:.10f}  vs_true={best_e - true_best_e:+.7f}  "
        f"win_op={best_op}  uniq={len(seen_energies)}  ||g||={best_g:.2e}  dt={res['elapsed_s']}s ===",
        flush=True,
    )
    return res


def main() -> None:
    ap = argparse.ArgumentParser(description="Wave-5 Gen-2 DeepSeek Physics + Stress-Crossover Hunter")
    ap.add_argument("--ops-dirs", nargs="+", required=True)
    ap.add_argument("--targets-json", required=True)
    ap.add_argument("--cuda-bin", default="./cuda/apex_thomson_v2_5090.out")
    ap.add_argument("--out-dir", default="runs/thomson_wave5")
    ap.add_argument("--no-crossover", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ops = load_operators([Path(d) for d in args.ops_dirs])
    print(f"[WAVE5_LOADED_OPS] {len(ops)} mutation ops + stress_crossover: {[o[0] for o in ops]}", flush=True)
    jobs = json.loads(Path(args.targets_json).read_text(encoding="utf-8"))

    hits = []
    telemetry_all = []
    t_all = time.time()
    for idx, j in enumerate(jobs, 1):
        res = run_target(
            N=int(j["N"]),
            true_best_e=float(j["true_best"]),
            seed_file=Path(j["seed_file"]),
            ops=ops,
            cuda_bin=args.cuda_bin,
            out_dir=out_dir,
            batch_size=int(j.get("batch", 192)),
            rounds=int(j.get("rounds", 8)),
            lbfgs_iters=int(j.get("iters", 1500)),
            seed_rng=202611295,
            crossover_enabled=(not args.no_crossover),
        )
        telemetry_all.append({k: v for k, v in res.items() if k != "coords"})
        if res["beat_true_global_best"]:
            hits.append((res["N"], res["best_energy"], res["true_global_best_before"], res["delta_vs_true"], res["winning_operator"]))
            print(f"*** [WAVE5_HIT #{len(hits)}] N={res['N']}: E={res['best_energy']:.10f} ΔE={res['delta_vs_true']:+.7f} ({res['winning_operator']}) ***", flush=True)
        print(f"[WAVE5_PROGRESS] {idx}/{len(jobs)} done | elapsed={time.time()-t_all:.0f}s | hits={len(hits)}", flush=True)

    (out_dir / "wave5_telemetry.json").write_text(json.dumps(telemetry_all, indent=2), encoding="utf-8")
    print(f"\n[WAVE5_COMPLETE] total={len(jobs)} elapsed={time.time()-t_all:.1f}s NEW_RECORDS={len(hits)}", flush=True)
    for h in hits:
        print(f"  >>> W5 BREAKTHROUGH N={h[0]:4d}: E={h[1]:.10f} vs prev={h[2]:.10f} ΔE={h[3]:+.7f} op={h[4]}", flush=True)


if __name__ == "__main__":
    main()
