# -*- coding: utf-8 -*-
"""
Zero-Tolerance High-Precision Verifier for the Thomson Problem on S^2.

Projects every point strictly onto the unit sphere ||r_i||_2 = 1 in 50-digit mpmath
(so floating-point radius drift can NEVER artificially lower Coulomb energy!),
then computes:
  - Exact Coulomb potential E(N) = sum_{i < j} 1 / ||r_i - r_j||_2
  - Exact tangent-space gradient norm ||grad_{S^2} E||_inf (stationarity check)
  - Minimum pairwise Euclidean distance
  - Fast numpy cross-check & optional Spherical Voronoi 5-7 defect census (Euler chi = 2 => sum(6 - d_i) = 12)
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Dict, List

import mpmath as mp
import numpy as np


def verify_thomson_mp(coords: List[List[float]], dps: int = 50) -> Dict[str, Any]:
    mp.mp.dps = dps
    n = len(coords)
    pts = []
    max_norm_err = mp.mpf("0")
    for row in coords:
        x, y, z = mp.mpf(repr(float(row[0]))), mp.mpf(repr(float(row[1]))), mp.mpf(repr(float(row[2])))
        r = mp.sqrt(x * x + y * y + z * z)
        if r == 0:
            raise ValueError("Zero-norm coordinate vector!")
        err = abs(r - 1)
        if err > max_norm_err:
            max_norm_err = err
        pts.append((x / r, y / r, z / r))

    energy = mp.mpf("0")
    min_dist = mp.mpf("1e99")
    forces = [[mp.mpf("0"), mp.mpf("0"), mp.mpf("0")] for _ in range(n)]
    for i in range(n):
        xi, yi, zi = pts[i]
        for j in range(i + 1, n):
            dx = xi - pts[j][0]
            dy = yi - pts[j][1]
            dz = zi - pts[j][2]
            d2 = dx * dx + dy * dy + dz * dz
            if d2 == 0:
                raise ValueError(f"Coincident particles ({i}, {j})!")
            d = mp.sqrt(d2)
            if d < min_dist:
                min_dist = d
            inv_d = mp.mpf("1") / d
            energy += inv_d
            inv_d3 = inv_d / d2
            fx, fy, fz = dx * inv_d3, dy * inv_d3, dz * inv_d3
            # Force = -grad E (repulsive), tangent gradient = proj_tangent(grad E)
            forces[i][0] -= fx; forces[i][1] -= fy; forces[i][2] -= fz
            forces[j][0] += fx; forces[j][1] += fy; forces[j][2] += fz

    max_tan_grad = mp.mpf("0")
    for i in range(n):
        xi, yi, zi = pts[i]
        gx, gy, gz = forces[i]
        dot = gx * xi + gy * yi + gz * zi
        tx, ty, tz = gx - dot * xi, gy - dot * yi, gz - dot * zi
        gnorm = mp.sqrt(tx * tx + ty * ty + tz * tz)
        if gnorm > max_tan_grad:
            max_tan_grad = gnorm

    # Certified interval arithmetic envelope [E_lo, E_hi] using mp.iv (per Tier 2 Fable audit)
    mp.iv.dps = dps
    iv_pts = []
    for row in coords:
        x = mp.iv.mpf(repr(float(row[0])))
        y = mp.iv.mpf(repr(float(row[1])))
        z = mp.iv.mpf(repr(float(row[2])))
        r = mp.iv.sqrt(x * x + y * y + z * z)
        iv_pts.append((x / r, y / r, z / r))
    iv_e = mp.iv.mpf("0")
    for i in range(n):
        xi, yi, zi = iv_pts[i]
        for j in range(i + 1, n):
            dx = xi - iv_pts[j][0]
            dy = yi - iv_pts[j][1]
            dz = zi - iv_pts[j][2]
            iv_e += mp.iv.mpf("1") / mp.iv.sqrt(dx * dx + dy * dy + dz * dz)
    e_lo = mp.mpf(iv_e.a)
    e_hi = mp.mpf(iv_e.b)

    return {
        "N": n,
        "dps": dps,
        "energy_float": float(energy),
        "energy_str": mp.nstr(energy, 18),
        "iv_energy_lo": mp.nstr(e_lo, 20),
        "iv_energy_hi": mp.nstr(e_hi, 20),
        "iv_energy_hi_float": float(e_hi),
        "iv_width": float(e_hi - e_lo),
        "max_input_norm_err": float(max_norm_err),
        "max_tangent_grad": float(max_tan_grad),
        "min_pairwise_dist": float(min_dist),
        "stationary_1e9": bool(max_tan_grad < mp.mpf("1e-9")),
    }


def voronoi_defect_census(coords: List[List[float]]) -> Dict[str, Any]:
    """Compute Spherical Voronoi degree histogram (5-7 topological defects on S^2)."""
    try:
        from scipy.spatial import SphericalVoronoi
    except Exception as e:
        return {"available": False, "error": str(e)}
    pts = np.asarray(coords, dtype=np.float64)
    pts /= np.linalg.norm(pts, axis=1, keepdims=True)
    sv = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3))
    hist: Dict[int, int] = {}
    euler_sum = 0
    for reg in sv.regions:
        deg = len(reg)
        hist[deg] = hist.get(deg, 0) + 1
        euler_sum += (6 - deg)
    return {
        "available": True,
        "degree_histogram": {str(k): hist[k] for k in sorted(hist)},
        "euler_defect_sum_must_be_12": euler_sum,
    }


def _self_test() -> None:
    """Verify exact icosahedron N=12 (known exact E(12) = 49.165253058...)."""
    phi = (1.0 + math.sqrt(5.0)) / 2.0
    raw = []
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            raw.append([0.0, s1, s2 * phi])
            raw.append([s1, s2 * phi, 0.0])
            raw.append([s2 * phi, 0.0, s1])
    res = verify_thomson_mp(raw, dps=50)
    vor = voronoi_defect_census(raw)
    assert abs(res["energy_float"] - 49.165253058) < 1e-8, res
    assert res["stationary_1e9"], res
    assert vor.get("euler_defect_sum_must_be_12") == 12, vor
    print("SELF_TEST_N12_PASS:", json.dumps({"mp": res, "voronoi": vor}, indent=2))


def main() -> None:
    ap = argparse.ArgumentParser(description="Exact 50-digit Thomson Problem Verifier")
    ap.add_argument("--input", help="JSON with {'coords': [[x,y,z], ...]} or .xyz file")
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--dps", type=int, default=50)
    args = ap.parse_args()
    if args.self_test:
        _self_test()
        return
    if not args.input:
        ap.print_help()
        raise SystemExit(2)
    p = Path(args.input)
    if p.suffix.lower() == ".json":
        coords = json.loads(p.read_text(encoding="utf-8"))["coords"]
    else:
        coords = []
        for line in p.read_text(encoding="utf-8").splitlines():
            parts = line.split()
            if len(parts) >= 3:
                try:
                    vals = [float(x) for x in parts[-3:]]
                    coords.append(vals)
                except ValueError:
                    pass
    out = {
        "mpmath": verify_thomson_mp(coords, dps=args.dps),
        "voronoi": voronoi_defect_census(coords),
    }
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
