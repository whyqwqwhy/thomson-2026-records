# -*- coding: utf-8 -*-
"""
Zero-Tolerance Certification, Cambridge Wales Submission Bundler, and
Publication-Grade Visualizer for Certified 2026 Thomson Problem (s=1) World Records.

Author: Hanyu Wang (packing-thomson-swarm)
"""
from __future__ import annotations

import argparse
import json
import math
import re
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
import mpmath as mp
import numpy as np
from scipy.spatial import SphericalVoronoi

from verify_thomson import verify_thomson_mp, voronoi_defect_census


def load_xyz_or_json(path: Path) -> np.ndarray:
    if path.suffix.lower() == ".json":
        obj = json.loads(path.read_text(encoding="utf-8"))
        arr = np.asarray(obj["coords"], dtype=np.float64)
    else:
        rows = []
        for ln in path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = ln.split()
            if len(parts) >= 3:
                try:
                    rows.append([float(parts[-3]), float(parts[-2]), float(parts[-1])])
                except ValueError:
                    pass
        arr = np.asarray(rows, dtype=np.float64)
    arr /= np.linalg.norm(arr, axis=1, keepdims=True)
    return arr


def parse_classic_cambridge_table(html_path: Path) -> Dict[int, float]:
    """Parse classic Cambridge Thomson table.html (Wales & Ulker + Deeter updates) for cross-check."""
    if not html_path.exists():
        return {}
    txt = html_path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[int, float] = {}
    for m in re.finditer(r"<tr[^>]*>(.*?)</tr>", txt, flags=re.S | re.I):
        tds = [re.sub(r"<[^>]+>", " ", td).strip() for td in re.findall(r"<td[^>]*>(.*?)</td>", m.group(1), flags=re.S | re.I)]
        if len(tds) >= 2:
            try:
                n = int(tds[0].split()[0])
                e = float(tds[1].split()[0])
                out[n] = e
            except Exception:
                pass
    return out


def parse_deeter_table(html_path: Path) -> Dict[int, float]:
    """Parse Wayne Deeter's deetour.net/oppp/thomson/ HTML table (N=4..552) to prevent false claims."""
    if not html_path.exists():
        return {}
    txt = html_path.read_text(encoding="utf-8", errors="ignore")
    out: Dict[int, float] = {}
    for m in re.finditer(r"<tr>\s*<td>(\d+)\s*<td[^>]*>[^<]*(?:<sub>[^<]*</sub>)?\s*<td[^>]*>([0-9]+\.[0-9]+)", txt, flags=re.S | re.I):
        out[int(m.group(1))] = float(m.group(2))
    return out


def analyze_point_group_hint(coords: np.ndarray) -> Dict[str, Any]:
    """Compute inertia-tensor eigenvalues and inversion/C2 checks as symmetry diagnostics."""
    pts = coords / np.linalg.norm(coords, axis=1, keepdims=True)
    cm = pts.mean(axis=0)
    cm_norm = float(np.linalg.norm(cm))
    # Covariance / inertia eigenvalues
    cov = (pts.T @ pts) / len(pts)
    evals = sorted(float(v) for v in np.linalg.eigvalsh(cov))
    # Check inversion symmetry (-x in pts?)
    # Nearest neighbor distance between pts and -pts
    dots = np.clip(pts @ (-pts).T, -1.0, 1.0)
    max_dots = np.max(dots, axis=1)
    inv_err = float(np.sqrt(np.maximum(0.0, 2.0 - 2.0 * np.min(max_dots))))
    return {
        "center_of_mass_norm": cm_norm,
        "cov_eigenvalues": [round(v, 8) for v in evals],
        "inversion_max_dist": inv_err,
        "has_inversion_Ci": bool(inv_err < 1e-4),
    }


def write_cambridge_dat(coords: np.ndarray, out_points: Path, out_angles: Path) -> None:
    """Write exact Cambridge Wales Riesz s=1 format: points_<N>_1.dat and angles_<N>_1.dat."""
    pts = coords / np.linalg.norm(coords, axis=1, keepdims=True)
    out_points.parent.mkdir(parents=True, exist_ok=True)
    pt_lines = [f"{r[0]:.18e} {r[1]:.18e} {r[2]:.18e}" for r in pts]
    out_points.write_text("\n".join(pt_lines) + "\n", encoding="utf-8")

    ang_lines: List[str] = []
    two_pi = 2.0 * math.pi
    for x, y, z in pts:
        th = math.acos(max(-1.0, min(1.0, float(z))))
        ph = math.atan2(float(y), float(x)) % two_pi
        ang_lines.append(f"{th:.18e}")
        ang_lines.append(f"{ph:.18e}")
    out_angles.write_text("\n".join(ang_lines) + "\n", encoding="utf-8")


def render_record_figure(
    n: int,
    coords: np.ndarray,
    e_ours: float,
    e_cam: float,
    grad_inf: float,
    vor: Dict[str, Any],
    out_png: Path,
) -> None:
    """Render dual-panel publication figure: 3D Spherical Voronoi + Mollweide 5-7 Defect Map."""
    pts = coords / np.linalg.norm(coords, axis=1, keepdims=True)
    sv = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3))
    sv.sort_vertices_of_regions()

    fig = plt.figure(figsize=(14.0, 6.2), dpi=240)
    fig.patch.set_facecolor("#0b1120")

    # Panel 1: 3D Spherical Voronoi
    ax1 = fig.add_subplot(121, projection="3d")
    ax1.set_facecolor("#0b1120")
    degs = np.zeros(n, dtype=int)
    for idx, reg in enumerate(sv.regions):
        d = len(reg)
        degs[idx] = d
        verts = sv.vertices[reg]
        if d == 5:
            col = "#f43f5e"
        elif d == 7:
            col = "#f59e0b"
        elif d == 6:
            col = "#38bdf8"
        else:
            col = "#a855f7"
        poly = Poly3DCollection([verts], alpha=0.92)
        poly.set_facecolor(col)
        poly.set_edgecolor("#0f172a")
        poly.set_linewidth(0.35)
        ax1.add_collection3d(poly)
    ax1.set_xlim(-1.04, 1.04)
    ax1.set_ylim(-1.04, 1.04)
    ax1.set_zlim(-1.04, 1.04)
    ax1.set_box_aspect([1, 1, 1])
    ax1.axis("off")
    ax1.set_title("3D Spherical Voronoi Crystal", color="#e2e8f0", fontsize=11.5, fontweight="bold", pad=6)

    # Panel 2: Mollweide projection highlighting 5-7 disclination scars
    ax2 = fig.add_subplot(122, projection="mollweide")
    ax2.set_facecolor("#111827")
    lon = np.arctan2(pts[:, 1], pts[:, 0])
    lat = np.arcsin(np.clip(pts[:, 2], -1.0, 1.0))

    m6 = degs == 6
    m5 = degs == 5
    m7 = degs == 7
    m_other = (degs != 5) & (degs != 6) & (degs != 7)

    ax2.scatter(lon[m6], lat[m6], s=14, c="#38bdf8", alpha=0.55, edgecolors="none", label=f"d=6 ({m6.sum()})")
    ax2.scatter(lon[m5], lat[m5], s=58, c="#f43f5e", alpha=0.98, edgecolors="#ffffff", linewidths=0.6, label=f"d=5 ({m5.sum()})")
    ax2.scatter(lon[m7], lat[m7], s=66, c="#f59e0b", marker="^", alpha=0.98, edgecolors="#ffffff", linewidths=0.6, label=f"d=7 ({m7.sum()})")
    if m_other.any():
        ax2.scatter(lon[m_other], lat[m_other], s=66, c="#a855f7", marker="D", alpha=0.98, edgecolors="#ffffff", linewidths=0.6, label=f"other ({m_other.sum()})")
    ax2.grid(True, color="#334155", linestyle="--", linewidth=0.5, alpha=0.6)
    ax2.tick_params(colors="#94a3b8", labelsize=8)
    leg = ax2.legend(loc="lower right", frameon=True, facecolor="#0f172a", edgecolor="#334155", fontsize=9)
    for t in leg.get_texts():
        t.set_color("#f1f5f9")
    ax2.set_title("Mollweide 5-7 Disclination Scar Map (Euler sum = 12)", color="#e2e8f0", fontsize=11.5, fontweight="bold", pad=12)

    delta = e_ours - e_cam
    hist = vor.get("degree_histogram", {})
    hist_str = ", ".join(f"d={k}:{hist[k]}" for k in sorted(hist, key=int))
    fig.suptitle(
        f"Thomson Problem (s=1) Certified New World Record  |  N = {n}\n"
        f"E_new = {e_ours:.10f}   vs   Cambridge (2026-11-22) = {e_cam:.10f}   |   "
        f"Delta E = {delta:+.8f}   |   ||g||_inf = {grad_inf:.2e}   |   [{hist_str}]",
        color="#f8fafc",
        fontsize=12.0,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0.02, 1, 0.90])
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, facecolor=fig.get_facecolor())
    plt.close(fig)


def render_hero_banner(certified_rows: List[Dict[str, Any]], out_png: Path) -> None:
    """Render crisp publication summary banner of ALL certified 2026-11 world records for GitHub/X."""
    k = len(certified_rows)
    if k == 0:
        return
    # Show up to 4 3D spheres on top + improvement table / bar chart on bottom
    show = certified_rows[: min(4, k)]
    fig = plt.figure(figsize=(15.0, 8.2), dpi=240)
    fig.patch.set_facecolor("#0b1120")

    gs = fig.add_gridspec(2, max(2, len(show)), height_ratios=[1.35, 1.0], hspace=0.25, wspace=0.10)
    for idx, row in enumerate(show):
        ax = fig.add_subplot(gs[0, idx], projection="3d")
        ax.set_facecolor("#0b1120")
        pts = np.asarray(row["_coords"], dtype=np.float64)
        sv = SphericalVoronoi(pts, radius=1.0, center=np.zeros(3))
        sv.sort_vertices_of_regions()
        for reg in sv.regions:
            d = len(reg)
            col = "#f43f5e" if d == 5 else ("#f59e0b" if d == 7 else ("#38bdf8" if d == 6 else "#a855f7"))
            poly = Poly3DCollection([sv.vertices[reg]], alpha=0.92)
            poly.set_facecolor(col)
            poly.set_edgecolor("#0f172a")
            poly.set_linewidth(0.28)
            ax.add_collection3d(poly)
        ax.set_xlim(-1.05, 1.05); ax.set_ylim(-1.05, 1.05); ax.set_zlim(-1.05, 1.05)
        ax.set_box_aspect([1, 1, 1]); ax.axis("off")
        ax.set_title(
            f"N = {row['N']}\nΔE = {row['delta_E_certified']:+.2e}",
            color="#f8fafc", fontsize=11, fontweight="bold", pad=2,
        )

    ax_bar = fig.add_subplot(gs[1, :])
    ax_bar.set_facecolor("#111827")
    labels = [f"N={r['N']}" for r in certified_rows]
    gains = [abs(r["delta_E_certified"]) for r in certified_rows]
    bars = ax_bar.bar(labels, gains, color="#38bdf8", edgecolor="#f8fafc", linewidth=0.8, width=0.55)
    ax_bar.set_yscale("log")
    ax_bar.set_ylabel("Strict Energy Drop |ΔE| vs Cambridge 2026-11-22 (log scale)", color="#e2e8f0", fontsize=10.5, fontweight="bold")
    ax_bar.tick_params(colors="#e2e8f0", labelsize=10)
    for spine in ax_bar.spines.values():
        spine.set_color("#334155")
    ax_bar.grid(axis="y", color="#334155", linestyle="--", alpha=0.6)
    for bar, r in zip(bars, certified_rows):
        h = bar.get_height()
        ax_bar.text(
            bar.get_x() + bar.get_width() / 2.0,
            h * 1.18,
            f"-{h:.2e}\n(||g||={r['ours_mp']['max_tangent_grad']:.1e})",
            ha="center", va="bottom", color="#fbbf24", fontsize=8.8, fontweight="bold",
        )
    ax_bar.set_ylim(min(gains) * 0.35, max(gains) * 3.8)

    fig.suptitle(
        f"Thomson Problem (s=1): {k} New Certified World Record{'s' if k > 1 else ''} Beating Cambridge Riesz Database (2026-11-22)\n"
        f"Native RTX 5090 D CUDA Riemannian L-BFGS + 12-Defect-Island Patch Recombination | 50-Digit mp.iv Interval Certified",
        color="#f8fafc", fontsize=13, fontweight="bold", y=0.97,
    )
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png, dpi=240, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser(description="Certify all Thomson breakthroughs with 50-digit mp.iv & export Cambridge bundle")
    ap.add_argument("--candidates-dir", required=True, help="Directory containing BREAKTHROUGH_N*.json files")
    ap.add_argument("--cambridge-dir", required=True, help="Directory containing cam2026_N*.dat and cambridge_s1_20261122.json")
    ap.add_argument("--out-bundle", required=True, help="Output directory for certified records, Cambridge dat files, and figures")
    ap.add_argument("--dps", type=int, default=50)
    args = ap.parse_args()

    cand_dir = Path(args.candidates_dir)
    cam_dir = Path(args.cambridge_dir)
    out_dir = Path(args.out_bundle)
    out_dir.mkdir(parents=True, exist_ok=True)

    cam_index = {int(x["N"]): x for x in json.loads((cam_dir / "cambridge_s1_20261122.json").read_text(encoding="utf-8"))}
    classic_table = parse_classic_cambridge_table(cam_dir / "cambridge_classic_table.html")
    deeter_table = parse_deeter_table(cam_dir / "deetour_thomson.html")
    print(f"[PRIOR_ART] Loaded Cambridge s_1={len(cam_index)}, Classic={len(classic_table)}, Wayne Deeter={len(deeter_table)}", flush=True)

    cand_files = sorted(cand_dir.glob("BREAKTHROUGH_N*.json"), key=lambda p: int(re.search(r"N(\d+)", p.name).group(1)))
    print(f"[CERTIFY] Found {len(cand_files)} candidate breakthrough files in {cand_dir}", flush=True)

    certified: List[Dict[str, Any]] = []
    rejected: List[Dict[str, Any]] = []

    for cf in cand_files:
        t0 = time.time()
        obj = json.loads(cf.read_text(encoding="utf-8"))
        n = int(obj["N"])
        ours_coords = load_xyz_or_json(cf)
        cam_dat = cam_dir / f"cam2026_N{n}.dat"
        if not cam_dat.exists():
            print(f"[WARN] Missing official Cambridge file {cam_dat}", flush=True)
            continue
        cam_coords = load_xyz_or_json(cam_dat)

        print(f"\n--- Certifying N={n} ({args.dps}-digit mpmath + mp.iv on BOTH Cambridge & Ours) ---", flush=True)
        ours_mp = verify_thomson_mp(ours_coords.tolist(), dps=args.dps)
        cam_mp = verify_thomson_mp(cam_coords.tolist(), dps=args.dps)
        ours_vor = voronoi_defect_census(ours_coords.tolist())
        cam_vor = voronoi_defect_census(cam_coords.tolist())
        ours_sym = analyze_point_group_hint(ours_coords)
        cam_sym = analyze_point_group_hint(cam_coords)

        mp.mp.dps = args.dps
        e_ours_hi = mp.mpf(ours_mp["iv_energy_hi"])
        e_cam_lo = mp.mpf(cam_mp["iv_energy_lo"])
        strict_delta = e_ours_hi - e_cam_lo
        strict_beat_cam_dat = bool(e_ours_hi < e_cam_lo)
        table_e = float(cam_index[n]["energy"]) if n in cam_index else float("inf")
        classic_e = classic_table.get(n)
        deeter_e = deeter_table.get(n)
        strict_beat_all_tables = (
            strict_beat_cam_dat
            and (float(e_ours_hi) < table_e - 1e-8)
            and (classic_e is None or float(e_ours_hi) < classic_e - 1e-8)
            and (deeter_e is None or float(e_ours_hi) < deeter_e - 1e-8)
        )
        valid_euler = ours_vor.get("euler_defect_sum_must_be_12") == 12
        valid_grad = bool(ours_mp["max_tangent_grad"] < 1e-9)

        passed = strict_beat_all_tables and valid_euler and valid_grad
        row = {
            "N": n,
            "certified_world_record": passed,
            "strict_iv_beat_cambridge_dat": strict_beat_cam_dat,
            "strict_beat_all_tables": strict_beat_all_tables,
            "delta_E_certified": float(strict_delta),
            "delta_E_certified_str": mp.nstr(strict_delta, 18),
            "cambridge_20261122_table_E": table_e,
            "cambridge_classic_table_E": classic_e,
            "wayne_deeter_table_E": deeter_e,
            "cambridge_mp": cam_mp,
            "ours_mp": ours_mp,
            "cambridge_voronoi": cam_vor,
            "ours_voronoi": ours_vor,
            "cambridge_symmetry": cam_sym,
            "ours_symmetry": ours_sym,
            "certify_elapsed_s": round(time.time() - t0, 2),
        }
        print(
            f"[N={n}] PASS={passed} | E_ours_hi={ours_mp['iv_energy_hi']} < E_cam_lo={cam_mp['iv_energy_lo']} "
            f"| ΔE={float(strict_delta):+.8e} | ||g||={ours_mp['max_tangent_grad']:.2e} | "
            f"Voronoi={ours_vor.get('degree_histogram')} (Euler={ours_vor.get('euler_defect_sum_must_be_12')}) "
            f"| dt={row['certify_elapsed_s']}s",
            flush=True,
        )

        if passed:
            # Write exact Cambridge format files + JSON certificate + individual figure
            write_cambridge_dat(
                ours_coords,
                out_dir / "cambridge_submission" / f"points_{n}_1.dat",
                out_dir / "cambridge_submission" / f"angles_{n}_1.dat",
            )
            cert_json = out_dir / "certificates" / f"CERTIFIED_N{n}.json"
            cert_json.parent.mkdir(parents=True, exist_ok=True)
            cert_payload = dict(row)
            cert_payload["coords"] = ours_coords.tolist()
            cert_json.write_text(json.dumps(cert_payload, indent=2), encoding="utf-8")

            render_record_figure(
                n=n,
                coords=ours_coords,
                e_ours=ours_mp["energy_float"],
                e_cam=cam_mp["energy_float"],
                grad_inf=ours_mp["max_tangent_grad"],
                vor=ours_vor,
                out_png=out_dir / "figures" / f"record_N{n}.png",
            )
            row_with_coords = dict(row)
            row_with_coords["_coords"] = ours_coords
            certified.append(row_with_coords)
        else:
            rejected.append(row)

    # Render composite hero banner
    if certified:
        render_hero_banner(certified, out_dir / "figures" / "thomson_2026_records_summary.png")

    # Strip _coords before saving manifest
    clean_cert = [{k: v for k, v in r.items() if k != "_coords"} for r in certified]
    manifest = {
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "author": "Hanyu Wang",
        "reference_database": "Cambridge University Wales Group Riesz Energy Database (s=1), updated 2026-11-22",
        "dps": args.dps,
        "certified_count": len(clean_cert),
        "rejected_count": len(rejected),
        "certified_records": clean_cert,
        "rejected_candidates": rejected,
    }
    (out_dir / "CERTIFIED_MANIFEST.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[CERTIFY_DONE] CERTIFIED={len(clean_cert)} REJECTED={len(rejected)} manifest={out_dir / 'CERTIFIED_MANIFEST.json'}", flush=True)


if __name__ == "__main__":
    main()
