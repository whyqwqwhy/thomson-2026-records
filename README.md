# New Putative Global Minima for the Thomson Problem (s = 1) at N = 722, 743, 745, and 777

[![arXiv](https://img.shields.io/badge/arXiv-2612.09066-b31b1b.svg)](https://arxiv.org/abs/2612.09066)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24670645.svg)](https://doi.org/10.5281/zenodo.24670645)

**Author:** Hanyu Wang ([ORCID 0009-0004-1815-0098](https://orcid.org/0009-0004-1815-0098))  
**Preprint:** [arXiv:2612.09066 \[cond-mat.soft\]](https://arxiv.org/abs/2612.09066) · **Archive DOI:** [10.5281/zenodo.24670645](https://doi.org/10.5281/zenodo.24670645)  
**Release:** `v2.0.1` (November 30, 2026)  
**Benchmark Reference:** P. Amore & D. J. Wales, *"Efficient searches for low-energy structures in clusters with thousands of particles: Application to the Thomson problem,"* *J. Chem. Phys.* **165**, 164104 (2026) ([arXiv:2610.08122](https://arxiv.org/abs/2610.08122), [doi:10.1063/5.0355867](https://doi.org/10.1063/5.0355867)), and the [Cambridge Riesz Energy Database (`s = 1`, updated 2026-11-22; re-checked 2026-11-30)](https://www-wales.ch.cam.ac.uk/~wales/CCD/Thomson/site/s_1/index.html).  
**Technical Note (7-page PDF):** [`paper/thomson_2026_note.pdf`](paper/thomson_2026_note.pdf) ([LaTeX source](paper/thomson_2026_note.tex))

![Summary of Certified New Putative Minima for N = 722, 743, 745, and 777](figures/thomson_2026_4records_summary.png)

---

## Key Results (`v2.0`)

Using a native double-precision CUDA Riemannian L-BFGS engine (`sm_120`, RTX 5090 D) paired with great-circle hemisphere slip and LLM-synthesized, telemetry-iterated physical perturbation operators (`operators/gen1/`, `operators/gen2/`), we located **four new putative global minima (lowest-known Coulomb energies to our knowledge)** among targeted `N > 552` benchmark sizes:

| N | Earlier Literature | Cambridge DB `2026-11-22` (recomputed) | **This Work (50-digit `mp.iv`)** | **Energy Drop ΔE** | Point Group | Voronoi `(5, 6, 7)` | Hessian `λ₄` (`‖H‖₂`) | Discovering Move |
|---:|---:|---:|---:|---:|:---:|:---|---:|:---|
| **722** | `249927.18054807` *(Altschuler & Pérez-Garrido, 2006)* | `249926.1662871907` | **`249926.0891077067`** | **`-0.07717948`** | `C₁` | `(24, 686, 12)` | **`+3.8100`** (`4275`) | Gen-2 `ds2_chiral_stress_twin` |
| **743** | `264837.70097130` *(Roshal et al., 2015)* | `264837.5858503621` | **`264837.4894859705`** | **`-0.09636439`** | `C₁` | `(25, 705, 13)` *(was `26, 703, 14`)* | **`+1.3922`** (`4458`) | `surg_m5` (Hemi-Slip) |
| **745** | `266280.73119190` *(Roshal et al., 2015)* | `266280.2589229109` | **`266280.2015165257`** | **`-0.05740639`** | `C₁` | `(24, 709, 12)` *(was `25, 707, 13`)* | **`+3.2791`** (`4472`) | Gen-1 `ds_stress_geodesic_shearer` |
| **777** | `289902.13212320` *(Altschuler & Pérez-Garrido, 2006)* | `289900.8082429849` | **`289900.6756719461`** | **`-0.13257104`** | **`C₂`** *(to `8.2 × 10⁻¹²`; was `C₁`)* | `(24, 741, 12)` | **`+4.0375`** (`4757`) | `surg_m5` (Hemi-Slip) |

### Structural Highlights
1. **`N = 722` (`ΔE = -0.07717948`, new in `v2.0`)**: Discovered by telemetry-evolved Gen-2 `ds2_chiral_stress_twin`. Retains canonical `{5: 24, 6: 686, 7: 12}` and `C₁` symmetry while cutting second-moment anisotropy `α_Q` by `60%` (`6.91e-5 → 2.76e-5`) and Coulomb stress spread `V_span` (`1.095 → 1.075`).
2. **`N = 743` (`ΔE = -0.09636439`)**: Eliminated one excess `5–7` dislocation pair (`{5: 26, 6: 703, 7: 14} → {5: 25, 6: 705, 7: 13}`).
3. **`N = 745` (`ΔE = -0.05740639`, new in `v2.0`)**: Discovered by Gen-1 `ds_stress_geodesic_shearer`, annihilating the stray 13th heptagon to restore the canonical 12-scar crystal (`{5: 25, 6: 707, 7: 13} → {5: 24, 6: 709, 7: 12}`).
4. **`N = 777` (`ΔE = -0.13257104`)**: Spontaneous `C₁ → C₂` symmetry acquisition (`1` particle on the `C₂` axis + `388` symmetric pairs, rotational Hausdorff error `8.2 × 10⁻¹²`; exact `C₂`-subspace re-optimization agrees within `5.8 × 10⁻¹¹`).

| `N = 722` (Gen-2 Chiral Stress Twin) | `N = 745` (Gen-1 Stress Geodesic Shearer) |
| :---: | :---: |
| ![N=722](figures/record_N722.png) | ![N=745](figures/record_N745.png) |

| `N = 743` (Great-Circle Hemisphere Slip) | `N = 777` (Spontaneous `C₁ → C₂`) |
| :---: | :---: |
| ![N=743](figures/record_N743.png) | ![N=777](figures/record_N777.png) |

---

## Operator Telemetry Across 51,968 GPU Trajectories

![Operator Telemetry and Scale Trend](figures/fig_operator_ablation.png)

Raw telemetry is archived in [`records/ablation_telemetry_compact.json`](records/ablation_telemetry_compact.json) and analyzed with explicit adaptive-bandit and fixed-window caveats in Section 4 of [`paper/thomson_2026_note.pdf`](paper/thomson_2026_note.pdf).

> **Scope & Negative-Result Notes**
> - **Quarantined `N = 534`**: Our sweep improved Cambridge's `s = 1` entry (`135762.9036990 → 135762.8632899`), but direct verification of Wayne Deeter's `e.534.txt` confirmed an already-lower `C₂` minimum at `135762.8145401`. `N = 534` is strictly excluded.
> - **Large-`N` Exploratory Runs (`N > 1000`)**: No new putative minima are claimed for `N > 1000`. Exploratory runs on `N = 3552` and `N = 5872` with `apex_thomson_v3_5090.cu` produced only `~10⁻⁵` gradient-polishing refinements of the published Cambridge basins and are uncertified/excluded.
> - **Prior-Art Scope**: Checked against Cambridge Riesz `s = 1` (`2026-11-22`, re-checked `2026-11-30`), Cambridge Classic `table.html`, and Wayne Deeter (`N = 4..552`, vacuous for `N > 552`). The Syracuse database (`thomson.phy.syr.edu`) returned HTTP 502 on 2026-11-29 and could not be checked.

---

## Four-Gate Verification & Certified Checksums

All four configurations cleared the complete verification protocol archived in [`records/CERT_ALL_4_V2.json`](records/CERT_ALL_4_V2.json) and documented in [`audit/AUDIT_CLOSURE_REPORT_V2.md`](audit/AUDIT_CLOSURE_REPORT_V2.md):
1. **Minimum-to-minimum baseline relaxation**: Relaxing official Cambridge `points_<N>_1.dat` files with our identical 2000-iter CUDA FP64 L-BFGS engine leaves all four incumbent energies unchanged (`‖g‖_∞ < 9 × 10⁻¹²`).
2. **50-digit on-disk interval arithmetic (`mpmath.iv`, exact `mp.mpf(float)`)**: `E_hi_new < E_lo_cambridge` strictly holds for both Cartesian (`_points.dat`) and interleaved spherical-angle (`_angles.dat`) files (`|E_ang − E_pts| < 3 × 10⁻²⁵`, interval widths `< 4 × 10⁻⁴³` for `N = 722, 745` and `< 9 × 10⁻⁴¹` for `N = 743, 777`).
3. **Independent summation**: `scipy.spatial.distance.pdist` + exactly rounded IEEE-754 `math.fsum` agrees with 50-digit `mpmath` to `< 5 × 10⁻¹¹`.
4. **Analytic FP64 `2N × 2N` Riemannian Hessian** (with Weingarten curvature term `+(Vᵢ/2) Pᵢ`): `0` modes below `-10⁻⁹`, `3` rotational zero modes (`|λ₁..₃| < 10⁻¹¹`), strictly positive `λ₄ ∈ [+1.39, +4.04] ≫ 10⁻¹⁰‖H‖₂`, and `10/10` Voronoi histogram invariance under `10⁻⁹` Gaussian perturbations on `S²`.

| File | N | 50-Digit Exact Energy (`mp.iv` mid) | SHA-256 | Angle–Points Diff |
|:---|---:|---:|:---|---:|
| [`cambridge_submission/thomson_N722_s1_points.dat`](cambridge_submission/thomson_N722_s1_points.dat) | 722 | `249926.08910770666288` | `564736428afeddd5efc79e26f816d10a9b9b3438bd9a1fb5a7d7977a3d14b472` | `2.54e-25` |
| [`cambridge_submission/thomson_N722_s1_angles.dat`](cambridge_submission/thomson_N722_s1_angles.dat) | 722 | `249926.08910770666288` | `9d99b5cf6b2b4af4b80bb34b0b7acaee21a44a3d478c70835a3e9df1f6a58c56` | |
| [`cambridge_submission/thomson_N743_s1_points.dat`](cambridge_submission/thomson_N743_s1_points.dat) | 743 | `264837.48948597050499` | `825e983dd49a66737599aaae5232ef4a007d4ac8b2d45d6ef5f2e3cfa8132605` | `5.35e-26` |
| [`cambridge_submission/thomson_N743_s1_angles.dat`](cambridge_submission/thomson_N743_s1_angles.dat) | 743 | `264837.48948597050499` | `f2257c9a9db7471cf590ae200d7765842296697c57df512af76f01a88a112465` | |
| [`cambridge_submission/thomson_N745_s1_points.dat`](cambridge_submission/thomson_N745_s1_points.dat) | 745 | `266280.20151652569243` | `6b6113389ec5da2cf72c70792de45badfe27fc881e53ce8456842af0e3b106f8` | `3.71e-26` |
| [`cambridge_submission/thomson_N745_s1_angles.dat`](cambridge_submission/thomson_N745_s1_angles.dat) | 745 | `266280.20151652569243` | `036caa4445352d8d1cdd866ef142f85ab3471e24091ea76e91d74f627726eb67` | |
| [`cambridge_submission/thomson_N777_s1_points.dat`](cambridge_submission/thomson_N777_s1_points.dat) | 777 | `289900.67567194606336` | `19ce419931a41d1456ee4b3d97d66d1f954fabd5ac8fe1d2a30b04f265f9a1f2` | `7.85e-26` |
| [`cambridge_submission/thomson_N777_s1_angles.dat`](cambridge_submission/thomson_N777_s1_angles.dat) | 777 | `289900.67567194606336` | `bf5516bd23b20b0a26cf2e12a5d0cf667e5a8443c339aed8b15c6905943f14d2` | |

---

## Independent Reproduction

```bash
pip install numpy scipy mpmath
for N in 722 743 745 777; do
  python verifiers/verify_thomson.py --input cambridge_submission/thomson_N${N}_s1_points.dat --dps 50
done
```

Compile the native FP64 CUDA Riemannian L-BFGS engine:
```bash
nvcc -O3 -std=c++17 -arch=sm_120 --fmad=false cuda/apex_thomson_v2_5090.cu -o apex_thomson_v2_5090.out
```

---

## AI-Usage & Consistency-Review Disclosure
No AI model is listed as an author. The human author (Hanyu Wang) directed all research, optimization, and verification protocols and bears sole responsibility for all claims and data. LLMs were used to synthesize candidate NumPy perturbation operators (DeepSeek API, combined operator-synthesis API cost ≈ CNY 0.49 ≈ US\$0.07), assist with code and manuscript drafting, and conduct automated LLM consistency reviews of author-supplied certificates, telemetry, and LaTeX text (archived under [`audit/`](audit/) as LLM consistency reviews rather than independent human peer review). All numerical energies, gradients, Hessians, Voronoi censuses, and checksums are produced deterministically by standard numerical libraries (`nvcc`/CUDA, NumPy/SciPy, `mpmath`).

## References
- P. Amore & D. J. Wales, *J. Chem. Phys.* **165**, 164104 (2026), [arXiv:2610.08122](https://arxiv.org/abs/2610.08122), [doi:10.1063/5.0355867](https://doi.org/10.1063/5.0355867).
- Cambridge Cluster Database, Riesz Energy Database (`s = 1`, updated 2026-11-22; checked 2026-11-30): `https://www-wales.ch.cam.ac.uk/~wales/CCD/Thomson/site/s_1/index.html`.
- D. J. Wales & S. Ulker, *Phys. Rev. B* **74**, 212101 (2006).
- E. L. Altschuler & A. Pérez-Garrido, *Phys. Rev. E* **73**, 036108 (2006).
- D. J. Wales, H. McKay, & E. L. Altschuler, *Phys. Rev. B* **79**, 224115 (2009).
- D. Roshal, A. Myasnikova, & S. Rochal, *Phys. Lett. A* **379**, 372–376 (2015).
- W. Deeter, *Best Known Minima for the Thomson Problem* (`N = 4..552`): `https://deetour.net/oppp/thomson/`.

## Citation

```bibtex
@misc{wang2026thomson,
  author        = {Hanyu Wang},
  title         = {New Putative Global Minima for the Thomson Problem ($s=1$) at $N=722, 743, 745,$ and $777$ with Certified Energy Bounds via GPU Riemannian Optimization and LLM-Assisted Physical Operators},
  year          = {2026},
  eprint        = {2612.09066},
  archivePrefix = {arXiv},
  primaryClass  = {cond-mat.soft},
  doi           = {10.5281/zenodo.24670645},
  url           = {https://arxiv.org/abs/2612.09066}
}
```

## License
MIT License — Copyright (c) 2026 Hanyu Wang.
