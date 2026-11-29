# Submission Email Draft — Cambridge University Riesz Energy Database (s = 1)

- **To**: Prof. David J. Wales (`dw34@cam.ac.uk`)
- **Subject**: Lower-energy Thomson (s = 1) minima for N = 743 and N = 777 (C2) improving on the Nov 2026 Riesz Database
- **Attachments**:
  - `thomson_N743_s1_points.dat`
  - `thomson_N743_s1_angles.dat`
  - `thomson_N777_s1_points.dat`
  - `thomson_N777_s1_angles.dat`

---

Dear Professor Wales,

Following your recent paper with Paolo Amore (*J. Chem. Phys.* **165**, 164104 (2026), arXiv:2610.08122) and the Cambridge Riesz Energy Database (*s* = 1, updated 22 November 2026), I would like to submit two new putative global minima for the Coulomb Thomson problem (*s* = 1) at **N = 743** and **N = 777** that substantially lower the currently tabulated energies.

### Summary of New Putative Minima

| N | Cambridge (2026-11-22) *E* | New Energy *E* (50-digit `mp.iv`) | Δ*E* | Point Group | Voronoi (5, 6, 7) | Max ‖∇*E*‖_∞ | Smallest Internal Hessian λ₄ |
|---:|---:|---:|---:|:---:|:---|---:|---:|
| **743** | `264837.5858503621` | **`264837.4894859705`** | **`-0.09636439`** | `C₁` | `(25, 705, 13)` *(was `26, 703, 14`)* | `7.20 × 10⁻¹²` | `+1.3922` (`0` neg, `3` rot) |
| **777** | `289900.8082429849` | **`289900.6756719461`** | **`-0.13257104`** | **`C₂`** *(to `<10⁻¹¹`)* | `(24, 741, 12)` *(Euler sum = 12)* | `9.15 × 10⁻¹²` | `+4.0375` (`0` neg, `3` rot) |

### Key Verification Notes
- **True strict local minima (full `2N × 2N` Riemannian Hessian)**: Diagonalizing the tangent-space Riemannian Hessian (including the Weingarten curvature term `(Vᵢ/2) Pᵢ`) yields `0` negative eigenvalues and exactly `3` zero `SO(3)` rotational modes (`< 1.5 × 10⁻¹¹`), with smallest internal positive eigenvalues `λ₄ = +1.3922` (`N = 743`) and `λ₄ = +4.0375` (`N = 777`).
- **N = 777 `C₂` symmetry**: Unconstrained Riemannian L-BFGS with great-circle hemisphere-slip perturbations spontaneously transitioned from the `C₁` seed into a `C₂`-symmetric minimum (1 fixed charge on the `C₂` axis + 388 symmetric pairs; Hausdorff error `8.2 × 10⁻¹²`; exact `C₂`-subspace projection and re-optimization leave the energy unchanged within `6 × 10⁻¹¹`).
- **On-disk artifact verification**: Both the Cartesian (`points`) and spherical-angle (`angles`, interleaved colatitude `θ = arccos(z)` and azimuth `φ ∈ [0, 2π)` in radians) files were re-read from disk and independently verified via 50-digit `mpmath` interval arithmetic (`E_hi_new < E_lo_cambridge`) and an independent `scipy.spatial.distance.pdist` + `math.fsum` sum (agreement `< 6 × 10⁻¹¹`). Relaxing the official Cambridge `.dat` files confirmed they remain stationary at their tabulated energies. Voronoi degree counts are invariant across 5 independent `10⁻⁹` coordinate perturbations.

### Attached Files & SHA-256 Checksums
- `thomson_N743_s1_points.dat` — `825e983dd49a66737599aaae5232ef4a007d4ac8b2d45d6ef5f2e3cfa8132605`
- `thomson_N743_s1_angles.dat` — `f2257c9a9db7471cf590ae200d7765842296697c57df512af76f01a88a112465`
- `thomson_N777_s1_points.dat` — `19ce419931a41d1456ee4b3d97d66d1f954fabd5ac8fe1d2a30b04f265f9a1f2`
- `thomson_N777_s1_angles.dat` — `bf5516bd23b20b0a26cf2e12a5d0cf667e5a8443c339aed8b15c6905943f14d2`

*(Note on N = 534: while cross-checking all `N ≤ 1000` entries, we confirmed via direct verification of Wayne Deeter's `e.534.txt` at `deetour.net/oppp/thomson/` that his `C₂` minimum has `E = 135762.8145401`, which already lies below the current `s = 1` entry `135762.9036990`. We therefore did not submit our intermediate `N = 534` finding.)*

Full verification scripts, Hessian checks, and solver source code are archived at:
`https://github.com/whyqwqwhy/thomson-2026-records`

Thank you very much for maintaining this benchmark database.

Best regards,
**Hanyu Wang**
