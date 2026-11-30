# v2.0 LLM Consistency-Review Closure Report (`N = 722, 743, 745, 777` & Technical Note)

- **Review Artifact**: [`LLM_CONSISTENCY_REVIEW_V2.md`](LLM_CONSISTENCY_REVIEW_V2.md) (automated LLM consistency review of author-supplied certificates, telemetry, and LaTeX manuscript)
- **Initial Verdict**: `CONDITIONAL PASS` (3 verification gaps `G1–G3`, 12 mandatory manuscript fixes `F1–F12`, 5 recommended improvements `S1–S5`)
- **Closure Status**: **ALL `G1–G3`, `F1–F12`, and `S1–S5` CLEARED** — unified machine-readable evidence archived in [`../records/CERT_ALL_4_V2.json`](../records/CERT_ALL_4_V2.json).

---

| ID | Consistency-Review Finding | Exact Closure Action & Evidence | Status |
|:---|:---|:---|:---:|
| **G1** | Relax official Cambridge `points_722_1.dat` and `points_745_1.dat` with identical CUDA L-BFGS engine | Ran 2000-iter CUDA FP64 quench on RTX 5090 D: `N = 722` stays at `249926.1662871907` (`‖g‖ = 8.25e-12`), `N = 745` stays at `266280.2589229108` (`‖g‖ = 8.69e-12`). Recorded in `CERT_ALL_4_V2.json`. | **CLOSED** |
| **G2** | Explicitly document Classic table check and vacuous Deeter range (`N > 552`) | Added full `prior_art_three_catalog` objects (`classic: null`, `deeter: null`, `deeter_max_N: 552`) and `syracuse_status: HTTP 502` to `CERT_ALL_4_V2.json`. | **CLOSED** |
| **G3** | Add Hessian norm `‖H‖₂` and explicit symmetry Hausdorff errors for `C₁` | Added `hessian_norm2` (`4275.3`, `4458.0`, `4472.3`, `4757.3`), `hessian_ratio_l4_over_1e10H`, and `sym_hausdorff` (`Ci, C2, Cs, C3` all `> 6.5e-2` for `722, 743, 745`) in `CERT_ALL_4_V2.json`. | **CLOSED** |
| **F1** | Wrong citation for Wales & Ulker (2006) | Corrected to *Phys. Rev. B* **74**, 212101 (2006) in `thomson_2026_note.tex` and `README.md`. | **CLOSED** |
| **F2** | Wrong great-circle seam particle count (`27`/`55`) & unlabelled `√N` scaling | Corrected to `2π/a ≈ 1.65√N` (`≈ 44` at `N=700`, `≈ 83` at `N=2500`) and explicitly labeled `ΔE_seam ∝ √N` as a heuristic. | **CLOSED** |
| **F3** | Overstated `"144×"` rescue across mixed waves/targets | Removed `"144×"` claim from paper & Figure 2; reworded cleanly as replacing a non-functional operator (`0.11%` in Wave 4). | **CLOSED** |
| **F4** | `"Closed-loop"` applied to Gen-1 (`N=745`) | Clearly distinguished Gen-1 pre-telemetry synthesis (`N=745`) vs Gen-2 telemetry-guided closed-loop evolution (`N=722`) in title, abstract, and Section 2.3. | **CLOSED** |
| **F5** | Ambiguous win annotations (`builtin_hemi_slip` vs `surg_m5`; Wave 4 vs Wave 5) | Clarified `surg_m5` equivalence in earlier Wave-2 runs and placed `N=745` win in the Wave-4 column of Table 2. | **CLOSED** |
| **F6** | Total trajectory count (`38,528` omitted Wave 4's `13,440`) | Updated total across Waves 4–5 to `51,968` trajectories (`13,440` W4 + `32,768` W5 sub-1000 + `5,760` W5 giants). | **CLOSED** |
| **F7** | Missing adaptive-bandit statistical caveats & omitted equal-budget Wave 4 | Added full equal-budget Wave-4 columns to Table 2 (`builtin_hemi_slip` #1 at `35.12%`), noted unequal calls (`1,523–7,168`), saturation, non-independence, statistical tie (`58.1%` vs `55.6%`), giant-N reversal, and lower-ranked Gen-2 ops. | **CLOSED** |
| **F8** | Overclaimed `"Sharp physics crossover"` & `"Ablation"` without controls | Retitled Section 4 to *"Operator Telemetry and Observed Scale Trend"*, noted fixed `+1.8` window is `~7×` tighter relatively at `N≈2500` and small giant counts. | **CLOSED** |
| **F9** | Verification precision details (`10` trials, `<10⁻²⁰`, `"exact"` Hessian, `0` negative) | Re-ran uniform `10/10` Voronoi `10⁻⁹` trials for all 4 records; computed exact `|E_ang − E_pts|` for all 4 (`2.54e-25`, `5.35e-26`, `3.71e-26`, `7.85e-26`); stated `"analytic FP64 Hessian"`, `"0 modes below -10⁻⁹"`, and `"|λ₁..₃| < 10⁻¹¹"`. | **CLOSED** |
| **F10** | Unsupported numbers in paper not in JSON | Populated every cited metric (`α_Q`, `V_span`, manifests/costs, runtimes, gradients, trajectory totals) verbatim in `CERT_ALL_4_V2.json`. | **CLOSED** |
| **F11** | Missing AI-usage disclosure & `"independent referee"` overclaim | Added explicit arXiv-compliant AI-Usage & Consistency-Review Statement; renamed v2 review artifact `LLM_CONSISTENCY_REVIEW_V2.md` and described it transparently as an LLM consistency review. | **CLOSED** |
| **F12** | Unreported `N > 3000` / `v3` probing | Explicitly stated no claims for `N > 1000` and labeled `N = 3552 / 5872` `~10⁻⁵` polishing differences as uncertified/excluded in both paper and `README.md`. | **CLOSED** |
| **S1–S5** | Title scope, notation (`P_i`, `M`, `math.fsum`, `<4×10⁻⁴³`), Table 1 header, live JCP/Cambridge verification, `"being submitted"` | All five resolved: updated title to `"with Certified Energy Bounds"`, corrected Weingarten to `+(Vᵢ/2) Pᵢ` and moment tensor to `M`, verified `J. Chem. Phys. 165, 164104 (2026)` (`doi:10.1063/5.0355867`) on AIP & Cambridge header, re-checked live Cambridge DB (`2026-11-22`, unchanged on `2026-11-30`), noted Syracuse HTTP 502, and updated submission wording. | **CLOSED** |
