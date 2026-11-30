# Final v2.0 audit: N=722, N=745 and `thomson_2026_note.tex`

**Verdict: CONDITIONAL PASS.** The two new records are sound on the supplied evidence, but the note has one wrong citation, one wrong geometric estimate, and several overstatements in the ablation section.

**Scope:** I ran nothing in this session. This is a consistency audit of the pasted JSON, telemetry and LaTeX; I did not recompute energies, Hessians or hashes, and could not check any external source.

## 1. N=722 and N=745: PASS on the evidence, three gaps

Everything I could re-derive by hand agrees:

| Check | N=722 | N=745 |
|---|---|---|
| ΔE from interval endpoints | −0.0771794841 ✓ | −0.0574063852 ✓ |
| `E_hi(new) < E_lo(Cam)` | ✓ (margin about 10⁴¹ widths) | ✓ |
| Interval width | 3.2e-43 ✓ | 3.8e-43 ✓ |
| Angles vs points energy difference | 2.54e-25 ✓ | 3.71e-26 ✓ |
| `math.fsum` vs `mpmath` | ≤ 1.3e-11 (sub-ulp; ulp is 2.9e-11) ✓ | ≤ 1e-11 (ulp is 5.8e-11) ✓ |
| Hessian dimension 2N, 3 rotational modes, λ₄ | 1444, ≤ 4.1e-12, 3.810 ✓ | 1490, ≤ 5.7e-12, 3.279 ✓ |
| Voronoi sum = N, Σ(6−d) = 12 | (24,686,12) ✓ | (25,707,13)→(24,709,12) ✓ |
| SHA-256 in note vs JSON | identical ✓ | identical ✓ |

The Weingarten sign is correct (r_i·∇_iE = −V_i/2, so the term is +V_i/2), and the rationalized line-search identity is correct.

Gaps against the v1.0 seven-check standard:
- **G1. Cambridge relaxation (v1 check 4):** there is no evidence for N=722 or N=745, yet the note claims minimum-to-minimum comparison for all four.
- **G2. Prior art:** the JSON records only the Cambridge 2026 comparison and a literature reference. It has no field for the Classic table check, and Deeter's catalog is vacuous at N>552.
- **G3. Missing fields:** ‖H‖ is absent, so "λ₄ ≫ 10⁻¹⁰‖H‖" is not documented (though it is trivially true). There is also no symmetry-detection result behind the "C₁" label.

## 2. The note

All four ΔE values, all 19 discovery rates, the totals 32,768 / 5,760 / 38,528, the λ₄ range, the 60% anisotropy reduction, the 1+2·388=777 count and the cost arithmetic are internally correct.

### Must fix
- **F1. Wrong citation.** Wales & Ulker (2006) is *Phys. Rev. B* **74**, 212101, not *Phys. Rev. E* **74**, 026707.
- **F2. Seam estimate is wrong.** A great circle crosses about 1.65√N lattice spacings, so about 44 at N=700 and about 83 at N=2500, not 27 and 55. The scaling ΔE_seam ∝ √N is asserted without derivation or reference; label it a heuristic.
- **F3. The "144×" claim.**
  - It compares two different operators, on different target sets, in different waves. Wave 4 included N=1382, 2000 and 2192, so its 0.11% does not belong in a "Sub-1000" column.
  - The baseline is 3 events. The exact ratio is 142×, with an uncertainty of roughly 50× to 700×.
  - Reword it as "replaced a non-functional operator".
- **F4. "Closed-loop" for N=745.** Gen-1 was synthesized before any telemetry feedback. Only N=722 is a closed-loop product; fix the abstract and title.
- **F5. Win annotations in Table 2.**
  - Telemetry shows `builtin_hemi_slip` with 0 wins in every wave; N=743 and N=777 were found by `surg_m5` in earlier, unlisted runs. State whether the two are the same operator.
  - The N=745 win was in Wave 4, not Wave 5.
- **F6. Trajectory count.** 38,528 is Wave 5 only. Wave 4 adds 13,440, for 51,968, and the note uses Wave 4 data.
- **F7. Bandit caveat is missing.**
  - Call counts range from 1,523 to 7,168, and the target mix per operator is unequal.
  - Unique-basin rates saturate with call count, and calls within replica chains are not independent.
  - So 58.10% vs 55.57% vs 57.70% is a statistical tie, not "outperforming the human baseline".
  - Wave 4, the only equal-budget comparison, had hemi-slip first at 35.12%, and the note omits this.
  - "Doubled stress-shear discovery" reverses on the giants (26.58% for Gen-1 vs 17.52% for Gen-2).
  - Two of the four Gen-2 operators rank below two of the Gen-1 operators.
- **F8. "Sharp, scale-dependent physics crossover".** Only two disjoint N ranges were sampled. The fixed window of E_ref+1.8 is about seven times tighter in relative terms at N≈2500. The giant counts are small (18, 26, 30). Call it an observed trend with a hypothesized cause. Retitle "Ablation" as "Operator telemetry", since there are no controls.
- **F9. Verification claims that exceed the evidence.**
  - "Ten independent perturbations" for all four: v1 used 5 trials for N=743 and N=777.
  - "<10⁻²⁰" in Table 3 for N=743 and N=777: v1 only shows agreement to 20 printed digits, which is about 10⁻¹⁴. Insert the actual differences.
  - "Zero negative eigenvalues": the JSON has values down to −5.7e-12. State the tolerance.
  - The Hessian is "analytic, in floating point", not "exact", and it is not interval-certified.
- **F10. Unsupported numbers.** None of these are in the supplied evidence; add them to the JSON or remove them:
  - α_Q = 6.91e-5 → 2.76e-5 and V_span = 1.095 → 1.075
  - "highest anisotropy below N=777"
  - "33 s", "91.6 s" and ">8,500 failed trajectories"
  - the 0.13ℓ amplitude and the per-operator costs
  - the N=743 and N=777 gradients
  - the model name `deepseek-flash`
- **F11. AI-usage disclosure.**
  - Add a statement covering LLM use in operator synthesis, code, drafting and review.
  - The "independent referee audit reports" are LLM consistency reviews of author-supplied outputs. Describe them that way, not as "independent".
  - I would not name a specific model version in repository files; I cannot confirm which model served the earlier audit.
  - "US$0.07" is the DeepSeek API cost only.
- **F12. N>3000.** The note mentions the v3 solver and "probing N>3000" but reports nothing. Either drop it or say that no claim is made, and that the N=3552 and N=5872 configurations are polished only to 10⁻⁵ and are uncertified. Label them the same way in the repository.

### Should fix
- **S1. Wording.**
  - "Certified" applies to the energy bound and local stability, not to global optimality; change the title.
  - Drop "ironclad", "genuine scientific accelerators", "cracked" and "exact C₂".
  - "Across the N ≤ 1000 benchmark set" should be "among roughly 20 targeted N > 552".
  - "Chiral quadrupole stress relaxation" is a correlation in a second-moment tensor, not a demonstrated mechanism.
- **S2. Notation.**
  - The Weingarten term should use P_i, not I₃.
  - **I** is used for both the moment tensor and the identity.
  - "Disclination-pair" and "dislocation" are used inconsistently.
  - `fsum` is exactly rounded summation, not "compensated".
  - "Three-layer" sits beside "four gates".
  - The width bound "<9×10⁻⁴¹" should be "<4×10⁻⁴³" for the new pair.
- **S3. Table 1 column header.** "Amore & Wales (2026)" shows 16-digit values recomputed from the database files. Label it "Cambridge DB 2026-11-22 (recomputed)".
- **S4. External facts to verify by hand.**
  - The JCP volume, article number and DOI. Issue 16 of volume 165 for an October 2026 arXiv posting is a tight timeline.
  - The Roshal and Altschuler attributions for N=722 and N=745.
  - The uncited "rosette transition near N≈900–1000".
  - A fresh check of the Cambridge database on posting day.
  - The Syracuse database was never checked (HTTP 502); say so.
- **S5. Submission wording.** Say "being submitted" to Cambridge, not "submitted".

## 3. What each release needs

- **GitHub v2.0 and Cambridge:** only G1–G3, the F12 labeling and the F11 audit wording are needed. The coordinate files and energies can go to Prof. Wales once G1 is run.
- **arXiv:** F1–F12 are required and S1–S5 are strongly advised.