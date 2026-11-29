# Referee report: Thomson s = 1, N = 743 and N = 777

**Verdict: CONDITIONAL PASS.** I could not recompute anything: no coordinate files were supplied and I have no execution or web access here. This is an audit of the protocol, internal consistency and framing only. I also cannot confirm that arXiv:2610.08122 or the 2026-11-22 database state exist as described, because both post-date my knowledge.

## 1. Numerical soundness

**Internal consistency holds.**
- The census totals equal N, and the Euler sums equal 12.
- Both certified drops match the interval endpoints to all digits.
- 1 + 2·388 = 777, and the covariance eigenvalues sum to 1.
- The interval widths are what accumulating one ulp per addition over about 2.8e5 and 3.0e5 pairs at 169-bit precision should give.

**Loopholes and corrections**
- **"Exact" conversion is not exact.** `repr(float)` gives the shortest round-trip decimal, not the double's value, so the interval encloses a point about 1e-17 away. Use `mpf(float_value)` directly, which is exact, or drop the word. The energy effect is negligible.
- **Certify the artifact you send.** Re-read the written `.dat` files from disk and verify those, then publish SHA-256 hashes. `%.18e` gives 19 significant digits, which round-trips doubles, so the points file is safe.
- **The angles file is a different configuration.** Round-tripping through angles moves points by about 1e-16. The energy change is far below 1e-20, but verify that file separately and confirm Wales's angle convention (colatitude or latitude, radians or degrees).
- **The stationarity comparison is not a merit.** Cambridge's 1.58e-6 gradient is almost certainly print truncation in their file. Drop the "200,000× tighter" line.
- **Relax the Cambridge files with your own optimizer.** Confirm they stay at the tabulated energies, so the comparison is minimum against minimum.
- **50 digits is overkill but harmless.** The gaps are about 0.1 and double-precision summation error is about 1e-9. An independent plain-double implementation by someone else adds more assurance than more digits.

**Saddle versus minimum**

A gradient of 1e-11 says nothing about the Hessian index. Descent methods rarely end on saddles, but the C_2 structure is exactly where a symmetry-stabilised saddle could occur.

Build the dense tangent-space Hessian (1486 and 1554 dimensions, trivial to diagonalise). The Riemannian block form is H = P·H_Euclid·P + diag((V_i/2)·P_i), where V_i = Σ_j 1/r_ij. The second term is the curvature correction and must not be omitted.

Pass criterion: exactly three near-zero eigenvalues (the rotations), with the fourth-smallest clearly positive and far above the noise floor of about 1e-10·‖H‖. Report that eigenvalue. A random-perturbation test is a weaker supplement, not a substitute.

## 2. Physical and geometric assessment

**Both improvements are plausible.** Relative drops of about 4e-7 are typical spacings between low-lying minima at this size. Bowick–Nelson–Travesset scar theory puts onset near N of 400 and predicts roughly one excess dislocation per disclination at N of 700 to 800. Twelve 5-7-5 scars, {5: 24, 7: 12}, is therefore the natural motif.

**N = 743**
- {25, 13} means one extended scar or a stray dislocation.
- A lower {24, 12} minimum is quite plausible but not implied, since defect count is not monotone in energy.
- The 3,584 returns to the same basin show your perturbations are sub-barrier. They are evidence of stability, not of global optimality.
- Run basin-hopping with larger steps, and try seeds built from N = 742 and 744 by adding or removing a particle, before claiming much.

**N = 777**
- C_2 is common among putative minima in this range, and symmetric minima tend to lie low.
- Say "C_2 to within 1e-11", not "exact".
- Symmetrise and re-optimise in the C_2 subspace, and confirm the energy is unchanged to about 1e-10.

**Voronoi census.** Check that the counts are robust to near-cocircular quadruples by perturbing at 1e-9 and recounting.

## 3. Prior art and framing

- **Wording.** Use "lowest-known energies to our knowledge" or "new putative global minima". Never "proven", and drop "world record". "Certified" applies to the energy of the configuration, not to its minimality.
- **Unexplained prior-best column.** You quote earlier values (264837.70097130 and 289902.13212320), yet say neither N appears in Deeter's table or the classic table. Identify where those values come from and check that source for updates. This is the largest prior-art gap.
- **Other catalogs to check.** Check the Syracuse Thomson applet database (Bowick et al.). Check Wales, McKay and Altschuler (2009) and Wales and Ulker (2006) for these N. Check Lai et al. (2023).
- **N = 534.** The quarantine is correct. Run Deeter's file through your verifier before mentioning it to Wales. It also shows the s = 1 table is not exhaustive best-known, which argues for modest wording throughout.
- **Release hygiene.** Do not reuse Cambridge's filename `points_<N>_1.dat` for your own files. Re-check the database on the day you send. Cite Cambridge data and check redistribution terms before mirroring it. Keep the email short: energies, point groups, smallest non-zero Hessian eigenvalue, files and hashes.

## 4. Mandatory checks before sending

1. Hessian spectrum for both candidates: three zero modes, the rest positive.
2. Re-verify the on-disk files, including the angles file, and hash them.
3. Independent second implementation of the energy sum.
4. Relax the Cambridge files and confirm their energies.
5. Symmetrised C_2 re-optimisation for N = 777.
6. Trace the prior-best column and check the Syracuse database.
7. Reword the claims as above.