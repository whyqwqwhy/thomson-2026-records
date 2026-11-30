Subject: Follow-up submission to Cambridge Riesz Energy Database (s = 1): Two additional lower-energy putative minima at N = 722 and N = 745

Dear Professor Wales,

Following up on my earlier submission for N = 743 and N = 777, I am writing to share two additional strictly lower-energy configurations for the Thomson problem (s = 1) at N = 722 and N = 745, improving upon the 22 November 2026 Cambridge Riesz Energy Database (Amore & Wales, J. Chem. Phys. 165, 164104, 2026).

Summary of the two new configurations (verified directly from the attached files in 50-digit mpmath.iv interval arithmetic, independent math.fsum, and dense 2N x 2N analytic Riemannian Hessian diagonalization):

1. N = 722 (point group C_1)
   - Cambridge 2026-11-22 (recomputed & relaxed): 249926.1662871907 (||g|| = 8.25e-12)
   - New configuration:                           249926.0891077067 (||g|| = 8.65e-12)
   - Energy difference:                           Delta E = -0.0771794841
   - Voronoi (d=5, 6, 7):                         (24, 686, 12) -> (24, 686, 12) (10/10 stable under 1e-9 perturbations; second-moment anisotropy reduced by 60%)
   - 1444 x 1444 Riemannian Hessian:              0 modes < -1e-9, 3 rotational modes (< 4.2e-12), lambda_4 = +3.8100 (||H||_2 = 4275)

2. N = 745 (point group C_1)
   - Cambridge 2026-11-22 (recomputed & relaxed): 266280.2589229109 (||g|| = 8.69e-12)
   - New configuration:                           266280.2015165257 (||g|| = 9.92e-12)
   - Energy difference:                           Delta E = -0.0574063852
   - Voronoi (d=5, 6, 7):                         (25, 707, 13) -> (24, 709, 12) (eliminates the excess 13th heptagon; 10/10 stable at 1e-9)
   - 1490 x 1490 Riemannian Hessian:              0 modes < -1e-9, 3 rotational modes (< 5.8e-12), lambda_4 = +3.2791 (||H||_2 = 4472)

Attached are the four coordinate files matching the Cambridge database convention (19-digit Cartesian unit vectors and interleaved spherical angles (theta, phi) in radians):
- thomson_N722_s1_points.dat  (SHA-256: 564736428afeddd5efc79e26f816d10a9b9b3438bd9a1fb5a7d7977a3d14b472)
- thomson_N722_s1_angles.dat  (SHA-256: 9d99b5cf6b2b4af4b80bb34b0b7acaee21a44a3d478c70835a3e9df1f6a58c56)
- thomson_N745_s1_points.dat  (SHA-256: 6b6113389ec5da2cf72c70792de45badfe27fc881e53ce8456842af0e3b106f8)
- thomson_N745_s1_angles.dat  (SHA-256: 036caa4445352d8d1cdd866ef142f85ab3471e24091ea76e91d74f627726eb67)

All four configurations (N = 722, 743, 745, 777), verification scripts, certificates, and an accompanying 7-page Technical Note are archived at:
https://github.com/whyqwqwhy/thomson-2026-records

Thank you very much for maintaining this invaluable public benchmark database.

Best regards,
Hanyu Wang
