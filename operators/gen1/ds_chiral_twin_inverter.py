import math
import numpy as np
from scipy.spatial import cKDTree


def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Chiral mutation on S^2: local handedness reflection or partial C2/C3/antipodal symmetrization.
    Returns an exactly unit-normalized (N,3) float64 coordinate array suitable for L-BFGS restarts."""
    r = np.asarray(coords, dtype=np.float64)
    N = r.shape[0]
    if N == 0:
        return np.empty((0, 3), dtype=np.float64)

    # Robust input normalization.
    r = r.copy()
    nrm = np.linalg.norm(r, axis=1)
    bad = (~np.isfinite(nrm)) | (nrm < 1e-12)
    if bad.any():
        r[bad] = rng.normal(size=(int(bad.sum()), 3))
        nrm = np.linalg.norm(r, axis=1)
    r /= nrm[:, None]

    s = float(np.clip(strength, 0.3, 2.0))

    # Principal covariance/inertia axes.
    C = (r.T @ r) / max(N, 1)
    _, V = np.linalg.eigh(C)

    # Fast defect proxy: low local density = large mean nearest-neighbor distance.
    tree = cKDTree(r)
    k = min(8, N)
    dist, _ = tree.query(r, k=k)
    if k > 1:
        score = dist[:, 1:].mean(axis=1)
    else:
        score = np.zeros(N, dtype=np.float64)
    ncore = max(3, N // 30)
    ncore = min(ncore, N)
    core_idx = np.argpartition(score, -ncore)[-ncore:]
    c = r[core_idx[int(rng.integers(0, core_idx.size))]].copy()

    new = r.copy()

    # ------------------------------------------------------------------
    # Move (a): local chiral reflection of a spherical cap plus boundary twist.
    # ------------------------------------------------------------------
    if rng.random() < 0.50:
        # Reflection plane normal n is perpendicular to the cap center c,
        # so the selected cap is mapped onto itself while its handedness flips.
        tmp = np.array([1.0, 0.0, 0.0]) if abs(c[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
        e1 = np.cross(c, tmp)
        e1 /= max(np.linalg.norm(e1), 1e-15)
        e2 = np.cross(c, e1)
        phi = rng.uniform(0.0, 2.0 * math.pi)
        n = math.cos(phi) * e1 + math.sin(phi) * e2
        n /= max(np.linalg.norm(n), 1e-15)

        theta = math.radians(rng.uniform(25.0, 90.0))
        cap = (r @ c) >= math.cos(theta)
        ncap = int(cap.sum())
        if ncap < max(6, N // 100):
            theta = math.radians(82.0)
            cap = (r @ c) >= math.cos(theta)
            ncap = int(cap.sum())
        if ncap < 3 or ncap > N - 3:
            rr = rng.normal(size=3)
            rr /= max(np.linalg.norm(rr), 1e-15)
            cap = (r @ rr) >= 0.0
            ncap = int(cap.sum())
        if ncap > 0 and ncap < N:
            rn = r[cap] @ n
            new[cap] = r[cap] - 2.0 * rn[:, None] * n

            # Small chiral boundary twist about the cap center.
            delta = float(rng.normal()) * math.radians(6.0) * s
            cd, sd = math.cos(delta), math.sin(delta)
            v = new[cap]
            v_rot = v * cd + np.cross(c, v) * sd + np.outer(v @ c, c) * (1.0 - cd)
            new[cap] = v_rot

    # ------------------------------------------------------------------
    # Move (b): partial C2/C3 symmetrization, or antipodal-pair (Ci) blending.
    # ------------------------------------------------------------------
    else:
        u = rng.random()
        if u < 0.45:  # C2
            axis = V[:, int(rng.integers(0, 3))].copy()
            if rng.random() < 0.5:
                axis = -axis
            if rng.random() < 0.35:
                rv = rng.normal(size=3)
                rv /= max(np.linalg.norm(rv), 1e-15)
                axis = axis + 0.35 * rv
                axis /= max(np.linalg.norm(axis), 1e-15)

            op = 2.0 * np.outer(r @ axis, axis) - r
            alpha = float(np.clip(0.32 * s, 0.04, 0.42))
            new = (1.0 - alpha) * r + alpha * op

        elif u < 0.82:  # C3
            axis = V[:, int(rng.integers(0, 3))].copy()
            if rng.random() < 0.5:
                axis = -axis
            if rng.random() < 0.35:
                rv = rng.normal(size=3)
                rv /= max(np.linalg.norm(rv), 1e-15)
                axis = axis + 0.35 * rv
                axis /= max(np.linalg.norm(axis), 1e-15)

            ang = (2.0 * math.pi / 3.0) * (1.0 if rng.random() < 0.5 else -1.0)
            ca, sa = math.cos(ang), math.sin(ang)
            op = r * ca + np.cross(axis, r) * sa + np.outer(r @ axis, axis) * (1.0 - ca)
            alpha = float(np.clip(0.35 * s, 0.05, 0.72))
            new = (1.0 - alpha) * r + alpha * op

        else:  # Ci-like antipodal pair symmetrization
            theta = math.radians(rng.uniform(30.0, 82.0))
            cap = (r @ c) >= math.cos(theta)
            pool = np.flatnonzero(cap)
            if pool.size < 6:
                pool = np.arange(N)
            m = int(min(pool.size, max(3, N // 8)))
            if m > 0:
                sel = rng.choice(pool, size=m, replace=False)
                _, j = tree.query(-r[sel], k=1)
                j = np.asarray(j, dtype=np.int64).ravel()
                v = r[sel] - r[j]
                vn = np.linalg.norm(v, axis=1)
                badv = (~np.isfinite(vn)) | (vn < 1e-12)
                if badv.any():
                    v[badv] = r[sel][badv]
                    vn[badv] = 1.0
                v /= vn[:, None]

                all_idx = np.concatenate([sel, j])
                all_val = np.concatenate([v, -v], axis=0)
                uniq, first = np.unique(all_idx, return_index=True)
                new[uniq] = all_val[first]

    # Tiny tangent jitter to avoid exact coincidences and boundary locks.
    jscale = 1.8e-3 * s
    g = rng.normal(size=(N, 3))
    g -= np.sum(g * r, axis=1)[:, None] * r
    new += jscale * g

    # Final strict unit normalization and finite-value repair.
    new = np.asarray(new, dtype=np.float64)
    finite = np.isfinite(new).all(axis=1)
    if not finite.all():
        new[~finite] = r[~finite]
    nn = np.linalg.norm(new, axis=1)
    badn = (~np.isfinite(nn)) | (nn < 1e-12)
    if badn.any():
        new[badn] = rng.normal(size=(int(badn.sum()), 3))
        nn = np.linalg.norm(new, axis=1)
    new /= nn[:, None]
    return new