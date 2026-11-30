import math
import numpy as np
from scipy.spatial import cKDTree


def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Chiral twin mutation on S^2: stress-asymmetric hemisphere healing or stress-centered cap flip."""
    r = np.asarray(coords, dtype=np.float64)
    N = r.shape[0]
    if N == 0:
        return np.empty((0, 3), dtype=np.float64)
    r = r.copy()
    nrm = np.linalg.norm(r, axis=1)
    bad = (~np.isfinite(nrm)) | (nrm < 1e-12)
    if bad.any():
        r[bad] = rng.normal(size=(int(bad.sum()), 3))
        nrm = np.linalg.norm(r, axis=1)
    r /= nrm[:, None]
    s = float(np.clip(strength, 0.3, 2.0))
    ell = math.sqrt(4.0 * math.pi / N)

    # Exact vectorized Coulomb stress V_i = sum_{j!=i} 1/r_ij (float32, ~3 ms at N=2832)
    rf = r.astype(np.float32)
    G = rf @ rf.T
    np.clip(G, -0.9999, 1.0, out=G)
    d2 = np.maximum(2.0 * (1.0 - G), 1e-6)
    inv = 1.0 / np.sqrt(d2)
    np.fill_diagonal(inv, 0.0)
    V = inv.sum(axis=1).astype(np.float64)

    # Excess-stress dipole -> high-stress hemisphere direction + random angular jitter
    dip = r.T @ (V - V.mean())
    dnorm = np.linalg.norm(dip)
    if dnorm < 1e-12:
        n = rng.normal(size=3); n /= max(np.linalg.norm(n), 1e-15)
    else:
        n = dip / dnorm
        jv = rng.normal(size=3); jv -= (jv @ n) * n
        jn = np.linalg.norm(jv)
        if jn > 1e-9:
            ang = math.radians(rng.uniform(0.0, 35.0))
            jv /= jn
            n = math.cos(ang) * n + math.sin(ang) * jv
            n /= max(np.linalg.norm(n), 1e-15)

    new = r.copy()
    if rng.random() < 0.55:
        # (A) Stress-Asymmetric Hemisphere Healing: donor(-n, low-V) -> acceptor(+n, high-V)
        order = np.argsort(r @ n)
        half = N // 2
        don_idx = order[:half]; acc_idx = order[half:]
        m = min(len(don_idx), len(acc_idx))
        if m < 3:
            new = r + rng.normal(size=(N, 3))
        else:
            acc_rep = acc_idx[np.argsort(-V[acc_idx])][:m]  # highest-stress acceptors
            ds = -V[don_idx]
            T = 0.1 * (V.std() + 1e-12)
            w = np.exp((ds - ds.max()) / T); w /= w.sum()
            don_pick = rng.choice(don_idx, size=m, replace=False, p=w)
            mode = rng.integers(0, 3)
            tmp = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            if mode == 0:  # C2 about equatorial axis
                ax = np.cross(n, tmp); ax /= max(np.linalg.norm(ax), 1e-15)
                op = 2.0 * np.outer(r[don_pick] @ ax, ax) - r[don_pick]
            elif mode == 1:  # Cs: mirror across equatorial plane
                op = r[don_pick] - 2.0 * np.outer(r[don_pick] @ n, n)
            else:  # Ci: inversion
                op = -r[don_pick]
            tw = rng.uniform(-0.8, 0.8) * ell * s
            ct, st = math.cos(tw), math.sin(tw)
            op = op * ct + np.cross(n, op) * st + np.outer(op @ n, n) * (1.0 - ct)
            new[acc_rep] = op
    else:
        # (B) Stress-Centered Chiral Cap Flip on a Boltzmann-sampled high-stress defect
        T = 0.1 * (V.max() - V.min() + 1e-12)
        w = np.exp((V - V.max()) / T); w /= w.sum()
        c = r[rng.choice(N, p=w)]
        theta = math.radians(rng.uniform(30.0, 78.0))
        cap = (r @ c) >= math.cos(theta)
        if cap.sum() < max(5, N // 60):
            cap = (r @ c) >= math.cos(math.radians(80.0))
        if cap.sum() < 3 or cap.sum() > N - 3:
            cap = (r @ c) >= 0.0
        if cap.sum() > 0:
            tmp = np.array([1.0, 0.0, 0.0]) if abs(c[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            e1 = np.cross(c, tmp); e1 /= max(np.linalg.norm(e1), 1e-15)
            e2 = np.cross(c, e1)
            phi = rng.uniform(0.0, 2.0 * math.pi)
            rn = math.cos(phi) * e1 + math.sin(phi) * e2
            rn /= max(np.linalg.norm(rn), 1e-15)
            new[cap] = r[cap] - 2.0 * np.outer(r[cap] @ rn, rn)  # chirality-inverting mirror
            tw = rng.uniform(-1.2, 1.2) * ell * s
            ct, st = math.cos(tw), math.sin(tw)
            v = new[cap]
            new[cap] = v * ct + np.cross(c, v) * st + np.outer(v @ c, c) * (1.0 - ct)

    # Tangent jitter (prevents coincidences) + strict unit normalization
    jscale = 2.0e-3 * ell * s
    g = rng.normal(size=(N, 3))
    g -= (np.sum(g * r, axis=1))[:, None] * r
    new = new + jscale * g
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