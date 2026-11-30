import math
import numpy as np
from scipy.spatial import cKDTree


def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Localized hot-cap glide: vortex twist + stress-gradient slide on a smooth spherical cap; exact zero outside."""
    X = np.asarray(coords, dtype=np.float64)
    N = X.shape[0]
    ell = math.sqrt(4.0 * math.pi / N)

    # --- 1. Exact vectorized float32 Coulomb potential V_i = sum_{j!=i} 1/||r_i-r_j|| ---
    Xf = X.astype(np.float32)
    C = Xf @ Xf.T
    d2 = 2.0 - 2.0 * C
    np.maximum(d2, 1e-12, out=d2)
    np.fill_diagonal(d2, 1.0)  # gives 1.0 contribution -> subtract 1.0 later
    V = (1.0 / np.sqrt(d2)).sum(axis=1, dtype=np.float32).astype(np.float64) - 1.0

    # --- 2. Boltzmann-sample 1 or 2 hot island centers from top-24 highest-V particles ---
    m = min(24, N)
    top = np.argpartition(-V, m - 1)[:m]
    Vt = V[top]
    T = 0.25 * (Vt.std() + 1e-6) + 1e-9
    logits = (Vt - Vt.max()) / T
    p = np.exp(logits); p /= p.sum()
    n_isl = 1 if rng.random() < 0.5 else 2
    order = rng.choice(m, size=m, replace=False, p=p)
    centers = [X[top[order[0]]]]
    if n_isl == 2:
        cos_sep = math.cos(math.radians(40.0))
        for k in range(1, m):
            cand = X[top[order[k]]]
            if float(cand @ centers[0]) < cos_sep:
                centers.append(cand); break

    disp_total = np.zeros((N, 3), dtype=np.float64)

    # --- 3-5. Per-island localized cap: raised-cosine window, vortex + stress-gradient slide ---
    for c in centers:
        R_deg = rng.uniform(22.0, 68.0)
        k_part = float(np.clip(N * (1.0 - math.cos(math.radians(R_deg))) / 2.0, 18.0, 220.0))
        cosR = float(np.clip(1.0 - 2.0 * k_part / N, -0.999, 0.999))
        R = math.acos(cosR)

        cos_theta = np.clip(X @ c, -1.0, 1.0)
        theta = np.arccos(cos_theta)
        inside = theta < R
        if not np.any(inside):
            continue
        w = 0.5 * (1.0 + np.cos(np.pi * theta / R)) * inside  # super-barrier window, exact 0 at R

        # local stress-gradient tangent at c
        r_minus = X - np.outer(cos_theta, c)  # r_i - (r_i.c)c
        wV = V[inside] - V[inside].mean()
        g = (wV[:, None] * r_minus[inside]).sum(axis=0)
        gn = float(np.linalg.norm(g))
        if gn < 1e-9:
            tmp = np.array([1.0, 0.0, 0.0]) if abs(c[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
            g = tmp - (tmp @ c) * c
            gn = float(np.linalg.norm(g))
        ghat = g / gn

        # project ghat onto each particle's tangent plane
        proj = ghat[None, :] - (X @ ghat)[:, None] * X
        pn = np.linalg.norm(proj, axis=1)
        pn = np.where(pn < 1e-12, 1.0, pn)
        that = proj / pn[:, None]

        # coherent tangential vortex around c (magnitude ~sin(theta), zero at pole)
        cv = np.cross(c[None, :], X)

        A_v = rng.uniform(0.65, 1.65) * ell * strength
        A_s = rng.uniform(0.75, 1.45) * ell * strength
        disp_total += w[:, None] * (A_v * cv + A_s * that)

    out = X + disp_total
    out /= np.linalg.norm(out, axis=1, keepdims=True)
    return out