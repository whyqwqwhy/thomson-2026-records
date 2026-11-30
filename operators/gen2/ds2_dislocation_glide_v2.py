import math
import numpy as np
from scipy.spatial import cKDTree, SphericalVoronoi

def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Super-barrier T1-flip / Burgers-glide perturb for spherical Wigner crystals.
    Escapes harmonic basins via defect-core stress targeting + lattice-scale topological moves."""
    N = coords.shape[0]
    ell = math.sqrt(4.0 * math.pi / N)
    r = np.asarray(coords, dtype=np.float64)
    r = r / np.linalg.norm(r, axis=1, keepdims=True)
    r_orig = r.copy()

    tree = cKDTree(r)
    k = min(8, N - 1)
    _, nb = tree.query(r, k=k + 1)
    nb = nb[:, 1:]

    try:
        sv = SphericalVoronoi(r, radius=1.0, threshold=1e-8)
        degs = np.array([len(v) for v in sv.regions], dtype=np.int32)
    except Exception:
        degs = np.full(N, 6, dtype=np.int32)

    defects = np.where(degs != 6)[0]
    if len(defects) == 0:
        defects = rng.choice(N, size=min(N // 20, 100), replace=False)

    # Fast defect-only vectorized float32 Coulomb stress (radial component)
    r_def = r[defects]
    diffs = r_def[:, None, :] - r[None, :, :]
    dist2 = np.einsum('dnk,dnk->dn', diffs, diffs)
    dist3 = np.power(np.maximum(dist2, 1e-12), 1.5)
    v_vec = np.einsum('dnk,dn->dk', diffs, 1.0 / dist3)
    V_radial = np.abs(np.einsum('dk,dk->d', v_vec, r_def))

    hept = (degs[defects] == 7).astype(np.float64)
    score = V_radial * (1.0 + 0.6 * hept) + 1e-9
    s_norm = score / score.mean()
    w = np.exp(s_norm * (2.0 + strength))
    w = w / w.sum()

    n_pick = 1 if len(defects) < 2 or rng.random() < 0.45 else 2
    picks = rng.choice(len(defects), size=n_pick, replace=False, p=w)
    cores = defects[picks]

    disp = np.zeros((N, 3), dtype=np.float64)

    if rng.random() < 0.5:
        # === Move A: True Stone-Wales T1 bond flip + local lattice slip halo ===
        a = int(cores[0])
        b = int(nb[a, 0])
        m = r[a] + r[b]
        m = m / (np.linalg.norm(m) + 1e-12)
        ap = r[a] - (r[a] @ m) * m
        bp = r[b] - (r[b] @ m) * m
        ap_n = np.linalg.norm(ap) + 1e-12
        bp_n = np.linalg.norm(bp) + 1e-12
        t2 = np.cross(m, ap)
        t2 = t2 / (np.linalg.norm(t2) + 1e-12)
        theta = (1.35 + 0.45 * rng.random()) * min(1.15, strength)
        a_new = m * (r[a] @ m) + np.cos(theta) * ap + np.sin(theta) * ap_n * t2
        b_new = m * (r[b] @ m) + np.cos(theta) * bp - np.sin(theta) * bp_n * t2
        a_new /= (np.linalg.norm(a_new) + 1e-12)
        b_new /= (np.linalg.norm(b_new) + 1e-12)
        disp[a] = a_new - r[a]
        disp[b] = b_new - r[b]
        local_amp = 0.15 * strength * ell
        na = nb[a][(nb[a] != b) & (nb[a] != a)][:3]
        disp[na] += local_amp * r[na]
        halo_r = 3.5 * ell
        da = np.linalg.norm(r - r[a], axis=1)
        db = np.linalg.norm(r - r[b], axis=1)
        halo_w = np.exp(-((np.minimum(da, db) / halo_r) ** 2))
        tang = rng.normal(size=(N, 3))
        tang -= np.einsum('nk,nk->n', tang, r)[:, None] * r
        tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
        disp += halo_w[:, None] * tang * (0.12 * strength * ell)
    else:
        # === Move B: Extended Burgers dislocation glide strip ===
        p = int(cores[0])
        if len(cores) > 1:
            h = int(cores[1])
        else:
            h_def = [j for j in nb[p] if degs[j] != 6]
            h = int(h_def[0]) if h_def else int(nb[p, 0])
        m = r[p] + r[h]
        m = m / (np.linalg.norm(m) + 1e-12)
        delta_vec = r[p] - r[h]
        delta_t = delta_vec - (delta_vec @ m) * m
        delta_t /= (np.linalg.norm(delta_t) + 1e-12)
        g = np.cross(m, delta_t)
        g /= (np.linalg.norm(g) + 1e-12)
        hw = (1.5 + 1.2 * rng.random()) * ell
        L_strip = (4.0 + 5.0 * rng.random()) * ell
        A = (0.65 + 0.45 * rng.random()) * strength * ell
        d_side = r @ delta_t
        s_along = r @ g
        window = np.tanh(d_side / hw) * np.exp(-(s_along / L_strip) ** 2)
        g_perp = g[None, :] - np.einsum('nk,k->n', r, g)[:, None] * r
        g_perp_n = np.linalg.norm(g_perp, axis=1, keepdims=True)
        g_perp = np.where(g_perp_n > 1e-6, g_perp / np.maximum(g_perp_n, 1e-6), 0.0)
        g_perp *= np.minimum(1.0, g_perp_n / 0.3)
        disp = A * window[:, None] * g_perp

    # Enforce super-barrier peak displacement (never fall back to harmonic basin)
    peak = np.linalg.norm(disp, axis=1).max()
    target = (0.60 + 0.45 * rng.random()) * strength * ell
    if peak < target and peak > 1e-12:
        disp *= target / peak
    elif peak <= 1e-12:
        tang = rng.normal(size=(N, 3))
        tang -= np.einsum('nk,nk->n', tang, r)[:, None] * r
        tang /= (np.linalg.norm(tang, axis=1, keepdims=True) + 1e-12)
        disp = target * tang

    new_r = r_orig + disp
    return new_r / np.linalg.norm(new_r, axis=1, keepdims=True)