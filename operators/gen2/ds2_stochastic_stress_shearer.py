import math
import numpy as np
from scipy.spatial import cKDTree


def custom_perturb(coords, rng, strength=1.0):
    """Stochastic multi-axis stress-guided geodesic shear on S^2 using exact Coulomb stress proxy."""
    X = np.asarray(coords, dtype=np.float64)
    N = X.shape[0]
    if N < 4:
        return X.copy()
    nrm = np.linalg.norm(X, axis=1, keepdims=True)
    nrm = np.where(nrm < 1e-15, 1.0, nrm)
    X = X / nrm
    try:
        strength = float(strength)
    except Exception:
        strength = 1.0
    if not np.isfinite(strength):
        strength = 1.0
    strength = min(max(strength, 0.0), 2.0)
    if strength <= 0.0:
        return X.astype(np.float64, copy=False)

    # Exact full float32 Coulomb stress proxy (fast BLAS matmul), kNN fallback only if huge.
    if N <= 3200:
        Xf = X.astype(np.float32, copy=False)
        G = Xf @ Xf.T
        np.clip(G, -1.0, 1.0, out=G)
        D = np.multiply(G, np.float32(-2.0))
        np.add(D, np.float32(2.0), out=D)
        np.maximum(D, np.float32(1e-12), out=D)
        np.sqrt(D, out=D)
        np.reciprocal(D, out=D)
        np.fill_diagonal(D, 0.0)
        V = D.sum(axis=1, dtype=np.float64)
    else:
        tree = cKDTree(X)
        d, _ = tree.query(X, k=min(N - 1, 64) + 1)
        d = np.maximum(d[:, 1:], 1e-6)
        V = np.sum(1.0 / d, axis=1)

    Vc = V - np.mean(V)
    Vstd = np.std(Vc)
    Vnorm = Vc / Vstd if Vstd > 1e-12 else np.zeros_like(Vc)
    spacing = math.sqrt(4.0 * math.pi / max(N, 1))

    def _pick_axis():
        m = int(min(N, 24))
        top = np.argpartition(V, -m)[-m:]
        beta = rng.uniform(0.6, 2.5)
        vv = Vnorm[top]
        pv = np.exp(beta * (vv - vv.max()))
        pv = pv / pv.sum()
        ia = int(rng.choice(m, p=pv))
        A = X[top[ia]]
        mask = np.ones(m, dtype=bool)
        mask[ia] = False
        cand = top[mask]
        if cand.size == 0:
            B = -A
        elif rng.random() < 0.15:
            perp = rng.normal(size=3)
            perp -= np.dot(perp, A) * A
            pn = np.linalg.norm(perp)
            B = perp / pn if pn > 1e-8 else -A
        else:
            dots = X[cand] @ A
            sep = np.sqrt(np.maximum(2.0 - 2.0 * dots, 0.0))
            w = sep * np.exp(0.5 * beta * Vnorm[cand])
            w = w / (w.sum() + 1e-30)
            B = X[cand[int(rng.choice(cand.size, p=w))]]
        n_pair = A - B
        nn = np.linalg.norm(n_pair)
        n_pair = n_pair / nn if nn > 1e-8 else np.array([0.0, 0.0, 1.0])
        dip = np.sum(Vc[:, None] * X, axis=0)
        dn = np.linalg.norm(dip)
        n = 0.75 * n_pair + 0.25 * (dip / dn) if dn > 1e-8 else n_pair
        if dn > 1e-8 and np.dot(n, n_pair) < 0.0:
            n = 0.75 * n_pair - 0.25 * (dip / dn)
        nd = np.linalg.norm(n)
        n = n / nd if nd > 1e-8 else n_pair
        jit = np.deg2rad(rng.uniform(5.0, 18.0))
        ax = rng.normal(size=3)
        ax -= np.dot(ax, n) * n
        an = np.linalg.norm(ax)
        if an > 1e-8:
            ax = ax / an
            n = np.cos(jit) * n + np.sin(jit) * np.cross(ax, n)
            nn2 = np.linalg.norm(n)
            n = n / nn2 if nn2 > 1e-8 else n_pair
        return n

    def _shear(Y, n, amp, width):
        z = Y @ n
        th = amp * np.tanh(z / width)
        c = np.cos(th)
        s = np.sin(th)
        return Y * c[:, None] + np.cross(n, Y) * s[:, None] + (1.0 - c)[:, None] * z[:, None] * n[None, :]

    n1 = _pick_axis()
    w1 = rng.uniform(0.7, 3.2) * spacing
    a1 = rng.uniform(0.45, 1.85) * spacing * strength * (1.0 if rng.random() < 0.5 else -1.0)
    Xp = _shear(X, n1, a1, w1)

    # 35% dual-axis chain: shear again about an orthogonalized hot axis.
    if rng.random() < 0.35:
        n2 = _pick_axis()
        n2 = n2 - np.dot(n2, n1) * n1
        nn2 = np.linalg.norm(n2)
        if nn2 > 1e-8:
            w2 = rng.uniform(0.7, 3.2) * spacing
            a2 = rng.uniform(0.45, 1.85) * spacing * strength * (1.0 if rng.random() < 0.5 else -1.0)
            Xp = _shear(Xp, n2 / nn2, a2, w2)
    elif rng.random() < 0.30:
        # Subtle orthogonal meridian compression to expel strained dislocations.
        ax = rng.normal(size=3)
        ax -= np.dot(ax, n1) * n1
        an = np.linalg.norm(ax)
        if an > 1e-8:
            w2 = rng.uniform(0.7, 3.2) * spacing
            a2 = 0.15 * abs(a1) * (1.0 if rng.random() < 0.5 else -1.0)
            Xp = _shear(Xp, ax / an, a2, w2)

    Xp = np.nan_to_num(Xp, nan=0.0, posinf=0.0, neginf=0.0)
    on = np.linalg.norm(Xp, axis=1, keepdims=True)
    bad = on[:, 0] < 1e-12
    if np.any(bad):
        Xp[bad] = X[bad]
        on[bad] = 1.0
    return (Xp / np.maximum(on, 1e-15)).astype(np.float64, copy=False)