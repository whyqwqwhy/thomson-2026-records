import math
import numpy as np
from scipy.spatial import cKDTree


def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Stress-guided geodesic shear: locate Coulomb hot spots, then shear about their bisector great circle.
    The tanh shear band glides high-stress islands coherently while returning finite unit vectors."""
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

    # Per-particle Coulomb stress proxy: exact float32 matrix for moderate N, local kNN otherwise.
    if N <= 1400:
        Xf = X.astype(np.float32, copy=False)
        G = Xf @ Xf.T
        np.clip(G, -1.0, 1.0, out=G)
        D = np.empty_like(G)
        np.multiply(G, np.float32(-2.0), out=D)
        np.add(D, np.float32(2.0), out=D)
        np.maximum(D, np.float32(1e-12), out=D)
        np.sqrt(D, out=D)
        np.reciprocal(D, out=D)
        np.fill_diagonal(D, 0.0)
        V = D.sum(axis=1, dtype=np.float64)
    else:
        k = int(min(N - 1, 64))
        tree = cKDTree(X)
        d, _ = tree.query(X, k=k + 1)
        d = d[:, 1:]
        d = np.maximum(d, 1e-6)
        V = np.sum(1.0 / d, axis=1)

    Vc = V - np.mean(V)
    Vstd = np.std(Vc)
    Vnorm = Vc / Vstd if Vstd > 1e-12 else np.zeros_like(Vc)

    m = int(min(N, 12))
    if m < N:
        top = np.argpartition(V, -m)[-m:]
    else:
        top = np.arange(N)
    top = top[np.argsort(V[top])[::-1]]

    A = X[top[0]]
    if m > 1:
        rest = top[1:]
        dots = X[rest] @ A
        sep = np.sqrt(np.maximum(2.0 - 2.0 * dots, 0.0))
        score = sep * (1.0 + 0.5 * Vnorm[rest])
        B = X[rest[int(np.argmax(score))]]
    else:
        B = -A

    # Great-circle normal that bisects the two hottest islands.
    n_pair = A - B
    npair_norm = np.linalg.norm(n_pair)
    n_pair = n_pair / npair_norm if npair_norm > 1e-8 else None

    # Excess-stress dipole direction gives a global shear axis.
    dip = np.sum(Vc[:, None] * X, axis=0)
    dip_norm = np.linalg.norm(dip)
    n_dip = dip / dip_norm if dip_norm > 1e-8 else None

    if n_pair is not None and n_dip is not None:
        if np.dot(n_pair, n_dip) < 0.0:
            n_dip = -n_dip
        n = 0.75 * n_pair + 0.25 * n_dip
        nn = np.linalg.norm(n)
        n = n / nn if nn > 1e-8 else n_pair
    elif n_pair is not None:
        n = n_pair
    elif n_dip is not None:
        n = n_dip
    else:
        n = rng.normal(size=3)
        nn = np.linalg.norm(n)
        n = n / nn if nn > 1e-8 else np.array([0.0, 0.0, 1.0])

    n = np.asarray(n, dtype=np.float64)
    n = np.nan_to_num(n, nan=0.0, posinf=0.0, neginf=0.0)
    nn = np.linalg.norm(n)
    n = n / nn if nn > 1e-8 else np.array([0.0, 0.0, 1.0])

    # ~3 lattice spacings wide shear band, ~0.45 spacing peak slip.
    spacing = math.sqrt(4.0 * math.pi / max(N, 1))
    width = max(1.5 * spacing, 1e-3)
    amp = min(strength * 0.45 * spacing, 0.12)

    z = X @ n
    theta = amp * np.tanh(z / width)
    c = np.cos(theta)
    s = np.sin(theta)
    nxr = np.cross(n, X)
    Xp = X * c[:, None] + nxr * s[:, None] + (1.0 - c)[:, None] * z[:, None] * n[None, :]

    Xp = np.nan_to_num(Xp, nan=0.0, posinf=0.0, neginf=0.0)
    out_norm = np.linalg.norm(Xp, axis=1, keepdims=True)
    bad = out_norm[:, 0] < 1e-12
    if np.any(bad):
        Xp[bad] = X[bad]
        out_norm[bad] = 1.0
    Xp = Xp / np.maximum(out_norm, 1e-15)
    return Xp.astype(np.float64, copy=False)