import math
import numpy as np
from scipy.spatial import SphericalVoronoi, cKDTree


def custom_perturb(coords: np.ndarray, rng: np.random.Generator, strength: float = 1.0) -> np.ndarray:
    """Coherently twist/remodel 5-7 defect islands to nucleate or unwind rosettes on S^2.
    Vectorized Voronoi coordination, KD-tree island clustering, and ring-wise local rotation."""
    X = np.array(coords, dtype=np.float64, copy=True)
    if X.ndim != 2 or X.shape[1] != 3:
        X = np.zeros((X.shape[0], 3), dtype=np.float64)
        X[:, 2] = 1.0
        return X

    N = X.shape[0]
    if N == 0:
        return X

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(X, axis=1)
    bad = (~np.isfinite(norms)) | (norms < 1e-14)
    if np.any(bad):
        X[bad] = np.array([0.0, 0.0, 1.0])
        norms[bad] = 1.0
    X /= norms[:, None]

    spacing = math.sqrt(4.0 * math.pi / float(N))
    strength = float(np.clip(strength, 0.0, 4.0))

    tree = cKDTree(X)

    try:
        sv = SphericalVoronoi(X, radius=1.0, center=np.zeros(3))
        coord = np.array([len(region) for region in sv.regions], dtype=np.int64)
        if coord.size != N:
            raise ValueError("Voronoi region count mismatch")
    except Exception:
        neigh = tree.query_ball_point(X, r=1.25 * spacing)
        coord = np.fromiter((max(0, len(n) - 1) for n in neigh), dtype=np.int64, count=N)

    defect_mask = coord != 6
    M = int(np.count_nonzero(defect_mask))
    if M < 2:
        return np.ascontiguousarray(X, dtype=np.float64)

    defect_idx = np.flatnonzero(defect_mask)
    defect_pts = X[defect_idx]

    pairs = cKDTree(defect_pts).query_pairs(
        r=2.6 * spacing, output_type="ndarray"
    )

    parent = np.arange(M, dtype=np.int64)

    def find(a):
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    if pairs.size:
        for i, j in pairs:
            ri = find(int(i))
            rj = find(int(j))
            if ri != rj:
                parent[rj] = ri

    roots = np.array([find(i) for i in range(M)], dtype=np.int64)
    uniq = np.unique(roots)
    islands = [defect_idx[roots == r] for r in uniq]

    hept = np.array(
        [np.count_nonzero(coord[isl] == 7) for isl in islands],
        dtype=np.int64,
    )
    med = float(np.median(hept)) if hept.size else 0.0

    cand = [k for k in range(len(islands)) if hept[k] != med]
    if not cand:
        cand = list(range(len(islands)))

    num = 1 if (rng.random() < 0.7 or len(cand) == 1) else 2
    num = min(num, len(cand))
    sel = rng.choice(np.asarray(cand, dtype=np.int64), size=num, replace=False)
    sel = np.atleast_1d(np.asarray(sel, dtype=np.int64))

    rq = 2.35 * spacing
    base_twist = 0.16 * strength
    breath_amp = 0.018 * strength * spacing

    for k in sel:
        nodes = islands[int(k)]
        if nodes.size < 1:
            continue

        c = X[nodes].mean(axis=0)
        nc = np.linalg.norm(c)
        if nc < 1e-12:
            continue
        c = c / nc

        near = tree.query_ball_point(c, r=rq)
        if len(near) < 4:
            near = tree.query_ball_point(c, r=1.4 * rq)

        idx = np.asarray(near, dtype=np.int64)
        if idx.size < 3:
            continue

        p = X[idx]
        dotc = np.clip(p @ c, -1.0, 1.0)
        alpha = np.arccos(dotc)

        good = (alpha > 1e-8) & (alpha < 1.2)
        if not np.any(good):
            continue

        w = np.exp(-((alpha / (1.55 * spacing)) ** 2))
        ring_sign = np.cos(math.pi * alpha / (1.05 * spacing))

        h = int(hept[int(k)])
        if h < med:
            sgn = 1.0
        elif h > med:
            sgn = -1.0
        else:
            sgn = 1.0 if rng.random() < 0.5 else -1.0

        theta = sgn * base_twist * ring_sign * w

        tang = p - c[None, :] * dotc[:, None]
        tn = np.linalg.norm(tang, axis=1)
        u = np.zeros_like(tang)

        g2 = good & (tn > 1e-12)
        if not np.any(g2):
            continue

        u[g2] = tang[g2] / tn[g2, None]

        cross = np.cross(c[None, :], u)
        ct = np.cos(theta)[:, None]
        st = np.sin(theta)[:, None]
        u_rot = u * ct + cross * st

        breath = breath_amp * w * np.sin(
            2.0 * math.pi * alpha / (1.35 * spacing)
        )
        alpha_new = np.clip(alpha + breath, 1e-8, math.pi - 1e-8)

        ca = np.cos(alpha_new)[:, None]
        sa = np.sin(alpha_new)[:, None]
        newp = c[None, :] * ca + u_rot * sa

        X[idx[g2]] = newp[g2]

    X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
    norms = np.linalg.norm(X, axis=1)
    bad = (~np.isfinite(norms)) | (norms < 1e-14)
    if np.any(bad):
        X[bad] = np.array([0.0, 0.0, 1.0])
        norms[bad] = 1.0

    X /= norms[:, None]
    return np.ascontiguousarray(X, dtype=np.float64)