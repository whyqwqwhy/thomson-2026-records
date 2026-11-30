import numpy as np
from scipy.spatial import SphericalVoronoi, cKDTree


def custom_perturb(coords, rng, strength=1.0):
    x = np.asarray(coords, dtype=np.float64)
    x = x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    if len(x) < 20:
        return x
    try:
        sv = SphericalVoronoi(x, radius=1.0)
    except Exception:
        return x

    sides = np.array([len(r) for r in sv.regions])
    pent = np.where(sides == 5)[0]
    hept = np.where(sides == 7)[0]
    if pent.size == 0 or hept.size == 0:
        return x

    d, _ = cKDTree(x).query(x, k=2)
    nn = float(np.median(d[:, 1])) + 1e-12

    defect_idx = np.concatenate([pent, hept])
    dc = x[defect_idx]
    prs = cKDTree(dc).query_pairs(r=1.9 * nn, output_type='ndarray')

    parent = np.arange(len(defect_idx))
    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for a, b in prs:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    roots = np.array([find(i) for i in range(len(defect_idx))])
    uniq, cnt = np.unique(roots, return_counts=True)

    big = uniq[np.argmax(cnt)]
    island_defects = defect_idx[roots == big]
    c = x[island_defects].mean(axis=0)
    c /= np.linalg.norm(c) + 1e-12

    ip = np.intersect1d(pent, island_defects)
    ih = np.intersect1d(hept, island_defects)
    if ip.size == 0 or ih.size == 0:
        return x

    dp, jj = cKDTree(x[ih]).query(x[ip], k=1)
    order = np.argsort(dp)[:2]

    disp = np.zeros_like(x)
    tree = cKDTree(x)
    for k in order:
        p, h = int(ip[k]), int(ih[jj[k]])
        axis = x[p] - x[h]
        axis -= c * (axis @ c)
        axis /= np.linalg.norm(axis) + 1e-12
        t = np.deg2rad(rng.uniform(60.0, 90.0))
        g = axis * np.cos(t) + np.cross(c, axis) * np.sin(t) + c * (c @ axis) * (1.0 - np.cos(t))
        g /= np.linalg.norm(g) + 1e-12
        amp = 0.13 * nn * strength
        mid = 0.5 * (x[p] + x[h])
        idx = np.array(tree.query_ball_point(mid, r=2.0 * nn), dtype=np.int64)
        idx = idx[(idx != p) & (idx != h)]
        if idx.size:
            dist = np.linalg.norm(x[idx] - mid, axis=1)
            w = 0.5 * (1.0 + np.cos(np.pi * np.clip(dist / (2.0 * nn), 0.0, 1.0)))
            disp[idx] += np.outer(w * amp, g)
        disp[p] += amp * g
        disp[h] -= amp * g

    x = x + disp
    x /= np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)
    return x