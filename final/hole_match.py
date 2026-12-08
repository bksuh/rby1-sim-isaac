"""A socket's opening found in colour pictures of its top face: the opening outline cut from the mesh (shape.opening) projected at the socket's pose,
matched to the image edges (one-way chamfer, model points to the nearest edge), over the shape, the half turn (key side) and a small shift / turn in
the top plane. Several views are scored together (their mean chamfer summed). No simulator state is read here."""
import cv2
import numpy as np

import kin
import shape as shape_mod

_PTS = {}
TOP_Z = {"socket": 0.039, "socket_top": 0.039, "peg": 0.051}                                 # the plane the outline lies in, part frame: the socket's top face / the pin's end (pin up)


def pin_outline(sh, z=0.036):
    """(n, 2, 3) segments of a peg's pin cross-section (the mesh cut half way up the pin, the plate left out), lifted to the pin's end."""
    tris = shape_mod.mesh(sh, "peg")
    segs = []
    for t in tris:
        d = t[:, 2] - z
        pts = [t[i] + d[i] / (d[i] - d[(i + 1) % 3]) * (t[(i + 1) % 3] - t[i]) for i in range(3) if (d[i] > 0) != (d[(i + 1) % 3] > 0)]
        if len(pts) == 2 and all(abs(p[0]) < 0.033 and abs(p[1]) < 0.025 for p in pts):
            segs.append(pts)
    segs = np.array(segs)
    if len(segs):
        segs[:, :, 2] = TOP_Z["peg"]
    return segs


def outline_points(sh, step=0.001, kind="socket"):
    """(n, 2) points every `step` along the opening outline of socket shape `sh` (kind "socket") or the pin's cross-section (kind "peg"), in the part
    frame's plane TOP_Z[kind]."""
    if (sh, kind) not in _PTS:
        pts = []
        if kind == "socket_top":                                       # the top face's 84 x 66 outline too (known size): it pins the centre where the opening alone is weak
            hx, hy = 0.042, 0.033
            for a, b in (((-hx, -hy), (hx, -hy)), ((hx, -hy), (hx, hy)), ((hx, hy), (-hx, hy)), ((-hx, hy), (-hx, -hy))):
                a, b = np.array(a), np.array(b)
                k = max(1, int(np.linalg.norm(b - a) / step))
                pts.append(a + (b - a) * np.linspace(0.0, 1.0, k, endpoint=False)[:, None])
        for a, b in (shape_mod.opening(sh) if kind in ("socket", "socket_top") else pin_outline(sh)):
            k = max(1, int(np.linalg.norm(b - a) / step))
            pts.append(a[:2] + (b[:2] - a[:2]) * np.linspace(0.0, 1.0, k, endpoint=False)[:, None])
        _PTS[(sh, kind)] = np.vstack(pts) if pts else np.zeros((0, 2))
    return _PTS[(sh, kind)]


def edge_maps(views, cap=6.0):
    """[(capped distance-to-edge map, K, T_cam)] for views [(rgb, K, T_cam)]."""
    return [(np.minimum(shape_mod._dt(shape_mod.image_edges(rgb)), cap), np.asarray(K, float), np.asarray(T_cam, float)) for rgb, K, T_cam in views]


def _score(maps, T_s, P2, cap, z=0.039):
    """Mean chamfer (px) of the top-plane points P2 (m, n, 2) [socket frame] summed over the views: (m,)."""
    m, n = P2.shape[:2]
    P = np.concatenate([P2.reshape(-1, 2), np.full((m * n, 1), z)], axis=1) @ T_s[:3, :3].T + T_s[:3, 3]
    tot = np.zeros(m)
    for dt, K, T_cam in maps:
        uv = kin.project(K, T_cam, P)
        h, w = dt.shape
        ok = np.isfinite(uv).all(axis=1)
        u = np.clip(np.nan_to_num(uv[:, 0]).round().astype(int), 0, w - 1)
        v = np.clip(np.nan_to_num(uv[:, 1]).round().astype(int), 0, h - 1)
        inside = ok & (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
        d = np.where(inside, dt[v, u], cap)
        tot += d.reshape(m, n).mean(axis=1)
    return tot


def match(views, T_s, shapes=None, flips=(0.0, np.pi), shift=0.004, shift_step=0.001, rots_deg=(-4, -2, 0, 2, 4), cap=6.0, maps=None, kind="socket"):
    """Best opening for a socket near pose T_s (4x4, base frame, z up) seen in views [(rgb, K, T_cam)].
    {"best": (shape, flip, dx, dy, rot, score), "by": {(shape, flip): (score, dx, dy, rot)}, "T": T_s moved / turned by the best one (the half turn included)}.
    A lower score is better (px)."""
    maps = maps if maps is not None else edge_maps(views, cap)
    shapes = tuple(shapes or shape_mod.SHAPES)
    g = np.arange(-shift, shift + 1e-9, shift_step)
    S = np.array([(dx, dy) for dx in g for dy in g])
    by = {}
    for sh in shapes:
        P0 = outline_points(sh, kind=kind)
        if not len(P0):
            continue
        for fl in flips:
            best = None
            for r in rots_deg:
                a = fl + np.radians(r)
                Rz = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                P2 = (P0 @ Rz.T)[None, :, :] + S[:, None, :]
                sc = _score(maps, T_s, P2, cap, TOP_Z[kind])
                i = int(np.argmin(sc))
                if best is None or sc[i] < best[0]:
                    best = (float(sc[i]), float(S[i, 0]), float(S[i, 1]), float(np.radians(r)))
            by[(sh, fl)] = best
    k = min(by, key=lambda k_: by[k_][0])
    sc, dx, dy, r = by[k]
    T = T_s.copy()
    M = np.eye(4)
    a = k[1] + r
    M[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    M[:2, 3] = [dx, dy]
    T = T_s @ M
    return {"best": (k[0], k[1], dx, dy, r, sc), "by": by, "T": T}
