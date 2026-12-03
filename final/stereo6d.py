"""6D pose of a part from a stereo depth map and its CAD mesh: the part's pixels (SAM mask) become base-frame points, every symmetric hypothesis of the head scan's
pose (keyed / d_flat / dual: the 180 degree turn about the mating axis; a socket: also end for end) is refined by point-to-plane ICP (scene points onto the mesh), and
the one that explains the points best and does not put material where the camera sees through wins.
  python final/stereo6d.py            (self-check on synthetic depth: noise as a 12 cm / 1280 px head pair through FoundationStereo)"""
import numpy as np
from scipy.spatial import cKDTree

import shape

FREE_TOL = 0.004          # [m] measured depth this far behind the model surface = the camera sees through where the model has material
FREE_WEIGHT = 0.01        # [m] cost of a model whose every pixel is seen through
SURE_GAP = 0.00015        # [m] the runner-up must cost this much more for a sure decision
_MODEL = {}


def depth_from_disparity(disp, fx, baseline):
    """Metric depth (NaN where no match) of a rectified pair's left-eye disparity map."""
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(disp > 0.5, fx * baseline / disp, np.nan)


def cloud(depth, K, T_cam, mask):
    """(n, 3) base-frame points of the masked pixels with a depth."""
    v, u = np.nonzero(mask & np.isfinite(depth))
    z = depth[v, u]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1)
    return p @ T_cam[:3, :3].T + T_cam[:3, 3]


def render_depth(tris, T_part, K, T_cam, size):
    """Depth map (inf off the part) of the mesh at T_part in the camera: per pixel the nearest front face, exact planar depth."""
    Tc = np.linalg.inv(T_cam) @ T_part
    v = tris @ Tc[:3, :3].T + Tc[:3, 3]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = (np.einsum("ij,ij->i", n, v.mean(1)) < 0) & (v[:, :, 2].min(1) > 0.02)
    v, n = v[keep], n[keep]
    d = np.einsum("ij,ij->i", n, v[:, 0])
    uv = v @ K.T
    uv = uv[:, :, :2] / uv[:, :, 2:3]
    h, w = size
    depth = np.full(size, np.inf)
    lo = np.clip(np.floor(uv.min(1)).astype(int), 0, [w - 1, h - 1])
    hi = np.clip(np.ceil(uv.max(1)).astype(int), 0, [w - 1, h - 1])
    Ki = np.linalg.inv(K)
    for i in range(len(v)):
        (u0, v0), (u1, v1) = lo[i], hi[i]
        if u1 < u0 or v1 < v0:
            continue
        uu, vv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
        a, b, c = uv[i]
        e = lambda p, q: (q[0] - p[0]) * (vv - p[1]) - (q[1] - p[1]) * (uu - p[0])         # noqa: E731
        s = np.sign((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))
        inside = (s * e(a, b) >= 0) & (s * e(b, c) >= 0) & (s * e(c, a) >= 0)
        if not inside.any():
            continue
        ray = Ki[0, 0] * uu + Ki[0, 2], Ki[1, 1] * vv + Ki[1, 2]
        z = d[i] / (n[i, 0] * ray[0] + n[i, 1] * ray[1] + n[i, 2])
        patch = depth[v0:v1 + 1, u0:u1 + 1]
        np.copyto(patch, np.minimum(patch, z), where=inside & (z > 0))
    return depth


def model(shape_name, kind, n=6000):
    """(points, normals, KD-tree) sampled area-weighted on the CAD mesh, part frame."""
    if (shape_name, kind) not in _MODEL:
        tris = shape.mesh(shape_name, kind)
        nrm = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
        area = np.linalg.norm(nrm, axis=1)
        rng = np.random.default_rng(0)
        i = rng.choice(len(tris), n, p=area / area.sum())
        a, b = rng.random((2, n, 1))
        flip = a + b > 1
        a, b = np.where(flip, 1 - a, a), np.where(flip, 1 - b, b)
        pts = tris[i, 0] + a * (tris[i, 1] - tris[i, 0]) + b * (tris[i, 2] - tris[i, 0])
        nn = nrm[i] / (area[i, None] + 1e-12)
        _MODEL[shape_name, kind] = (pts, nn, cKDTree(pts))
    return _MODEL[shape_name, kind]


def icp(points, shape_name, kind, T0, iters=25, keep=0.8):
    """Point-to-plane ICP of base-frame scene points onto the mesh from T0: (T, trimmed mean |residual| [m])."""
    mp, mn, tree = model(shape_name, kind)
    T = T0.copy()
    for _ in range(iters):
        A = np.linalg.inv(T)
        p = points @ A[:3, :3].T + A[:3, 3]
        _, j = tree.query(p)
        q, nq = mp[j], mn[j]
        r = np.einsum("ij,ij->i", p - q, nq)
        inl = np.abs(r) <= np.quantile(np.abs(r), keep)
        J = np.hstack([np.cross(p[inl], nq[inl]), nq[inl]])         # d r / d (rotation, translation) of the scene points
        x = np.linalg.lstsq(J, -r[inl], rcond=None)[0]
        D = np.eye(4)
        D[:3, :3] = shape.kin.rodrigues(x[:3], np.linalg.norm(x[:3]))
        D[:3, 3] = x[3:]
        T = T @ np.linalg.inv(D)                                     # scene moved by D in the part frame = part moved by D^-1
        if np.linalg.norm(x) < 1e-6:
            break
    A = np.linalg.inv(T)
    p = points @ A[:3, :3].T + A[:3, 3]
    r, _ = tree.query(p)                                             # scored point-to-point: point-to-plane forgives scene material over a hole's rim
    return T, float(np.sort(r)[: int(len(r) * keep)].mean())


def seen_through(T, shape_name, kind, K, T_cam, depth):
    """Fraction of the model's pixels where the measured depth lies FREE_TOL behind the model surface (the model claims material the camera sees past)."""
    md = render_depth(shape.mesh(shape_name, kind), T, K, T_cam, depth.shape)
    on = np.isfinite(md) & np.isfinite(depth)
    return float((depth[on] > md[on] + FREE_TOL).mean()) if on.any() else 1.0


def hypotheses(shape_name, kind):
    """Part-frame turns the head scan cannot tell apart: [(label, H)]; the pose to try is T_scan @ H."""
    out = [("as is", np.eye(4))]
    if shape_name in ("keyed", "d_flat", "dual"):
        out.append(("turned", np.diag([-1.0, -1.0, 1.0, 1.0])))
    if kind == "socket":
        F = np.diag([1.0, -1.0, -1.0, 1.0])
        F[2, 3] = 2 * 0.0195                                          # end for end about the body centre (grasp.MID["socket"])
        out += [(lab + ", end for end", H @ F) for lab, H in list(out)]
    return out


def fit(depth, K, T_cam, mask, shape_name, kind, T0):
    """(T, label, costs {label: cost}, sure) of the best hypothesis around the head scan's T0; sure = False when a twin explains the depth about as well (the
    telling feature faces away from the camera: decide it later, e.g. with a wrist pair)."""
    pts = cloud(depth, K, T_cam, mask)
    best, costs = None, {}
    for lab, H in hypotheses(shape_name, kind):
        T, rms = icp(pts, shape_name, kind, T0 @ H)
        c = rms + FREE_WEIGHT * seen_through(T, shape_name, kind, K, T_cam, depth)
        costs[lab] = c
        if best is None or c < best[0]:
            best = (c, T, lab)
    second = sorted(costs.values())[1] if len(costs) > 1 else np.inf
    return best[1], best[2], costs, bool(second - best[0] > SURE_GAP)


def track(depth, mask, K, T_cam, shape_name, kind, T_pred, near=0.015):
    """A part whose pose is known to a centimetre (held: the hand's pose times the grasp): ICP from T_pred on the masked points within `near` of the model there
    (keeps out the fingers' and other parts' points). (T, trimmed mean residual [m], points used); (None, inf, n) with too few points."""
    pts = cloud(depth, K, T_cam, mask)
    _, _, tree = model(shape_name, kind)
    A = np.linalg.inv(T_pred)
    d, _ = tree.query(pts @ A[:3, :3].T + A[:3, 3])
    pts = pts[d < near]
    if len(pts) < 200:
        return None, np.inf, len(pts)
    T, rms = icp(pts, shape_name, kind, T_pred)
    return T, rms, len(pts)


def fit_any(depth, K, T_cam, mask, kind, T0, shapes=shape.SHAPES):
    """Shape too: fit() for every candidate CAD; (shape, T, label, sure, {shape: best cost}); sure needs both the shape and its turn to stand out."""
    res = {s_: fit(depth, K, T_cam, mask, s_, kind, T0) for s_ in shapes}
    best = {s_: min(r[2].values()) for s_, r in res.items()}
    order = sorted(best, key=best.get)
    s0 = order[0]
    T, lab, _, sure = res[s0]
    return s0, T, lab, sure and (len(order) < 2 or best[order[1]] - best[s0] > SURE_GAP), best


def _selfcheck():
    import robot as RB
    from layout import TABLE
    from scipy.spatial.transform import Rotation
    rng = np.random.default_rng(1)
    K = np.array([[793.9, 0, 639.5], [0, 793.9, 479.5], [0, 0, 1]])
    T_cam = shape.kin.camera_pose("head", RB.SCAN)
    size = (960, 1280)
    bad = 0
    for trial in range(12):
        shape_name = ("keyed", "round")[trial % 2]
        kind = ("socket", "peg")[(trial // 2) % 2]
        rest = (Rotation.identity(), Rotation.from_euler("x", 180, degrees=True), Rotation.from_euler("x", 90, degrees=True))[(trial // 4) % 3]
        R = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)) * rest
        tris = shape.mesh(shape_name, kind)
        lo = (tris.reshape(-1, 3) @ R.as_matrix().T)[:, 2].min()
        T = np.eye(4)
        T[:3, :3] = R.as_matrix()
        T[:3, 3] = [rng.uniform(0.33, 0.52), rng.uniform(0.1, 0.3) * (1 if kind == "socket" else -1), TABLE - lo]
        part = render_depth(tris, T, K, T_cam, size)
        v, u = np.mgrid[:size[0], :size[1]]                      # the table plane behind the part
        ray = np.linalg.inv(K) @ np.stack([u.ravel(), v.ravel(), np.ones(u.size)])
        rb = T_cam[:3, :3] @ ray
        table = ((TABLE - T_cam[2, 3]) / rb[2]).reshape(size)
        depth = np.minimum(part, table)
        sigma = depth ** 2 * 0.3 / (793.9 * 0.12)                 # FoundationStereo ~0.3 px disparity noise
        depth = depth + rng.normal(size=size) * sigma
        mask = np.isfinite(part)
        Tn = shape.kin.rodrigues(rng.normal(size=3), np.radians(4))
        T0 = T.copy()
        T0[:3, :3] = Tn @ T[:3, :3]
        T0[:3, 3] += rng.normal(size=3) * 0.003
        wrong = dict(hypotheses(shape_name, kind))
        lab0 = list(wrong)[rng.integers(len(wrong))]
        T0 = T0 @ np.linalg.inv(wrong[lab0])                     # the scan's guess may be any symmetric twin of the truth
        Tf, lab, costs, sure = fit(depth, K, T_cam, mask, shape_name, kind, T0)
        dp = np.linalg.norm(Tf[:3, 3] - T[:3, 3]) * 1000
        da = np.degrees(np.arccos(np.clip((np.trace(Tf[:3, :3].T @ T[:3, :3]) - 1) / 2, -1, 1)))
        ok = dp < 2.0 and da < 2.0
        bad += sure and not ok                                       # a wrong pick flagged unsure is handed on, not an error
        print(f"{shape_name:6s} {kind:6s} rest {('up', 'down', 'side')[(trial // 4) % 3]:4s} {mask.sum():6d} px  {'OK ' if ok else 'BAD' if sure else 'n/s'} {dp:5.2f} mm {da:5.2f} deg  "
              f"(guess was '{lab0}')  " + ", ".join(f"{k} {c * 1000:.2f}" for k, c in sorted(costs.items(), key=lambda kv: kv[1])))
    print(f"{bad} sure-but-wrong of 12 (n/s: unsure, handed on)")
    assert bad == 0


if __name__ == "__main__":
    _selfcheck()
