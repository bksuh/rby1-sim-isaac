"""Which of the five shapes a held part has: every candidate CAD mesh (course blocks/<shape>_<kind>/body.stl; the pegs share one base, the sockets one body, only the pin / hole
differs) is rendered at the estimated part pose in the observing camera; its outline and crease edges are compared with the image edges (chamfer distance both ways, at the best
2-D shift, which absorbs a few mm of in-hand error). The lowest distance wins. The asymmetric shapes are tried at both yaws (the scan cannot tell a box from its 180 degree turn)."""
import os
from pathlib import Path

import cv2
import numpy as np

import kin
import parts_model as PM
import scan
import vision
import viz

SHAPES = ("round", "square", "d_flat", "keyed", "dual")
FLIPS = {"round": (0.0,), "square": (0.0,), "d_flat": (0.0, np.pi), "keyed": (0.0, np.pi), "dual": (0.0, np.pi)}
BLOCKS = Path(kin.rig.__file__).resolve().parent / "blocks"
CREASE = np.cos(np.radians(25))        # neighbouring normals further apart than this make an edge (a tessellated cylinder's facets are ~11 degrees apart)
HOLE_WEIGHT = 6.0                      # sockets: cost of an opening that does not overlap the dark pixels at all
TAU = 6.0                              # [px] chamfer distances are capped here: an edge with no partner costs TAU, whatever its distance
_MESH = {}


def mesh(shape, kind):
    """(n, 3, 3) triangles of the part in its own frame (metres)."""
    if (shape, kind) not in _MESH:
        d = (BLOCKS / f"{shape}_{kind}" / "body.stl").read_bytes()
        n = int.from_bytes(d[80:84], "little")
        _MESH[shape, kind] = np.frombuffer(d, np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]), n, 84)["v"].astype(float)
    return _MESH[shape, kind]


def box_mesh(kind):
    """(12, 3, 3) triangles of the base box every shape of `kind` shares (parts_model: the peg's plate, the socket's body)."""
    (c, size), = PM.BOXES[kind][:1]
    h = np.array(size) / 2
    v = np.array([[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    quads = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]          # -x, +x, -y, +y, -z, +z faces, outward
    return np.array([[v[a], v[b], v[c_]] for a, b, c_, d in quads for a, b, c_ in ((a, b, c_), (a, c_, d))])


def render(tris, T_part, K, T_cam, size):
    """Normal map (h, w, 3, camera frame) and mask of the mesh at T_part seen by the camera: painter's algorithm (far triangles first), back faces culled."""
    Tc = np.linalg.inv(T_cam) @ T_part
    v = tris @ Tc[:3, :3].T + Tc[:3, 3]
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
    keep = (np.einsum("ij,ij->i", n, v.mean(1)) < 0) & (v[:, :, 2].min(1) > 0.02)
    v, n = v[keep], n[keep]
    uv = v @ K.T
    uv = uv[:, :, :2] / uv[:, :, 2:3]
    nmap = np.zeros((*size, 3), np.float32)
    mask = np.zeros(size, np.uint8)
    for i in np.argsort(-v[:, :, 2].mean(1)):
        p = np.round(uv[i] * 4).astype(np.int32)                  # 2 fractional bits
        cv2.fillConvexPoly(nmap, p, tuple(float(c) for c in n[i]), cv2.LINE_8, 2)
        cv2.fillConvexPoly(mask, p, 1, cv2.LINE_8, 2)
    return nmap, mask


def model_edges(nmap, mask):
    """Outline (mask border) and creases (normal jump > 25 degrees) of a rendering."""
    h, w = mask.shape
    e = np.zeros((h, w), bool)
    for dy, dx in ((0, 1), (1, 0)):
        a, b = nmap[:h - dy, :w - dx], nmap[dy:, dx:]
        ma, mb = mask[:h - dy, :w - dx] > 0, mask[dy:, dx:] > 0
        e[:h - dy, :w - dx] |= (ma != mb) | (ma & mb & (np.einsum("ijk,ijk->ij", a, b) < CREASE))
    return e


_OPEN = {}


def opening(shape):
    """(n, 2, 3) segments of the socket's opening outline in the part frame, on its top face (z = 39 mm): the mesh cut just below the top, the outer walls left out."""
    if shape not in _OPEN:
        tris, z = mesh(shape, "socket"), 0.036
        segs = []
        for t in tris:
            d = t[:, 2] - z
            pts = [t[i] + d[i] / (d[i] - d[(i + 1) % 3]) * (t[(i + 1) % 3] - t[i]) for i in range(3) if (d[i] > 0) != (d[(i + 1) % 3] > 0)]
            if len(pts) == 2 and all(abs(p[0]) < 0.040 and abs(p[1]) < 0.031 for p in pts):
                segs.append(pts)
        segs = np.array(segs)
        segs[:, :, 2] = 0.039
        _OPEN[shape] = segs
    return _OPEN[shape]


def opening_mask(shape, T, K, T_cam, size):
    """Filled image region inside the projected opening outline."""
    segs = opening(shape)
    uv = kin.project(K, T_cam, segs.reshape(-1, 3) @ T[:3, :3].T + T[:3, 3]).reshape(-1, 2, 2)
    m = np.zeros(size, np.uint8)
    if np.isnan(uv).any():
        return m > 0
    for a, b in np.round(uv).astype(np.int32):
        cv2.line(m, tuple(a), tuple(b), 1, 1)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cv2.drawContours(m, cnts, -1, 1, -1)
    return m > 0


def shadow(rgb, T, K, T_cam, ratio=0.8):
    """Pixels of the socket's opening face (the 84 x 66 top, projected, a little eroded) clearly darker than the face's median: the inside of the opening."""
    face = np.array([[sx * 0.042, sy * 0.033, 0.039] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    uv = kin.project(K, T_cam, face @ T[:3, :3].T + T[:3, 3])
    m = np.zeros(rgb.shape[:2], np.uint8)
    if np.isnan(uv).any():
        return m > 0
    cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
    m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    return m & (v < ratio * np.median(v[m])) if m.any() else m


def image_edges(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    return cv2.Canny(g, 30, 80) > 0


def _dt(edges):
    return cv2.distanceTransform((~edges).astype(np.uint8), cv2.DIST_L2, 3)


def moved(T, T_cam, d):
    """T turned by d[:3] (rotation vector, camera axes, about the part origin) and shifted by d[3:] (metres, camera axes)."""
    Rc = T_cam[:3, :3]
    out = T.copy()
    out[:3, :3] = Rc @ kin.rodrigues(d[:3], np.linalg.norm(d[:3])) @ Rc.T @ T[:3, :3]
    out[:3, 3] = T[:3, 3] + Rc @ np.asarray(d[3:], float)
    return out


def held_region(rgb, kind, guess):
    """The colour region (filled, full-image bool) of the held part: the blob of its colour overlapping the predicted silhouette `guess` most."""
    m = vision.masks(rgb)[kind]
    n, lab = cv2.connectedComponents(m)
    near = cv2.dilate(guess.astype(np.uint8), np.ones((61, 61), np.uint8)) > 0
    best = max(range(1, n), key=lambda i: np.logical_and(lab == i, near).sum(), default=None)
    if best is None or not np.logical_and(lab == best, near).any():
        return None
    blob = (lab == best).astype(np.uint8)
    cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(blob, cnts, -1, 1, -1)                     # the dark socket hole is not "yellow": fill it
    return blob > 0


def refine(kind, region, K, T_cam, T0):
    """The part pose whose box silhouette (parts_model) overlaps the observed colour region best: the centroids matched, a coarse turn about the viewing ray, then coordinate
    descent on all six (turns about the camera axes, shifts in the camera frame). Returns (T, IoU)."""
    ys, xs = np.nonzero(region)
    pad = 50
    roi = (max(0, xs.min() - pad), max(0, ys.min() - pad))
    roi = (*roi, min(region.shape[1], xs.max() + pad) - roi[0], min(region.shape[0], ys.max() + pad) - roi[1])
    target = region[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]]
    z = (np.linalg.inv(T_cam) @ T0)[2, 3]
    sil = lambda T: scan.silhouette(kind, T, K, T_cam, region.shape, roi)
    m = sil(T0)
    d = np.zeros(6)
    if m.any():                                                # centroids together
        my, mx = np.nonzero(m)
        d[3:5] = (xs.mean() - roi[0] - mx.mean()) * z / K[0, 0], (ys.mean() - roi[1] - my.mean()) * z / K[1, 1]
    score = lambda d: scan.iou(sil(moved(T0, T_cam, d)), target)
    s = score(d)
    for rz in np.radians(np.arange(-30, 31, 5)):
        d2 = d.copy()
        d2[2] = rz
        s2 = score(d2)
        if s2 > s:
            d, s = d2, s2
    for rot, tr in ((np.radians(6), 0.006), (np.radians(3), 0.003), (np.radians(1.5), 0.0015), (np.radians(0.7), 0.0007)):
        improved = True
        while improved:
            improved = False
            for i in range(6):
                for sign in (1, -1):
                    d2 = d.copy()
                    d2[i] += sign * (rot if i < 3 else tr * (3 if i == 5 else 1))      # depth moves the silhouette little: bigger steps
                    s2 = score(d2)
                    if s2 > s + 1e-4:
                        d, s, improved = d2, s2, True
    return moved(T0, T_cam, d), s


def refine_edges(rgb, K, T_cam, kind, shape_name, T0, region, iters=4):
    """6-DoF render-and-compare: the full CAD mesh of the known shape (pin / opening included) rendered at the pose, its outline and creases against the image edges near the
    part (chamfer both ways), coordinate descent on turns about the camera axes and shifts in the camera frame. The pin / opening edges pin down the tilt a box outline cannot.
    Returns (T, cost)."""
    tris = mesh(shape_name, kind)
    size = rgb.shape[:2]
    near = cv2.dilate(region.astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    ys, xs = np.nonzero(near)
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img_e = (image_edges(rgb) & near)[y0:y1, x0:x1]
    img_dt = _dt(img_e)
    iy, ix = np.nonzero(img_e)

    def cost(T):
        nmap, mask = render(tris, T, K, T_cam, size)
        me = model_edges(nmap, mask)[y0:y1, x0:x1]
        my, mx = np.nonzero(me)
        if len(my) < 20:
            return 1e9
        m_dt = _dt(me)
        return np.minimum(img_dt[my, mx], TAU).mean() + (np.minimum(m_dt[iy, ix], TAU).mean() if len(iy) else TAU)

    d = np.zeros(6)
    best = cost(T0)
    for rot, tr in ((np.radians(4), 0.004), (np.radians(2), 0.002), (np.radians(1), 0.001), (np.radians(0.5), 0.0005))[:iters]:
        improved = True
        while improved:
            improved = False
            for i in range(6):
                for sign in (1, -1):
                    d2 = d.copy()
                    d2[i] += sign * (rot if i < 3 else tr * (3 if i == 5 else 1))
                    c = cost(moved(T0, T_cam, d2))
                    if c < best - 1e-3:
                        d, best, improved = d2, c, True
    return moved(T0, T_cam, d), best


def classify(rgb, K, T_cam, kind, T_part, search=12, name=None):
    """Best shape for the held part at (about) T_part seen in rgb: the pose refined on the colour region first (refine), then every shape's edges against the image edges inside
    the region (chamfer both ways, best shift within +-search px: a small tilt moves the 30 mm pin / the opening against the fitted box). {"shape", "yaw" (0 / pi about the part z), "score", "scores": {shape: best}, "iou", "T": refined pose}."""
    size = rgb.shape[:2]
    guess = scan.silhouette(kind, T_part, K, T_cam, size, (0, 0, size[1], size[0]))
    region = held_region(rgb, kind, guess)
    if region is None:
        return None
    T_part, fit = refine(kind, region, K, T_cam, T_part)
    hyps = []
    for s in SHAPES:
        for flip in FLIPS[s]:
            R = np.eye(4)
            R[:2, :2] = [[np.cos(flip), -np.sin(flip)], [np.sin(flip), np.cos(flip)]]
            nmap, mask = render(mesh(s, kind), T_part @ R, K, T_cam, size)
            hole = opening_mask(s, T_part @ R, K, T_cam, size) if kind == "socket" else None
            hyps.append((s, flip, model_edges(nmap, mask), hole, T_part @ R))
    near = cv2.dilate(region.astype(np.uint8), np.ones((7, 7), np.uint8)) > 0
    # the base box's own edges are the same for every shape (and fitted already): leave them out on both sides, compare the pin / opening edges only
    base = cv2.dilate(model_edges(*render(box_mesh(kind), T_part, K, T_cam, size)).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    hyps = [(s_, f_, me & ~base, hole, T_) for s_, f_, me, hole, T_ in hyps]
    img_e = image_edges(rgb) & near & ~base
    ys, xs = np.nonzero(near)
    y0, y1, x0, x1 = max(0, ys.min() - search), min(size[0], ys.max() + 1 + search), max(0, xs.min() - search), min(size[1], xs.max() + 1 + search)
    img_dt = _dt(img_e[y0:y1, x0:x1])
    iy, ix = np.nonzero(img_e[y0:y1, x0:x1])
    hh, ww = y1 - y0, x1 - x0
    # sockets: the opening's inside is darker than the face around it: those pixels against each shape's projected opening (IoU), next to the edges
    dark = shadow(rgb, T_part, K, T_cam)[y0:y1, x0:x1] if kind == "socket" else None
    results = []
    for s, flip, me, hole, T in hyps:
        my, mx = np.nonzero(me[y0:y1, x0:x1])
        if len(my) < 20:
            continue
        m_dt = _dt(me[y0:y1, x0:x1])
        hole = None if hole is None else hole[y0:y1, x0:x1]

        def cost(du, dv):
            fy, fx = np.clip(my + dv, 0, hh - 1), np.clip(mx + du, 0, ww - 1)
            by, bx = np.clip(iy - dv, 0, hh - 1), np.clip(ix - du, 0, ww - 1)
            c = np.minimum(img_dt[fy, fx], TAU).mean() + (np.minimum(m_dt[by, bx], TAU).mean() if len(iy) else TAU)
            if hole is not None:
                c += HOLE_WEIGHT * (1 - scan.iou(np.roll(hole, (dv, du), axis=(0, 1)), dark))
            return c

        c, du, dv = min((cost(du, dv), du, dv) for du in range(-search, search + 1, 2) for dv in range(-search, search + 1, 2))
        c, du, dv = min((cost(du + a, dv + b), du + a, dv + b) for a in (-1, 0, 1) for b in (-1, 0, 1))
        results.append((c, s, flip, du, dv, me, T))
    if not results:
        return None
    results.sort(key=lambda r: r[0])
    c, s, flip, du, dv, me, T = results[0]
    scores = {}
    for r in results:
        scores.setdefault(r[1], round(float(r[0]), 3))
    z = (np.linalg.inv(T_cam) @ T)[2, 3]
    T_ref = T.copy()
    T_ref[:3, 3] += T_cam[:3, :3] @ np.array([du * z / K[0, 0], dv * z / K[1, 1], 0.0])
    edge_cost = float("nan")
    if not os.path.exists("/tmp/rt758_dev/NO_EDGE_REFINE"):                       # dev switch for comparisons
        T_ref, edge_cost = refine_edges(rgb, K, T_cam, kind, s, T_ref, region)      # the shape is known now: its full mesh fixes the tilt
    out = {"shape": s, "yaw": flip, "score": float(c), "scores": scores, "shift": (du, dv), "iou": fit, "T": T_ref, "edge_cost": float(edge_cost)}
    if kind == "socket":                       # no shadow where the opening should be: we are looking at the back (picked upside down), the shape is unknown
        expected = opening_mask(s, T, K, T_cam, size).sum()
        out["opening_seen"] = float(shadow(rgb, T_part, K, T_cam).sum() / max(1, expected))
        if out["opening_seen"] < 0.5:              # back face seen: ~0.4; real openings 0.9-1.0
            out["shape"] = None
    if viz.LIVE:
        viz.show(name or f"shape_{kind}", picture(rgb, img_e, results, (y0, y1, x0, x1)), f"{kind}: pose fit IoU {fit:.2f}; image edges (white), best {s} (green), "
                 "runner-up (red); " + " ".join(f"{k} {v:.2f}" for k, v in scores.items()))
    return out


def picture(rgb, img_e, results, box):
    """The matching picture: the image dimmed, its edges white, the best candidate's edges green and the runner-up shape's red (each at its best shift), scores listed."""
    y0, y1, x0, x1 = box
    img = (rgb[y0:y1, x0:x1] * 0.45).astype(np.uint8)
    img[img_e[y0:y1, x0:x1]] = 255
    second = next((r for r in results[1:] if r[1] != results[0][1]), None)
    for r, col in ((second, (255, 60, 60)), (results[0], (60, 255, 60))):
        if r is None:
            continue
        _, s, flip, du, dv, me, _ = r
        my, mx = np.nonzero(me[y0:y1, x0:x1])
        ok = (my + dv >= 0) & (my + dv < y1 - y0) & (mx + du >= 0) & (mx + du < x1 - x0)
        img[my[ok] + dv, mx[ok] + du] = col
    scale = max(1, int(360 / max(1, y1 - y0)))
    img = cv2.resize(img, None, fx=scale, fy=scale, interpolation=cv2.INTER_NEAREST)
    seen = []
    for r in results:
        if r[1] in seen:
            continue
        seen.append(r[1])
        cv2.putText(img, f"{r[1]:7s} {r[0]:.2f}" + (f" yaw {np.degrees(r[2]):.0f}" if r[2] else ""), (6, 18 + 18 * len(seen)), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (60, 255, 60) if len(seen) == 1 else (230, 230, 230), 1, cv2.LINE_AA)
    return img


if __name__ == "__main__":      # self-check on synthetic pictures: each mesh shaded (Lambertian) at a known pose, shifted 3 mm, must be recognised
    import json
    import time
    meet = json.load(open(Path(__file__).resolve().parent / "meet_pose.json"))
    K = np.array([[305.3, 0, 320], [0, 305.3, 240], [0, 0, 1]])
    import robot as RB
    q = {**RB.WORK, **meet["q"]}
    import ik
    for kind, cam, holder, depth in (("peg", "left", "right", 0.010), ("socket", "right", "left", 0.015)):
        T_cam = kin.camera_pose(cam, q)
        T_ee = ik.ee_pose(holder, q)
        tool = -T_ee[:3, 2]
        T_part = np.eye(4)                                      # back grasp: part z along the tool, part y along the closing axis (ee x)
        T_part[:3, :3] = np.column_stack([np.cross(T_ee[:3, 0], tool), T_ee[:3, 0], tool])
        T_part[:3, 3] = T_ee[:3, 3] + tool * (RB.PAD - depth)
        for s in SHAPES:
            truth = T_part.copy()
            truth[:3, 3] += T_cam[:3, :3] @ np.array([0.003, -0.002, 0])
            nmap, mask = render(mesh(s, kind), truth, K, T_cam, (480, 640))
            shade = np.clip(0.25 + 0.75 * np.abs(nmap @ np.array([0.3, -0.5, -0.81])), 0, 1)
            rgb = np.where(mask[..., None] > 0, (shade[..., None] * np.array([60, 140, 230] if kind == "peg" else [230, 190, 60])), 200).astype(np.uint8)
            if kind == "socket":                                # the opening's inside in shadow, as in the simulator
                rgb[opening_mask(s, truth, K, T_cam, (480, 640))] //= 4
            t = time.time()
            r = classify(rgb, K, T_cam, kind, T_part)
            print(f"{kind:6s} {s:7s} -> {r['shape']:7s} shift {r['shift']} {time.time() - t:.2f}s  {r['scores']}")
            assert r["shape"] == s
    print("ok")
