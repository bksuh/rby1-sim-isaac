"""Held-part pose from its mating face seen by a wrist camera, by geometry: the face is a rectangle of known size (socket opening face 84 x 66, peg plate face 72 x 54), like a
marker. SAM 3 gives the part's mask; around each edge of the face as projected from the believed pose, image edge points are collected and a line fitted; neighbouring lines
meet at the corners (sub-pixel); planar PnP (IPPE) gives the pose, the solution nearer the belief kept; twice. No training.
  PYTHONPATH=<course sim> /isaac-sim/python.sh final/face_pnp.py [folder] [n]     (accuracy on lookgen samples against their true poses)"""
import glob
import os
import sys

import cv2
import numpy as np

FACE = {"socket": (0.042, 0.033, 0.039), "peg": (0.036, 0.027, 0.021)}      # half sizes and the face's height in the part frame
BAND = 15                                                                  # [px] search band around a predicted edge


def face_corners(kind):
    a, b, z = FACE[kind]
    return np.array([[-a, -b, z], [a, -b, z], [a, b, z], [-a, b, z]], float)


def project(K, T_cam_part, P):
    p = P @ T_cam_part[:3, :3].T + T_cam_part[:3, 3]
    uv = p @ K.T
    return uv[:, :2] / uv[:, 2:3]


def fit_line(pts):
    """Total least squares line through pts (n, 2): (point, unit direction); one pass of outlier removal."""
    c = pts.mean(0)
    d = np.linalg.svd(pts - c)[2][0]
    nrm = np.array([-d[1], d[0]])
    r = np.abs((pts - c) @ nrm)
    keep = r < max(1.5, 2.5 * np.median(r))
    if keep.sum() >= 8:
        pts = pts[keep]
        c = pts.mean(0)
        d = np.linalg.svd(pts - c)[2][0]
    return c, d


def intersect(l1, l2):
    (p, d), (q, e) = l1, l2
    A = np.array([d, -e]).T
    if abs(np.linalg.det(A)) < 1e-6:
        return None
    t = np.linalg.solve(A, q - p)
    return p + t[0] * d


def part_mask(rgb, kind, guess_uv):
    """SAM 3 mask of the held part: the instance of its colour that covers the predicted face best."""
    import sam_client
    poly = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(poly, np.round(guess_uv).astype(np.int32), 1)
    best = None
    for inst in sam_client.parts(rgb):
        if inst["kind"] != kind:
            continue
        ov = (inst["mask"] & (poly > 0)).sum()
        if best is None or ov > best[0]:
            best = (ov, inst["mask"])
    return None if best is None or best[0] == 0 else best[1]


def pose(rgb, K, kind, T_cam_part0, mask=None, bands=(35, 12, 6), debug=None):
    """Refined T_cam_part (4x4) of the held part from the believed one, or None."""
    gray = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY), (3, 3), 0)
    edges = cv2.Canny(gray, 20, 60) > 0
    obj = face_corners(kind)
    T = T_cam_part0.copy()
    if mask is None:
        mask = part_mask(rgb, kind, project(K, T, obj))
    if mask is None:
        return None
    near = cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    ys, xs = np.nonzero(edges & near)
    cnts, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    outline = np.vstack([c.reshape(-1, 2) for c in cnts]).astype(float)      # the mask's own border: the face's outer edges lie on it
    E = np.vstack([np.column_stack([xs, ys]).astype(float), outline])
    for band in bands:
        uv = project(K, T, obj)
        lines = []
        for i in range(4):
            a, b = uv[i], uv[(i + 1) % 4]
            d = (b - a) / np.linalg.norm(b - a)
            n = np.array([-d[1], d[0]])
            s = (E - a) @ d
            r = (E - a) @ n
            L = np.linalg.norm(b - a)
            sel = (np.abs(r) < band) & (s > 0.1 * L) & (s < 0.9 * L)       # the middle of the edge: the corners are where fingers / other faces crowd
            if sel.sum() < 10:
                return None
            # the strongest straight run inside the band: the edge points closest to the predicted line on each slice dominate; a robust fit does the rest
            lines.append(fit_line(E[sel]))
        img = []
        for i in range(4):
            p = intersect(lines[i - 1], lines[i])
            if p is None:
                return None
            img.append(p)
        img = np.array(img)
        ok, rvecs, tvecs, _ = cv2.solvePnPGeneric(obj.astype(np.float32), img.astype(np.float32), K.astype(np.float64), None, flags=cv2.SOLVEPNP_IPPE)
        if not ok:
            return None
        best = None
        for rv, tv in zip(rvecs, tvecs):
            R = cv2.Rodrigues(rv)[0]
            ang = np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1))
            if best is None or ang < best[0]:
                best = (ang, R, tv.ravel())
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = best[1], best[2]
        # the solved face pose: express the part origin (the face sits at z = FACE[2] above it: already in obj)
    if debug is not None:
        debug.update(lines=lines, corners=img, mask=mask)
    return T


if __name__ == "__main__":
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import hand_net
    folder = sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_dev/handdata"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 200
    rows, fails = [], 0
    files = sorted(glob.glob(os.path.join(folder, "look_*.npz")))
    for i, f in enumerate(files):
        if i % 10 not in (0, 1) or len(rows) + fails >= n:          # pegs and sockets alternate
            continue
        d = np.load(f)
        kind = str(d["kind"])
        Ci = np.linalg.inv(d["T_cam"])
        T0 = Ci @ d["T_nom"]
        T = pose(d["rgb"], d["K"], kind, T0)
        if T is None:
            fails += 1
            continue
        T_world = d["T_cam"] @ T
        dp_true, z_true = hand_net.labels(d["T_cam"], d["T_part"], d["T_nom"])
        dp_est, _ = hand_net.labels(d["T_cam"], T_world, d["T_nom"])
        rows.append((dp_est, Ci[:3, :3] @ T_world[:3, 2], dp_true, z_true, kind))
    for k in ("peg", "socket", None):
        sub = [r for r in rows if k is None or r[4] == k]
        side, along, ang = hand_net.errors(*(np.array([r[j] for r in sub]) for j in range(4)))
        print(f"face PnP {k or 'all':6s} on {len(sub)} (failed {fails if k is None else '-'}): sideways {np.median(side):.2f} mm (p90 {np.percentile(side, 90):.2f}), "
              f"along {np.median(along):.2f} mm (p90 {np.percentile(along, 90):.2f}), axis {np.median(ang):.2f} deg (p90 {np.percentile(ang, 90):.2f})")
