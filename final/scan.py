"""Pose of every part from one head-camera image: colour blobs (vision.py), then for each blob the resting face, position and yaw whose projected box silhouette (parts_model.py) overlaps the
blob best (IoU), searched coarse to fine around a start from the blob's outline put on the plane of the part's top."""
import os

import cv2
import numpy as np

import kin
import part_net
import parts_model as PM
import vision
import viz

TABLE = PM.TABLE


def part_net_model():
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "part_net.pt")


def silhouette(kind, T_part, K, T_cam, shape, roi):
    """Filled silhouette (uint8 mask of the ROI size) of the part's boxes seen by the camera."""
    x0, y0, w, h = roi
    m = np.zeros((h, w), np.uint8)
    for c in PM.corners(kind):
        uv = kin.project(K, T_cam, (T_part[:3, :3] @ c.T).T + T_part[:3, 3])
        if np.isnan(uv).any():
            return m
        hull = cv2.convexHull((uv - (x0, y0)).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 1)
    return m


def iou(a, b):
    inter = np.logical_and(a, b).sum()
    return inter / max(1, np.logical_or(a, b).sum())


def fit_blob(kind, blob_mask, K, T_cam, faces=None, axis=None):
    """Best (score, face, x, y, yaw, T) for one blob (a full-image boolean mask). `axis` (unit, base frame: the mating axis part_net predicts) keeps only the faces that agree
    (up / down / a side) and, among the fits, prefers the one whose axis points the same way."""
    if axis is not None and faces is None:
        faces = ["up"] if axis[2] > 0.7 else ["down"] if axis[2] < -0.7 else [f for f in PM.FACES if f.startswith("side")]
    ys, xs = np.nonzero(blob_mask)
    pad = 40
    roi = (max(0, xs.min() - pad), max(0, ys.min() - pad), 0, 0)
    roi = (roi[0], roi[1], min(blob_mask.shape[1], xs.max() + pad) - roi[0], min(blob_mask.shape[0], ys.max() + pad) - roi[1])
    target = blob_mask[roi[1]:roi[1] + roi[3], roi[0]:roi[0] + roi[2]].astype(np.uint8)
    contour = np.column_stack([xs, ys]).astype(np.float32)
    hull = cv2.convexHull(contour).reshape(-1, 2)
    best = None
    for face in faces or PM.FACES:
        h = PM.top_height(kind, face)
        ground = np.array([vision.pixel_to_plane(K, T_cam, p, TABLE + h) for p in hull])     # the outline put on the plane of the top (the camera looks down)
        (cx, cy), (w, l), ang = cv2.minAreaRect(ground[:, :2].astype(np.float32))
        yaw0 = np.radians(ang)
        cands = []
        for q in range(4):                                    # the box looks the same every 180 deg; the peg's pin breaks it for the side faces: try all four
            yaw = yaw0 + q * np.pi / 2
            cands.append((cx, cy, yaw))
        for cx_, cy_, yaw in cands:
            x, y = cx_, cy_
            # the rect centre is the centre of the footprint; the origin of the part sits at the footprint centre for every face but the peg's sides (the pin): close enough to start
            p = (x, y, yaw)
            s = iou(silhouette(kind, PM.pose(kind, face, *p), K, T_cam, blob_mask.shape, roi), target)
            for step_xy, step_yaw in ((0.008, np.radians(6)), (0.004, np.radians(3)), (0.002, np.radians(1.5)), (0.001, np.radians(0.7))):
                improved = True
                while improved:
                    improved = False
                    for d in ((step_xy, 0, 0), (-step_xy, 0, 0), (0, step_xy, 0), (0, -step_xy, 0), (0, 0, step_yaw), (0, 0, -step_yaw)):
                        q_ = (p[0] + d[0], p[1] + d[1], p[2] + d[2])
                        s_ = iou(silhouette(kind, PM.pose(kind, face, *q_), K, T_cam, blob_mask.shape, roi), target)
                        if s_ > s + 1e-4:
                            p, s, improved = q_, s_, True
            T = PM.pose(kind, face, *p)
            rank = s + (0.5 * float(T[:3, 2] @ axis) if axis is not None else 0.0)
            if best is None or rank > best[0]:
                best = (rank, (s, face, p[0], p[1], p[2], T))
    return best[1]


def _full_silhouette(kind, T, K, T_cam, shape):
    return silhouette(kind, T, K, T_cam, shape, (0, 0, shape[1], shape[0])).astype(bool)


def twin(kind, T):
    """The other pose with the same silhouette: a socket is a box, so opening up / down (and the two directions of a side) look alike from outside. Flip about the
    part's x axis through the box centre."""
    b = np.array([0, 0, PM.BOXES[kind][0][0][2]])
    Cw = T[:3, :3] @ b + T[:3, 3]
    T2 = np.eye(4)
    T2[:3, :3] = T[:3, :3] @ np.diag([1.0, -1.0, -1.0])
    T2[:3, 3] = Cw - T2[:3, :3] @ b
    return T2


def opening_darkness(rgb, T, K, T_cam):
    """How much of the socket's opening face (84 x 66 top, projected) is clearly darker than the face's median (> ~0.06: the hole is seen; returned as 1 - that fraction so
    that, as before, small = hole seen), None when that face is turned away from the camera or hardly visible."""
    h = PM.BOXES["socket"][0][1][2]
    n = T[:3, 2]
    c = T[:3, :3] @ np.array([0, 0, h]) + T[:3, 3]
    if np.dot(T_cam[:3, 3] - c, n) <= 0:
        return None
    pts = np.array([[a * 0.042, b * 0.033, h] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    uv = kin.project(K, T_cam, (T[:3, :3] @ pts.T).T + T[:3, 3])
    m = np.zeros(rgb.shape[:2], np.uint8)
    cv2.fillConvexPoly(m, np.round(uv).astype(np.int32), 1)
    m = cv2.erode(m, np.ones((3, 3), np.uint8)) > 0
    if m.sum() < 40:
        return None
    v = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)[:, :, 2]
    return 1.0 - float((v[m] < 0.8 * np.median(v[m])).mean())


def split(blob, rgb, min_area=300):
    """Touching parts make one blob: cut it at its necks (the distance transform's separate peaks seed a watershed). Returns boolean masks."""
    m = blob.astype(np.uint8)
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    peaks = (dist > 0.55 * dist.max()).astype(np.uint8)
    n, markers = cv2.connectedComponents(peaks)          # labels 1..n-1 at the peaks, 0 elsewhere
    if n <= 2:
        return [blob]
    markers = markers.astype(np.int32)
    markers[m == 0] = n                                     # outside the blob: its own label, so the flood stays inside
    ws = cv2.watershed(np.ascontiguousarray(rgb[:, :, ::-1]), markers)      # 0 inside the blob = to be flooded from the peaks
    pieces = [np.logical_and(ws == k, blob) for k in range(1, n)]
    return [p for p in pieces if p.sum() >= min_area] or [blob]


def scan(rgb, K, T_cam, single_area=None, instances=None):
    """[{"kind", "face", "T", "score", "area", "opening": "seen" / "hidden" / None}] of the parts seen. `instances` (sam_client.parts: one mask per part) are fitted one by
    one; without them the colour blobs are used, a blob much larger than one part (parts touching) explained part by part: fit one, take its silhouette away, fit the rest."""
    out = []
    pieces = [(d["kind"], [d["mask"]], 1) for d in instances] if instances is not None else []
    preds = [None] * len(pieces)
    if instances is not None and os.path.exists(part_net_model()):           # part_net on each instance: which part, which way its mating axis points
        import sam_client
        preds = sam_client.classify([part_net.crop(rgb, d["mask"]) for d in instances])
    if instances is None:
        for kind, mask in vision.masks(rgb).items():
            n, lab, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
            pieces += [(kind, split(lab == i, rgb), 2) for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= 300]
    for (kind, splits, tries), pred in zip(pieces, preds):
            axis = None if pred is None else T_cam[:3, :3] @ np.array(pred["axis"])
            for rest in splits:
              for _ in range(tries):                             # what a piece does not explain is fitted again
                  if rest.sum() < 300:
                      break
                  sc, face, x, y, yaw, T = fit_blob(kind, rest, K, T_cam, axis=axis)
                  sil = _full_silhouette(kind, T, K, T_cam, rest.shape)
                  inside = np.logical_and(sil, rest).sum() / max(1, sil.sum())
                  if inside < 0.6:
                      break
                  d = {"kind": kind, "face": face, "T": T, "score": float(sc), "area": int(rest.sum()), "opening": None}
                  if pred is not None:
                      c = int(np.argmax(pred["probs"]))
                      d["probs"] = pred["probs"]
                      if part_net.CLASSES[c].endswith(kind) and pred["probs"][c] > 0.7:     # the mating face is seen: the shape is known already
                          d["shape"] = part_net.CLASSES[c].rsplit("_", 1)[0]
                      if kind == "socket" and T[:3, 2] @ axis < 0:
                          d["T"] = twin(kind, T)
                  elif kind == "socket":                             # which way the opening looks: the dark hole is seen on a face turned to the camera, or not
                      for cand in (T, twin(kind, T)):
                          dk = opening_darkness(rgb, cand, K, T_cam)
                          if dk is not None and dk < 0.94:
                              d["T"], d["opening"] = cand, "seen"
                              break
                      else:
                          visible = [cand for cand in (T, twin(kind, T)) if opening_darkness(rgb, cand, K, T_cam) is not None]
                          if visible:                              # a face towards the camera without a hole: the opening is on the other side
                              d["T"], d["opening"] = twin(kind, visible[0]), "hidden"
                  out.append(d)
                  rest = np.logical_and(rest, ~cv2.dilate(sil.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool))
    if viz.LIVE:
        viz.show("scan", draw(rgb, K, T_cam, out), "head camera: colour masks (tint), fitted part boxes, mating axis (red), face + opening")
    return out


def draw(rgb, K, T_cam, found):
    """The scan picture: the colour masks tinted, every fitted silhouette outlined, the face and opening written next to it."""
    img = rgb.copy()
    for kind, mask in vision.masks(rgb).items():
        img[mask > 0] = (0.5 * img[mask > 0] + 0.5 * np.array(viz.COLORS[kind])).astype(np.uint8)
    for d in found:
        sil = _full_silhouette(d["kind"], d["T"], K, T_cam, img.shape[:2]).astype(np.uint8)
        cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0), 2)
        viz.draw_part(img, d["kind"], d["T"], K, T_cam, color=(0, 90, 0), label=f"{d['face']} {d['opening'] or ''} {d['score']:.2f}")
    return img
