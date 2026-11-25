"""Finding the parts in the camera images: the pegs are blue, the sockets yellow (course scene), the table light grey, the bin green. Colour segmentation into blobs, and the ground position of a
blob from the camera pose (ray against a horizontal plane)."""
import cv2
import numpy as np

# OpenCV HSV (hue 0..179). Measured on the course images: blue parts ~ hue 95-110, yellow ~ 18-32.
RANGES = {"peg": ((88, 70, 60), (125, 255, 255)), "socket": ((12, 70, 60), (40, 255, 255))}


def masks(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = {}
    for name, (lo, hi) in RANGES.items():
        m = cv2.inRange(hsv, np.array(lo), np.array(hi))
        out[name] = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    return out


def blobs(mask, min_area=60):
    """[{"c": (u, v) centroid, "area": px, "box": (x, y, w, h), "rect": ((cu, cv), (w, h), angle)}] of the connected regions, largest first."""
    n, lab, stats, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = []
    for i in range(1, n):
        if stats[i, cv2.CC_STAT_AREA] < min_area:
            continue
        pts = np.column_stack(np.nonzero(lab == i))[:, ::-1].astype(np.float32)
        out.append({"c": tuple(cen[i]), "area": int(stats[i, cv2.CC_STAT_AREA]), "box": tuple(int(v) for v in stats[i, :4]), "rect": cv2.minAreaRect(pts)})
    return sorted(out, key=lambda b: -b["area"])


def pixel_to_plane(K, T_base_cam, uv, z):
    """The base-frame point on the plane Z = z seen at pixel uv by a camera at T_base_cam (optical frame)."""
    d = np.linalg.inv(K) @ np.array([uv[0], uv[1], 1.0])
    d_base = T_base_cam[:3, :3] @ d
    o = T_base_cam[:3, 3]
    t = (z - o[2]) / d_base[2]
    return o + t * d_base
