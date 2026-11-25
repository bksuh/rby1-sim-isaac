"""Joint zero-offset estimation from the bench's ArUco markers (Week 9/10 idea, course guide p. 2): the markers' corners are known in the base frame (rig.MARKS), a camera's pose
follows from the joints through the nominal kinematics, so with the wrong zero offsets the corners project to the wrong pixels. Collect views at several poses, then fit the 22 rotary
offsets that minimise the reprojection error of all detected corners (Levenberg-Marquardt, robust loss)."""
import cv2
import numpy as np
from scipy.optimize import least_squares

import kin

_DET = None
PRIOR_SIGMA = np.radians(2.0)      # weak: with marker views from every camera the data decide; only the parallel torso pitch joints lean on it


def detector():
    global _DET
    if _DET is None:
        p = cv2.aruco.DetectorParameters()
        p.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        _DET = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p)
    return _DET


def detect(rgb):
    """{marker id: (4, 2) corners in pixels, in the marker's own order top-left, top-right, bottom-right, bottom-left} of the bench markers (ids 0..7) seen in an RGB image."""
    corners, ids, _ = detector().detectMarkers(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY))
    if ids is None:
        return {}
    return {int(i): c.reshape(4, 2) for c, i in zip(corners, ids.flatten()) if int(i) in kin.rig.MARKS}


def residuals(b, views):
    """Pixel residuals of every detected corner for offsets b (vector aligned with kin.ROTARY): views = [(camera key, K, q reported, {id: corners})]."""
    off = dict(zip(kin.ROTARY, b))
    out = []
    for key, K, q, found in views:
        q_true = {n: v - off.get(n, 0.0) for n, v in q.items()}
        T = kin.camera_pose(key, q_true)
        for i, c in found.items():
            uv = kin.project(K, T, kin.corners(i))
            out.append((uv - c).ravel())
    out.append(np.asarray(b) / PRIOR_SIGMA)      # a weak prior towards zero: the parallel torso pitch joints only show their sum, split the rest by the prior, not at random
    return np.concatenate(out)


def estimate(views, b0=None, bound=np.radians(2.0)):
    """Offsets (dict joint -> rad) minimising the reprojection error; returns (offsets, rms pixel error before, after)."""
    b0 = np.zeros(len(kin.ROTARY)) if b0 is None else np.asarray(b0, float)
    before = residuals(np.zeros_like(b0), views)
    sol = least_squares(residuals, b0, args=(views,), bounds=(-bound, bound), loss="soft_l1", f_scale=1.5, x_scale=np.radians(0.5), method="trf")
    after = residuals(sol.x, views)
    n = len(b0)
    rms = lambda r: float(np.sqrt(np.mean(r[:-n] ** 2))) if r.size > n else float("nan")      # pixels only
    return dict(zip(kin.ROTARY, sol.x)), rms(before), rms(after)
