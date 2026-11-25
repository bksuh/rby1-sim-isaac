"""Dev policy: squat, calibrate, scan posture, estimate every part's pose from the head camera (scan.py), report against the true poses."""
import time

import numpy as np

import kin
import scan
from robot import SCAN, WORK, Robot

ROBOT = Robot()
RESULT = {}


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    T = kin.camera_pose("head", ROBOT.q_est())
    t0 = time.time()
    RESULT["parts"] = scan.scan(ROBOT.obs["rgb"]["head"], ROBOT.obs["K"]["head"], T)
    RESULT["img"], RESULT["K"], RESULT["T"] = ROBOT.obs["rgb"]["head"].copy(), ROBOT.obs["K"]["head"], T
    RESULT["seconds"] = time.time() - t0
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def _true_face(R):
    z = R[:, 2]
    if z[2] > 0.8:
        return "up"
    if z[2] < -0.8:
        return "down"
    # which part axis points up decides the side face, as in parts_model.FACES (side+x: part +x down ... compare by matching the table normal)
    import parts_model as PM
    up = np.array([0, 0, 1.0])
    return max((f for f in PM.FACES if f.startswith("side")), key=lambda f: (np.linalg.inv(PM.FACES[f]) @ up) @ (R.T @ up))


def report(truth, out):
    from scipy.spatial.transform import Rotation
    import cv2
    vis = RESULT["img"].copy()
    for d in RESULT["parts"]:                                   # the fitted silhouettes drawn over the head image: green outline, the part axis as a red line
        sil = scan._full_silhouette(d["kind"], d["T"], RESULT["K"], RESULT["T"], vis.shape[:2]).astype(np.uint8)
        cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, cnts, -1, (0, 255, 0), 2)
        o = d["T"][:3, 3]
        a, b = kin.project(RESULT["K"], RESULT["T"], np.array([o, o + d["T"][:3, 2] * 0.06]))
        cv2.arrowedLine(vis, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 0, 0), 2, tipLength=0.3)
    cv2.imwrite(str(out / "scan_fit.png"), cv2.cvtColor(vis, cv2.COLOR_RGB2BGR))
    lines = [f"scan took {RESULT['seconds']:.2f} s, {len(RESULT['parts'])} blobs fitted (overlay: {out / 'scan_fit.png'})"]
    for d in RESULT["parts"]:
        best, bd = None, 1e9
        for name, p in truth["parts"].items():
            if not name.endswith(d["kind"]):
                continue
            dist = np.linalg.norm(np.array(p["pos"][:2]) - d["T"][:2, 3])
            if dist < bd:
                best, bd = name, dist
        p = truth["parts"][best]
        R = Rotation.from_quat([p["quat"][1], p["quat"][2], p["quat"][3], p["quat"][0]]).as_matrix()
        tf = _true_face(R)
        dz = abs(p["pos"][2] - d["T"][2, 3]) * 1000
        zdot = float(R[:, 2] @ d["T"][:3, 2])
        lines.append(f"  {d['kind']:6s} IoU {d['score']:.2f} opening {str(d.get('opening')):6s} true face {tf:7s} axis agrees {zdot:+.2f}  origin off by {bd * 1000:5.1f} mm in xy, {dz:4.1f} mm in z  -> {best}")
    return "\n".join(lines)
