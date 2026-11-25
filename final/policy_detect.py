"""Dev policy: squat, calibrate, look at the table from the scan posture, find the parts by colour, put them on the table plane, report against the true part positions."""
import numpy as np

import kin
import vision
from robot import SCAN, WORK, Robot  # noqa: F401
from rig import HOME

import layout

ROBOT = Robot()
RESULT = {}


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    obs = ROBOT.obs
    T = kin.camera_pose("head", ROBOT.q_est())
    img = obs["rgb"]["head"]
    m = vision.masks(img)
    out = []
    for kind, mask in m.items():
        for b in vision.blobs(mask):
            out.append({"kind": kind, **b, "ground": vision.pixel_to_plane(obs["K"]["head"], T, b["c"], layout.TABLE + 0.02).tolist()})
    RESULT["detections"] = out
    RESULT["image"] = img
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    from PIL import Image
    from scipy.spatial.transform import Rotation
    Image.fromarray(RESULT["image"]).save(out / "scan_head.png")
    height = {"peg": 0.051, "socket": 0.039}
    true_c = {}
    for name, p in truth["parts"].items():
        R = Rotation.from_quat([p["quat"][1], p["quat"][2], p["quat"][3], p["quat"][0]]).as_matrix()
        true_c[name] = np.array(p["pos"]) + R @ np.array([0, 0, height["peg" if name.endswith("peg") else "socket"] / 2])
    lines = [f"{len(RESULT['detections'])} blobs ({sum(d['kind'] == 'peg' for d in RESULT['detections'])} pegs, {sum(d['kind'] == 'socket' for d in RESULT['detections'])} sockets)"]
    for d in RESULT["detections"]:
        cands = {n: c for n, c in true_c.items() if n.endswith(d["kind"])}
        near = min(cands, key=lambda n: np.linalg.norm(cands[n][:2] - d["ground"][:2]))
        e = np.linalg.norm(cands[near][:2] - d["ground"][:2]) * 1000
        lines.append(f"  {d['kind']:6s} blob area {d['area']:5d} px at ground ({d['ground'][0]:.3f}, {d['ground'][1]:.3f}): nearest true {near} off by {e:5.1f} mm")
    return "\n".join(lines)
