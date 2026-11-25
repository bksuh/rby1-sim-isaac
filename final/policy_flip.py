"""Dev policy: regrasp test. Scan, then flip (skills.flip: top grasp, handover, set down face-down at a shared spot) the first face-up peg and the first face-up socket
(FLIP_FACE=side tries parts on their side instead). The report says where the flipped parts really ended and which way they face."""
import os

import numpy as np

import kin
import sam_client
import scan
import skills
import viz
from policy_plan import publish, to_planner
from robot import SCAN, WORK, Robot

sam_client.start()
ROBOT = Robot()
import policy_plan  # noqa: E402
policy_plan.ROBOT = ROBOT                       # publish() reads the robot from there
RESULT = {"events": [], "flipped": []}
WANT = os.environ.get("FLIP_FACE", "up")


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:5.1f}s {msg}")
    viz.event(msg, ROBOT.obs["time"])


def face(p):
    z = p.T[2, 2]
    return "down" if z < -0.8 else "up" if z > 0.8 else "side"


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=20)
    rgb = ROBOT.obs["rgb"]["head"]
    parts = to_planner(scan.scan(rgb, ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()), instances=sam_client.parts(rgb)))
    log("scan: " + ", ".join(f"{p!r}/{face(p)}" for p in parts))
    publish(parts)
    yield from ROBOT.move(dict(WORK), steps=45, settle=5)
    for kind in ("peg", "socket"):
        cands = [p for p in parts if p.kind == kind and face(p) == WANT]
        if not cands:
            log(f"no {WANT} {kind}")
            continue
        p = cands[0]
        before = p.T.copy()
        ok = yield from skills.flip(ROBOT, p, parts, log)
        RESULT["flipped"].append((p, before, ok))
        publish(parts)
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    viz.cameras(obs, ROBOT.q_est())
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    import cv2
    for label, imgs in skills.SNAPS:
        cv2.imwrite(str(out / f"snap_{label}.png"), cv2.cvtColor(np.hstack([imgs["head"], imgs["left"], imgs["right"]]), cv2.COLOR_RGB2BGR))
    lines = list(RESULT["events"])
    for p, before, ok in RESULT["flipped"]:
        name = min((n for n in truth["parts"] if n.endswith(p.kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"][:2]) - p.T[:2, 3]))
        w, x, y, z = truth["parts"][name]["quat"]
        zz = 1 - 2 * (x * x + y * y)                                  # z component of the part's z axis
        pos = np.array(truth["parts"][name]["pos"])
        lines.append(f"{p.kind}: flip {'done' if ok else 'FAILED'}; nearest true part to where we think it is: {name} at {np.round(pos, 3)}, "
                     f"{np.linalg.norm(pos[:2] - p.T[:2, 3]) * 1000:.0f} mm off, its mating axis z = {zz:+.2f} ({'face-down' if zz < -0.8 else 'NOT face-down'})")
    return "\n".join(lines)
