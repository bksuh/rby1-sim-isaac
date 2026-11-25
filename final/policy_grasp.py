"""Dev policy: squat, calibrate, scan, then pick a face-down peg from the back with the right arm (pre-grasp above, open, descend, close, lift) and report how it went."""
import numpy as np

import grasp
import kin
import scan
from robot import SCAN, WORK, Robot

ROBOT = Robot()
RESULT = {"events": []}


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:.1f}s {msg}")


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    parts = scan.scan(ROBOT.obs["rgb"]["head"], ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()))
    cands = sorted([p for p in parts if p["kind"] == "peg" and p["face"] == "down"], key=lambda p: p["T"][0, 3])
    log(f"scan: {len(parts)} parts, face-down pegs: {len(cands)}")
    yield from ROBOT.move(dict(WORK), steps=45, settle=10)          # arms back over the table
    for part in cands:
        for T_pre, T_grasp in zip(grasp.back_grasp("peg", part["T"], standoff=0.08), grasp.back_grasp("peg", part["T"])):
            yield from ROBOT.grip("right", 0.045, steps=10)
            ok = yield from ROBOT.reach("right", T_pre, settle=15)
            if not ok:
                log("pre-grasp: no IK solution for this closing direction")
                continue
            RESULT["target"] = part["T"].copy()
            log(f"pre-grasp over the peg at ({part['T'][0, 3]:.3f}, {part['T'][1, 3]:.3f})")
            ok = yield from ROBOT.reach("right", T_grasp, steps=40, settle=20)
            if not ok:
                log("grasp pose: no IK solution")
                continue
            log("at the grasp pose: closing")
            yield from ROBOT.grip("right", 0.0, steps=30)
            T_lift = T_grasp.copy()
            T_lift[2, 3] += 0.12
            yield from ROBOT.reach("right", T_lift, steps=45, settle=20)
            q = ROBOT.obs["q"]
            RESULT["fingers"] = (q["gripper_finger_r1"], q["gripper_finger_r2"])
            log(f"lifted; fingers at {q['gripper_finger_r1'] * 1000:.1f} / {q['gripper_finger_r2'] * 1000:.1f} mm")
            RESULT["picked"] = part
            yield {}
            return
    log("no face-down peg could be reached")
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    lines = list(RESULT["events"])
    if "picked" in RESULT:
        T = RESULT["target"]
        best = min((n for n in truth["parts"] if n.endswith("peg")), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"][:2]) - T[:2, 3]))
        z = truth["parts"][best]["pos"][2]
        lines.append(f"{best}: origin now at z {z:.3f} m (on the table it was {0.78 + 0.051:.3f}): {'LIFTED' if z > 0.86 else 'not lifted'}")
    return "\n".join(lines)
