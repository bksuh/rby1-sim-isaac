"""Dev policy: pick a face-down peg with the right arm (policy_grasp's routine), then turn both hands to face each other in front of the chest (right tool +y, left tool -y) so that the
LEFT wrist camera looks at the peg's pin end-on; save what the left wrist and the head cameras see."""
import numpy as np

import grasp
import ik
import kin
import scan
from robot import PAD, SCAN, WORK, Robot

ROBOT = Robot()
RESULT = {"events": []}


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:.1f}s {msg}")


def facing(side, tip, tool, roll):
    """ee pose of `side` whose tool axis is `tool` (unit) with the point PAD - ... in front: here the ee is put so that `tip` lies `dist` ahead along the tool."""
    z = -tool
    a = np.array([0, 0, 1.0])
    x = np.cos(roll) * a + np.sin(roll) * np.cross(z, a)
    T = np.eye(4)
    T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
    T[:3, 3] = tip
    return T


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    parts = scan.scan(ROBOT.obs["rgb"]["head"], ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()))
    cands = sorted([p for p in parts if p["kind"] == "peg" and p["face"] == "down"], key=lambda p: p["T"][0, 3])
    yield from ROBOT.move(dict(WORK), steps=45, settle=10)
    held = None
    for part in cands:
        for T_pre, T_grasp in zip(grasp.back_grasp("peg", part["T"], standoff=0.08), grasp.back_grasp("peg", part["T"])):
            yield from ROBOT.grip("right", 0.045, steps=10)
            if not (yield from ROBOT.reach("right", T_pre, settle=15)):
                continue
            if not (yield from ROBOT.reach("right", T_grasp, steps=40, settle=20)):
                continue
            yield from ROBOT.grip("right", 0.0, steps=30)
            T_ee = ik.ee_pose("right", ROBOT.q_est())
            held = np.linalg.inv(T_ee) @ part["T"]                  # the peg in the hand (from the scan pose and where the hand is)
            T_lift = T_grasp.copy()
            T_lift[2, 3] += 0.12
            yield from ROBOT.reach("right", T_lift, steps=45, settle=20)
            log("peg picked and lifted")
            break
        if held is not None:
            break
    if held is None:
        log("no peg picked")
        yield {}
        return
    # right hand: tool +y, the pin tip 2 cm right of the middle; ee = tip - tool * (distance from the ee to the pin tip)
    tool_r = np.array([0, 1.0, 0])
    tip = np.array([0.42, -0.02, 1.05])
    ee_to_tip = PAD - grasp.SPEC["peg"]["depth"] + 0.051
    T_r = None
    for roll in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        T = facing("right", tip - tool_r * ee_to_tip, tool_r, roll)
        if ik.solve("right", T, ROBOT.q_est()) is not None:
            T_r = T
            break
    if T_r is None or not (yield from ROBOT.reach("right", T_r, steps=60, settle=20)):
        log("right hand cannot face left")
        yield {}
        return
    log("right hand facing left")
    T_peg = ik.ee_pose("right", ROBOT.q_est()) @ held
    pin_tip = T_peg[:3, :3] @ np.array([0, 0, 0.051]) + T_peg[:3, 3]
    # left hand: tool -y, 12 cm left of the pin tip; the roll that puts the pin tip nearest the middle of its camera image
    best = None
    for roll in np.linspace(0, 2 * np.pi, 12, endpoint=False):
        T = facing("left", pin_tip + np.array([0, 0.12 + PAD, 0]), -tool_r, roll)
        sol = ik.solve("left", T, ROBOT.q_est())
        if sol is None:
            continue
        q = {**ROBOT.q_est(), **sol}
        uv = kin.project(ROBOT.obs["K"]["left"], kin.camera_pose("left", q), pin_tip[None])[0]
        d = np.linalg.norm(uv - (320, 240)) if not np.isnan(uv).any() else 1e9
        if best is None or d < best[0]:
            best = (d, T, uv)
    if best is None:
        log("left hand cannot face the peg")
        yield {}
        return
    log(f"left hand roll chosen: pin tip predicted at pixel ({best[2][0]:.0f}, {best[2][1]:.0f}) of the left wrist image")
    yield from ROBOT.reach("left", best[1], steps=60, settle=30)
    RESULT["left"], RESULT["head"] = ROBOT.obs["rgb"]["left"].copy(), ROBOT.obs["rgb"]["head"].copy()
    log("pictures taken")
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
    for k in ("left", "head"):
        if k in RESULT:
            Image.fromarray(RESULT[k]).save(out / f"show_{k}.png")
    return "\n".join(RESULT["events"])
