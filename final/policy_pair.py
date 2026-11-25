"""Dev policy, both arms at once: scan; the right arm picks a face-down peg WHILE the left arm picks a face-down socket (back grasps); both hands go to the meet pose
(meet_pose.json, study_meet.py): the socket's opening square-on in the right wrist camera; then both hands to the second pose with the peg's pins square-on in the left
wrist camera; each part's shape is matched against the CAD meshes (shape.py). Everything shows on the dashboard (dev_run.py --gui)."""
import json
import os

import numpy as np

import grasp
import ik
import kin
import sam_client
import scan
import shape
import viz
from robot import FINGERS, SCAN, WORK, Robot, together

sam_client.start()            # SAM 3 (+ part_net) loads in its own process while the robot moves
ROBOT = Robot()
MEET = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meet_pose.json")))
RESULT = {"events": [], "held": {}, "shapes": {}}
PARTS = []                    # scan estimates; a picked one gets "where" = hand and "held" = T_ee^-1 T_part
KIND = {"right": "peg", "left": "socket"}
OBSERVER = {"right": "left", "left": "right"}          # the camera that looks at what this hand holds


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:5.1f}s {msg}")
    viz.event(msg, ROBOT.obs["time"])


def publish_parts():
    q = ROBOT.q_est()
    for p in PARTS:
        if "held" in p:
            p["T"] = ik.ee_pose(p["where"].split()[0], q) @ p["held"]
    viz.parts(PARTS)


def gap(side):
    """Distance between the two fingers from their encoders [m]."""
    a, b = FINGERS[side]
    return ROBOT.obs["q"][b] - ROBOT.obs["q"][a]


def holding(side, kind):
    """The fingers stopped on the part (about its width apart), not closed on air."""
    return gap(side) > grasp.SPEC[kind]["width"] - 0.015


def pick(side, cands):
    """Back grasp of the first candidate the arm reaches: fingers open on the way above it, down, close, lift 12 cm. Returns the part (dict) or None."""
    kind = KIND[side]
    for part in cands:
        for T_pre, T_grasp in zip(grasp.back_grasp(kind, part["T"], standoff=0.08), grasp.back_grasp(kind, part["T"])):
            q = ROBOT.q_est()
            if ik.solve(side, T_pre, q) is None or ik.solve(side, T_grasp, q) is None:
                continue
            yield from together(ROBOT.grip(side, 0.045, steps=10), ROBOT.reach(side, T_pre, settle=10))
            yield from ROBOT.reach(side, T_grasp, steps=35, settle=15)
            yield from ROBOT.grip(side, 0.0, steps=25)
            if not holding(side, kind):
                log(f"{side} arm: {kind} missed (fingers closed to {gap(side) * 1000:.0f} mm)")
                yield from together(ROBOT.grip(side, 0.045, steps=10), ROBOT.reach(side, T_pre, settle=5))
                continue
            part["held"] = np.linalg.inv(ik.ee_pose(side, ROBOT.q_est())) @ part["T"]
            part["where"] = f"{side} hand"
            T_lift = T_grasp.copy()
            T_lift[2, 3] += 0.12
            yield from ROBOT.reach(side, T_lift, steps=35, settle=10)
            if not holding(side, kind):
                log(f"{side} arm: {kind} dropped while lifting")
                del part["held"], part["where"]
                continue
            log(f"{side} arm: {kind} picked and lifted (fingers {gap(side) * 1000:.0f} mm apart)")
            return part
    log(f"{side} arm: no {kind} picked")
    return None


def look(part, side):
    """Shape of the part `side` holds, from the other hand's camera (shape.py); a later look overrides an earlier one."""
    cam, q = OBSERVER[side], ROBOT.q_est()
    T_part = ik.ee_pose(side, q) @ part["held"]
    RESULT[f"input_{part['kind']}"] = dict(rgb=ROBOT.obs["rgb"][cam].copy(), K=ROBOT.obs["K"][cam], T_cam=kin.camera_pose(cam, q), T_part=T_part)    # for offline tests
    r = shape.classify(ROBOT.obs["rgb"][cam], ROBOT.obs["K"][cam], kin.camera_pose(cam, q), part["kind"], T_part, name=f"shape_{part['kind']}")
    if r is None:
        log(f"{part['kind']} not in the {cam} camera's view")
        return
    if r["shape"] is None:
        log(f"{part['kind']} in the {side} hand: opening not seen (held the wrong way round?)")
        return
    part["shape"] = r["shape"]
    part["held"] = np.linalg.inv(ik.ee_pose(side, q)) @ r["T"]          # the in-hand pose refined by the match
    RESULT["shapes"][part["kind"]] = (r, part)
    RESULT[f"img_{cam}"] = ROBOT.obs["rgb"][cam].copy()
    log(f"{part['kind']} in the {side} hand is {r['shape']} (scores {r['scores']})")
    publish_parts()


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    rgb = ROBOT.obs["rgb"]["head"]
    PARTS.extend(scan.scan(rgb, ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()), instances=sam_client.parts(rgb)))
    publish_parts()
    log(f"scan: {sum(p['kind'] == 'peg' for p in PARTS)} pegs, {sum(p['kind'] == 'socket' for p in PARTS)} sockets")
    down = {k: sorted([p for p in PARTS if p["kind"] == k and p["T"][2, 2] < -0.8], key=lambda p: p["T"][0, 3]) for k in ("peg", "socket")}
    yield from ROBOT.move(dict(WORK), steps=45, settle=10)
    picked = yield from together(pick("right", down["peg"]), pick("left", down["socket"]))
    held = {side: p for side, p in zip(("right", "left"), picked) if p is not None}
    if not held:
        yield {}
        return
    # first pose: the socket square-on in the right camera (the peg is seen too, obliquely: a provisional answer); second pose: the peg square-on in the left camera
    for n, pose, sides in ((1, MEET, ("left", "right")), (2, MEET.get("second_look"), ("right",))):
        sides = [s for s in sides if s in held]
        if pose is None or not sides:
            continue
        ok = yield from together(*(ROBOT.reach(s, np.array(pose[s]), steps=None if n == 2 else 60, settle=20, seed=pose["q"]) for s in ("right", "left")))
        log(f"look {n}: pose reached {dict(zip(('right', 'left'), ok))}")
        for side in sides:
            look(held[side], side)
    publish_parts()
    yield from ROBOT.wait(30)
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    viz.cameras(obs, ROBOT.q_est())
    if viz.LIVE and int(obs["time"] * 30) % 15 == 0:
        publish_parts()
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    from PIL import Image
    for k in ("left", "right"):
        if f"img_{k}" in RESULT:
            Image.fromarray(RESULT[f"img_{k}"]).save(out / f"pair_{k}.png")
    for k in ("peg", "socket"):
        if f"input_{k}" in RESULT:
            np.savez(out / f"shape_input_{k}_seed{os.environ.get('RT758_SEED', 'x')}.npz", **RESULT[f"input_{k}"])
    lines = list(RESULT["events"])
    for kind, (r, part) in RESULT["shapes"].items():
        # the part picked: the true part nearest to where we think it is now (in the hand)
        name = min((n for n in truth["parts"] if n.endswith(kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"]) - part["T"][:3, 3]))
        lines.append(f"{kind}: classified {r['shape']}, truth {name} -> {'RIGHT' if name.startswith(r['shape'] + '_') else 'WRONG'}  (yaw {np.degrees(r['yaw']):.0f}, pose fit IoU {r['iou']:.2f}, scores {r['scores']})")
    return "\n".join(lines)
