"""Robot skills the planner (planner.py) calls, as generators on a Robot (robot.py): pick a part by its back, look at what the hands hold, put a part back where it was
picked, and a stand-in for assembly (both parts dropped into the bin: the in-air insertion is not written yet). Each returns its result as the generator's value."""
import json
import os
import time

import numpy as np

import grasp
import ik
import kin
import scan
import shape
from robot import FINGERS, PAD, R_SIDE, WORK, together
from study_calib import R_ARM, _arm, clear

PAD_UP = PAD                                           # the ee sits PAD above the pads: hovering `height` above the part puts the ee this much higher

HAND_NET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_net.pt")
MEET = json.load(open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meet_pose.json")))
OBSERVER = {"right": "left", "left": "right"}          # the camera that looks at what a hand holds
LOOKS = {}                                              # dev: the last look per kind (image, camera, the estimates of each method)
ESTIMATES = {}                                          # dev: where we think the parts are when seated (compared with the truth)
SNAPS = []                                             # (label, {camera: rgb}) at key moments, for debugging (dev policies save them)


def snap(robot, label):
    SNAPS.append((f"t{robot.obs['time']:.1f}_{label}", {k: v.copy() for k, v in robot.obs["rgb"].items()}))
BIN = {"right": (0.70, -0.07, 1.00), "left": (0.70, 0.07, 1.00)}       # above the bin (inner X 0.60-0.81, Y +-0.17), each hand on its half


Z_SAFE = 1.03                   # [m] ee height for travelling with the tool down: fingertips ~13 cm lower, 4 cm over the tallest resting part (a socket on its side, 84 mm)


HAND_OF = {"peg": "right", "socket": "left"}
SLOW_ZONE = 0.03                # [m] the last stretch before a grasp / set-down goes slowly; everything before it fast


def descend(robot, side, T, settle=8):
    """Straight down to T: fast (30 cm/s) to SLOW_ZONE above it, then slowly (3 cm/s) the rest, so the fingers arrive gently and on target."""
    T_mid = T.copy()
    T_mid[2, 3] += SLOW_ZONE
    if ik.ee_pose(side, robot.q_est())[2, 3] > T_mid[2, 3] + 0.005:
        if (yield from robot.line({side: T_mid}, step=0.02, steps_per=2, settle=2)) is False:
            return False
    return (yield from robot.line({side: T}, step=0.002, steps_per=2, settle=settle))


def approach(robot, side, T, seed=None, settle=8):
    """To T without sweeping over the table low: up to the safe height first (straight), across at that height, then straight down to T."""
    q = robot.q_est()
    T_now = ik.ee_pose(side, q)
    if T_now[2, 3] < Z_SAFE - 0.01:
        T_up = T_now.copy()
        T_up[2, 3] = Z_SAFE
        yield from robot.line({side: T_up}, step=0.02, steps_per=2, settle=2)
    T_above = T.copy()
    T_above[2, 3] = max(T[2, 3], Z_SAFE)
    ok = yield from robot.reach(side, T_above, settle=3, seed=seed)
    if ok is False:
        return False
    if T_above[2, 3] - T[2, 3] > 0.005:
        ok = yield from descend(robot, side, T, settle=settle)
    return ok is not False


def lift(robot, side, dz=0.12):
    """Straight up by dz (a held part does not swing into its neighbours)."""
    T = ik.ee_pose(side, robot.q_est())
    T[2, 3] += dz
    yield from robot.line({side: T}, step=0.015, steps_per=2, settle=3)          # 22 cm/s: the grip holds (team finger force)


def gap(robot, side):
    """Distance between the two fingers from their encoders [m]."""
    a, b = FINGERS[side]
    return robot.obs["q"][b] - robot.obs["q"][a]


SQUEEZE = 0.015                 # [m] each finger aims this far inside the part's face: ~67 N (team finger drive capped at 80 N, scene.py on branch team-grip)


def close_on(robot, side, width, steps=25):
    """Close centred: each finger aims at width / 2 - SQUEEZE from the hand's centre (not at 0). The finger that touches first pushes the part towards the middle until the
    other one meets it, so the part always ends centred between the fingers (repeatable in-hand pose), then both press with the squeeze."""
    yield from robot.grip(side, max(0.0, width / 2 - SQUEEZE), steps=steps)


def holding(robot, side, kind):
    """The fingers stopped on the part (about its width apart), not closed on air."""
    return gap(robot, side) > grasp.SPEC[kind]["width"] - 0.015


def view_pose(side, T_grasp, part_centre, height=0.18):
    """ee pose above the part, tool down as in T_grasp, shifted sideways so that the wrist camera's image centre falls on the part (the camera looks 32 deg away from the
    tool axis: straight above the part it does not see it). Newton steps on the horizontal shift."""
    K = np.array([[305.3, 0, 320], [0, 305.3, 240], [0, 0, 1]])
    T = T_grasp.copy()
    T[2, 3] = part_centre[2] + height + PAD_UP
    for _ in range(8):
        uv = kin.project(K, T @ kin.MOUNTS[side], part_centre[None])[0]
        if np.isnan(uv).any():
            return None
        err = uv - (320, 240)
        if np.hypot(*err) < 3:
            break
        J = np.zeros((2, 2))
        for i in range(2):
            Td = T.copy()
            Td[i, 3] += 0.001
            J[:, i] = (kin.project(K, Td @ kin.MOUNTS[side], part_centre[None])[0] - uv) / 0.001
        T[:2, 3] -= np.linalg.lstsq(J, err, rcond=None)[0]
    return T


def look_down(robot, side, part, log):
    """Hover where the wrist camera sees the part, re-fit its pose on the table from that close view (SAM 3 mask + the box silhouette on the known table plane).
    Returns True when part.T was refined."""
    import sam_client
    T_grasp = grasp.back_grasp(part.kind, part.T)[0]
    centre = part.T[:3, 3] + part.T[:3, 2] * 0.02
    T_view = view_pose(side, T_grasp, centre)
    if T_view is None or not (yield from robot.reach(side, T_view, settle=12)):
        return False
    rgb, K = robot.obs["rgb"][side], robot.obs["K"][side]
    T_cam = kin.camera_pose(side, robot.q_est())
    uv = kin.project(K, T_cam, centre[None])[0]
    best = None
    for inst in sam_client.parts(rgb):
        if inst["kind"] != part.kind:
            continue
        ys, xs = np.nonzero(inst["mask"])
        d = np.hypot(xs.mean() - uv[0], ys.mean() - uv[1])
        if d < 120 and (best is None or d < best[0]):
            best = (d, inst["mask"])
    if best is None:
        log(f"{side}: {part} not found in the close view")
        return False
    face = "down" if part.T[2, 2] < -0.8 else "up" if part.T[2, 2] > 0.8 else None
    sc, f, x, y, yaw, T = scan.fit_blob(part.kind, best[1], K, T_cam, faces=[face] if face else None)
    # keep the turn closest to the old one (the box looks the same every 180 deg)
    if T[:3, 0] @ part.T[:3, 0] < 0 and face:
        Rz = np.diag([-1.0, -1.0, 1.0])
        T = T.copy()
        T[:3, :3] = T[:3, :3] @ Rz
    log(f"{side}: close view moved {part} {np.hypot(*(T[:2, 3] - part.T[:2, 3])) * 1000:.1f} mm (fit IoU {sc:.2f})")
    part.T = T
    return True


def pick(robot, side, part, log):
    """Back grasp of `part` (planner.Part with T): fingers open on the way above it, down, close, check, lift 12 cm, check. Keeps the grasp pose (put_down returns the part
    there) and the part in the hand (part.held = T_ee^-1 T_part). Returns True when the part is held."""
    kind = part.kind
    yield from look_down(robot, side, part, log)                   # repeatable grasps: aim at where the part really is
    for T_pre, T_grasp in zip(grasp.back_grasp(kind, part.T, standoff=0.08), grasp.back_grasp(kind, part.T)):
        seed = None
        for start in (None, WORK):                                 # IK from where the arm is, else from the working posture
            q = {**robot.q_est(), **(start or {})}
            pre = ik.solve(side, T_pre, q)
            if pre is not None and ik.solve(side, T_grasp, {**q, **pre}) is not None:
                seed = pre
                break
        if seed is None:
            continue
        yield from together(robot.grip(side, 0.045, steps=10), approach(robot, side, T_pre, seed=seed, settle=2))
        yield from descend(robot, side, T_grasp, settle=8)
        yield from close_on(robot, side, grasp.SPEC[kind]["width"])
        a, b = FINGERS[side]
        log(f"{side}: closed on {part}: part {-(robot.obs['q'][a] + robot.obs['q'][b]) / 2 * 1000:+.1f} mm off the fingers' middle, gap {gap(robot, side) * 1000:.1f} mm")
        if not holding(robot, side, kind):
            log(f"{side}: {part} missed (fingers closed to {gap(robot, side) * 1000:.0f} mm)")
            yield from together(robot.grip(side, 0.045, steps=10), robot.reach(side, T_pre, settle=5))
            return False
        part.T_grasp = T_grasp
        part.held = np.linalg.inv(ik.ee_pose(side, robot.q_est())) @ part.T
        part.looked = False
        yield from lift(robot, side, max(0.12, Z_SAFE - T_grasp[2, 3]))
        if not holding(robot, side, kind):
            log(f"{side}: {part} dropped while lifting")
            return False
        return True
    log(f"{side}: {part} out of reach")
    return False


def _yolo_shape(rgb, K, T_cam, kind, T_part, min_conf=0.5):
    """(shape, confidence) of the detection of this kind nearest to where the part should be in the image, or None."""
    import sam_client
    uv = kin.project(K, T_cam, (T_part @ np.array([0, 0, 0.02, 1.0]))[:3][None])[0]
    best = None
    for d in sam_client.shape(rgb):
        k, sh = d["cls"].split("_", 1)
        if k != kind or d["conf"] < min_conf:
            continue
        x0, y0, x1, y1 = d["box"]
        dist = np.hypot((x0 + x1) / 2 - uv[0], (y0 + y1) / 2 - uv[1])
        if dist < 150 and (best is None or dist < best[0]):
            best = (dist, sh, d["conf"])
    return None if best is None else best[1:]


def classify(robot, side, part, log):
    """Shape of the part `side` holds, from the other hand's camera; None when not identified. Refines the part's pose in the hand."""
    cam, q = OBSERVER[side], robot.q_est()
    np.savez(f"/tmp/rt758_dev/look_{part.kind}.npz", rgb=robot.obs["rgb"][cam], K=robot.obs["K"][cam], T_cam=kin.camera_pose(cam, q),
             T_part=ik.ee_pose(side, q) @ part.held)                         # dev: the last look's input, for offline checks
    r = shape.classify(robot.obs["rgb"][cam], robot.obs["K"][cam], kin.camera_pose(cam, q), part.kind, ik.ee_pose(side, q) @ part.held, name=f"shape_{part.kind}")
    # the shape from the YOLO26 detector (98 % on held parts vs 77 % for the CAD edge match: yolo_shape.py); the CAD fit still gives the pose
    yolo = _yolo_shape(robot.obs["rgb"][cam], robot.obs["K"][cam], kin.camera_pose(cam, q), part.kind, ik.ee_pose(side, q) @ part.held)
    if yolo is not None:
        if r is None:
            r = {"shape": yolo[0], "T": ik.ee_pose(side, q) @ part.held, "scores": {}}
        elif r["shape"] != yolo[0]:
            log(f"{side}: {part.kind} shape: YOLO says {yolo[0]} ({yolo[1]:.2f}), the CAD match said {r['shape']}")
        r["shape"] = yolo[0]
    if r is None or r["shape"] is None:
        log(f"{side}: {part} not identified ({'not in view' if r is None else 'mating face not seen'})")
        return None
    T = r["T"]
    T_cam = kin.camera_pose(cam, q)
    T_net = None
    if os.path.exists(HAND_NET):                                                # the learned in-hand pose (hand_net): origin and mating axis, the turn about it kept
        import hand_net
        import sam_client
        h = sam_client.hand([hand_net.crop(robot.obs["rgb"][cam], hand_net.centre_px(robot.obs["K"][cam], T_cam, T, part.kind))])[0]
        Rc = T_cam[:3, :3]
        z = Rc @ np.array(h["z"])
        x = T[:3, 0] - (T[:3, 0] @ z) * z
        x /= np.linalg.norm(x)
        T_net = np.eye(4)
        T_net[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T_net[:3, 3] = T[:3, 3] + Rc @ np.array(h["dp"])
    T_grasp = ik.ee_pose(side, q) @ part.held
    if T_grasp[:3, 0] @ T[:3, 0] < 0:                                           # the look decides which way round the part is about its axis (the scan cannot)
        part.held = part.held @ np.diag([-1.0, -1.0, 1.0, 1.0])
        T_grasp = ik.ee_pose(side, q) @ part.held
    LOOKS[part.kind] = dict(rgb=robot.obs["rgb"][cam].copy(), K=robot.obs["K"][cam], T_cam=T_cam, grasp=T_grasp, cad=T, net=T_net, side=side, T_ee=ik.ee_pose(side, q))     # dev: for the error picture
    if not os.path.exists("/tmp/rt758_dev/REFINE_LOOK"):
        # Fuse: while the part sits as it was grasped, the grasp-implied pose is the most accurate (centred closing + close view: socket 0.8 mm / 0.1 deg); when the
        # camera sees it moved (slipped / turned in the fingers while the arms swung), the camera estimate (hand_net, else the CAD fit) wins.
        T_vis = T_net if T_net is not None else T
        moved_mm = np.linalg.norm(T_vis[:3, 3] - T_grasp[:3, 3]) * 1000
        moved_deg = np.degrees(np.arccos(np.clip(T_vis[:3, 2] @ T_grasp[:3, 2], -1, 1)))
        if moved_mm > 3.0 or moved_deg > 2.5:
            T_use = T_grasp.copy()
            T_use[:3, :3] = _part_frame(T_vis[:3, 2], T_grasp[:3, 0], "x")
            T_use[:3, 3] = T_vis[:3, 3]
            log(f"{side}: {part.kind} moved in the hand ({moved_mm:.1f} mm, {moved_deg:.1f} deg from the grasp): using the camera estimate")
        else:
            T_use = T_grasp
            if part.kind == "peg":                                              # the CAD fit places the peg sideways best (0.5 mm), the grasp tilts it best (0.3 deg)
                T_use = T_grasp.copy()
                T_use[:3, 3] = T[:3, 3]
        part.held = np.linalg.inv(ik.ee_pose(side, q)) @ T_use
        part.looked = True
        ESTIMATES[part.kind] = T_use
        log(f"{side}: {part.kind} is {r['shape']}")
        return r["shape"]
    if T_net is not None:
        T = T_net
    part.held = np.linalg.inv(ik.ee_pose(side, q)) @ T
    part.looked = True
    ESTIMATES[part.kind] = T                                           # dev: compared with the truth when a run stops right after the looks
    log(f"{side}: {part.kind} is {r['shape']} (scores {r['scores']})")
    return r["shape"]


def look(robot, held, log):
    """held = {side: part} whose shapes are wanted. The socket reads square-on at the meet pose (right camera), the peg at the second pose (left camera); only the poses
    needed are visited, both hands moving together. Returns {side: shape or None}."""
    # with the wrist cameras of bracket E one meet pose shows each camera the other hand's mating face square-on (study_meet.py): both parts at once
    yield from together(*(robot.reach(s, np.array(MEET[s]), settle=20, seed=MEET["q"]) for s in ("right", "left")))
    return {side: classify(robot, side, part, log) for side, part in held.items()}


def put_down(robot, side, part, log):
    """The part back where it was picked (its grasp pose), fingers open, hand up. A regrasped part (no back-grasp pose on the table) goes back face-up: handed back to the
    other hand's top grasp, set down where that hand took it."""
    if getattr(part, "T_grasp", None) is None and getattr(part, "held_top", None) is not None:
        other = "left" if side == "right" else "right"
        if (yield from handover_back(robot, side, other, part, part.held, log)):
            yield from robot.move({n: WORK[n] for n in ik.ARM[side]}, settle=3)
            yield from put_down_top(robot, other, part, log)
            yield from robot.move({n: WORK[n] for n in ik.ARM[other]}, settle=3)
        return True
    T_pre = part.T_grasp.copy()
    T_pre[2, 3] += 0.10
    T_place = part.T_grasp.copy()
    T_place[2, 3] += 0.003                                     # a hair above: let it settle rather than push it into the table
    yield from approach(robot, side, T_pre)
    yield from robot.line({side: T_place}, step=0.005, steps_per=4, settle=10)
    T_now = ik.ee_pose(side, robot.q_est()) @ part.held              # the refined pose (the look fixed its turn about the axis): a later pick starts from it
    part.T = T_now
    yield from robot.grip(side, 0.045, steps=15)
    yield from lift(robot, side, max(0.10, Z_SAFE - T_place[2, 3]))
    log(f"{side}: {part} put back")
    return True


def stash(robot, log):
    """Stand-in for assembly + bin: both hands over the bin, fingers open (the parts drop in). To be replaced by the in-air insertion."""
    targets = {}
    for side, pos in BIN.items():
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_SIDE[side], pos
        targets[side] = T
    yield from together(*(robot.reach(s, targets[s], settle=10) for s in ("right", "left")))
    yield from together(robot.grip("right", 0.045, steps=15), robot.grip("left", 0.045, steps=15))
    log("pair dropped into the bin (stand-in for the insertion)")
    return True


# ------------------------------------------------------------------ regrasp: a part that is face-up or on its side ends face-down at a spot both arms reach
# where a flipped part is set down: in reach of the receiving hand (it places) and of the part's zone hand (it picks later); reach study: both arms y -0.06..+0.12, x 0.30..0.43
SHARED = {"peg": [(x, y) for y in (0.0, -0.05) for x in (0.36, 0.30, 0.42)],
          "socket": [(x, y) for y in (0.0, 0.05, 0.10) for x in (0.36, 0.30, 0.42)]}
DEPTH = {"peg": 0.051, "socket": 0.039}                                             # back face to mating face


def top_pick(robot, side, part, log):
    """Grasp from above (grasp.top_grasp), lift 12 cm. Keeps part.held and the closing axis (part.top_axis). Returns True when held."""
    cands, axis = grasp.top_grasp(part.kind, part.T)
    for T_grasp in cands:
        T_pre = T_grasp.copy()
        T_pre[2, 3] += 0.08
        q = {**robot.q_est(), **WORK}
        pre = ik.solve(side, T_pre, q)
        if pre is None or ik.solve(side, T_grasp, {**q, **pre}) is None:
            continue
        yield from together(robot.grip(side, 0.05, steps=10), robot.reach(side, T_pre, settle=10, seed=pre))
        yield from robot.reach(side, T_grasp, steps=35, settle=15)
        snap(robot, "top_grasp_before_close")
        yield from close_on(robot, side, grasp.WIDTH[part.kind][axis])
        if gap(robot, side) < grasp.WIDTH[part.kind][axis] - 0.015:
            log(f"{side}: top grasp of {part} missed (fingers {gap(robot, side) * 1000:.0f} mm)")
            yield from together(robot.grip(side, 0.05, steps=10), robot.reach(side, T_pre, settle=5))
            return False
        part.held, part.top_axis, part.T_top = np.linalg.inv(ik.ee_pose(side, robot.q_est())) @ part.T, axis, T_grasp
        part.held_top = part.held
        T_lift = T_grasp.copy()
        T_lift[2, 3] += 0.12
        yield from robot.reach(side, T_lift, steps=35, settle=10)
        return True
    log(f"{side}: no top grasp of {part} in reach")
    return False


def _part_frame(z, giver_dir, giver_axis):
    """Rotation of a part whose mating axis is z and whose giver closing axis (part x or y) points along giver_dir."""
    z = z / np.linalg.norm(z)
    g = giver_dir - (giver_dir @ z) * z
    g /= np.linalg.norm(g)
    if giver_axis == "x":
        return np.column_stack([g, np.cross(z, g), z])
    return np.column_stack([np.cross(g, z), g, z])


def handover(robot, giver, part, log):
    """The giver (holding the part from above) turns its back to the receiver, which grasps the back (closing on the other side-face pair), then the giver lets go.
    A face-up part's back points away from the giver's palm: the giver's tool turns horizontal, at the receiver; a part on its side keeps the giver's tool down.
    Returns True when the receiver holds it (part.held then belongs to the receiver)."""
    receiver = "left" if giver == "right" else "right"
    toward = np.array([0, 1.0, 0]) if giver == "right" else np.array([0, -1.0, 0])
    R_held = part.held[:3, :3]
    tool_in_part = R_held.T @ np.array([0, 0, -1.0])               # the giver's tool in the part frame
    face_up = tool_in_part[2] < -0.8                               # tool against the mating axis: the palm is over the mating face
    other = "y" if part.top_axis == "x" else "x"
    q0 = {**robot.q_est(), **WORK}
    for (cx, cz), yaw, roll in [(c, y, r) for c in ((0.40, 1.04), (0.44, 1.08), (0.38, 1.02), (0.46, 1.10)) for y in np.radians((0, -15, 15, -30, 30))
                                for r in np.radians((0, 90, 180, 270))]:
        d = kin.rodrigues([0, 0, 1], yaw) @ toward
        if face_up:
            z = -d                                                  # giver's tool along d (at the receiver), the mating face at its palm
            gdir = kin.rodrigues(d, roll) @ np.array([0, 0, 1.0])
        else:
            if roll >= np.pi:
                continue
            z = -d                                                  # the back faces the receiver, the giver's tool stays down
            gdir = np.cross(z, [0, 0, 1.0]) * (1 if roll < np.pi / 2 else -1)
        R = _part_frame(z, gdir, part.top_axis)
        T_part = np.eye(4)
        T_part[:3, :3], T_part[:3, 3] = R, np.array([cx, 0.0, cz]) - R @ np.array([0, 0, DEPTH[part.kind] / 2])
        T_g = T_part @ np.linalg.inv(part.held)
        sg = ik.solve(giver, T_g, q0)
        if sg is None:
            continue
        for T_r, T_near, T_far in zip(grasp.back_grasp(part.kind, T_part, axis=other), grasp.back_grasp(part.kind, T_part, standoff=0.05, axis=other),
                                      grasp.back_grasp(part.kind, T_part, standoff=0.15, axis=other)):
            if np.linalg.norm(T_r[:3, 3] - T_g[:3, 3]) < 0.14:
                continue
            sr = ik.solve(receiver, T_r, {**q0, **sg})
            s_far = ik.solve(receiver, T_far, {**q0, **sg})
            if sr is None or s_far is None:
                continue
            # one arm at a time: the receiver waits 15 cm behind the part's back, then the giver brings the part, then the receiver comes in along the part's axis
            yield from together(robot.grip(receiver, 0.05, steps=10), robot.reach(receiver, T_far, settle=10, seed=s_far))
            yield from robot.reach(giver, T_g, settle=15, seed=sg)
            yield from robot.reach(receiver, T_near, steps=35, settle=10, seed=sr)
            snap(robot, "handover_giver_ready")
            fmt = lambda v: "(" + ", ".join(f"{x:+.3f}" for x in v) + ")"
            q = robot.q_est()
            Tg_now, Tr_now = ik.ee_pose(giver, q), ik.ee_pose(receiver, q)
            log(f"handover debug: part centre {fmt(np.array([cx, 0, cz]))} z {fmt(z)} | giver target {fmt(T_g[:3, 3])} tool {fmt(-T_g[:3, 2])} now {fmt(Tg_now[:3, 3])} "
                f"| receiver target {fmt(T_r[:3, 3])} tool {fmt(-T_r[:3, 2])} pre now {fmt(Tr_now[:3, 3])} | held part z in giver ee {fmt(part.held[:3, 2])} "
                f"origin {fmt(part.held[:3, 3])}")
            yield from robot.reach(receiver, T_r, steps=45, settle=15, seed=sr)
            snap(robot, "handover_receiver_at_grasp")
            yield from close_on(robot, receiver, grasp.WIDTH[part.kind][other])
            if gap(robot, receiver) < grasp.WIDTH[part.kind][other] - 0.015:
                log(f"handover of {part}: the {receiver} hand closed on air")
                yield from robot.grip(receiver, 0.05, steps=10)
                return False
            T_part_est = ik.ee_pose(giver, robot.q_est()) @ part.held
            yield from robot.grip(giver, 0.05, steps=20)
            T_back = ik.ee_pose(giver, robot.q_est())
            T_back[:3, 3] += T_back[:3, 2] * 0.12                    # straight back along the giver's own -tool, then the whole arm home to its side:
            yield from robot.reach(giver, T_back, steps=25, settle=5)  # the receiver must not swing the part into it on the way to the table
            yield from robot.move({n: WORK[n] for n in ik.ARM[giver]}, settle=5)
            part.held = np.linalg.inv(ik.ee_pose(receiver, robot.q_est())) @ T_part_est
            log(f"{giver} hand gave {part} to the {receiver} hand ({'face-up' if face_up else 'side'} case)")
            return True
    log(f"no handover pose for {part}")
    return False


def free_spot(parts, me):
    """First spot for this kind at least 9 cm from every other part on the table."""
    for x, y in SHARED[me.kind]:
        if all(np.hypot(p.T[0, 3] - x, p.T[1, 3] - y) > 0.09 for p in parts if p is not me and p.where == "table" and p.T is not None):
            return x, y
    return None


def place_face_down(robot, side, part, spot, log):
    """Set the held part down mating face first at `spot` (x, y), fingers open, hand up. The part is then face-down: a back grasp picks it like any other."""
    x, y = spot
    T_part = np.eye(4)
    T_part[:3, :3] = np.diag([1.0, -1.0, -1.0])                      # mating axis down, part x along base x
    T_part[:3, 3] = (x, y, 0.780 + DEPTH[part.kind] + 0.005)
    for yaw in np.radians((0, 90, 180, 270)):
        Tz = np.eye(4)
        Tz[:3, :3] = kin.rodrigues([0, 0, 1], yaw)
        T_p = Tz @ T_part
        T_p[:3, 3] = T_part[:3, 3]
        T_ee = T_p @ np.linalg.inv(part.held)
        T_pre = T_ee.copy()
        T_pre[2, 3] += 0.08
        q = {**robot.q_est(), **WORK}
        pre = ik.solve(side, T_pre, q)
        if pre is None or ik.solve(side, T_ee, {**q, **pre}) is None:
            continue
        yield from robot.reach(side, T_pre, settle=10, seed=pre)
        yield from robot.reach(side, T_ee, steps=40, settle=15)
        snap(robot, "place_before_open")
        yield from robot.grip(side, 0.05, steps=30)                # slowly, and wait: a face-down peg balances on its pin, a finger still touching it as the hand lifts tips it
        yield from robot.wait(10)
        T_up = T_ee.copy()
        T_up[2, 3] += 0.02
        yield from robot.reach(side, T_up, steps=25, settle=5)
        yield from robot.reach(side, T_pre, steps=20, settle=5)
        snap(robot, "place_after")
        part.T = T_p
        log(f"{side}: {part} set down face-down at ({x:.2f}, {y:+.2f})")
        return True
    log(f"{side}: cannot set {part} down at {spot}")
    return False


# central strip both hands reach from above (top_reach study: the cross hand reaches only |y| <= ~0.12 of the other zone)
HANDOFF_SPOTS = {"peg": [(0.38, -0.08), (0.33, -0.08), (0.43, -0.08), (0.36, -0.12), (0.31, -0.12)],
                 "socket": [(0.38, 0.08), (0.33, 0.08), (0.43, 0.08), (0.36, 0.12), (0.31, 0.12)]}


def top_reachable(side, part):
    """`side` can take `part` (lying face-up) from above."""
    for T_grasp in grasp.top_grasp(part.kind, part.T)[0]:
        T_pre = T_grasp.copy()
        T_pre[2, 3] += 0.08
        pre = ik.solve(side, T_pre, dict(WORK))
        if pre is not None and ik.solve(side, T_grasp, {**WORK, **pre}) is not None:
            return True
    return False


def regrasp(robot, part, parts, log):
    """A face-up part ends in its own hand with a back grasp (as if it had lain face-down): the OTHER hand takes it from above and hands it over (the receiver grasps
    its back). If the other hand cannot reach it, its own hand first moves it, still face-up (stable), to a free spot in the central strip. Returns True when held."""
    own = HAND_OF[part.kind]
    other = "left" if own == "right" else "right"
    if not top_reachable(other, part):
        spot = next(((x, y) for x, y in HANDOFF_SPOTS[part.kind]
                     if all(np.hypot(q.T[0, 3] - x, q.T[1, 3] - y) > 0.10 for q in parts if q is not part and q.where == "table" and q.T is not None)), None)
        if spot is None or not (yield from top_pick(robot, own, part, log)):
            log(f"{part}: no free spot to bring it within the {other} hand's reach")
            return False
        T_part = part.T.copy()
        T_part[:2, 3] = spot
        T_ee = T_part @ np.linalg.inv(part.held)
        T_ee[2, 3] += 0.004
        yield from approach(robot, own, T_ee)
        yield from robot.grip(own, 0.05, steps=15)
        yield from lift(robot, own, 0.10)
        part.T = T_part
        log(f"{own}: {part} moved face-up to ({spot[0]:.2f}, {spot[1]:+.2f}) for the {other} hand")
        yield from robot.move({n: WORK[n] for n in ik.ARM[own]}, settle=3)
    if not (yield from top_pick(robot, other, part, log)):
        return False
    if not (yield from handover(robot, other, part, log)):
        yield from put_down_top(robot, other, part, log)
        return False
    part.T_grasp = None                                             # not from a back grasp on the table: put_down sets it face-up again (put_down_top)
    return True


def flip(robot, part, parts, log):
    """Face-up / side part -> face-down at a shared spot: top grasp by its zone hand, handover, set down. Returns True when it lies face-down (part.graspable then)."""
    giver = "right" if part.kind == "peg" else "left"
    receiver = "left" if giver == "right" else "right"
    if not (yield from top_pick(robot, giver, part, log)):
        return False
    if not (yield from handover(robot, giver, part, log)):
        yield from put_down_top(robot, giver, part, log)
        return False
    spot = free_spot(parts, part)
    ok = spot is not None and (yield from place_face_down(robot, receiver, part, spot, log))
    if not ok:                                                      # no free spot / not placeable: never open in the air; hand it back and set it where it came from
        log(f"{part}: no spot to set it down face-down")
        held_r = part.held
        if (yield from handover_back(robot, receiver, giver, part, held_r, log)):
            yield from put_down_top(robot, giver, part, log)
    yield from robot.move(dict(WORK), steps=40, settle=5)
    if ok:
        relocate(robot, part, log)
    return ok


def relocate(robot, part, log):
    """Find the part again in the head image (the working posture sees the shared spots in the middle): the SAM instance of its kind nearest to where it should be, fitted
    face-down (scan.fit_blob). Corrects the few cm a flip adds (scan + top grasp + handover errors)."""
    import sam_client
    import scan
    rgb, K = robot.obs["rgb"]["head"], robot.obs["K"]["head"]
    T_cam = kin.camera_pose("head", robot.q_est())
    uv = kin.project(K, T_cam, part.T[:3, 3][None])[0]
    best = None
    for inst in sam_client.parts(rgb):
        if inst["kind"] != part.kind:
            continue
        ys, xs = np.nonzero(inst["mask"])
        d = np.hypot(xs.mean() - uv[0], ys.mean() - uv[1])
        if d < 80 and (best is None or d < best[0]):
            best = (d, inst["mask"])
    if best is None:
        snap(robot, "relocate_not_found")
        log(f"relocate {part}: not found near where it was set down")
        return
    sc, face, x, y, yaw, T = scan.fit_blob(part.kind, best[1], K, T_cam, faces=["down"])
    log(f"relocate {part}: {np.hypot(*(T[:2, 3] - part.T[:2, 3])) * 1000:.0f} mm from the estimate (fit IoU {sc:.2f})")
    part.T = T


def handover_back(robot, holder, taker, part, held_holder, log):
    """Undo a handover: the taker grasps the part again the way it held it from above, the holder lets go."""
    T_part = ik.ee_pose(holder, robot.q_est()) @ held_holder
    T_t = T_part @ np.linalg.inv(part.held_top)
    T_far = T_t.copy()
    T_far[:3, 3] -= -T_t[:3, 2] * 0.12                              # 12 cm back along the taker's tool
    if ik.solve(taker, T_t, robot.q_est()) is None:
        log(f"{part}: cannot hand it back, opening over the table")
        yield from robot.grip(holder, 0.05, steps=30)
        return False
    yield from together(robot.grip(taker, 0.05, steps=10), robot.reach(taker, T_far, settle=10))
    yield from robot.reach(taker, T_t, steps=40, settle=10)
    yield from close_on(robot, taker, grasp.WIDTH[part.kind][part.top_axis])
    yield from robot.grip(holder, 0.05, steps=20)
    part.held = part.held_top
    return True


def put_down_top(robot, side, part, log):
    """A top-grasped part back where it was picked."""
    T_pre = part.T_top.copy()
    T_pre[2, 3] += 0.10
    yield from robot.reach(side, T_pre, settle=10)
    yield from robot.reach(side, part.T_top, steps=30, settle=10)
    yield from robot.grip(side, 0.05, steps=15)
    yield from robot.reach(side, T_pre, steps=25, settle=5)
    log(f"{side}: {part} put back")
    return True


# ------------------------------------------------------------------ in-air insertion and bin placement
BIN_FLOOR = 0.786                       # bin floor top [m]
SOCKET_DEPTH, PLATE = 0.039, 0.021      # socket back face to opening face; peg back face to the face of its plate (the pin starts there)
RELEASE = np.array([0.68, 0.0, 0.86])   # the joint's centre when both hands let go: bin interior X 0.60-0.81, floor at 0.786: about 3 cm above it
CARRY_LEAN = 0.6                        # torso lean for the bin (the hands keep their grip on the set while only the torso moves: both move as one)


CARRY_FILE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "carry_paths.json")


def _carry_store(key=None, entries=None):
    """The stored carry plans {insertion key: [{q0, wps, release, turn, torso}]}; with key / entries: replace that key's list and write the file."""
    data = json.load(open(CARRY_FILE)) if os.path.exists(CARRY_FILE) else {}
    if key is not None:
        data[key] = entries
        json.dump(data, open(CARRY_FILE, "w"))
    return data


def assembly(centre, yaw, roll, gap):
    """(T_socket, T_peg): coaxial, the socket opening facing -y turned by yaw, its x turned by roll about the axis; the peg x along the socket x (keys, flats and dual pins line
    up), its plate `gap` m off the socket face (0 = seated)."""
    u = kin.rodrigues([0, 0, 1], yaw) @ np.array([0, -1.0, 0])
    x = kin.rodrigues(u, roll) @ np.array([0, 0, 1.0])
    R_s = np.column_stack([x, np.cross(u, x), u])
    T_s, T_p = np.eye(4), np.eye(4)
    T_s[:3, :3], T_s[:3, 3] = R_s, centre - u * SOCKET_DEPTH
    T_p[:3, :3], T_p[:3, 3] = R_s @ np.diag([1.0, -1.0, -1.0]), centre + u * (PLATE + gap)
    return T_s, T_p


def measure(robot, peg, sock):
    """Both held parts in the head image: each part's box silhouette fitted to its colour region, starting from where the hands say it is (shape.refine).
    Returns ({kind: T}, {kind: IoU}) or None when a part is not found."""
    q = robot.q_est()
    rgb, K = robot.obs["rgb"]["head"], robot.obs["K"]["head"]
    T_cam = kin.camera_pose("head", q)
    out, fit = {}, {}
    for part, side in ((peg, "right"), (sock, "left")):
        T0 = ik.ee_pose(side, q) @ part.held
        guess = scan.silhouette(part.kind, T0, K, T_cam, rgb.shape[:2], (0, 0, rgb.shape[1], rgb.shape[0]))
        region = shape.held_region(rgb, part.kind, guess)
        if region is None:
            return None
        out[part.kind], fit[part.kind] = shape.refine(part.kind, region, K, T_cam, T0)
    return out, fit


def head_on(robot, point):
    """Head pitch (head_1) that puts `point` in the middle of the head image."""
    K = robot.obs["K"]["head"]
    q = robot.q_est()
    best = min(np.arange(-0.5, 0.6, 0.05), key=lambda h: abs(kin.project(K, kin.camera_pose("head", {**q, "head_1": h}), point[None])[0][1] - 240))
    yield from robot.move({"head_1": float(best), "head_0": 0.0}, steps=20, settle=8)


def assemble(robot, peg, sock, log):
    """Right hand holds the peg, left the socket (back grasps). Socket held still, the peg coaxial 2 cm off (axis turned 30 degrees from base y so that the head camera sees
    both sideways directions); then visual servoing: the head image measures both parts, the peg's sideways / angle error in the socket frame is corrected, again until small;
    straight in, measured again (backed off and corrected when not seated). Then the torso leans (set carried rigidly), both hands straight to the bin, both let go at once."""
    inv = np.linalg.inv
    q0 = {**robot.q_est(), **WORK}
    found = None
    for c in ((0.46, 0.0, 1.05), (0.44, 0.0, 1.08), (0.40, 0.0, 1.05), (0.50, 0.0, 1.05), (0.46, 0.0, 0.98)):
        for yaw in np.radians((0, -15, 15)):                       # axis across (base y): with it the set reaches the bin after the torso lean
            for roll in np.radians((0, 90, 180, 270)):
                T_s, _ = assembly(np.array(c), yaw, roll, 0.0)
                Tl = T_s @ inv(sock.held)
                sl = ik.solve("left", Tl, q0)
                if sl is None:
                    continue
                q = {**q0, **sl}
                sols = []
                for g in (0.08, 0.02, 0.0):
                    s_ = ik.solve("right", assembly(np.array(c), yaw, roll, g)[1] @ inv(peg.held), q)
                    if s_ is None:
                        break
                    sols.append(s_)
                    q = {**q, **s_}
                if len(sols) == 3:
                    found = (np.array(c), yaw, roll, Tl, sl, sols[0])
                    break
            if found:
                break
        if found:
            break
    if found is None:
        log("no insertion pose solves")
        return False
    c, yaw, roll, Tl, sl, sr = found
    rel = {g: inv(assembly(c, yaw, roll, g)[0]) @ assembly(c, yaw, roll, g)[1] for g in (0.08, 0.02, 0.0)}     # the peg in the socket frame at each gap
    yield from robot.reach("right", assembly(c, yaw, roll, 0.08)[1] @ inv(peg.held), settle=10, seed=sr)    # peg out of the way first
    yield from robot.reach("left", Tl, settle=15, seed=sl)
    yield from head_on(robot, c)

    def target(gap):
        """Right-hand pose that puts the peg at `gap` in front of the socket as the hands believe the parts are."""
        q = robot.q_est()
        T_s = ik.ee_pose("left", q) @ sock.held
        return T_s @ rel[gap] @ inv(peg.held)

    # the head-camera servo (measure() in a loop) is off: the grippers hide the parts, the fits mislead and the loop diverged. Open loop on the looks' estimates.
    yield from robot.line({"right": target(0.02)}, settle=10)
    snap(robot, "insert_ready")
    # in with a twist: the peg turns +-4 deg about its own axis while it advances (a square / keyed / D / dual pin caught on the rim finds the angle that drops in),
    # the last 3 mm pushed past seated
    q = robot.q_est()
    T_s_now = ik.ee_pose("left", q) @ sock.held
    wps, qq, n = [], dict(q), 40
    for k in range(1, n + 1):
        g = 0.02 - (0.023 * k / n)
        th = np.radians(4.0 if peg.shape in ("square", "d_flat", "keyed") else 0.0) * np.sin(2 * np.pi * k / 10)     # a round pin needs no turn; dual has one angle only
        Rz = np.eye(4)
        Rz[:2, :2] = [[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]]
        P = T_s_now @ rel[0.0]
        P[:3, 3] = P[:3, 3] - P[:3, 2] * g                                  # the peg's own axis points into the socket: back off by g along it
        sol = ik.solve("right", P @ Rz @ inv(peg.held), qq)
        if sol is None:
            break
        qq.update(sol)
        wps.append(dict(sol))
    if len(wps) == n:
        yield from robot.path(wps, steps_per=4, settle=15)
    else:
        yield from robot.line({"right": target(0.0)}, step=0.002, steps_per=6, settle=20)
    # the socket may have slid back in its grasp while the pin went in, or sit deeper in the hand than estimated (seed 23: 8 mm, the pin stopped 6 mm short and the set
    # came apart in the bin): both hands press 10 mm further towards each other along the axis; once seated the parts just slip in the fingers
    q = robot.q_est()
    u = (ik.ee_pose("left", q) @ sock.held)[:3, 2]                       # socket opening direction (towards the peg)
    T_l, T_r = ik.ee_pose("left", q), ik.ee_pose("right", q)
    T_l[:3, 3] += u * 0.010
    T_r[:3, 3] -= u * 0.010
    yield from robot.line({"left": T_l, "right": T_r}, step=0.001, steps_per=6, settle=15)
    snap(robot, "inserted")
    q = robot.q_est()
    ESTIMATES["peg"], ESTIMATES["socket"] = ik.ee_pose("right", q) @ peg.held, ik.ee_pose("left", q) @ sock.held
    if os.path.exists("/tmp/rt758_dev/STOP_AFTER_INSERT") or os.path.exists("/tmp/rt758_dev/STOP_BEFORE_INSERT"):
        return True
    # bin placement, both hands on the set (one hand alone let the peg slide out of the tilted socket, and reached the bin only over its near wall):
    # carried with the trunk leant at most 0.5 rad (arms reaching out, the set turned about its joint) to a point 13-19 cm over the bin floor, then set down by
    # squatting straight down (trunk angle kept) until the floor holds it; both hands open slowly and back off
    q0 = robot.q_est()
    T_l, T_r = ik.ee_pose("left", q0), ik.ee_pose("right", q0)
    joint = (T_l @ sock.held)[:3, 3] + (T_l @ sock.held)[:3, :3] @ np.array([0, 0, SOCKET_DEPTH])

    def turned(deg, at):
        """World move: the set turned by (about its axis = base y, about vertical, about base x) degrees about its joint, the joint brought to `at`."""
        R = kin.rodrigues([0, 0, 1.0], np.radians(deg[1])) @ kin.rodrigues([1.0, 0, 0], np.radians(deg[2])) @ kin.rodrigues([0, 1.0, 0], np.radians(deg[0]))
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = R, at - R @ joint
        return G

    def over_walls(qq, side):
        """Forearm and gripper above the bin walls (top 0.826 m) where they cross them (a forearm resting on the near wall kept the hand from going down)."""
        for a_, b_ in _arm(side, qq)[1:]:
            for t_ in np.linspace(0, 1, 9):
                p_ = a_ + t_ * (b_ - a_)
                near_wall = (abs(p_[0] - 0.598) < 0.06 and abs(p_[1]) < 0.20) or (abs(abs(p_[1]) - 0.177) < 0.06 and 0.58 < p_[0] < 0.83) or (abs(p_[0] - 0.812) < 0.06 and abs(p_[1]) < 0.20)
                if near_wall and p_[2] < 0.826 + R_ARM + 0.01:
                    return False
        return True

    names = [c for _, _, _, c, _, _ in kin.rig.JOINTS]
    elbows = {sd: kin.Chain(next(nm for nm in names if f"{sd}_arm_3" in nm)) for sd in ("left", "right")}
    # trunk lean up to 1.0 rad (user: bending is fine as long as it is slow; move() caps the torso speed): with the set turned 25 deg about vertical both grippers
    # come inside the side walls and the set goes all the way down; held straight across, the grippers sat on the walls and the set fell the last 7 cm apart
    ELBOW_MIN, LEAN_MAX = 0.90, 1.0                                           # parts stand up to 0.864 m; trunk lean = torso_1 + torso_2 + torso_3
    torsos = [(t1, -2 * t1, t3) for t1, t3 in ((0.6, 1.1), (0.7, 1.2), (0.5, 1.15), (0.4, 1.2), (0.3, 1.1), (0.1, 1.1), (0.2, 1.2), (0.3, 1.3), (0.4, 1.4)) if t3 - t1 <= LEAN_MAX + 1e-6]   # low torso_3 first: it rises while squatting down
    # turns about the set's axis by multiples of 90 deg first: the set lands on a flat face (at 135 it landed on an edge and toppled apart when let go)
    # 135 first (most completed sets in tests); 180 next; never 90: the socket stands on its narrow side, the set is too tall for the torso to set it down
    turns = ((135, 25, 0), (135, -25, 0), (135, 35, 0), (135, -35, 0), (180, 25, 0), (180, -25, 0), (180, 35, 0), (180, -35, 0), (45, 25, 0), (45, -25, 0),
             (0, 25, 0), (0, -25, 0), (-135, 25, 0), (-135, -25, 0), (-45, 25, 0), (-45, -25, 0))
    fails, plan, t_plan = {}, None, time.time()

    def hands_inside(qq):
        """Both grippers inside the bin walls at the release point (so they can follow the set below the rim)."""
        for sd in ("left", "right"):
            T_ = ik.ee_pose(sd, qq)
            for p_ in (T_[:3, 3] - T_[:3, 2] * 0.06, T_[:3, 3] - T_[:3, 2] * (PAD + 0.025)):   # mid-gripper and fingertips (the low part going below the rim);
                if abs(p_[1]) > 0.13 or not 0.62 < p_[0] < 0.79:            # 4 cm inside the walls: the wrist axis alone at 0.15 let the gripper sit on a side wall
                    return False
        return True

    FINGERS_OF = {"left": ("ee_finger_l1", "ee_finger_l2"), "right": ("ee_finger_r1", "ee_finger_r2")}
    finger_chain = {f: kin.Chain(f) for fs in FINGERS_OF.values() for f in fs}

    def set_lowest(qq):
        """The set's lowest corner at least 1 cm below every finger: with a finger lowest (the 135 deg turn put one under the set) the finger met the floor first,
        the set was let go 3-5 cm up, rested on the open finger, then dropped off it and tipped 5-8 mm apart (d_flat seed 2)."""
        T_sk = ik.ee_pose("left", qq) @ sock.held
        T_pg = T_sk @ rel[0.0]
        low_set = min((T[:3, :3] @ np.array([cx * sx / 2, cy * sy / 2, cz * sz]) + T[:3, 3])[2]
                      for T, (sx, sy, sz) in ((T_sk, (0.084, 0.066, 0.039)), (T_pg, (0.072, 0.054, 0.021))) for cx in (-1, 1) for cy in (-1, 1) for cz in (0, 1))
        low_finger = 9.0
        for sd, fs in FINGERS_OF.items():
            tool = -ik.ee_pose(sd, qq)[:3, 2]
            for f in fs:
                o = finger_chain[f].pose(qq)[:3, 3]
                low_finger = min(low_finger, o[2], (o + tool * 0.10)[2])        # 10 cm: with 6 cm the descent still met something 13-15 mm before the set touched
        return low_set < low_finger - 0.025                                  # 2.5 cm: with 1 cm the floor was still met ~14 mm early (the finger pads reach further)

    # stored carries: the grasps are centred and the insertion pose repeats, so the arms start the carry from nearly the same joints every time: a plan found once
    # (here or offline, carry_prefill.py) is replayed instead of searched again (the search took up to 74 s)
    names_c = ik.ARM["left"] + ik.ARM["right"] + ["torso_1", "torso_2", "torso_3"]
    key = f"{c[0]:.2f},{c[1]:.2f},{c[2]:.2f}|{np.degrees(yaw):.0f}|{np.degrees(roll):.0f}"
    stored = _carry_store().get(key, [])
    near = []
    # the stored decisions (where to, how turned, which torso) re-solved for these hands, each IK seeded with the stored joints of that waypoint (a few iterations):
    # replaying the joints themselves would pull the set apart (the two hands are tied through it and the grasp differs by mm / the wrist by 180 deg)
    for e in sorted(stored, key=lambda e: max(abs(e["q0"][n] - q0[n]) for n in names_c)):
        release_e, turn_e, (t1, t2, t3) = tuple(e["release"]), tuple(e["turn"]), e["torso"]
        above = np.array([release_e[0], release_e[1], max(1.05, joint[2])])
        stops = [joint + (above - joint) * a for a in np.linspace(0, 1, 16)[1:]] + [above + (np.array(release_e) - above) * a for a in np.linspace(0, 1, 6)[1:]]
        wps, qq = [], dict(q0)
        for k, (pt, w_e) in enumerate(zip(stops, e["wps"])):
            a = min(1.0, (k + 1) / 15)
            qq.update(torso_1=q0["torso_1"] + a * (t1 - q0["torso_1"]), torso_2=q0["torso_2"] + a * (t2 - q0["torso_2"]), torso_3=q0["torso_3"] + a * (t3 - q0["torso_3"]))
            G = turned(tuple(a * v for v in turn_e), pt)
            seed_e = {**qq, **{n: w_e[n] for n in ik.ARM["left"] + ik.ARM["right"]}} if max(abs(e["q0"][n] - q0[n]) for n in names_c) < np.radians(10) else qq
            sl = ik.solve("left", G @ T_l, seed_e)
            sr = ik.solve("right", G @ T_r, {**seed_e, **sl}) if sl is not None else None
            if sr is None or min(elbows[sd].pose({**qq, **sl, **sr})[2, 3] for sd in elbows) < ELBOW_MIN:
                wps = None
                break
            qq.update(sl)
            qq.update(sr)
            wps.append({nm: qq[nm] for nm in names_c})
        if wps:
            plan, near = (wps, release_e, turn_e, (t1, t2, t3)), [e]
            log(f"carry: stored decision reused ({key}, turn {turn_e}, torso {tuple(round(v, 2) for v in (t1, t2, t3))}) in {time.time() - t_plan:.2f} s")
            break
    for release in ([] if plan else [(x, 0.0, z) for z in (0.90, 0.92, 0.95) for x in (0.68, 0.70, 0.66)]):     # lowest reachable first (0.86 / 0.88 never solved)
        for turn in turns:
            for t1, t2, t3 in torsos:
                # the end first (one IK and every check there): most candidates fail at the end, and building their 20-waypoint path first cost up to 4 min
                qe = {**q0, "torso_1": t1, "torso_2": t2, "torso_3": t3}
                Ge = turned(turn, np.array(release))
                se_l = ik.solve("left", Ge @ T_l, qe)
                se_r = ik.solve("right", Ge @ T_r, {**qe, **se_l}) if se_l is not None else None
                if se_r is None:
                    fails["end ik"] = fails.get("end ik", 0) + 1
                    continue
                qe.update(se_l)
                qe.update(se_r)
                if (min(elbows[sd].pose(qe)[2, 3] for sd in elbows) < ELBOW_MIN or not hands_inside(qe) or not set_lowest(qe)
                        or not (over_walls(qe, "left") and over_walls(qe, "right"))):
                    fails["end checks"] = fails.get("end checks", 0) + 1
                    continue
                above = np.array([release[0], release[1], max(1.05, joint[2])])
                stops = [joint + (above - joint) * a for a in np.linspace(0, 1, 16)[1:]] + [above + (np.array(release) - above) * a for a in np.linspace(0, 1, 6)[1:]]
                wps, qq, ok = [], dict(q0), True
                for k, pt in enumerate(stops):
                    a = min(1.0, (k + 1) / 15)
                    qq["torso_1"] = q0["torso_1"] + a * (t1 - q0["torso_1"])
                    qq["torso_2"] = q0["torso_2"] + a * (t2 - q0["torso_2"])
                    qq["torso_3"] = q0["torso_3"] + a * (t3 - q0["torso_3"])
                    G = turned(tuple(a * v for v in turn), pt)
                    sl = ik.solve("left", G @ T_l, qq)
                    sr = ik.solve("right", G @ T_r, {**qq, **sl}) if sl is not None else None
                    why = None
                    if sr is None:
                        why = "ik"
                    else:
                        qq.update(sl)
                        qq.update(sr)
                        if min(elbows[sd].pose(qq)[2, 3] for sd in elbows) < ELBOW_MIN:
                            why = "elbow"
                        elif not (clear(qq, ("left",)) and clear(qq, ("right",))):
                            why = "body"
                        elif not (over_walls(qq, "left") and over_walls(qq, "right")):
                            why = "wall"
                    if why:
                        ok = False
                        fails[why] = fails.get(why, 0) + 1
                        break
                    wps.append({nm: qq[nm] for nm in ik.ARM["left"] + ik.ARM["right"] + ["torso_1", "torso_2", "torso_3"]})
                if ok and not hands_inside(qq):
                    ok = False
                    fails["hands on walls"] = fails.get("hands on walls", 0) + 1
                if ok and not set_lowest(qq):
                    ok = False
                    fails["finger under the set"] = fails.get("finger under the set", 0) + 1
                if ok:
                    plan = (wps, release, turn, (t1, t2, t3))
                    break
            if plan:
                break
        if plan:
            break
    if plan and not near:                                              # found by the search: keep it for next time
        stored.append({"q0": {n: float(q0[n]) for n in names_c}, "wps": [{n: float(v) for n, v in w.items()} for w in plan[0]], "release": list(plan[1]),
                       "turn": list(plan[2]), "torso": [float(v) for v in plan[3]]})
        _carry_store(key, stored)
    if not plan:
        log(f"bin not reachable with the set (plans failed: {fails}): letting go where it is")
    else:
        yield from robot.path(plan[0], steps_per=8, settle=20)
        log(f"carried the set to {plan[1]} turned {plan[2]} (trunk lean {sum(plan[3]):.2f} rad; planned in {time.time() - t_plan:.1f} s; rejected on the way: {fails})")
        # set down: squat straight down (torso_1 + torso_2 + torso_3 kept), quick to 3 cm over the expected contact, then 2 mm a step until the hands stop following
        q_c = robot.q_est()
        T_e = ik.ee_pose("left", q_c)
        T_sk = T_e @ sock.held
        pts = [T_sk[:3, :3] @ np.array([cx * 0.042, cy * 0.033, cz * 0.039]) + T_sk[:3, 3] for cx in (-1, 1) for cy in (-1, 1) for cz in (0, 1)]
        T_pg = T_sk @ rel[0.0]
        pts += [T_pg[:3, :3] @ np.array([cx * 0.036, cy * 0.027, cz * 0.021]) + T_pg[:3, 3] for cx in (-1, 1) for cy in (-1, 1) for cz in (0, 1)]
        for sd in ("left", "right"):
            T_ = ik.ee_pose(sd, q_c)
            pts.append(T_[:3, 3] - T_[:3, 2] * (PAD + 0.025))
        z_need = min(p_[2] for p_ in pts) - BIN_FLOOR
        yield from robot.wait(15)
        base = ik.ee_pose("left", robot.q_est())[2, 3] - ik.ee_pose("left", q_c)[2, 3]
        went, lag, slow, why = 0.0, 0.0, False, "contact"
        for _ in range(100):
            q_n = dict(q_c)
            h = 0.01
            q_n.update(torso_1=q_c["torso_1"] + h, torso_2=q_c["torso_2"] - 2 * h, torso_3=q_c["torso_3"] + h)
            dzdh = (ik.ee_pose("left", q_n)[2, 3] - ik.ee_pose("left", q_c)[2, 3]) / h
            if dzdh > -0.05:
                why = "squat no longer lowers the hands"
                break
            step = 0.002 if went > z_need - 0.03 else 0.006
            if step == 0.002 and not slow:                                   # the torso lags the quick part by 3-4 cm: let it catch up, new baseline
                slow = True
                yield from robot.wait(30)
                base = ik.ee_pose("left", robot.q_est())[2, 3] - ik.ee_pose("left", q_c)[2, 3]
            h = step / -dzdh
            q_c.update(torso_1=q_c["torso_1"] + h, torso_2=q_c["torso_2"] - 2 * h, torso_3=q_c["torso_3"] + h)
            if q_c["torso_1"] > ik.LIMITS["torso_1"][1] - 0.05 or q_c["torso_2"] < ik.LIMITS["torso_2"][0] + 0.05 or q_c["torso_3"] > ik.LIMITS["torso_3"][1] - 0.05:
                why = "torso at its limit"                                   # seed 2: torso_3 ran out 26 mm short; the hands opened 9 cm up and the peg fell off
                q_c.update(torso_1=q_c["torso_1"] - h, torso_2=q_c["torso_2"] + 2 * h, torso_3=q_c["torso_3"] - h)
                break
            for _ in range(8 if slow else 5):
                yield {n: q_c[n] + robot.off.get(n, 0.0) for n in ("torso_1", "torso_2", "torso_3")}
            went += step
            lag = ik.ee_pose("left", robot.q_est())[2, 3] - ik.ee_pose("left", q_c)[2, 3] - base
            if step == 0.002 and ((lag > 0.004 and went > z_need - 0.01) or lag > 0.012):    # small lags before the expected contact are the torso's, not the floor
                break
            qa = robot.q_est()
            if max(abs(qa[n] - q_c[n]) for n in ("torso_1", "torso_2", "torso_3")) > np.radians(3.0):
                why = "torso held up (the set rests on something)"            # do not keep lowering a target the body cannot follow
                break
        if why != "contact" and z_need - went > 0.008:                        # the rest with both arms, straight down
            rest = z_need - went - 0.004
            q_a = robot.q_est()
            T_l, T_r = ik.ee_pose("left", q_a), ik.ee_pose("right", q_a)
            T_l[2, 3] -= rest
            T_r[2, 3] -= rest
            if (yield from robot.line({"left": T_l, "right": T_r}, step=0.002, steps_per=5, settle=15)):
                went += rest
            else:
                why += f"; the arms could not lower the last {rest * 1000:.0f} mm"
        log(f"set lowered {went * 1000:.0f} mm (expected {z_need * 1000:.0f}; stopped: {why}; hand {lag * 1000:.1f} mm behind)")
        # the torso target back to where the torso really is: left ahead of it (the set held the body up), the torso dropped 15 deg at 250 deg/s the moment the
        # hands let go (the slump seen at every set-down)
        qa = robot.q_est()
        for _ in range(15):
            yield {n: qa[n] + robot.off.get(n, 0.0) for n in ("torso_1", "torso_2", "torso_3")}
    snap(robot, "over_bin")
    if os.path.exists("/tmp/rt758_dev/STOP_BEFORE_RELEASE"):
        return True
    log("release: socket hand opening, cradle stays")
    yield from robot.grip("left", 0.05, steps=40)                         # slowly: a snap open kicked the set
    yield from robot.wait(15)
    snap(robot, "release_open")
    # the cradle opens wide and backs away along the axis (nothing to drag: it never gripped), then both hands straight up out of the bin
    yield from robot.grip("right", 0.05, steps=20)
    T_r3 = ik.ee_pose("right", robot.q_est())
    T_r3[:3, 3] += T_r3[:3, 2] * 0.06
    yield from robot.line({"right": T_r3}, step=0.003, steps_per=2, settle=4)
    log("release: cradle backed off, hands going up")
    T_l3, T_r3 = ik.ee_pose("left", robot.q_est()), ik.ee_pose("right", robot.q_est())
    T_l3[:3, 3] += [0, 0, 0.20]
    T_r3[:3, 3] += [0, 0, 0.20]
    yield from robot.line({"left": T_l3, "right": T_r3}, step=0.006, steps_per=2, settle=5)
    snap(robot, "release_up")
    log("release: going home")
    # home with the fingers still open (closing them on the way back hit the set and flung it), fingers last
    yield from robot.move({n: v for n, v in WORK.items() if not n.startswith("gripper")}, steps=60, settle=5)
    yield from robot.move(dict(WORK), steps=60, settle=5)
    log("set released over the bin")
    return True
