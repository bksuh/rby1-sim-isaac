"""Dev policy: the whole pairing loop. Scan (SAM 3 + part_net + CAD fit), then the planner (planner.py) decides and the skills (skills.py) act until the planner is done or
the clock runs out: pick (both arms at once when it can), look only at unknown shapes, swap / put back on a mismatch, pair -> (stand-in) into the bin. Dashboard shows it all."""
import os

import numpy as np

import grasp

import kin
import planner as PL
import sam_client
import scan
import skills
import viz
from robot import SCAN, WORK, Robot, together

sam_client.start()
ROBOT = Robot()
RESULT = {"events": []}
BUDGET = 115.0                                 # [s] of the 120 s attempt


def log(msg):
    RESULT["events"].append(f"t={ROBOT.obs['time']:5.1f}s {msg}")
    viz.event(msg, ROBOT.obs["time"])


def to_planner(found):
    """Scan estimates -> planner parts: graspable when the back faces up (mating axis down); shape probabilities from part_net (this kind's five, renormalised)."""
    parts = []
    for d in found:
        probs = None
        if "probs" in d:
            k = 0 if d["kind"] == "peg" else 5
            pr = np.array(d["probs"][k:k + 5])
            probs = pr / pr.sum()
        up = bool(d["T"][2, 2] > 0.8)                                     # face-up: taken by a regrasp (top grasp + handover)
        p = PL.Part(len(parts), d["kind"], T=d["T"], probs=probs, graspable=bool(grasp.grasps(d["kind"], d["T"])[0]) or d["kind"] == "socket" or up)      # a fixed grasp; a socket laid on a side first (skills.lay_on_side); peg face-up: the handover
        p.face_up = up
        parts.append(p)
    return parts


def publish(parts):
    q = ROBOT.q_est()
    import ik
    viz.parts([{"kind": p.kind, "T": (ik.ee_pose(p.where, q) @ p.held) if p.where in ("right", "left") else p.T, "face": "", "shape": p.shape or "",
                "where": {"table": "table", "done": "done"}.get(p.where, p.where + " hand")} for p in parts if p.where != "done"])


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=20)
    rgb = ROBOT.obs["rgb"]["head"]
    found = scan.scan(rgb, ROBOT.obs["K"]["head"], kin.camera_pose("head", ROBOT.q_est()), instances=sam_client.parts(rgb))
    parts = to_planner(found)
    RESULT["parts"] = parts
    log("scan: " + ", ".join(map(repr, parts)))
    publish(parts)
    yield from ROBOT.move(dict(WORK), steps=45, settle=5)
    pl = PL.Planner(parts)
    while ROBOT.obs["time"] < BUDGET:
        a = pl.next()
        log(f"plan: {a[0]} " + (str({s: repr(p) for s, p in a[1].items()}) if a[0] == "pick" else str(a[1:]) if len(a) > 1 else ""))
        if a[0] == "done":
            break
        if a[0] == "pick":
            sides = list(a[1])
            ups = [s for s in sides if getattr(a[1][s], "face_up", False) and a[1][s].kind == "peg"]     # a face-up socket is laid on a side in pick()
            for s in ups:                                                # a regrasp needs both hands: alone, before the plain picks
                ok = yield from skills.regrasp(ROBOT, a[1][s], parts, log)
                pl.picked(s, a[1][s], bool(ok))
                if ok:
                    a[1][s].face_up = False
            rest = [s for s in sides if s not in ups]
            # the peg is gripped deep when its socket lies on a side (vertical insertion: the peg drops home, so the fingertips may stand proud of the plate)
            sock_side = True                                       # every socket is now held from the side (laid down first when needed)
            oks = yield from together(*(skills.pick(ROBOT, s, a[1][s], log, deep=(s == "right" and sock_side)) for s in rest))
            for s, ok in zip(rest, oks):
                pl.picked(s, a[1][s], bool(ok))
        elif a[0] == "look":
            got = yield from skills.look(ROBOT, {s: pl.held(s) for s in a[1]}, log)
            for s in a[1]:
                pl.seen(s, got.get(s))
        elif a[0] == "put_down":
            yield from skills.put_down(ROBOT, a[1], pl.held(a[1]), log)
            pl.put(a[1])
        elif a[0] == "assemble":
            # look again right before the horizontal insertion (the parts may have moved in the fingers); the vertical one trusts the grasp (shape and way round were
            # decided from the low side view before it)
            # the horizontal insertion looks again (the parts may have moved in the fingers); the vertical one trusts the head's 6D pose and the grasp, except a keyed pair:
            # its key side is not seen from above, so both mating faces are shown to the other camera once (the CAD edges decide which way round)
            if not getattr(pl.held("left"), "on_side", False) or pl.held("left").shape in ("keyed", "d_flat", "dual"):
                yield from skills.look(ROBOT, {"right": pl.held("right"), "left": pl.held("left")}, log)
            if os.path.exists("/tmp/rt758_dev/STOP_AFTER_LOOK"):
                import ik
                q = ROBOT.q_est()
                skills.ESTIMATES["peg"] = ik.ee_pose("right", q) @ pl.held("right").held
                skills.ESTIMATES["socket"] = ik.ee_pose("left", q) @ pl.held("left").held
                RESULT["q_enc"], RESULT["off"] = dict(ROBOT.obs["q"]), dict(ROBOT.off)
                break
            if getattr(pl.held("left"), "on_side", False):              # socket held from the side: turned opening up, the peg from above
                yield from skills.assemble_upright(ROBOT, pl.held("right"), pl.held("left"), log)
            else:
                yield from skills.assemble(ROBOT, pl.held("right"), pl.held("left"), log)
            pl.assembled()
            if os.path.exists("/tmp/rt758_dev/STOP_AFTER_INSERT") or os.path.exists("/tmp/rt758_dev/STOP_BEFORE_INSERT"):
                RESULT["insert_names"] = (pl.parts, )
                break
        publish(parts)
    RESULT["pairs"] = sum(p.where == "done" for p in parts) // 2
    log(f"finished: {RESULT['pairs']} pairs")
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
    if "q_enc" in RESULT:                                                     # dev: how far our camera / hand poses are from the true ones at that moment
        import kin, ik
        bias = dict(zip(truth["names"], truth["bias"]))
        q_true = {n: v - bias.get(n, 0.0) for n, v in RESULT["q_enc"].items()}
        q_est = {n: v - RESULT["off"].get(n, 0.0) for n, v in RESULT["q_enc"].items()}
        for key in ("head", "left", "right"):
            A, B = kin.camera_pose(key, q_true), kin.camera_pose(key, q_est)
            lines.append(f"POSE ERROR camera {key}: {np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000:.1f} mm, "
                         f"{np.degrees(np.arccos(np.clip((np.trace(A[:3, :3].T @ B[:3, :3]) - 1) / 2, -1, 1))):.2f} deg")
        for side in ("left", "right"):
            A, B = ik.ee_pose(side, q_true), ik.ee_pose(side, q_est)
            lines.append(f"POSE ERROR hand {side}: {np.linalg.norm(A[:3, 3] - B[:3, 3]) * 1000:.1f} mm")
        err = {n: np.degrees(RESULT["off"].get(n, 0.0) - bias[n]) for n in kin.ROTARY}
        lines.append("OFFSET ERROR deg: " + " ".join(f"{n.replace('_arm_', 'A').replace('torso_', 'T').replace('head_', 'H')}:{e:+.2f}" for n, e in err.items()))
        lines.append("TRUE OFFSET deg:  " + " ".join(f"{n.replace('_arm_', 'A').replace('torso_', 'T').replace('head_', 'H')}:{np.degrees(bias[n]):+.2f}" for n in kin.ROTARY))
    if skills.LOOKS and os.path.exists("/tmp/rt758_dev/STOP_AFTER_LOOK"):     # dev: picture of each method's estimate against the truth on the look image
        import error_picture
        import ik as ik_
        q_now = {n: v - RESULT["off"].get(n, 0.0) for n, v in RESULT["q_enc"].items()}
        lines.append(error_picture.draw(skills.LOOKS, truth, out, ee_now={s: ik_.ee_pose(s, q_now) for s in ("left", "right")}))
    ESTS = {}
    for kind, T in skills.ESTIMATES.items():                                  # estimate vs truth at the end (with STOP_AFTER_INSERT: right after seating)
        name = min((n for n in truth["parts"] if n.endswith(kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"]) - T[:3, 3]))
        P = truth["parts"][name]
        w, x, y, z = P["quat"]
        R = np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                      [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])
        dang = np.degrees(np.arccos(np.clip((np.trace(R.T @ T[:3, :3]) - 1) / 2, -1, 1)))
        ESTS[kind] = (np.array(P["pos"]), R, T)
        lines.append(f"ESTIMATE {kind} ({name}): position off {(np.array(P['pos']) - T[:3, 3]) * 1000} mm, rotation off {dang:.1f} deg, true axis {R[:, 2].round(2)} est {T[:3, 2].round(2)}")
    if len(ESTS) == 2:                                                        # what matters: the peg relative to the socket, true vs believed
        def rel(Ts, Tp):
            return np.linalg.inv(Ts) @ Tp
        def mk(pos, R):
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R, pos
            return T
        rt = rel(mk(*ESTS["socket"][:2]), mk(*ESTS["peg"][:2]))
        re = rel(ESTS["socket"][2], ESTS["peg"][2])
        dp = (rt[:3, 3] - re[:3, 3]) * 1000
        dang = np.degrees(np.arccos(np.clip((np.trace(rt[:3, :3].T @ re[:3, :3]) - 1) / 2, -1, 1)))
        lines.append(f"RELATIVE peg in socket frame: off x {dp[0]:+.1f} y {dp[1]:+.1f} mm (lateral; clearance 3), z {dp[2]:+.1f} mm (axial), rotation {dang:.1f} deg")
    for s in ("round", "square", "d_flat", "keyed", "dual"):                 # completed set: both in the bin, still joined (peg axis against the socket's, 6 cm apart)
        P, S = truth["parts"][s + "_peg"], truth["parts"][s + "_socket"]
        inbin = lambda p: 0.60 < p["pos"][0] < 0.81 and abs(p["pos"][1]) < 0.17 and p["pos"][2] < 0.9
        d_ = np.linalg.norm(np.array(P["pos"]) - np.array(S["pos"]))
        if not (inbin(P) or inbin(S)):
            if d_ < 0.15:                                                    # still held together (a STOP run): how far from seated
                lines.append(f"PAIR {s}: origins {d_ * 1000:.0f} mm apart (60 seated), not in the bin")
            continue
        def zax(qt):
            w, x, y, z = qt
            return np.array([2 * (x * z + w * y), 2 * (y * z - w * x), 1 - 2 * (x * x + y * y)])
        d = np.linalg.norm(np.array(P["pos"]) - np.array(S["pos"]))
        joined = inbin(P) and inbin(S) and abs(d - 0.060) < 0.006 and zax(P["quat"]) @ zax(S["quat"]) < -0.97
        lines.append(f"SET {s}: peg in bin {inbin(P)}, socket in bin {inbin(S)}, origins {d * 1000:.0f} mm apart (60 seated), axes {zax(P['quat']) @ zax(S['quat']):+.2f} -> "
                     f"{'COMPLETED' if joined else 'not completed'}")
    if "parts" in RESULT:                          # what the scan said vs the truth (nearest true part of the kind)
        for p in RESULT["parts"]:
            if p.T is None or p.where != "table" or hasattr(p, "T_grasp"):      # moved (in a hand, in the bin, put back): the nearest part to its old spot says nothing
                lines.append(f"  {p!r}: moved")
                continue
            name = min((n for n in truth["parts"] if n.endswith(p.kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"][:2]) - p.T[:2, 3]))
            lines.append(f"  {p!r}: true {name}" + ("" if p.shape is None else " RIGHT" if name.startswith(p.shape + "_") else " WRONG"))
    return "\n".join(lines)
