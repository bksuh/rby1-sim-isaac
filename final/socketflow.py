"""Bench script: the socket phase on the full ten-part table, as the seed lays it. Scan (truth poses for now); face-up sockets go straight into the bin's
left slots by the left arm; when two are not in yet, a face-down socket is passed to the right arm in front of the chest (frontal handover) and set in a
right slot. Picks open the fingers only a little wider than the block and check the way down against the neighbours. Pegs are not touched.
  python3 final/dev_job.py final/socketflow.py --bench --arg seed=1"""
import importlib
import json
import pathlib
import time

import numpy as np


def run(bench, job):
    importlib.invalidate_caches()
    import benchkit
    import curobo_client
    import dev_run
    import grasp
    import ik
    import motion_client
    import robot as RB
    import rviz_live
    import skills
    for m in (benchkit, curobo_client, grasp, ik, motion_client, rviz_live, skills):
        importlib.reload(m)
    from layout import TABLE
    from scipy.spatial.transform import Rotation as R
    inv = np.linalg.inv
    seed = int(job.get("seed", 1))
    dev_run.reset(bench, seed, test=True)
    out = []
    kit = benchkit.Kit(bench, out)
    rviz_live.write(targets={}, stations={})                           # nothing left over from earlier benches in RViz
    import stereo_client
    import stereo_view
    from rig import STEREO
    stereo_client.start()

    import itertools
    import cv2
    import sam_client
    import scan
    import shape as shape_mod
    import stereo6d
    sam_client.start()
    GT = kit.true_T                                                    # the simulator's truth: ONLY to log how far the estimates are off
    EST, HOLD = {}, {}                                                 # parts as perceived (head stereo + CAD fit); parts in a hand: (hand, pose in the hand)
    FAR = np.eye(4)
    FAR[:3, 3] = (5.0, 5.0, -5.0)

    def rest_of(T):
        z = T[2, 2]
        if z > 0.9:
            return "up"
        if z < -0.9:
            return "down"
        return "side" if abs(T[2, :3] @ np.array([0.084, 0.066, 0.039])) / 2 < 0.04 else "standing"

    def match_gt(xy, kind="socket"):
        """(real name, true pose, xy distance mm) of the nearest real part of that kind: evaluation only, names ignored."""
        d_, m_ = min((np.hypot(*(GT(m)[:2, 3] - xy)), m) for m in kit.PARTS if m.endswith("_" + kind))
        return m_, GT(m_), d_ * 1000

    def holding(side, width):
        fa_, fb_ = RB.FINGERS[side]
        qn_ = kit.q_now()
        return min(abs(qn_[fa_]), abs(qn_[fb_])) > width / 2 - 0.008     # closed on a part: the fingers stop at its faces

    def est_T(n):
        if n in HOLD:
            s_, h_ = HOLD[n]
            return ik.ee_pose(s_, kit.q_now()) @ h_
        return EST.get(n, FAR)
    kit.true_T = est_T                                                 # every planning step reads the estimates from here on

    def look(why):
        """Head stereo look, no CAD fitting: FoundationStereo depth (published to RViz), SAM masks, and from each mask's points the part's pose
        directly: top height -> how it lies (39 mm flat, 66 mm on its side, 84 mm standing), the top face's min-area rectangle -> centre and yaw,
        a hole in a flat top -> opening up (else down); a side opening from the dark hole in the image. Names are only labels kept from look to look
        (which socket is which is read in the bin later). Parts in a hand are left alone."""
        t_ = time.time()
        kit.note = f"stereo: {why}"
        left, right, _, K, T_cam = stereo_view.capture(bench)
        small = left.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        Ks = K.copy()
        Ks[:2] /= 2
        Ks[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5

        def both():                                                    # depth and masks at the same time (the masks need only the colour image)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(2) as ex:
                f_d = ex.submit(stereo_client.depth, left, right, K, STEREO["head"])
                f_m = ex.submit(sam_client.parts, small)
                return f_d.result(), f_m.result()
        depth, inst = kit.wait(both)
        rviz_live.cloud(depth, left, K, T_cam)
        import part_net
        preds = kit.wait(sam_client.classify, [part_net.crop(small, d["mask"]) for d in inst])   # part_net: which way each part's mating axis points (camera frame)
        dets = []
        for d, pr in zip(inst, preds):
            ax_w = T_cam[:3, :3] @ np.asarray(pr["axis"], float)
            ax_w /= max(1e-9, np.linalg.norm(ax_w))
            mk = cv2.erode(cv2.resize(d["mask"].astype(np.uint8), (1280, 960), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
            pts = stereo6d.cloud(depth, K, T_cam, mk)
            pts = pts[(pts[:, 2] > TABLE + 0.003) & (pts[:, 2] < TABLE + 0.15)]
            if len(pts) < 50:
                continue
            z_top = float(np.percentile(pts[:, 2], 97))
            top = pts[pts[:, 2] > z_top - 0.006]
            (cx, cy), (w_, l_), ang = cv2.minAreaRect((top[:, :2] * 1000).astype(np.float32))
            if d["kind"] == "peg":                                     # pegs: obstacles only (a box where it lies)
                a_ = np.radians(ang)
                ex = np.array([np.cos(a_), np.sin(a_), 0.0]) if w_ >= l_ else np.array([-np.sin(a_), np.cos(a_), 0.0])
                T = np.eye(4)
                T[:3, :3] = np.column_stack([ex, np.cross([0, 0, 1.0], ex), [0, 0, 1.0]])
                T[:3, 3] = [cx / 1000, cy / 1000, TABLE]
                dets.append(("peg", T, "?"))
                continue
            # how it lies: the top height snapped to the box's three sizes (39 / 66 / 84 mm)
            h = z_top - TABLE
            H = min((0.039, 0.066, 0.084), key=lambda v_: abs(v_ - h))
            half = {0.039: (0.042, 0.033, 0.0195), 0.066: (0.042, 0.0195, 0.033), 0.084: (0.033, 0.0195, 0.042)}[H]   # along (long footprint, short footprint, up)
            body = pts[pts[:, 2] > TABLE + 0.008]

            def resid(x_, pts_=body, half_=np.array(half), H_=H):
                cxx, cyy, yw = x_
                Rz = np.array([[np.cos(yw), -np.sin(yw), 0], [np.sin(yw), np.cos(yw), 0], [0, 0, 1.0]])
                q_ = np.abs((pts_ - [cxx, cyy, TABLE + H_ / 2]) @ Rz) - half_
                dist = np.linalg.norm(np.maximum(q_, 0.0), axis=1) + np.minimum(q_.max(axis=1), 0.0)
                return np.clip(np.abs(dist), 0, 0.008)                 # distance to the box surface, truncated at 8 mm
            from scipy.optimize import least_squares
            fits_ = []
            for yw0 in (np.radians(ang), np.radians(ang) + np.pi / 2):  # both ways round: the long side is never taken for the short one
                r_ = least_squares(resid, [cx / 1000, cy / 1000, yw0], loss="huber", f_scale=0.003, max_nfev=60)
                fits_.append((float(np.sum(r_.fun ** 2)), r_.x))
            cxx, cyy, yw = min(fits_, key=lambda f_: f_[0])[1]
            ex, ey = np.array([np.cos(yw), np.sin(yw), 0.0]), np.array([-np.sin(yw), np.cos(yw), 0.0])
            c = np.array([cxx, cyy, 0.0])
            T = np.eye(4)
            if H == 0.039:                                             # flat: opening up or down
                rel = (pts[:, :2] - c[:2]) @ np.column_stack([ex[:2], ey[:2]])
                core = pts[(np.abs(rel[:, 0]) < 0.025) & (np.abs(rel[:, 1]) < 0.018)]
                deep = float(np.mean(core[:, 2] < TABLE + 0.028)) if len(core) > 20 else 0.05
                if deep > 0.15:
                    hole = True                                        # a hole seen in the depth: sure
                elif deep < 0.02:
                    hole = False                                       # a solid top: sure
                else:
                    hole = ax_w[2] > 0 if abs(ax_w[2]) > 0.3 else deep > 0.06   # part_net decides the unclear ones
                z = np.array([0, 0, 1.0 if hole else -1.0])
                T[:3, :3] = np.column_stack([ex, np.cross(z, ex), z])
                T[:3, 3] = [c[0], c[1], TABLE if hole else TABLE + 0.039]
                rest_ = "up" if hole else "down"
            else:                                                      # on its side (66 tall: socket y up) or standing (84 tall: socket x up)
                up = np.array([0, 0, 1.0])
                cands = []
                for sgn in (1.0, -1.0):
                    z = sgn * ey                                       # the opening axis along the short (39 mm) side of the footprint
                    if H == 0.066:
                        x_, y_ = ex, np.cross(z, ex)
                        if y_ @ up < 0:
                            x_, y_ = -ex, np.cross(z, -ex)
                    else:
                        y_, x_ = ex, np.cross(ex, z)
                        if x_ @ up < 0:
                            y_, x_ = -ex, np.cross(-ex, z)
                    Tc = np.eye(4)
                    Tc[:3, :3] = np.column_stack([x_, y_, z])
                    Tc[:3, 3] = c + np.array([0, 0, TABLE + H / 2]) - 0.0195 * z
                    cands.append(Tc)
                pick_ = 0 if cands[0][:3, 2] @ ax_w >= cands[1][:3, 2] @ ax_w else 1   # the opening the way part_net's axis points
                T = cands[pick_]
                rest_ = "side" if H == 0.066 else "standing"
            dets.append(("socket", T, rest_))
        # names: kept from the last look by position (labels only), new ones get a free label
        for kind in ("socket", "peg"):
            free_names = [f"{sh}_{kind}" for sh in shape_mod.SHAPES if f"{sh}_{kind}" not in HOLD]
            prev = {n: EST[n] for n in free_names if n in EST}
            taken = set()
            for kd, T, rest_ in sorted(dets, key=lambda d_: d_[1][0, 3]):
                if kd != kind:
                    continue
                near = sorted(((np.linalg.norm(Tp[:2, 3] - T[:2, 3]), n) for n, Tp in prev.items() if n not in taken))
                n = near[0][1] if near and near[0][0] < 0.05 else next((m for m in free_names if m not in taken and m not in prev), None)
                if n is None:
                    continue
                taken.add(n)
                EST[n] = T
        rows = []
        for n, T in sorted(EST.items()):
            if n in HOLD or not n.endswith("_socket"):
                continue
            m_, Tt, dd = match_gt(T[:2, 3])
            yaw_e = np.degrees(np.arccos(np.clip(abs(T[:3, 0] @ Tt[:3, 0]), 0, 1)))
            rows.append(f"{m_.rsplit('_', 1)[0]} {dd:.0f}mm/{yaw_e:.0f}deg {rest_of(T)}{'' if rest_of(T) == rest_of(Tt) else '!=' + rest_of(Tt)}")
        out.append("      [sockets seen vs the nearest real one (log only): " + "; ".join(rows) + "]")
        # how far off (log only): each estimate against the nearest true part of its kind
        errs, flips = [], 0
        for n, T in EST.items():
            if n in HOLD:
                continue
            kind = n.rsplit("_", 1)[1]
            tru = min((GT(m) for m in kit.PARTS if m.endswith(kind)), key=lambda Tt: np.linalg.norm(Tt[:2, 3] - T[:2, 3]))
            errs.append(np.linalg.norm(tru[:2, 3] - T[:2, 3]) * 1000)
            if kind == "socket" and rest_of(T) != rest_of(tru):
                flips += 1
        out.append(f"   (stereo: {why}: {len(dets)} parts in {time.time() - t_:.1f} s; vs the truth (log only): xy median {np.median(errs) if errs else float('nan'):.1f} mm, "
                   f"max {max(errs) if errs else float('nan'):.1f} mm, socket rest wrong {flips})")

    kp0, kd0 = (np.asarray(v, np.float32).ravel() for v in bench.arm.get_gains())
    KP_X = {"arm": 5.0, "torso": 4.0}                                  # stiffer joint drives (allowed by the TA): the arm sags ~5x less under its own and the part's weight
    kx = np.array([KP_X["arm"] if "_arm_" in n else KP_X["torso"] if n.startswith("torso") else 1.0 for n in kit.names], np.float32)
    if job.get("stiff", "1") != "0" and kp0[kit.names.index("left_arm_0")] < 2000:     # not twice
        bench.arm.set_gains(kps=(kp0 * kx)[None], kds=(kd0 * np.sqrt(kx))[None])
    curobo_client.start()
    names = kit.names
    HEAD = {k: v for k, v in RB.SCAN.items() if k.startswith("head")}  # the head pitched down at the table the whole time (stereo looks)
    full = np.array([{**RB.WORK, **HEAD}.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(30)
    t0, wall0 = bench.ticks, time.time()
    q = kit.q_now()
    look("scan")
    TORSOS = [(sq, lean) for lean in (0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]
    TORSO_KEYS = ("torso_1", "torso_2", "torso_3")
    HOME_KEYS = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)   # home means the torso too (arm joints alone on a leaning torso hit the table parts)
    SLOTS = {sd: [tuple(skills.SLOTS[sd]), tuple(skills.SLOTS[sd + "2"])] for sd in ("left", "right")}   # each hand's two slots, the inner one first
    GOAL = 4
    HO_AXES = tuple(job.get("ho_axes", "yx"))                          # the pair A takes for a handover (B gets the other)           # the same slots RViz draws as guides (skills.SLOTS)
    used = []

    def free_of(sd):
        return [sl for sl in SLOTS[sd] if sl not in used]
    H = np.array([0.42, 0.0, 1.05])                                    # the handover spot, in front of the chest

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    def arm_goal(side, sol):
        return {**{k: sol[k] for k in kit.ARM[side]}, **{k: sol[k] for k in TORSO_KEYS}}

    GRIP_PAD = 0.037                                                   # pad centre above the table (the fingertip is 25 mm lower): not too deep
    RELEASE_UP = 0.012                                                 # let go this far above the bin floor (no stamping on it)
    SAG = np.array([0.0, 0.0, 0.0])                                    # calibration knob: aim offset for the release (zero: stiff drives + the touch-up over the slot)
    PICK_GAP = 0.010                                                   # fingers open 6 mm wider than the block on each side when picking

    def ajar(side, width, gap=0.012):
        """Fingers just wider than the block: the neighbours stay clear."""
        a, b = RB.FINGERS[side]
        return {a: -(width / 2 + gap), b: width / 2 + gap}

    # ---- pick from above on a horizontal pair of side faces
    SLIPPED = set()                                                    # (socket, pair) it slipped out of once: not that pair again

    def grasp_plan(side, name, qb, torsos=None, quiet=False, axes=("x", "y"), skip=()):
        """A top grasp for `side` on `name` from joint values qb (the other arm as in qb): (axis, width, Tg, Tp, q_pre, off) or None. Nothing moves."""
        T0 = kit.true_T(name)
        Rm, o = T0[:3, :3], T0[:3, 3]
        up_ = Rm[2, 2] > 0.8

        def top_on(axis_, standoff=0.0, off=0.0):
            """Top grasps closing along axis_, the pads moved `off` along the faces (off-centre: away from a neighbour)."""
            c0 = Rm @ grasp.AXES[axis_]
            along = np.cross([0, 0, 1.0], c0 - c0[2] * np.array([0, 0, 1.0]))   # horizontal, across the closing axis
            along /= np.linalg.norm(along)
            pads = o + Rm @ np.array([0, 0, grasp.TOP_PADS["socket"] if up_ else grasp.MID["socket"]]) + off * along
            h_ = abs(Rm[2, :]) @ np.array([0.084, 0.066, 0.039])      # how tall it stands
            pads[2] = TABLE + max(GRIP_PAD, h_ - 0.022)                # flat: the top ~70 % (fingertips 12 mm up); tall: 22 mm below its top (the palm clears it)
            c = Rm @ grasp.AXES[axis_]
            c = c - c[2] * np.array([0, 0, 1.0])
            c /= np.linalg.norm(c)
            return [grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, standoff) for sg in (1.0, -1.0)]

        kit.plan("set_ignore", [name])
        choice, rejected = None, []
        OFFS = {"x": (0.0, 0.012, -0.012), "y": (0.0, 0.015, -0.015, 0.025, -0.025)}   # pads along the 66 / 84 mm faces
        cands = [(axis, off) for axis in axes for off in OFFS[axis]]   # x pair first: fingers along the row, clear of the neighbours
        cross = (T0[1, 3] > 0.02) if side == "right" else (T0[1, 3] < -0.02)   # this hand over the other hand's half of the table
        oh = {}                                                        # the other arm per torso candidate, worked out once

        def other_for(t):
            if t not in oh:
                oh[t] = other_home(with_torso(qb, t), side, park=cross)
            return oh[t]
        fallback = None                                                # a descent clear only by the 5 mm margin: used if none clears the full 15 mm
        for axis, off in sorted(cands, key=lambda c: (abs(c[1]) > 0, axes.index(c[0]), abs(c[1]))):   # centred first (preferred pair first), then off-centre
            if (axis, round(off, 3)) in skip or (name, axis) in SLIPPED:   # tried for real: the hand was stopped / it slipped out
                continue
            width = grasp.WIDTH["socket"][axis]
            for Tg, Tp in zip(top_on(axis, 0.0, off), top_on(axis, 0.12, off)):   # come in 12 cm above: clear of standing neighbours
                for t in (torsos or TORSOS):
                    qt = other_for(t)
                    if qt is None:
                        continue
                    qt = {**qt, **ajar(side, width, PICK_GAP)}
                    sp = ik.solve(side, Tp, qt)
                    if sp is None:
                        continue
                    path = kit.plan("straight", side, {**qt, **sp}, Tp, Tg, 0.01)
                    if path is None:
                        continue
                    kit.plan("set_tight", False)
                    clash = kit.plan("hits", {**qt, **sp})
                    if clash:                                          # the top of the descent needs the full margin (the way to it)
                        rejected.append(f"{axis}{off * 1000:+.0f}mm above: {clash}")
                        break
                    if kit.plan("trajectory", {**qt, **sp}, {side: path}, None, 1.0, 1.0 / 60, 1.0) is not None:
                        choice = (axis, width, Tg, Tp, {**qt, **sp}, off)   # clear by 15 mm all the way down
                        break
                    kit.plan("set_tight", True)
                    ok_t = kit.plan("trajectory", {**qt, **sp}, {side: path}, None, 1.0, 1.0 / 60, 1.0) is not None
                    if not ok_t:
                        rejected.append(f"{axis}{off * 1000:+.0f}mm: {kit.plan('last_hit')}")
                    kit.plan("set_tight", False)
                    if ok_t and fallback is None:
                        fallback = (axis, width, Tg, Tp, {**qt, **sp}, off)
                    break                                              # this approach decided (fingers / gripper body vs the neighbours)
                if choice:
                    break
            if choice:
                break
        choice = choice or fallback
        kit.plan("set_tight", False)
        if not quiet and rejected and choice is None:
            out.append(f"   {name}: grasps rejected (neighbours): " + "; ".join(rejected))
        if not quiet and choice is None:
            out.append(f"   {name}: no grasp from above that clears the neighbours")
        return choice

    def pick(side, name, other_goal=None, axes=("x", "y"), to_slot=False, first=None):
        nonlocal q
        kit.obstacles([name])
        o_ = "right" if side == "left" else "left"
        other_goal = other_goal or {k: RB.WORK[k] for k in kit.ARM[o_]}   # the other arm goes home on the same move (no separate trip)
        skip = set()
        for attempt in range(3):                                       # a grasp the hand is physically stopped on: the next candidate (off-centre / other pair)
            if attempt:
                kit.obstacles([name])                                  # a stopped try may have nudged a part
            choice = first if (attempt == 0 and first is not None) else grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=attempt > 0)
            while choice is not None and to_slot and not place_ok(side, name, choice):   # a grasp it could not then set in a slot: not that one
                skip.add((choice[0], round(choice[5], 3)))
                choice = grasp_plan(side, name, {**q, **other_goal}, axes=axes, skip=skip, quiet=True)
            if choice is None:
                return None
            axis, width, Tg, Tp, q_pre, off = choice
            if off:
                out.append(f"   {name}: grasped {off * 1000:+.0f} mm off centre on its {axis} pair (neighbours)")
            kit.note = f"{side}: pick {name} on its {axis} pair"
            goal = arm_goal(side, q_pre)
            goal.update({k: q_pre[k] for k in kit.ARM[o_]})            # the other arm as planned (home hand pose / parked), not home joints on a leaning torso
            q, ok = kit.go(q, goal, {**ajar(side, width, PICK_GAP)})
            if not ok:
                out.append(f"   {name}: no path to over it")
                return None
            kit.comp.clear()
            kit.arrive(q, [side], tol=0.004, rounds=4)                 # only drives if the hand is off (no fixed pause)
            kit.plan("set_tight", True)
            q, ok = kit.straight(q, side, Tp, Tg, ajar(side, width, PICK_GAP), tmin=0.35)
            kit.arrive(q, [side], rounds=2)                            # a short touch-up only: pushing on (offsets winding up) would shove a part it rests on
            short = np.linalg.norm(ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3])
            if short > 0.005:
                T_s = kit.true_T(name)
                out.append(f"   {name}: hand stopped {short * 1000:.0f} mm short of the grasp (not closing), trying another grasp "
                           f"[socket axis z {T_s[2, 2]:+.3f}, base {(T_s[2, 3] - TABLE) * 1000:+.1f} mm, hand off {np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3]) * 1000, 1)}]")
                kit.comp.clear()
                E_b = ik.ee_pose(side, q)
                E_b[2, 3] = Tp[2, 3]
                q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, ajar(side, width, PICK_GAP), step=0.015)
                kit.plan("set_tight", False)
                skip.add((axis, round(off, 3)))
                continue
            q = kit.drive(q, {**q, **kit.closed(side, width)}, 10)
            bench.advance(6)
            held_g = inv(ik.ee_pose(side, kit.q_now())) @ est_T(name)   # the part in the hand, from its estimated pose at the grasp
            for lift in (0.18, 0.12, 0.08):                            # well up before turning anywhere (standing neighbours are 84 mm tall), as high as the arm reaches
                E_up = ik.ee_pose(side, q)
                E_up[2, 3] += lift
                if kit.plan("straight", side, q, ik.ee_pose(side, q), E_up, 0.015):
                    break
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_up, kit.closed(side, width), step=0.015, tmin=0.3)
            kit.plan("set_tight", False)
            if holding(side, width):
                HOLD[name] = (side, held_g)
                return axis, width, held_g
            fa_, fb_ = RB.FINGERS[side]
            out.append(f"   {name}: slipped out on its {axis} pair, trying the other grasp "
                       f"[hand at the grasp was {short * 1000:.1f} mm off, fingers closed to {abs(kit.q_now()[fa_]) * 1000:.0f}/{abs(kit.q_now()[fb_]) * 1000:.0f} mm (part half-width {width * 500:.0f})]")   # let go, the next candidate
            SLIPPED.add((name, axis))
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            E_off = ik.ee_pose(side, q)
            E_off[2, 3] += 0.08
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_off, kit.opened(side), step=0.015)
            skip |= {(axis, round(o_, 3)) for o_ in (0.0, 0.012, -0.012, 0.015, -0.015, 0.025, -0.025)}   # that whole pair
        return None

    def other_home(qq, side, park=False):
        """qq with the other arm holding its home hand pose (the world pose it has at home), whatever the torso: home joints on a leaning torso would
        put that hand down into the table parts. park: that hand moved out (and up) to its own side, clear of work over its half of the table.
        None if no IK (the caller drops that candidate)."""
        o_ = "right" if side == "left" else "left"
        E_o = ik.ee_pose(o_, {**qq, **{k: RB.WORK[k] for k in kit.ARM[o_] + list(TORSO_KEYS)}})
        if park:
            E_o = E_o.copy()
            E_o[1, 3] += 0.18 if o_ == "left" else -0.18
            E_o[2, 3] += 0.05
        s_o = ik.solve(o_, E_o, {**qq, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, iters=300)
        return {**qq, **s_o} if s_o else None

    # ---- set a held socket (opening up) in a free slot on this arm's side
    SLOT_IK_F = pathlib.Path(__file__).with_name("canned") / "slot_ik.json"
    SLOT_IK = json.loads(SLOT_IK_F.read_text()) if SLOT_IK_F.exists() else {}   # slot_ik_table.py: one solved pose per (hand, slot, yaw, closing axis)
    ROUTES_F = pathlib.Path(__file__).with_name("canned") / "place_routes.json"
    ROUTES = json.loads(ROUTES_F.read_text()) if ROUTES_F.exists() else {}     # routes that worked before: replayed, not planned again

    def place(side, name, width, held, other_goal=None, lead=None, tag="direct", also_held=()):
        nonlocal q
        if other_goal is None and not also_held:                       # the other hand goes home on the same move (as can_place assumed)
            other_goal = {k: RB.WORK[k] for k in kit.ARM["right" if side == "left" else "left"]}
        kit.obstacles([name, *also_held])                              # what the hands hold is not an obstacle
        free = free_of(side)                                           # each hand its own two slots only (never across the body)

        yaws = (0.0, np.pi)                                            # the socket's long side (84 mm) always along base x: fingers fit whichever pair is held
        other = "right" if side == "left" else "left"
        lead = {s_: p_ for s_, p_ in (lead or {}).items() if p_}
        q_s = dict(q)                                                  # where the lead-in (A backing off, B turning it up) ends
        for s_, p_ in lead.items():
            q_s.update({k: p_[-1][k] for k in kit.ARM[s_]})
        moving = kit.ARM[side] + list(TORSO_KEYS)
        kit.note = f"{side}: {name} to a slot"
        cands = []
        for slot in free:
            per = []
            for yaw in yaws:
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held)
                E_pl[:3, 3] += SAG                                     # the hand ends this much off its target at the bottom (gravity sag, frozen while moving)
                key = f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{tag}"
                c = ROUTES.get(key)
                if c and max(abs(c["start"][k] - q_s[k]) for k in c["start"]) < 0.1:
                    per.append((0.0, slot, yaw, T_slot, E_pl, key, None))
                    continue
                sol, tabled = None, False
                for cl_ in ("x", "y"):                                 # the table's pose for this slot first: a solved pose a few mm away always converges
                    t_ = SLOT_IK.get(f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{cl_}")
                    if t_ is None or sol is not None:
                        continue
                    seed_ = {**q_s, **(other_goal or {}), **t_}
                    sol = ik.solve(side, E_pl, seed_, iters=150)
                    if sol is not None:
                        q_pl = other_home({**seed_, **sol}, side)
                        sol = sol if q_pl is not None else None
                        sol, tabled = (sol, True) if q_pl is not None else (None, False)
                if sol is None:
                    sol = ik.solve(side, E_pl, {**q_s, **(other_goal or {})}, iters=150)   # local IK from where the arm is: same wrist branch, no swinging round
                    if sol is not None:
                        q_pl = {**q_s, **(other_goal or {}), **sol}
                home_arm = {k: RB.WORK[k] for k in kit.ARM[side]}
                seeds_x = [{k: RB.WORK[k] for k in TORSO_KEYS}, {**home_arm, **{k: RB.WORK[k] for k in TORSO_KEYS}}] + \
                          [{**home_arm, **{k: v for k, v in with_torso({}, t_).items()}} for t_ in TORSOS]   # upright torso first, then leaning (a handover is done upright: the bin needs a lean)
                for seed_x in (seeds_x if not (cands or per) else []):  # one combination solved already: no long search for the others
                    if sol is not None:
                        break
                    seed_ = {**q_s, **(other_goal or {}), **seed_x}
                    sol = ik.solve(side, E_pl, seed_, iters=150)
                    if sol is not None:
                        q_pl = other_home({**seed_, **sol}, side)
                if sol is None and not (cands or per):
                    sol = kit.wait(curobo_client.ik, q_s, {f"ee_{side}": E_pl, f"ee_{other}": ik.ee_pose(other, {**q_s, **(other_goal or {})})})
                    if sol is not None:
                        q_pl = {**q_s, **{k: v for k, v in sol.items() if k in q}}   # other arm as IK solved it (torso may differ)
                if sol is None:
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: no IK; hand would be at {np.round(E_pl[:3, 3], 3)}, tool {np.round(-E_pl[:3, 2], 2)}, closing {np.round(E_pl[:3, 0], 2)})")
                    continue
                roll = f"{side}_arm_6"                                 # the wrist roll only spins the hand in place: allowed further than the arm joints
                travel = max(abs(q_pl[k] - q_s[k]) * (0.6 if k == roll else 1.0) for k in moving)
                if travel > 2.0 and not tabled:                        # a joint swinging > ~115 deg: the arm going round (a table pose is a sane one, near home)
                    big = {k: round(float(np.degrees(q_pl[k] - q_s[k]))) for k in moving if abs(q_pl[k] - q_s[k]) > 1.0}
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: IK needs a {np.degrees(travel):.0f} deg swing {big}, skipped)")
                    continue
                per.append((travel, slot, yaw, T_slot, E_pl, key, q_pl))
            cands += sorted(per, key=lambda c_: c_[0])                 # own slot first; within it the yaw that turns the arm least
        for travel, slot, yaw, T_slot, E_pl, key, q_pl in cands:
            E_pp = E_pl.copy()
            E_pp[2, 3] += 0.10
            c = ROUTES.get(key)
            if q_pl is None:
                wps = [{**q_s, **w} for w in c["wps"]]
                down = [{**q_s, **w} for w in c["down"]]
                dn = kit.plan("straight", side, wps[-1], ik.ee_pose(side, wps[-1]), E_pl, 0.01)   # this grip's own way down from the replayed top
                if dn:
                    down = dn
                fresh = False
                out.append(f"      (slot {slot}: saved route replayed)")
            else:
                up = kit.plan("straight", side, q_pl, E_pl, E_pp, 0.01)    # the vertical descent, worked out before moving (never let go in the air)
                if up is None:
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: no straight descent)")
                    continue
                keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                wps = kit.route(q_s, {k: up[-1][k] for k in keys})
                if wps is None:
                    continue
                span = max(max(w[k] for w in wps) - min(w[k] for w in wps) - abs(up[-1][k] - q_s[k]) for k in keys)
                if span > 0.6:                                         # the planner wandered (a joint swinging out and back): not this route
                    out.append(f"      (slot {slot} yaw {np.degrees(yaw):.0f}: path detours {np.degrees(span):.0f} deg, skipped)")
                    continue
                down = up[::-1][1:] + [q_pl]
                fresh = True
            kit.note = f"{side}: {name} to slot {slot}"
            segs = {s_: lead.get(s_, []) + wps for s_ in ("left", "right")}   # lead-in and transfer on one spline: no stop in between
            q2 = kit.move(q, segs, {**kit.closed(side, width), **(kit.opened(other) if lead else {})})
            if q2 is q:
                ROUTES.pop(key, None)
                continue
            kit.arrive(q2, [side], tol=0.0015, rounds=3)               # a short closed-loop touch-up over the slot: the descent then lands within ~1 mm
            q = kit.move(q2, {side: down}, kit.closed(side, width), None, 0.4)
            if fresh:
                arm_keys = kit.ARM["left"] + kit.ARM["right"] + list(TORSO_KEYS)
                ROUTES[key] = {"start": {k: q_s[k] for k in arm_keys}, "wps": [{k: w[k] for k in arm_keys} for w in wps],
                               "down": [{k: w[k] for k in arm_keys} for w in down]}
                ROUTES_F.write_text(json.dumps(ROUTES))
            if np.linalg.norm(ik.ee_pose(side, q)[:3, 3] - E_pl[:3, 3]) > 0.02:
                out.append(f"   {name}: descent into slot {slot} blocked, trying the next")
                continue
            Ts_ = kit.true_T(name)
            off = max(np.linalg.norm(Ts_[:2, 3] - T_slot[:2, 3]), Ts_[2, 3] - T_slot[2, 3])
            if off > 0.02:                                             # the socket is not over its slot (hand pushed or stopped): lift back, never let go off the slot
                out.append(f"   {name}: hand stopped {off * 1000:.0f} mm short of slot {slot} "
                           f"({np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - E_pl[:3, 3]) * 1000, 0)} mm, socket {np.round((kit.true_T(name)[:3, 3] - T_slot[:3, 3]) * 1000, 0)}), lifting back")
                q = kit.move(q, {side: down[::-1][1:]}, kit.closed(side, width), None, 0.8)
                ROUTES.pop(key, None)
                continue
            ok = True
            T0 = kit.true_T(name)
            dbg = (f"down ok {ok}, hand {np.round((ik.ee_pose(side, kit.q_now())[:3, 3] - E_pl[:3, 3]) * 1000, 1)} mm off, "
                   f"socket before release {np.round((T0[:3, 3] - T_slot[:3, 3]) * 1000, 1)} mm, yaw {np.degrees(yaw):.0f}")
            T_rel = est_T(name).copy()                                 # where the hand lets it go
            q = kit.drive(q, {**q, **ajar(side, width, 0.006)}, 6)
            bench.advance(4)
            HOLD.pop(name, None)
            T_rel[2, 3] = skills.BIN_FLOOR
            EST[name] = T_rel                                          # on the bin floor under the hand (the end-of-phase look measures it again)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.10
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_u, ajar(side, width, 0.006), step=0.015, tmin=0.25)
            q = kit.drive(q, {**q, **kit.opened(side)}, 8)
            used.append(slot)
            bench.advance(5)
            d = np.hypot(*(T_rel[:2, 3] - T_slot[:2, 3])) * 1000
            ok = d < 25
            m_, Tt, dd = match_gt(T_slot[:2, 3])                       # log only: the real socket now at that slot
            out.append(f"   {name}: {'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off slot {slot} by the estimate; truth (log only): {m_.rsplit('_', 1)[0]} "
                       f"{dd:.1f} mm off, {'UPSIDE DOWN' if Tt[2, 2] < -0.9 else 'up' if Tt[2, 2] > 0.9 else 'ON ITS SIDE'})")
            out.append(f"      [{dbg}]")
            return ok
        out.append(f"   {name}: no way into a free {side} slot")
        return None                                                    # still in the hand

    # ---- both arms at once: two face-up sockets, one per hand, picked and set in the two slots together
    def pick_both(nl, nr):
        """Plan both grasps on one torso pose (nothing moves unless both work), then reach, close and lift together. {side: (name, width, held)} or None."""
        nonlocal q
        kit.obstacles([nl, nr])
        cl = grasp_plan("left", nl, q, quiet=True)
        if cl is None:
            return None
        t_ = (cl[4]["torso_1"], cl[4]["torso_3"] - cl[4]["torso_1"])
        cr = grasp_plan("right", nr, cl[4], torsos=[t_], quiet=True)  # the right grasp with the left hand already over its socket, same torso
        if cr is None:
            return None
        q_pre = {**cl[4], **{k: cr[4][k] for k in kit.ARM["right"]}}
        kit.plan("set_ignore", [])
        if kit.plan("hits", q_pre):
            return None
        both_open = {**ajar("left", cl[1], PICK_GAP), **ajar("right", cr[1], PICK_GAP)}
        kit.note = f"both hands: pick {nl} and {nr}"
        q, ok = kit.go(q, {k: q_pre[k] for k in HOME_KEYS}, both_open)
        if not ok:
            return None
        kit.comp.clear()
        kit.arrive(q, ["left", "right"], tol=0.004, rounds=4)
        kit.plan("set_tight", True)
        kit.plan("set_ignore", [nl, nr])
        pl = kit.plan("straight", "left", q, cl[3], cl[2], 0.01)
        pr = kit.plan("straight", "right", q, cr[3], cr[2], 0.01)
        if pl and pr:
            q = kit.move(q, {"left": pl, "right": pr}, both_open, None, 0.6)
        kit.arrive(q, ["left", "right"])
        qm = kit.q_now()
        offs_ = {s_: (ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) * 1000 for s_, c_ in (("left", cl), ("right", cr))}
        if pl is None or pr is None or max(np.linalg.norm(ik.ee_pose(s_, qm)[:3, 3] - c_[2][:3, 3]) for s_, c_ in (("left", cl), ("right", cr))) > 0.005:
            out.append(f"   both hands: did not get down onto {nl} / {nr} (not closing)")
            ups = {s_: kit.plan("straight", s_, q, ik.ee_pose(s_, q), c_[3], 0.015) for s_, c_ in (("left", cl), ("right", cr))}
            q = kit.move(q, {s_: p_ for s_, p_ in ups.items() if p_}, both_open, None, 0.8)
            kit.plan("set_tight", False)
            return None
        shut = {**kit.closed("left", cl[1]), **kit.closed("right", cr[1])}
        q = kit.drive(q, {**q, **shut}, 12)
        bench.advance(12)
        held_g = {s_: inv(ik.ee_pose(s_, kit.q_now())) @ est_T(n_) for s_, n_ in (("left", nl), ("right", nr))}   # each part in its hand, from its estimate
        lifts = {}
        for s_ in ("left", "right"):
            for lift in (0.18, 0.12, 0.08):                            # well up (the planner needs a start clear of the parts), as high as this arm reaches
                E_up = ik.ee_pose(s_, q)
                E_up[2, 3] += lift
                lifts[s_] = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_up, 0.015)
                if lifts[s_]:
                    break
        q = kit.move(q, {s_: p_ for s_, p_ in lifts.items() if p_}, shut, None, 0.5)
        kit.plan("set_tight", False)
        got, empty = {}, []
        for s_, n_, c_ in (("left", nl, cl), ("right", nr, cr)):
            if not lifts.get(s_) or not holding(s_, c_[1]):
                fa_, fb_ = RB.FINGERS[s_]
                qn_ = kit.q_now()
                out.append(f"   {n_}: slipped out on its {c_[0]} pair (not that pair again) [hand at the grasp {np.round(offs_[s_], 1)} mm off, "
                           f"fingers {abs(qn_[fa_]) * 1000:.0f}/{abs(qn_[fb_]) * 1000:.0f} mm (part half-width {c_[1] * 500:.0f}), grasp {c_[5] * 1000:+.0f} mm off centre]")
                SLIPPED.add((n_, c_[0]))
                empty.append(s_)
                continue
            HOLD[n_] = (s_, held_g[s_])
            got[s_] = (n_, c_[1], held_g[s_])
        if empty and got:                                              # the empty hand opens and goes home, out of the way of the one still holding
            q = kit.drive(q, {**q, **{k: v for s_ in empty for k, v in kit.opened(s_).items()}}, 10)
            kit.obstacles([v[0] for v in got.values()])
            kit.note = f"{empty[0]} hand home (empty)"
            q, _ = kit.go(q, {k: RB.WORK[k] for s_ in empty for k in kit.ARM[s_]},
                          {**{k: v for s_ in empty for k, v in kit.opened(s_).items()}, **{k: v for s_, v_ in got.items() for k, v in kit.closed(s_, v_[1]).items()}})
        return got

    def place_both(got):
        """Both held sockets into their own slots on one move: the yaw that turns each arm least, one route, down together, let go together.
        {side: True / False (released) }, or None if no joint move was found (nothing moved, both still held)."""
        nonlocal q
        kit.obstacles([v[0] for v in got.values()])
        kit.plan("set_ignore", [v[0] for v in got.values()])           # the sockets in the hands are not obstacles
        sides = list(got)
        T_slots, E_pls = {}, {}
        slot_of = {}
        for side in sides:
            n_, w_, held_ = got[side]
            if not free_of(side):
                return None
            slot = slot_of[side] = free_of(side)[-1]                   # both hands: the outer slots (the inner pair puts the two wrists together)
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held_)
                E_pl[:3, 3] += SAG
                T_slots[(side, yaw)], E_pls[(side, yaw)] = T_slot, E_pl
        best = None
        combos = [dict(zip(sides, ys)) for ys in ([(0.0,), (np.pi,)] if len(sides) == 1 else [(a_, b_) for a_ in (0.0, np.pi) for b_ in (0.0, np.pi)])]
        for yw in combos:
            from_table = False
            tab_both = dict(q)
            for s_ in sides:
                for cl_ in ("x", "y"):
                    t_ = SLOT_IK.get(f"{s_}|{slot_of[s_][0]:.3f},{slot_of[s_][1]:.3f}|{yw[s_]:.2f}|{cl_}")
                    if t_:
                        tab_both.update({k: v for k, v in t_.items() if k in kit.ARM[s_]})
                        tab_both.update({k: t_[k] for k in TORSO_KEYS})
                        break
            for base_ in (tab_both, dict(q), {**q, **{k: RB.WORK[k] for k in TORSO_KEYS}}):   # the table's poses first, then local (the picking lean, the home torso)
                q_pl = dict(base_)
                for side in sides:
                    sol = ik.solve(side, E_pls[(side, yw[side])], q_pl, iters=150)
                    if sol is None:
                        break
                    q_pl.update(sol)
                else:
                    sol = True
                if sol is not None:
                    from_table = base_ is tab_both
                    break
            if sol is None:                                            # one IK for both hands, torso free (the picking lean may not reach the bin)
                sol = kit.wait(curobo_client.ik, q, {f"ee_{s_}": E_pls[(s_, yw[s_])] for s_ in sides}
                               | ({} if len(sides) == 2 else {f"ee_{o_}": ik.ee_pose(o_, q) for o_ in ("left", "right") if o_ not in sides}))
                if sol is None:
                    continue
                q_pl = {**q, **{k: v for k, v in sol.items() if k in q}}
            travel = max(abs(q_pl[k] - q[k]) * (0.6 if k.endswith("arm_6") else 1.0) for k in HOME_KEYS)
            if travel > 2.0 and not from_table:
                continue
            ups = {}
            for side in sides:
                E_pp = E_pls[(side, yw[side])].copy()
                E_pp[2, 3] += 0.10
                ups[side] = kit.plan("straight", side, q_pl, E_pls[(side, yw[side])], E_pp, 0.01)
            if any(u_ is None for u_ in ups.values()):
                continue
            if best is None or travel < best[0]:
                best = (travel, yw, q_pl, ups)
        if best is None:
            out.append("      (both hands: no slot pose for both)")
            return None
        _, yw, q_pl, ups = best
        aims = {s_: T_slots[(s_, yw[s_])] for s_ in sides}
        q_top = {**q_pl, **{k: v for s_ in sides for k, v in ups[s_][-1].items() if k in kit.ARM[s_]}}
        downs = {}
        for s_ in sides:                                               # each hand down its own straight line, the other hand at its top until the end
            downs[s_] = [{**q_top, **{k: w[k] for k in kit.ARM[s_]}} for w in ups[s_][::-1][1:]] + [{**q_top, **{k: q_pl[k] for k in kit.ARM[s_]}}]
        held_shut = {k: v for s_, (n_, w_, h_) in got.items() for k, v in kit.closed(s_, w_).items()}
        kit.note = "both hands: to the slots"
        wps = kit.route(q, {k: q_top[k] for k in HOME_KEYS})
        if wps is None:
            return None
        q2 = kit.move(q, {"left": wps, "right": wps}, held_shut)
        if q2 is q:
            return None
        kit.arrive(q2, sides, tol=0.0015, rounds=3)                    # short closed-loop touch-up over the slots
        q = kit.move(q2, downs, held_shut, None, 0.4)
        res = {}
        for side, (n_, w_, h_) in got.items():                        # a socket not over its slot is not let go
            Ts_ = kit.true_T(n_)
            if max(np.linalg.norm(Ts_[:2, 3] - aims[side][:2, 3]), Ts_[2, 3] - aims[side][2, 3]) > 0.02:
                out.append(f"   {n_}: not over its slot, kept in the {side} hand")
        let = {s_: v for s_, v in got.items() if max(np.linalg.norm(kit.true_T(v[0])[:2, 3] - aims[s_][:2, 3]), kit.true_T(v[0])[2, 3] - aims[s_][2, 3]) <= 0.02}
        loose = {k: v for s_, (n_, w_, h_) in let.items() for k, v in ajar(s_, w_, 0.006).items()}
        T_rel = {s_: est_T(v[0]).copy() for s_, v in let.items()}     # where each hand lets go
        q = kit.drive(q, {**q, **loose}, 10)
        bench.advance(8)
        for s_, (n_, w_, h_) in let.items():
            HOLD.pop(n_, None)
            T_rel[s_][2, 3] = skills.BIN_FLOOR
            EST[n_] = T_rel[s_]
        rise = {}
        for s_ in let:
            E_u = ik.ee_pose(s_, q)
            E_u[2, 3] += 0.10
            rise[s_] = kit.plan("straight", s_, q, ik.ee_pose(s_, q), E_u, 0.015)
        q = kit.move(q, {s_: p_ for s_, p_ in rise.items() if p_}, {**held_shut, **loose}, None, 0.5)
        q = kit.drive(q, {**q, **{k: v for s_ in let for k, v in kit.opened(s_).items()}}, 15)
        bench.advance(15)
        for s_, (n_, w_, h_) in let.items():
            d = np.hypot(*(T_rel[s_][:2, 3] - aims[s_][:2, 3])) * 1000
            ok = d < 25
            m_, Tt, dd = match_gt(aims[s_][:2, 3])                     # log only
            used.append(slot_of[s_])
            out.append(f"   {n_}: {'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off slot {slot_of[s_]} by the estimate; truth (log only): {m_.rsplit('_', 1)[0]} "
                       f"{dd:.1f} mm off, {'UPSIDE DOWN' if Tt[2, 2] < -0.9 else 'up' if Tt[2, 2] > 0.9 else 'ON ITS SIDE'}) [both hands]")
            res[s_] = ok
        for s_ in got:
            if s_ not in let:
                res[s_] = None                                         # kept in the hand (not over its slot)
        return res

    # ---- frontal handover: A (left) holds it, B (right) takes it level and turns the opening up
    def handover(name, width_a, held_a, turn=-90, A="left"):
        """A gives, B takes. A left: B is the right hand (y -). A right: everything mirrored in y."""
        nonlocal q
        B = "right" if A == "left" else "left"
        sy = 1.0 if A == "left" else -1.0
        T_ = kit.true_T(name)
        axis_b = "y" if abs((inv(T_)[:3, :3] @ ik.ee_pose(A, q)[:3, 0])[0]) > 0.7 else "x"   # B closes on the pair A does not hold
        w_b = grasp.WIDTH["socket"][axis_b]
        c_now = ik.ee_pose(A, q)[:3, 0]
        torso = {k: RB.WORK[k] for k in TORSO_KEYS}
        sA = None
        for sa_ in ((1.0, -1.0) if c_now[0] >= 0 else (-1.0, 1.0)):
            E_A = grasp._ee(np.array([1.0, 0, 0]) * sa_, np.array([0, -sy, 0]), H, 0.0)
            sA = ik.solve(A, E_A, {**q, **torso}, iters=150)
            if sA:
                break
        if sA is None:
            out.append(f"   {name}: A has no IK at the handover pose")
            return None
        kit.obstacles([name])
        E_Bw = grasp._ee(np.array([0, 0, 1.0]), np.array([0, sy, 0]), H, 0.16)        # B waits well back so A can turn the socket freely
        sBw = ik.solve(B, E_Bw, {**q, **torso, **sA}, iters=150)
        goal = {**torso, **{k: sA[k] for k in kit.ARM[A]}}
        if sBw:
            goal.update({k: sBw[k] for k in kit.ARM[B]})
        kit.note = "handover: A in front of the chest, B beside it"
        q, ok = kit.go(q, goal, {**kit.closed(A, width_a), **kit.opened(B)})
        if not ok:
            out.append(f"   {name}: no path to the handover pose")
            return None
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        E_B = grasp._ee(np.array([0, 0, 1.0]), np.array([0, sy, 0]), ctr, 0.0)
        q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_B, {**kit.closed(A, width_a), **kit.opened(B)}, tmin=0.45)   # straight in from the wait pose, no stop
        if not ok:
            out.append(f"   {name}: B could not come in onto the socket")
            return None
        kit.arrive(q, [B], rounds=3)
        q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 12)
        bench.advance(4)
        q = kit.drive(q, {**q, **kit.opened(A)}, 10)
        E_aw = ik.ee_pose(A, q)
        E_aw[1, 3] += sy * 0.15
        held_b = inv(ik.ee_pose(B, kit.q_now())) @ est_T(name)        # B's grip is known now (from A's): it turns the opening up on its way to the slot (place)
        HOLD[name] = (B, held_b)
        T_x = kit.true_T(name)
        out.append(f"      [handover {A}->{B}: opening points {np.round(-T_x[:3, 2], 2)} (want {'-y' if A == 'left' else '+y'}), "
                   f"B tool {np.round(ik.ee_pose(B, kit.q_now())[:3, 2], 2)}, socket in B: axis {np.round(held_b[:3, 2], 2)}]")
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        E_now = ik.ee_pose(B, q)
        Rx = R.from_euler("x", sy * turn, degrees=True).as_matrix()  # face-down: the opening faces B, -90 turns it up (mirrored: +90)
        E_pitch = np.eye(4)
        E_pitch[:3, :3] = Rx @ E_now[:3, :3]
        E_pitch[:3, 3] = Rx @ (E_now[:3, 3] - ctr) + ctr
        pa = kit.plan("straight", A, q, ik.ee_pose(A, q), E_aw, 0.015) or []
        pb = kit.plan("straight", B, q, E_now, E_pitch, 0.02) or []
        return w_b, held_b, {A: pa, B: pb}                            # played by place as the start of one smooth move to the slot

    # ---- would `side` reach a free slot with the grasp it would take on `name`? (IK only, nothing moves)
    def can_place(side, name):
        o_ = "right" if side == "left" else "left"
        ch = grasp_plan(side, name, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True)
        return ch if ch is not None and place_ok(side, name, ch) else None   # the grasp itself (the pick reuses it)

    def place_ok(side, name, ch):
        """With grasp `ch`, would `side` reach a free slot? (IK only)"""
        o_ = "right" if side == "left" else "left"
        held_ = inv(ch[2]) @ kit.true_T(name)                          # the socket in the hand as it will be held
        for slot in free_of(side):                                     # its own two slots only
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                E_pl = T_slot @ inv(held_)
                tab_ = [{**ch[4], **t_} for cl_ in ("x", "y") for t_ in [SLOT_IK.get(f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{cl_}")] if t_]
                for seed_ in tab_ + [ch[4], {**ch[4], **{k: RB.WORK[k] for k in TORSO_KEYS}}]:   # the table's solved poses first
                    if ik.solve(side, E_pl, seed_, iters=300) is not None:
                        return True
        for slot in free_of(side):                                     # last: the global IK, as placing itself does
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP]
                q_h = {**q, **{k: RB.WORK[k] for k in HOME_KEYS}}
                if kit.wait(curobo_client.ik, q_h, {f"ee_{side}": T_slot @ inv(held_), f"ee_{o_}": ik.ee_pose(o_, q_h)}) is not None:
                    return True
        return False

    # ---- put a held socket back where it lay (a step after the pick failed)
    def set_back(side, name, width, held, T_rest, also_held=()):
        nonlocal q
        E_rest = T_rest @ inv(held)
        E_rest[2, 3] += 0.005
        E_above = E_rest.copy()
        E_above[2, 3] += 0.12
        kit.obstacles([name, *also_held])
        kit.note = f"{side}: set {name} back down"
        q2, ok = kit.go_pose(q, side, E_above, kit.closed(side, width))
        if not ok:
            return False
        q = q2
        kit.plan("set_tight", True)
        q, ok = kit.straight(q, side, E_above, E_rest, kit.closed(side, width), tmin=0.5)
        q = kit.drive(q, {**q, **kit.opened(side)}, 10)
        HOLD.pop(name, None)
        EST[name] = T_rest.copy()                                      # where it was set down
        E_u = ik.ee_pose(side, q)
        E_u[2, 3] += 0.10
        q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
        kit.plan("set_tight", False)
        out.append(f"   {name}: set back down")
        return True

    # ---- a socket on its side / standing: grip the horizontal pair that is not its axis, turn it 90 deg about the fingers, drop it from 2 cm
    def flip_drop(name):
        """Plan first, then move: for each hand, a grasp, the lift and a tilt that lands it face-up (face-down only if no hand can tip it face-up).
        Only a plan that works end to end is executed (no picking up just to put it back)."""
        nonlocal q
        T_rest = kit.true_T(name)
        Rm = T_rest[:3, :3]
        ax = "x" if abs(Rm[2, 0]) < abs(Rm[2, 1]) else "y"            # the more horizontal of the socket's x / y: turning about it stands the axis up
        near = "left" if T_rest[1, 3] > 0 else "right"
        if free_of("left") and not free_of("right"):                   # the hand that will put it in: it tips it over, on its own side
            near = "left"
        elif free_of("right") and not free_of("left"):
            near = "right"
        arms = (near, "right" if near == "left" else "left")
        y_side = 0.25 if near == "left" else -0.25
        corners = np.array([[sx * 0.042, sy * 0.033, z_] for sx in (-1, 1) for sy in (-1, 1) for z_ in (0.0, 0.039)])
        ctr0 = T_rest[:3, 3] + Rm @ np.array([0, 0, grasp.MID["socket"]])
        c = Rm @ grasp.AXES[ax]
        c /= np.linalg.norm(c)
        kit.obstacles([name])

        def tilt_of(E_hold, deg, sg, T_hold, ctr_):
            Rc = R.from_rotvec(sg * np.radians(deg) * c).as_matrix()
            E_t = np.eye(4)
            E_t[:3, :3] = Rc @ E_hold[:3, :3]
            E_t[:3, 3] = Rc @ (E_hold[:3, 3] - ctr_) + ctr_
            T_t = np.eye(4)
            T_t[:3, :3] = Rc @ T_hold[:3, :3]
            T_t[:3, 3] = Rc @ (T_hold[:3, 3] - ctr_) + ctr_
            low = min((T_t[:3, :3] @ k_ + T_t[:3, 3])[2] for k_ in corners)
            E_t[2, 3] += (TABLE + 0.02) - low                          # the lowest corner 2 cm above the table
            return E_t, (Rc @ T_hold[:3, :3])[2, 2]

        others = [kit.true_T(m)[:2, 3] for m in kit.PARTS if m != name and abs(kit.true_T(m)[0, 3]) < 1.5]
        spots = [ctr0[:2]] + sorted(
            [np.array([x_, y_]) for x_ in np.arange(0.36, 0.57, 0.05) for y_ in np.arange(-0.36, 0.37, 0.06)
             if not (x_ > 0.55 and abs(y_) < 0.23) and all(np.linalg.norm(np.array([x_, y_]) - o_) > 0.12 for o_ in others)],
            key=lambda v_: np.linalg.norm(v_ - np.array([0.46, y_side])))[:8]   # where it lies, then free table spots on that hand's side (clear of the parts and the bin)
        plan_ = None
        for want_up in (True,):                                          # face-up only (face-down would need a handover; leave it if no hand can tip it face-up)
            for side in arms:
                o_ = "right" if side == "left" else "left"
                ch = grasp_plan(side, name, {**q, **{k: RB.WORK[k] for k in kit.ARM[o_]}}, quiet=True, axes=(ax,))
                if ch is None:
                    continue
                q_pre, Tg = ch[4], ch[2]
                sg_ = ik.solve(side, Tg, q_pre, iters=150)
                if sg_ is None:
                    continue
                q_g = {**q_pre, **sg_}
                for lift in (0.18, 0.12, 0.08):
                    E_up = Tg.copy()
                    E_up[2, 3] += lift
                    up_p = kit.plan("straight", side, q_g, Tg, E_up, 0.015)
                    if not up_p:
                        continue
                    for spot in spots:                                 # tip it over here, or carried to a free spot
                        d_ = np.r_[spot - ctr0[:2], 0.0]
                        E_mv = E_up.copy()
                        E_mv[:3, 3] += d_
                        mv_p = up_p if not d_.any() else kit.plan("straight", side, up_p[-1], E_up, E_mv, 0.015)
                        if not mv_p:
                            continue
                        T_mv = T_rest.copy()
                        T_mv[:3, 3] += d_ + np.array([0, 0, lift])
                        for deg in (40, 55, 70):                       # just past the tipping point (25-30 deg): it falls the rest of the way
                            for sgn in (1.0, -1.0):
                                E_t, zz = tilt_of(E_mv, deg, sgn, T_mv, ctr0 + d_ + np.array([0, 0, lift]))
                                if (zz > 0) != want_up or abs(zz) < np.sin(np.radians(deg)) - 0.05:
                                    continue
                                if ik.solve(side, E_t, mv_p[-1], iters=150) is None:   # the tilted end itself out of reach: not this one
                                    continue
                                if kit.plan("straight", side, mv_p[-1], E_mv, E_t, 0.01):
                                    plan_ = (side, want_up, deg, sgn, d_, ch)
                                    break
                            if plan_:
                                break
                        if plan_:
                            break
                    break                                              # the highest lift that works
                if plan_:
                    break
            if plan_:
                break
        if plan_ is None:
            out.append(f"   {name}: no hand can pick it and tip it over (left where it is)")
            return False
        side, want_up, deg, sgn, d_, ch_ = plan_
        r = pick(side, name, axes=(ax,), first=ch_)
        if r is None:
            out.append(f"   {name}: the planned pick did not work")
            return False
        width = r[1]
        if d_.any():                                                   # carry it to the free spot at the same height
            E0 = ik.ee_pose(side, q)
            E1 = E0.copy()
            E1[:3, 3] += d_
            kit.note = f"{side}: carry {name} to a free spot"
            q, ok = kit.straight(q, side, E0, E1, kit.closed(side, width), step=0.015, tmin=0.5)
            out.append(f"   {name}: carried {np.linalg.norm(d_) * 100:.0f} cm to a free spot to tip it over")
        E = ik.ee_pose(side, q)
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        for deg_, sgn_ in [(deg, sgn)] + [(d_, s_) for d_ in (40, 55, 70) for s_ in (1.0, -1.0) if (d_, s_) != (deg, sgn)]:
            E_t, zz = tilt_of(E, deg_, sgn_, Tn, ctr)
            if (zz > 0) != want_up or abs(zz) < np.sin(np.radians(deg_)) - 0.05:
                continue
            kit.note = f"{side}: tilt {name} {deg_} deg and drop it"
            q2, ok = kit.straight(q, side, E, E_t, kit.closed(side, width), step=0.01, tmin=0.6)   # local only: a global IK here crossed the arms
            if not ok or q2 is q:
                continue
            q = q2
            q = kit.drive(q, {**q, **kit.opened(side)}, 10)
            HOLD.pop(name, None)
            EST.pop(name, None)                                        # fell: where it lies now is measured by the next look
            bench.advance(40)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.08                                          # straight up first (open fingers pass the fallen socket), then away
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
            E_b = ik.ee_pose(side, q)
            E_b[:3, 3] -= 0.06 * (E_b[:3, :3] @ np.array([0, 0, 1.0]))
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, kit.opened(side), step=0.015)
            out.append(f"   {name}: {side} hand tilted it {deg_} deg and dropped it (truth, log only: {rest_of(GT(name))})")
            return True
        E_d = E.copy()                                                 # the planned tilt failed on the real pose: set it back down
        E_d[2, 3] -= (Tn[2, 3] - T_rest[2, 3]) - 0.005
        q, _ = kit.straight(q, side, E, E_d, kit.closed(side, width), step=0.015)
        q = kit.drive(q, {**q, **kit.opened(side)}, 10)
        HOLD.pop(name, None)
        EST[name] = T_rest.copy()
        E_u = ik.ee_pose(side, q)
        E_u[2, 3] += 0.10
        q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_u, kit.opened(side), step=0.015)
        out.append(f"   {name}: planned tilt failed, set back down")
        return False
    # ---- the flow
    socks = [n for n in kit.PARTS if n.endswith("_socket")]          # all five (dual too); the bin takes four
    rest = {n: rest_of(kit.true_T(n)) if (n in EST or n in HOLD) else "unseen" for n in socks}
    out.append("sockets: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items()))
    in_bin = []
    halted = False                                                     # a socket is stuck in a hand: nothing more this phase
    tried = set()
    flips = 0
    for pass_ in range(1, 8):                                          # after pass 1: turn ONE over, put it straight in, again only while a slot is free
        if pass_ > 1:
            todo = [n for n in socks if n not in in_bin and n not in tried and n in EST and rest_of(kit.true_T(n)) in ("side", "standing")]
            if halted or len(in_bin) >= GOAL or not todo or flips >= 6:
                break
            turned = False
            for n in todo:
                flips += 1
                if flip_drop(n):
                    turned = True
                    break
            if not turned:                                             # nothing could be turned over: the table is as it was, the same tries would fail again
                break
            look("after turning one over")
            rest = {n: rest_of(kit.true_T(n)) if (n in EST or n in HOLD) else "unseen" for n in socks}
            out.append("after turning over: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items() if n not in in_bin))
        ups_ = [n for n in socks if rest[n] == "up"]
        tried = set()
        while not halted and free_of("left") and free_of("right"):         # 0. two face-up: one per hand, both at once (if both grasps and the two arms clear)
            left_ = [n_ for n_ in ups_ if n_ not in in_bin and n_ not in tried]
            if len(left_) < 2:
                break
            got = None
            rests_ = {n_: kit.true_T(n_) for n_ in left_}
            for nl in sorted(left_, key=lambda n_: -kit.true_T(n_)[1, 3]):   # the left hand from the left side of the table
                for nr in sorted([n_ for n_ in left_ if n_ != nl], key=lambda n_: kit.true_T(n_)[1, 3]):
                    got = pick_both(nl, nr)
                    if got is not None:
                        break
                if got is not None:
                    break
            if got is None:
                break
            tried |= {v[0] for v in got.values()}
            if got:
                res2 = place_both(got)
                if res2 is None:                                           # no joint move: one hand at a time, still holding
                    res2 = {}
                    for s_, (n_, w_, h_) in got.items():
                        res2[s_] = place(s_, n_, w_, h_, also_held=[v[0] for o_, v in got.items() if o_ != s_ and res2.get(o_) is None])
                in_bin += [got[s_][0] for s_, ok_ in res2.items() if ok_]
                stuck = {s_: got[s_] for s_ in got if res2.get(s_) is None}   # still in a hand: put back where it lay (never dropped)
                for s_ in list(stuck):
                    n_, w_, h_ = stuck[s_]
                    if set_back(s_, n_, w_, h_, rests_[n_], also_held=[v[0] for o_, v in stuck.items() if o_ != s_]):
                        del stuck[s_]
                if stuck:
                    kit.note = "both home"
                    q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS},
                                  {**kit.opened("left"), **kit.opened("right"), **{k: v for s_, v_ in stuck.items() for k, v in kit.closed(s_, v_[1]).items()}})
                    out.append(f"   {[v[0] for v in stuck.values()]}: still in hand, socket phase stopped")
                    halted = True
        for n in [n for n in socks if rest[n] == "up" and n not in in_bin and n not in tried and not halted]:   # 1. face-up: straight in, one hand
            if len(in_bin) >= GOAL:
                break
            T_rest1 = kit.true_T(n)
            first = "left" if free_of("left") else "right"             # the arm on a free slot's side first
            r = None
            for arm in (first, "right" if first == "left" else "left"):
                ch_ = can_place(arm, n)                                # plan first: a hand that could not then reach a free slot does not pick it up
                if ch_ is None:
                    continue
                r = pick(arm, n, to_slot=True, first=ch_)
                if r is not None:
                    break
            if r is None:
                tried.add(n)
                continue
            res = place(arm, n, r[1], r[2])
            width_h = r[1]
            if res:
                in_bin.append(n)
            elif res is None and set_back(arm, n, width_h, r[2], T_rest1):   # no slot reachable: put it back where it lay
                tried.add(n)
            elif res is None:                                              # still held: never drop it on the way home
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left" if arm == "right" else "right"), **kit.closed(arm, width_h)})
                out.append(f"   {n}: still in the {arm} hand (no slot reachable), socket phase stopped")
                halted = True
                break
        for n in [n for n in socks if rest[n] == "down" and n not in in_bin and n not in tried]:                  # 2. not enough: face-down by the frontal handover
            if len(in_bin) >= GOAL or halted:
                break
            T_rest_ = kit.true_T(n)
            A_ = "left" if free_of("right") else "right"               # B is the hand whose slots are still free; A gives
            r = pick(A_, n, axes=HO_AXES)                          # A on the y pair, so B gets the x pair (fingers along the row in the bin)
            if r is None and free_of(A_):                              # that hand cannot get at it: the other one gives, if the taker then still has a slot on its side
                A_ = "right" if A_ == "left" else "left"
                r = pick(A_, n, axes=HO_AXES)
            if r is None:
                continue
            B_ = "right" if A_ == "left" else "left"
            hb = handover(n, r[1], r[2], A=A_)
            if hb is None and set_back(A_, n, r[1], r[2], T_rest_):    # no handover: put it back where it lay, try the next
                tried.add(n)
                continue
            res = place(B_, n, hb[0], hb[1], {k: RB.WORK[k] for k in kit.ARM[A_]}, hb[2], "handover") if hb else None
            holder, wh = (B_, hb[0]) if hb else (A_, r[1])            # a failed handover leaves it in A's hand
            if res is None and hb:                                     # B holds it opening up: set it down so where it lay (face-up next pass)
                kit.obstacles([n])
                kit.note = f"{A_} hand away from the handover spot"     # A is still right at B's hand (its back-off was not played): move it home first
                pa_ = hb[2].get(A_) or []
                if pa_:
                    q = kit.move(q, {A_: pa_}, {**kit.opened(A_), **kit.closed(B_, hb[0])}, None, 0.5)
                q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A_]}, {**kit.opened(A_), **kit.closed(B_, hb[0])})
                Tb_ = kit.true_T(n)
                T_up_ = np.eye(4)
                T_up_[:3, :3] = Tb_[:3, :3]
                T_up_[:3, 3] = [T_rest_[0, 3], T_rest_[1, 3], TABLE]
                if set_back(B_, n, hb[0], inv(ik.ee_pose(B_, kit.q_now())) @ Tb_, T_up_):
                    tried.add(n)
                    continue
            if res:
                in_bin.append(n)
            elif res is None:                                              # still held: never drop it on the way home; stop the socket phase here
                q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS},
                              {**kit.opened("right" if holder == "left" else "left"), **kit.closed(holder, wh)})
                out.append(f"   {n}: still in the {holder} hand, socket phase stopped")
                halted = True
                break
    if not halted:                                                     # one trip home at the end (none between sockets: each pick takes the other arm home)
        kit.note = "both home"
        q, _ = kit.go(q, {k: RB.WORK[k] for k in HOME_KEYS}, {**kit.opened("left"), **kit.opened("right")})
    slots_all = [tuple(v) for v in skills.SLOTS.values()]
    real = [m for m in kit.PARTS if m.endswith("_socket") and GT(m)[2, 2] > 0.95
            and min(np.hypot(GT(m)[0, 3] - sx, GT(m)[1, 3] - sy) for sx, sy in slots_all) < 0.015]
    st = []
    for k_, (sx, sy) in skills.SLOTS.items():
        m_, Tt, dd = match_gt(np.array([sx, sy]))
        st.append(f"{k_}=" + ("EMPTY" if dd > 25 else f"{m_.rsplit('_', 1)[0]}({dd:.1f}mm,{'up' if Tt[2, 2] > 0.95 else 'DOWN!' if Tt[2, 2] < -0.9 else 'SIDE!'})"))
    out.append(f"   TRUTH (evaluation only, names ignored): {len(real)} sockets upright in a bin slot; slots: " + " ".join(st))
    out.append("   " + kit.wait_report())
    out.append(f"SOCKETS IN BIN {len(in_bin)}/{GOAL}: {in_bin}; robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s; "
               f"blocked {len(kit.blocked)}, cuRobo {len(kit.cu_ms)} paths")
    kit.note = f"sockets in the bin: {len(in_bin)}"
    rviz_live.snapshot(bench, note=kit.note)
    return "\n".join(out)
