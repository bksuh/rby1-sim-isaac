"""Bench script: the socket phase on the full ten-part table, as the seed lays it. Scan (truth poses for now); face-up sockets go straight into the bin's
left slots by the left arm; when two are not in yet, a face-down socket is passed to the right arm in front of the chest (frontal handover) and set in a
right slot. Picks open the fingers only a little wider than the block and check the way down against the neighbours. Pegs are not touched.
  python3 final/dev_job.py final/socketflow.py --bench --arg seed=1"""
import importlib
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
    curobo_client.start()
    names = kit.names
    full = np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(120)
    t0, wall0 = bench.ticks, time.time()
    q = kit.q_now()
    TORSOS = [(sq, lean) for lean in (0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]
    TORSO_KEYS = ("torso_1", "torso_2", "torso_3")
    SLOTS = {"left": [(0.665, 0.04), (0.665, 0.12)], "right": [(0.665, -0.04), (0.665, -0.12)]}
    used = []
    H = np.array([0.42, 0.0, 1.05])                                    # the handover spot, in front of the chest

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    def arm_goal(side, sol):
        return {**{k: sol[k] for k in kit.ARM[side]}, **{k: sol[k] for k in TORSO_KEYS}}

    def ajar(side, width, gap=0.012):
        """Fingers just wider than the block: the neighbours stay clear."""
        a, b = RB.FINGERS[side]
        return {a: -(width / 2 + gap), b: width / 2 + gap}

    def rest_of(T):
        z = T[2, 2]
        if z > 0.9:
            return "up"
        if z < -0.9:
            return "down"
        return "side" if abs(T[2, :3] @ np.array([0.084, 0.066, 0.039])) / 2 < 0.04 else "standing"

    # ---- pick from above on a horizontal pair of side faces
    def pick(side, name, other_goal=None):
        nonlocal q
        T0 = kit.true_T(name)
        Rm, o = T0[:3, :3], T0[:3, 3]
        up_ = Rm[2, 2] > 0.8

        def top_on(axis_, standoff=0.0):
            pads = o + Rm @ np.array([0, 0, grasp.TOP_PADS["socket"] if up_ else grasp.MID["socket"]])
            pads[2] = max(pads[2], TABLE + grasp.TOP_PADS["socket"])    # fingertips 3-4 mm off the table
            c = Rm @ grasp.AXES[axis_]
            c = c - c[2] * np.array([0, 0, 1.0])
            c /= np.linalg.norm(c)
            return [grasp._ee(sg * c, np.array([0, 0, -1.0]), pads, standoff) for sg in (1.0, -1.0)]

        kit.obstacles([name])
        choice, rejected = None, []
        for axis in ("x", "y"):
            width = grasp.WIDTH["socket"][axis]
            for Tg, Tp in zip(top_on(axis), top_on(axis, 0.08)):
                for t in TORSOS:
                    qt = {**with_torso(q, t), **ajar(side, width)}
                    sp = ik.solve(side, Tp, qt)
                    if sp is None:
                        continue
                    path = kit.plan("straight", side, {**qt, **sp}, Tp, Tg, 0.01)
                    if path is None:
                        continue
                    if kit.plan("trajectory", {**qt, **sp}, {side: path}, None, 1.0, 1.0 / 60, 1.0) is None:
                        rejected.append(f"{axis}: {kit.plan('last_hit')}")
                        break                                          # fingers would touch a neighbour on the way down
                    choice = (axis, width, Tg, Tp, {**qt, **sp})
                    break
                if choice:
                    break
            if choice:
                break
        if rejected:
            out.append(f"   {name}: grasps rejected (neighbours): " + "; ".join(rejected))
        if choice is None:
            out.append(f"   {name}: no grasp from above that clears the neighbours")
            return None
        axis, width, Tg, Tp, q_pre = choice
        kit.note = f"{side}: pick {name} on its {axis} pair"
        goal = arm_goal(side, q_pre)
        if other_goal:
            goal.update(other_goal)
        q, ok = kit.go(q, goal, {**ajar(side, width)})
        if not ok:
            out.append(f"   {name}: no path to over it")
            return None
        kit.comp.clear()
        kit.settle(q, rounds=3)
        q, ok = kit.straight(q, side, Tp, Tg, ajar(side, width), tmin=1.0)
        kit.arrive(q, [side])
        short = np.linalg.norm(ik.ee_pose(side, kit.q_now())[:3, 3] - Tg[:3, 3])
        if short > 0.005:
            out.append(f"   {name}: hand stopped {short * 1000:.0f} mm short of the grasp (not closing)")
            E_b = ik.ee_pose(side, q)
            E_b[2, 3] = Tp[2, 3]
            q, _ = kit.straight(q, side, ik.ee_pose(side, q), E_b, ajar(side, width), step=0.015)
            return None
        q = kit.drive(q, {**q, **kit.closed(side, width)}, 25)
        bench.advance(40)
        E_up = ik.ee_pose(side, q)
        E_up[2, 3] += 0.12
        q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_up, kit.closed(side, width), step=0.015)
        if kit.true_T(name)[2, 3] < TABLE + 0.04:
            out.append(f"   {name}: lifted nothing")
            return None
        held = inv(ik.ee_pose(side, kit.q_now())) @ kit.true_T(name)
        return axis, width, held

    # ---- set a held socket (opening up) in a free slot on this arm's side
    def place(side, name, width, held, other_goal=None):
        nonlocal q
        kit.obstacles([name])
        free = [sl for sl in SLOTS[side] if sl not in used]

        def along_x(yaw_):
            T_ = np.eye(4)
            T_[:3, :3] = R.from_euler("z", yaw_).as_matrix()
            return abs((T_ @ inv(held))[0, 0])
        yaws = sorted(np.radians((0, 90, 180, 270)), key=along_x)       # fingers clear of the bin's near wall first
        for slot, yaw in [(sl, y_) for sl in free for y_ in yaws]:
            T_slot = np.eye(4)
            T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
            T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + 0.004]
            E_pl = T_slot @ inv(held)
            E_pp = E_pl.copy()
            E_pp[2, 3] += 0.10
            E_hi = E_pp.copy()
            E_hi[2, 3] = max(E_pp[2, 3], ik.ee_pose(side, q)[2, 3])
            kit.note = f"{side}: {name} to slot {slot}"
            q2, ok = kit.go_pose(q, side, E_hi, kit.closed(side, width))
            if not ok:
                continue
            q2, ok = kit.go_pose(q2, side, E_pp, kit.closed(side, width))
            q = q2
            if not ok:
                continue
            kit.settle(q, rounds=3)
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_pl, kit.closed(side, width), tmin=0.8)
            bench.advance(15)
            q = kit.drive(q, {**q, **ajar(side, width, 0.006)}, 20)
            bench.advance(30)
            E_u = ik.ee_pose(side, q)
            E_u[2, 3] += 0.10
            q, ok = kit.straight(q, side, ik.ee_pose(side, q), E_u, ajar(side, width, 0.006), step=0.015)
            q = kit.drive(q, {**q, **kit.opened(side)}, 15)
            used.append(slot)
            bench.advance(40)
            Tt = kit.true_T(name)
            d = np.hypot(*(Tt[:2, 3] - T_slot[:2, 3])) * 1000
            ok = d < 10 and Tt[2, 2] > 0.95 and abs(Tt[2, 3] - skills.BIN_FLOOR) < 0.01
            out.append(f"   {name}: {'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off slot {slot}, axis z {Tt[2, 2]:+.2f})")
            return ok
        out.append(f"   {name}: no way into a free {side} slot")
        return False

    # ---- frontal handover: A (left) holds it, B (right) takes it level and turns the opening up
    def handover(name, width_a, held_a):
        nonlocal q
        A, B = "left", "right"
        T_ = kit.true_T(name)
        axis_b = "y" if abs((inv(T_)[:3, :3] @ ik.ee_pose(A, q)[:3, 0])[0]) > 0.7 else "x"   # B closes on the pair A does not hold
        w_b = grasp.WIDTH["socket"][axis_b]
        c_now = ik.ee_pose(A, q)[:3, 0]
        torso = {k: RB.WORK[k] for k in TORSO_KEYS}
        sA = None
        for sa_ in ((1.0, -1.0) if c_now[0] >= 0 else (-1.0, 1.0)):
            E_A = grasp._ee(np.array([1.0, 0, 0]) * sa_, np.array([0, -1.0, 0]), H, 0.0)
            sA = ik.solve(A, E_A, {**q, **torso}, iters=400)
            if sA:
                break
        if sA is None:
            out.append(f"   {name}: A has no IK at the handover pose")
            return None
        kit.obstacles([name])
        E_Bw = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), H, 0.08)
        sBw = ik.solve(B, E_Bw, {**q, **torso, **sA}, iters=400)
        goal = {**torso, **{k: sA[k] for k in kit.ARM[A]}}
        if sBw:
            goal.update({k: sBw[k] for k in kit.ARM[B]})
        kit.note = "handover: A in front of the chest, B beside it"
        q, ok = kit.go(q, goal, {**kit.closed(A, width_a), **kit.opened(B)})
        if not ok:
            out.append(f"   {name}: no path to the handover pose")
            return None
        kit.settle(q, rounds=3)
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        E_B = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), ctr, 0.0)
        E_Bp = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), ctr, 0.08)
        sBp = ik.solve(B, E_Bp, q, iters=400)
        if sBp is None:
            out.append(f"   {name}: B has no IK beside it")
            return None
        q, ok = kit.go(q, {k: sBp[k] for k in kit.ARM[B]}, {**kit.closed(A, width_a), **kit.opened(B)})
        q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_B, {**kit.closed(A, width_a), **kit.opened(B)}, tmin=1.0)
        kit.arrive(q, [B])
        q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 25)
        bench.advance(30)
        q = kit.drive(q, {**q, **kit.opened(A)}, 20)
        bench.advance(30)
        E_aw = ik.ee_pose(A, q)
        E_aw[1, 3] += 0.10
        Tn = kit.true_T(name)
        ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
        E_now = ik.ee_pose(B, q)
        Rx = R.from_euler("x", -90, degrees=True).as_matrix()
        E_pitch = np.eye(4)
        E_pitch[:3, :3] = Rx @ E_now[:3, :3]
        E_pitch[:3, 3] = Rx @ (E_now[:3, 3] - ctr) + ctr
        pa = kit.plan("straight", A, q, ik.ee_pose(A, q), E_aw, 0.015)
        pb = kit.plan("straight", B, q, E_now, E_pitch, 0.02)
        kit.note = "A backs off, B turns the opening up"
        q = kit.move(q, {s_: p_ for s_, p_ in ((A, pa), (B, pb)) if p_}, {**kit.opened(A), **kit.closed(B, w_b)}, None, 1.2)
        if pb is None:
            q, ok = kit.go_pose(q, B, E_pitch, kit.closed(B, w_b))
        kit.settle(q, rounds=2)
        q, ok = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, {**kit.opened(A), **kit.closed(B, w_b)})
        Tn = kit.true_T(name)
        if Tn[2, 2] < 0.8:                                             # a few degrees off is fine: it settles on the bin floor
            out.append(f"   {name}: after the handover the opening is not up (axis z {Tn[2, 2]:+.2f})")
            return None
        return w_b, inv(ik.ee_pose(B, kit.q_now())) @ Tn

    # ---- the flow
    socks = [n for n in kit.PARTS if n.endswith("_socket") and not n.startswith("dual")]
    rest = {n: rest_of(kit.true_T(n)) for n in socks}
    out.append("sockets: " + ", ".join(f"{n.rsplit('_', 1)[0]} {r}" for n, r in rest.items()))
    in_bin = []
    for n in [n for n in socks if rest[n] == "up"]:                    # 1. face-up: straight in, left arm
        if len(in_bin) >= 2:
            break
        r = pick("left", n)
        if r and place("left", n, r[1], r[2]):
            in_bin.append(n)
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"] + kit.ARM["right"]}, {**kit.opened("left"), **kit.opened("right")})
    for n in [n for n in socks if rest[n] == "down"]:                  # 2. not enough: face-down by the frontal handover
        if len(in_bin) >= 2:
            break
        r = pick("left", n)
        if r is None:
            continue
        hb = handover(n, r[1], r[2])
        if hb and place("right", n, hb[0], hb[1]):
            in_bin.append(n)
        q, _ = kit.go(q, {k: RB.WORK[k] for k in kit.ARM["left"] + kit.ARM["right"]}, {**kit.opened("left"), **kit.opened("right")})
    out.append(f"SOCKETS IN BIN {len(in_bin)}/2: {in_bin}; robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s; "
               f"blocked {len(kit.blocked)}, cuRobo {len(kit.cu_ms)} paths")
    kit.note = f"sockets in the bin: {len(in_bin)}"
    rviz_live.snapshot(bench, note=kit.note)
    return "\n".join(out)
