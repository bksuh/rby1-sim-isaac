"""Bench script (frontal handover, the torso held at the working posture): one socket handed from arm A to arm B so that its opening ends up pointing up, then set in a bin slot by B. The socket (default round)
is laid face-down (case=down: A turns it 180 deg) or on a side (case=side: 90 deg) in its own cell at a random turn; the other nine parts stay as the seed
lays them and are obstacles. A picks it from above on one pair of side faces, cuRobo carries it to the handover spot (0.40, 0, 1.10) turning it on the way,
B takes it from above on the other pair, A lets go and leaves, B sets it in the slot. Truth poses (in-hand measured from the truth); scored on the slot.
  python3 final/dev_job.py final/handover_test.py --bench --arg seed=1 --arg case=down"""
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
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE, body_corners
    from scipy.spatial.transform import Rotation as R
    inv = np.linalg.inv
    seed, case = int(job.get("seed", 1)), job.get("case", "down")
    name = job.get("part", "round_socket")
    rng = np.random.default_rng(seed + 100)
    dev_run.reset(bench, seed, test=True)
    out = []
    kit = benchkit.Kit(bench, out)
    curobo_client.start()
    v = RigidPrim("/World/Parts/" + name)
    v.initialize()
    (p0,), _ = v.get_world_poses()
    tilt = R.from_euler("x", 180, degrees=True) if case == "down" else R.from_euler(rng.choice(["x", "y"]), rng.choice([-90, 90]), degrees=True)
    Rp = R.from_euler("z", rng.uniform(-np.pi, np.pi)) * tilt
    lo = Rp.apply(body_corners(name)).min(axis=0)
    v.set_world_poses(np.array([[p0[0], p0[1], TABLE - lo[2] + 0.002]], np.float32), np.array([Rp.as_quat()[[3, 0, 1, 2]]], np.float32))
    v.set_velocities(np.zeros((1, 6), np.float32))
    names = kit.names
    full = np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(120)
    t0, wall0 = bench.ticks, time.time()
    q = kit.q_now()
    A, B = "left", "right"
    TORSOS = [(sq, lean) for lean in (0.2, 0.35, 0.5, 0.65) for sq in (0.6, 0.75, 0.85)]

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    def arm_goal(side, sol, qq):
        return {**{k: sol[k] for k in kit.ARM[side]}, **{k: qq[k] for k in ("torso_1", "torso_2", "torso_3")}}

    def fail(why):
        out.append(f"FAILED: {why}")
        out.append(f"robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s")
        return "\n".join(out)

    # ---- 1. A picks the socket from above on a horizontal pair of side faces
    kit.note = f"{A}: pick {name} ({case})"
    kit.obstacles([name])
    T0 = kit.true_T(name)
    def top_on(axis_, standoff=0.0):
        """Top grasps on the given horizontal pair (x: 84 apart, y: 66 apart) of a part lying face-down / up: both signs."""
        Rm, o = T0[:3, :3], T0[:3, 3]
        up_ = Rm[2, 2] > 0.8
        pads_ = o + Rm @ np.array([0, 0, grasp.TOP_PADS["socket"] if up_ else grasp.MID["socket"]])
        pads_[2] = max(pads_[2], TABLE + grasp.TOP_PADS["socket"])     # the fingertips (25 mm below the pads) stay 3-4 mm off the table
        c_ = Rm @ grasp.AXES[axis_]
        c_ = c_ - c_[2] * np.array([0, 0, 1.0])
        c_ /= np.linalg.norm(c_)
        return [grasp._ee(sg * c_, np.array([0, 0, -1.0]), pads_, standoff) for sg in (1.0, -1.0)]

    axes_ = ["x", "y"] if abs(T0[2, 2]) > 0.8 else [grasp.top_grasp("socket", T0)[1]]
    pick, why_pick = None, []
    for axis in axes_:                                                 # the pair whose fingers clear the neighbours on the way down
        for Tg, Tp in zip(top_on(axis), top_on(axis, 0.08)):
            for t in TORSOS:
                qt = {**with_torso(q, t), **kit.opened(A)}                # checked with the fingers open, as they go down
                sp = ik.solve(A, Tp, qt)
                if sp is None:
                    continue
                path = kit.plan("straight", A, {**qt, **sp}, Tp, Tg, 0.01)
                if path is None:
                    continue
                if kit.plan("trajectory", {**qt, **sp}, {A: path}, None, 1.0, 1.0 / 60, 1.0) is None:
                    why_pick.append(f"{axis}: {kit.plan('last_hit')}")
                    break                                              # this sign collides on the way down whatever the torso
                pick = (Tg, Tp, {**qt, **sp})
                break
            if pick:
                break
        if pick:
            break
    if why_pick:
        out.append("   grasp candidates rejected: " + "; ".join(why_pick))
    if pick is None:
        return fail("A reaches no top grasp of the socket")
    Tg, Tp, q_pre = pick
    H = np.array([0.42, 0.0, 1.05])
    E_Bwait = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), H, 0.08)   # B waits level beside the handover spot from the start
    sBw = ik.solve(B, E_Bwait, {**q, **{k: RB.WORK[k] for k in ("torso_1", "torso_2", "torso_3")}}, iters=400)
    goal_pick = arm_goal(A, q_pre, q_pre)
    if sBw is not None:
        goal_pick.update({k: sBw[k] for k in kit.ARM[B]})
    q, ok = kit.go(q, goal_pick, {**kit.opened(A), **kit.opened(B)})    # A over the part and B to its waiting pose, at the same time
    if not ok:
        return fail("no cuRobo path to over the socket")
    kit.comp.clear()
    kit.settle(q, rounds=3)
    q, ok = kit.straight(q, A, Tp, Tg, kit.opened(A), tmin=1.0)
    gap_ = kit.arrive(q, [A])
    width = grasp.WIDTH["socket"][axis]
    short = np.linalg.norm(ik.ee_pose(A, kit.q_now())[:3, 3] - Tg[:3, 3])
    if short > 0.005:                                                  # never close on air: the hand must be at the grasp
        return fail(f"hand stopped {short * 1000:.0f} mm from the grasp (not closing)")
    Tq = kit.true_T(name)
    out.append(f"grasp: hand {np.round(ik.ee_pose(A, kit.q_now())[:3, 3], 3)} vs planned {np.round(Tg[:3, 3], 3)} (gap {gap_ * 1000:.1f} mm); "
               f"socket at {np.round(Tq[:3, 3], 3)} axis z {Tq[2, 2]:+.2f}; plan made for {np.round(T0[:3, 3], 3)}")
    q = kit.drive(q, {**q, **kit.closed(A, width)}, 25)
    bench.advance(40)
    E_up = ik.ee_pose(A, q)
    E_up[2, 3] += 0.12
    q, ok = kit.straight(q, A, ik.ee_pose(A, q), E_up, kit.closed(A, width), step=0.015)
    held = inv(ik.ee_pose(A, kit.q_now())) @ kit.true_T(name)          # ponytail: the truth; a head look at the held part on the robot
    if kit.true_T(name)[2, 3] < 0.83:
        return fail("A lifted nothing")
    out.append(f"A holds it on its {axis} pair")

    # ---- 2. frontal handover, torso at the working posture: A brings it in front of the chest, its hand level and pointing at B (the opening, which
    #         faced down with A's tool at the pick, now faces B); B comes in level from its side, closes on the other pair (top / bottom faces), A lets
    #         go and backs off; B pitches its hand 90 deg down: opening up, held from above
    other = "y" if axis == "x" else "x"
    w_b = grasp.WIDTH["socket"][other]
    torso = {k: RB.WORK[k] for k in ("torso_1", "torso_2", "torso_3")}
    c_now = ik.ee_pose(A, q)[:3, 0]
    sa_ = 1.0 if c_now[0] >= 0 else -1.0                               # keep the closing direction as near as it is
    E_A = grasp._ee(np.array([1.0, 0, 0]) * sa_, np.array([0, -1.0, 0]), H, 0.0)
    sA = ik.solve(A, E_A, {**q, **torso}, iters=400)
    if sA is None:
        E_A = grasp._ee(np.array([-1.0, 0, 0]) * sa_, np.array([0, -1.0, 0]), H, 0.0)
        sA = ik.solve(A, E_A, {**q, **torso}, iters=400)
    if sA is None:
        return fail("A: no IK at the handover pose")
    kit.note = f"{A}: to the handover pose"
    kit.obstacles([name])
    q, ok = kit.go(q, {**torso, **{k: sA[k] for k in kit.ARM[A]}}, kit.closed(A, width))
    if not ok:
        return fail("A: no path to the handover pose")
    kit.settle(q, rounds=3)
    Tn = kit.true_T(name)
    out.append(f"at the handover: opening {np.round(Tn[:3, 2], 2)} (want -y, towards B)")
    held_a = inv(ik.ee_pose(A, kit.q_now())) @ Tn
    ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])     # where the body centre actually is
    E_B = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), ctr, 0.0)
    E_Bp = grasp._ee(np.array([0, 0, 1.0]), np.array([0, 1.0, 0]), ctr, 0.08)
    sBp = ik.solve(B, E_Bp, q, iters=400)
    sB = ik.solve(B, E_B, {**q, **sBp}, iters=400) if sBp else None
    if sB is None:
        return fail("B: no IK on the socket")
    kit.note = f"{B}: take it"
    q, ok = kit.go(q, {k: sBp[k] for k in kit.ARM[B]}, {**kit.closed(A, width), **kit.opened(B)})
    if not ok:
        return fail("B: no path to beside the socket")
    kit.settle(q, rounds=2)
    q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_B, {**kit.closed(A, width), **kit.opened(B)}, tmin=1.0)
    kit.arrive(q, [B])
    q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 25)
    bench.advance(30)
    q = kit.drive(q, {**q, **kit.opened(A)}, 20)
    bench.advance(30)
    E_aw = ik.ee_pose(A, q)
    E_aw[1, 3] += 0.10                                                 # A backs off to its side ...
    Tn = kit.true_T(name)
    ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
    E_now = ik.ee_pose(B, q)
    Rx = R.from_euler("x", -90, degrees=True).as_matrix()              # ... while B pitches its hand 90 deg down about world x through the body centre
    E_pitch = np.eye(4)
    E_pitch[:3, :3] = Rx @ E_now[:3, :3]
    E_pitch[:3, 3] = Rx @ (E_now[:3, 3] - ctr) + ctr
    pa = kit.plan("straight", A, q, ik.ee_pose(A, q), E_aw, 0.015)
    pb = kit.plan("straight", B, q, E_now, E_pitch, 0.02)
    kit.note = f"{A} backs off, {B} turns the opening up"
    q = kit.move(q, {s_: p_ for s_, p_ in ((A, pa), (B, pb)) if p_}, {**kit.opened(A), **kit.closed(B, w_b)}, None, 1.2)
    if pb is None:
        q, ok = kit.go_pose(q, B, E_pitch, kit.closed(B, w_b))
    kit.settle(q, rounds=2)
    Tn = kit.true_T(name)
    held_b = inv(ik.ee_pose(B, kit.q_now())) @ Tn
    out.append(f"B holds it: axis z {Tn[2, 2]:+.2f} (want +1)")
    canned = {"A handover": {k: sA[k] for k in kit.ARM[A]}, "B beside": {k: sBp[k] for k in kit.ARM[B]}, "B on it": {k: sB[k] for k in kit.ARM[B]},
              "B pitched": {k: q[k] for k in kit.ARM[B]}}
    BOTH = kit.ARM[A] + kit.ARM[B] + ["torso_1", "torso_2", "torso_3"]

    # ---- 4. B sets it in a slot (any of four turns about vertical)
    kit.note = f"{B}: to the slot"
    kit.obstacles([name])
    place, ok = None, False
    def fingers_along_x(yaw_):                                         # B's closing axis along base x puts a finger against the bin's near wall
        T_ = np.eye(4)
        T_[:3, :3] = R.from_euler("z", yaw_).as_matrix()
        return abs((T_ @ inv(held_b))[0, 0])
    yaws = sorted(np.radians((0, 90, 180, 270)), key=fingers_along_x)
    for slot, yaw in [(sl, y_) for sl in ((0.665, -0.04), (0.665, -0.12), (0.665, 0.04)) for y_ in yaws]:
        T_slot = np.eye(4)                                             # any slot on B's side, any turn about vertical: over it at 1.10 m first, then 10 cm up
        T_slot[:3, :3] = R.from_euler("z", yaw).as_matrix()
        T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + 0.004]
        E_pl = T_slot @ inv(held_b)
        E_pp = E_pl.copy()
        E_pp[2, 3] += 0.10
        E_hi = E_pp.copy()
        E_hi[2, 3] = max(E_pp[2, 3], ik.ee_pose(B, q)[2, 3])
        q2, ok = kit.go_pose(q, B, E_hi, kit.closed(B, w_b))
        if not ok:
            continue
        q2, ok = kit.go_pose(q2, B, E_pp, kit.closed(B, w_b))
        q = q2
        if ok:
            place = (T_slot, E_pl, E_pp)
            canned["B over slot"] = {k: q[k] for k in BOTH}
            break
    if place is None:
        return fail("no cuRobo path to over the slot")
    T_slot, E_pl, E_pp = place
    kit.settle(q, rounds=3)
    q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_pl, kit.closed(B, w_b), tmin=0.8)
    bench.advance(15)
    f1_, f2_ = RB.FINGERS[B]
    ajar = {f1_: -(w_b / 2 + 0.006), f2_: w_b / 2 + 0.006}             # let go by opening only a little: the neighbours in the bin are 14 mm away
    q = kit.drive(q, {**q, **ajar}, 20)
    bench.advance(30)
    E_u = ik.ee_pose(B, q)
    E_u[2, 3] += 0.10
    q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_u, ajar, step=0.015)   # straight up, clear of the sockets ...
    q = kit.drive(q, {**q, **kit.opened(B)}, 15)                       # ... then wide open
    q, ok = kit.go(q, {**{k: RB.WORK[k] for k in kit.ARM[B]}, **{k: RB.WORK[k] for k in kit.ARM[A]}}, kit.opened(B))
    bench.advance(60)
    Tt = kit.true_T(name)
    d = np.hypot(*(Tt[:2, 3] - T_slot[:2, 3])) * 1000
    ok = d < 10 and Tt[2, 2] > 0.95 and abs(Tt[2, 3] - skills.BIN_FLOOR) < 0.01
    out.append(f"RESULT {'IN BIN' if ok else 'MISSED'}: {d:.1f} mm off the slot, axis z {Tt[2, 2]:+.2f}; blocked {len(kit.blocked)}; "
               f"cuRobo {len(kit.cu_ms)} paths ({np.mean(kit.cu_ms):.0f} ms avg)" if kit.cu_ms else f"RESULT {'IN BIN' if ok else 'MISSED'}")
    out.append(f"robot time {(bench.ticks - t0) / 120:.1f} s, wall {time.time() - wall0:.0f} s")
    if ok:                                                             # the handover's joint values, kept to be replayed (the canned table)
        import json
        from pathlib import Path
        d = Path(__file__).resolve().parent / "canned"
        d.mkdir(exist_ok=True)
        key = f"frontal_{case}_{A}_{axis}"
        json.dump(canned, open(d / f"{key}.json", "w"), indent=1)
        out.append(f"canned joint values saved: canned/{key}.json ({len(canned)} poses)")
    kit.note = f"handover {'OK' if ok else 'missed'}"
    rviz_live.snapshot(bench, note=kit.note)
    return "\n".join(out)
