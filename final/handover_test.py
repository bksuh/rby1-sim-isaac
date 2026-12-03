"""Bench script: one socket handed from arm A to arm B so that its opening ends up pointing up, then set in a bin slot by B. The socket (default round)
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
    cands, axis = grasp.top_grasp("socket", T0)
    pres = grasp.top_grasp("socket", T0, standoff=0.08)[0]
    pick = None
    for t in TORSOS:
        qt = with_torso(q, t)
        for Tg, Tp in zip(cands, pres):
            sp = ik.solve(A, Tp, qt)
            sg = ik.solve(A, Tg, {**qt, **sp}) if sp else None
            if sg:
                pick = (Tg, Tp, {**qt, **sp})
                break
        if pick:
            break
    if pick is None:
        return fail("A reaches no top grasp of the socket")
    Tg, Tp, q_pre = pick
    q, ok = kit.go(q, arm_goal(A, q_pre, q_pre), kit.opened(A))
    if not ok:
        return fail("no cuRobo path to over the socket")
    kit.comp.clear()
    kit.settle(q, rounds=3)
    q, ok = kit.straight(q, A, Tp, Tg, kit.opened(A), tmin=1.0)
    kit.arrive(q, [A])
    width = grasp.WIDTH["socket"][axis]
    q = kit.drive(q, {**q, **kit.closed(A, width)}, 25)
    bench.advance(40)
    E_up = ik.ee_pose(A, q)
    E_up[2, 3] += 0.12
    q, ok = kit.straight(q, A, ik.ee_pose(A, q), E_up, kit.closed(A, width), step=0.015)
    held = inv(ik.ee_pose(A, kit.q_now())) @ kit.true_T(name)          # ponytail: the truth; a head look at the held part on the robot
    if kit.true_T(name)[2, 3] < 0.83:
        return fail("A lifted nothing")
    out.append(f"A holds it on its {axis} pair")

    # ---- 2. side-by-side handover: A turns it 90 deg about its closing axis (opening sideways) at the spot; B comes in level from the opening side and
    #         closes on the other pair (vertical at that moment); A lets go and backs off along its tool; B turns it 90 deg more about the same axis:
    #         opening up, B holding it from above (as a face-up socket is held)
    SPOTS = [np.array(v) for v in ((0.42, 0.0, 1.10), (0.45, 0.0, 1.10), (0.42, 0.0, 1.05), (0.48, 0.0, 1.10), (0.42, 0.04, 1.10), (0.42, -0.04, 1.10))]
    other = "y" if axis == "x" else "x"
    w_b = grasp.WIDTH["socket"][other]
    E_hold = ik.ee_pose(A, q)
    c = E_hold[:3, 0]                                                  # A's closing axis = the part's `axis` direction
    Rpart = (E_hold @ held)[:3, :3]
    PADS = grasp.TOP_PADS["socket"]                                    # where a face-up socket is held from above: 29 mm up from its back face
    kit.obstacles([name])
    found, why = None, {"A+B ik": 0}
    for spot, psi, ang in [(sp, ps, a_) for sp in SPOTS for ps in np.radians(range(0, 360, 30)) for a_ in ((np.pi / 2, -np.pi / 2) if case == "down" else (0.0,))]:
        Rt = R.from_rotvec(R.from_euler("z", psi).as_matrix() @ c * ang).as_matrix() @ R.from_euler("z", psi).as_matrix()
        Rs = Rt @ Rpart
        if abs(Rs[2, 2]) > 0.1:                                         # the opening must point sideways now
            continue
        T_s = np.eye(4)
        T_s[:3, :3] = Rs
        T_s[:3, 3] = spot - Rs @ np.array([0, 0, grasp.MID["socket"]])
        E_a = T_s @ inv(held)
        if E_a[2, 2] > 0.5 or E_a[2, 2] < -0.5:                          # A's hand level-ish
            pass
        zb = Rs[:, 2]                                                  # opening direction (level)
        yb = Rs @ (np.array([0, 1.0, 0]) if other == "y" else np.array([1.0, 0, 0]))
        pads = T_s[:3, :3] @ np.array([0, 0, PADS]) + T_s[:3, 3]
        for sign in (1.0, -1.0):
            E_b = grasp._ee(yb * sign, -zb, pads, 0.0)                  # tool into the opening face, fingers on the other pair
            E_bp = grasp._ee(yb * sign, -zb, pads, 0.08)
            qb = kit.wait(curobo_client.ik, q, {f"ee_{A}": E_a, f"ee_{B}": E_b})
            if qb is None:
                why["A+B ik"] += 1
                continue
            qbp = kit.wait(curobo_client.ik, {**q, **qb}, {f"ee_{A}": E_a, f"ee_{B}": E_bp})
            if qbp is None:
                why["A+B ik"] += 1
                continue
            found = (T_s, {**q, **qbp}, E_b, E_bp, zb, {**q, **qb}, E_a)
            break
        if found:
            break
    if found is None:
        return fail(f"no side-by-side handover pose: {why}")
    T_s, qbp, E_b, E_bp, zb, qb, E_a = found
    BOTH = kit.ARM[A] + kit.ARM[B] + ["torso_1", "torso_2", "torso_3"]
    canned = {"A at spot, B ready": {k: qbp[k] for k in BOTH}, "B on it": {k: qb[k] for k in BOTH}}
    kit.note = f"{A} turns it, {B} comes alongside"
    goal_both = {k: qbp[k] for k in kit.ARM[A] + kit.ARM[B] + ["torso_1", "torso_2", "torso_3"]}
    q, ok = kit.go(q, goal_both, {**kit.closed(A, width), **kit.opened(B)})
    if not ok:
        return fail("no cuRobo path to the handover poses")
    kit.settle(q, rounds=3)
    out.append(f"at the spot: opening {np.round(kit.true_T(name)[:3, 2], 2)} (want level)")
    q, ok = kit.go(q, {k: qb[k] for k in BOTH}, {**kit.closed(A, width), **kit.opened(B)})    # B in, level, onto the other pair (pose found with A's)
    if not ok:
        return fail("B could not come in onto the socket")
    kit.arrive(q, [B])
    q = kit.drive(q, {**q, **kit.closed(B, w_b)}, 25)
    bench.advance(30)
    q = kit.drive(q, {**q, **kit.opened(A)}, 20)
    bench.advance(30)
    E_aw = ik.ee_pose(A, q)
    E_aw[:3, 3] += E_aw[:3, 2] * 0.08                                  # A backs off along its own tool axis (ee z points back from the fingers)
    sol = kit.wait(curobo_client.ik, q, {f"ee_{A}": E_aw, f"ee_{B}": ik.ee_pose(B, q)})
    if sol is not None:
        q, ok = kit.go(q, {k: sol[k] for k in BOTH}, {**kit.opened(A), **kit.closed(B, w_b)})
    q, ok = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[A]}, {**kit.opened(A), **kit.closed(B, w_b)})
    # B turns it 90 deg about the level axis across its fingers' axis and the opening: opening up, B above it
    Tn = kit.true_T(name)
    held_b = inv(ik.ee_pose(B, kit.q_now())) @ Tn
    E_bn = ik.ee_pose(B, q)
    axis_b = np.cross(Tn[:3, 2], [0, 0, 1.0])
    axis_b /= np.linalg.norm(axis_b)
    ctr = Tn[:3, 3] + Tn[:3, :3] @ np.array([0, 0, grasp.MID["socket"]])
    Rr = R.from_rotvec(axis_b * np.arccos(np.clip(Tn[2, 2], -1, 1))).as_matrix()
    E_up_b = np.eye(4)
    E_up_b[:3, :3] = Rr @ E_bn[:3, :3]
    E_up_b[:3, 3] = Rr @ (E_bn[:3, 3] - ctr) + ctr
    kit.note = f"{B}: turn it opening up"
    q, ok = kit.go_pose(q, B, E_up_b, kit.closed(B, w_b))
    Tn = kit.true_T(name)
    held_b = inv(ik.ee_pose(B, kit.q_now())) @ Tn
    out.append(f"B holds it: axis z {Tn[2, 2]:+.2f} (want +1)")
    canned["B turned it up"] = {k: q[k] for k in BOTH}

    # ---- 4. B sets it in a slot (any of four turns about vertical)
    kit.note = f"{B}: to the slot"
    kit.obstacles([name])
    place, ok = None, False
    for slot, yaw in [(sl, y_) for sl in ((0.665, -0.04), (0.665, -0.12), (0.665, 0.04)) for y_ in np.radians((0, 90, 180, 270))]:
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
    q = kit.drive(q, {**q, **kit.opened(B)}, 20)
    bench.advance(30)
    E_u = ik.ee_pose(B, q)
    E_u[2, 3] += 0.10
    q, ok = kit.straight(q, B, ik.ee_pose(B, q), E_u, kit.opened(B), step=0.015)
    q, ok = kit.go(q, {k: RB.WORK[k] for k in kit.ARM[B]}, kit.opened(B))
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
        key = f"handover_{case}_{A}_{axis}"
        json.dump(canned, open(d / f"{key}.json", "w"), indent=1)
        out.append(f"canned joint values saved: canned/{key}.json ({len(canned)} poses)")
    kit.note = f"handover {'OK' if ok else 'missed'}"
    rviz_live.snapshot(bench, note=kit.note)
    return "\n".join(out)
