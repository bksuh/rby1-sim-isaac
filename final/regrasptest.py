"""Bench script: the set held upright by both hands (socket below, opening up, peg on top); the peg hand lets go (the peg stays seated by its weight), takes the socket
by its side faces from above, the socket hand lets go and drops away, then the peg hand alone sets the set down on the bin floor (hand above it: no drop) at each of
three bin slots. Joined or not per slot.   python3 final/dev_job.py final/regrasptest.py --bench --arg shape=round"""
import numpy as np

SLOTS = [(0.70, -0.10), (0.70, 0.0), (0.70, 0.10)]


def run(bench, job):
    import dev_run
    import grasp
    import ik
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    from skills import assembly, SOCKET_DEPTH
    shape = job.get("shape", "round")
    names = list(bench.names)
    inv = np.linalg.inv
    q0 = dict(RB.WORK)
    for roll in np.radians((0, 90, 180, 270)):
        T_s, T_p = assembly(np.array([0.46, 0, 1.05]), 0.0, roll, 0.0)
        Tl = next((T for T in grasp.back_grasp("socket", T_s) if ik.solve("left", T, q0) is not None), None)
        if Tl is None:
            continue
        sl = ik.solve("left", Tl, q0)
        Tr = next((T for T in grasp.back_grasp("peg", T_p) if ik.solve("right", T, {**q0, **sl}) is not None), None)
        if Tr is not None:
            break
    held_s, held_p = inv(Tl) @ T_s, inv(Tr) @ T_p
    joint = T_s[:3, 3] + T_s[:3, 2] * SOCKET_DEPTH
    u0 = T_s[:3, 2]
    R_up = kin.rodrigues([1.0, 0, 0], np.radians(-90))
    torsos = [(0.85, -1.7, 1.05), (0.4, -0.8, 1.2), (0.3, -0.6, 1.3), (0.2, -0.4, 1.3), (0.7, -1.4, 1.0)]
    views = {k: RigidPrim(f"/World/Parts/{shape}_{k}") for k in ("peg", "socket")}
    # an upright two-hand hold from which the peg hand can also take the socket from above
    hold = None
    stats = {}
    for (x, y), yaw, rc, t in [(p, yw, r, tt) for p in ((0.45, 0.0), (0.55, 0.0), (0.62, 0.0), (0.45, 0.06)) for yw in range(0, 360, 30) for r in range(0, 360, 45) for tt in torsos]:
        R = kin.rodrigues([0, 0, 1.0], np.radians(yaw)) @ R_up @ kin.rodrigues(u0, np.radians(rc))
        G = np.eye(4)
        G[:3, :3], G[:3, 3] = R, np.array([x, y, 1.15]) - R @ joint
        qq = {**q0, "torso_1": t[0], "torso_2": t[1], "torso_3": t[2]}
        a = ik.solve("left", G @ Tl, qq)
        b = ik.solve("right", G @ Tr, {**qq, **a}) if a else None
        if not b:
            continue
        qq.update(a)
        qq.update(b)
        T_sock = G @ T_s
        # side grasp: tool horizontal along the socket's x or y (both horizontal: it stands upright), closing on the other pair of side faces, pads at mid-height
        Rs = T_sock[:3, :3]
        pads = T_sock[:3, 3] + Rs[:, 2] * 0.0195
        cands = []
        for tool_ax, close_ax, axis_name in ((1, 0, "x"), (0, 1, "y")):
            for sgn in (1.0, -1.0):
                cands.append(grasp._ee(Rs[:, close_ax], sgn * Rs[:, tool_ax], pads, 0.0))
        axis = None
        for ci, Tg in enumerate(cands):
            axis = "x" if ci < 2 else "y"
            T_up = ik.ee_pose("right", qq)
            T_up[2, 3] += 0.10
            up = ik.solve("right", T_up, qq)
            Tpre = Tg.copy()
            Tpre[:3, 3] += Tg[:3, 2] * 0.08                            # 8 cm back along its own tool
            seeds = [{**qq, **(up or {})}, {**qq, **{n: RB.WORK[n] for n in ik.ARM["right"]}}]
            pre = next((p_ for p_ in (ik.solve("right", Tpre, sd) for sd in seeds) if p_), None)
            g = ik.solve("right", Tg, {**qq, **pre}) if pre else None
            stats[(bool(up), bool(pre), bool(g))] = stats.get((bool(up), bool(pre), bool(g)), 0) + 1
            if g:
                hold = (dict(qq), G, Tg, axis, up, pre, g)
                break
        if hold:
            break
    if hold is None:
        return f"no upright hold with a reachable side regrasp (lift ok, pre-pose ok, grasp ok: counts {stats})"
    out = [f"hold at {np.round(hold[1][:3, 3] + hold[1][:3, :3] @ joint, 3)}"]
    for slot in SLOTS:
        dev_run.reset(bench, 1, only=shape, test=True)
        for v in views.values():
            v.initialize()
        q, G, Tg, axis, up, pre, g = dict(hold[0]), hold[1], hold[2], hold[3], hold[4], hold[5], hold[6]
        for side, kind in (("left", "socket"), ("right", "peg")):
            w = grasp.SPEC[kind]["width"]
            f1, f2 = RB.FINGERS[side]
            q[f1], q[f2] = -(w / 2 - 0.004), w / 2 - 0.004
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        qt = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
        for kind, held, side in (("socket", held_s, "left"), ("peg", held_p, "right")):
            T = kin.CHAINS[side].pose(qt) @ held
            views[kind].set_world_poses(np.array([T[:3, 3]], np.float32), np.array([Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]], np.float32))
            views[kind].set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(60)

        def cmd(qd):
            bench.arm.set_joint_position_targets(np.array([qd.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None])

        def go(target, ticks=40):
            start = dict(q)
            for k in range(1, ticks + 1):
                cmd({**q, **{n: start[n] + k / ticks * (target[n] - start[n]) for n in target}})
                bench.advance(1)
            q.update(target)

        def dist():
            (ps,), _ = views["socket"].get_world_poses()
            (pp,), _ = views["peg"].get_world_poses()
            return np.linalg.norm(np.asarray(pp) - np.asarray(ps)) * 1000

        fr1, fr2 = RB.FINGERS["right"]
        fl1, fl2 = RB.FINGERS["left"]
        q[fr1], q[fr2] = -0.05, 0.05                                   # 1. peg hand opens (the peg rests seated), lifts, comes down beside the socket
        cmd(q)
        bench.advance(40)
        if up:
            go(up, 30)
        go(pre, 40)
        go(g, 40)
        d1 = dist()
        w = grasp.WIDTH["socket"][axis]
        q[fr1], q[fr2] = -(w / 2 - 0.006), w / 2 - 0.006                # 2. closes on the socket's side faces
        cmd(q)
        bench.advance(40)
        q[fl1], q[fl2] = -0.05, 0.05                                   # 3. socket hand opens and drops away
        cmd(q)
        bench.advance(30)
        T_l = ik.ee_pose("left", q)
        T_l[2, 3] -= 0.06
        sl2 = ik.solve("left", T_l, q, w_rot=0.0)
        if sl2:
            go(sl2, 30)
        go({n: RB.WORK[n] for n in ik.ARM["left"]}, 80)
        d2 = dist()
        # 4. the peg hand alone: over the slot, down until the socket is 5 mm over the bin floor, open, up
        T_now = ik.ee_pose("right", q)
        (ps,), _ = views["socket"].get_world_poses()
        ps = np.asarray(ps)
        # the set upright: turn it about vertical as needed (search), socket bottom 5 mm over the floor at the slot; and 15 cm above that to come in from
        so = sd = None
        for dyaw in list(range(0, 360, 20)):
            Rz = kin.rodrigues([0, 0, 1.0], np.radians(dyaw))
            T_low = np.eye(4)
            T_low[:3, :3] = Rz @ T_now[:3, :3]
            T_low[:3, 3] = Rz @ (T_now[:3, 3] - ps) + np.array([slot[0], slot[1], 0.786 + 0.005])
            T_high = T_low.copy()
            T_high[2, 3] += 0.15
            for t in torsos:
                qt_ = {**q, "torso_1": t[0], "torso_2": t[1], "torso_3": t[2]}
                hi = ik.solve("right", T_high, qt_) or ik.solve("right", T_high, {**qt_, **{n: RB.WORK[n] for n in ik.ARM["right"]}})
                lo = ik.solve("right", T_low, {**qt_, **hi}) if hi else None
                if lo:
                    so = {**hi, "torso_1": t[0], "torso_2": t[1], "torso_3": t[2]}
                    sd = lo
                    break
            if so:
                break
        if not so:
            out.append(f"slot {slot}: not reachable with the set (after the regrasp: {d1:.0f} -> {d2:.0f} mm)")
            continue
        go(so, 150)
        go(sd, 90)
        q[fr1], q[fr2] = -0.05, 0.05
        cmd(q)
        bench.advance(40)
        T_up2 = ik.ee_pose("right", q)
        T_up2[2, 3] += 0.12
        su = ik.solve("right", T_up2, q)
        if su:
            go(su, 40)
        bench.advance(120)
        (ps,), (qs_,) = views["socket"].get_world_poses()
        (pp,), (qp_,) = views["peg"].get_world_poses()
        zs = Rotation.from_quat(np.asarray(qs_)[[1, 2, 3, 0]]).apply([0, 0, 1])
        zp = Rotation.from_quat(np.asarray(qp_)[[1, 2, 3, 0]]).apply([0, 0, 1])
        d = np.linalg.norm(np.asarray(pp) - np.asarray(ps))
        inbin = 0.60 < ps[0] < 0.81 and abs(ps[1]) < 0.17 and ps[2] < 0.9
        joined = abs(d - 0.060) < 0.006 and zs @ zp < -0.97
        out.append(f"slot {slot}: {'set down' if sd else 'not lowered'}; peg hand let go {d1:.0f} mm, after the regrasp {d2:.0f} mm, end: socket {np.round(np.asarray(ps), 3)}, "
                   f"{d * 1000:.0f} mm, axes {zs @ zp:+.2f} -> {'JOINED IN BIN' if inbin and joined else 'no'}")
    cmd({n: RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)})
    bench.advance(120)
    return "\n".join(out)
