"""Bench script: can the hand UNDER an upright set get out of the way so the set drops into the bin joined? The robot is set (not driven) into a two-hand hold of a
seated set over the bin, socket opening up (tilted `tilt` deg from vertical), peg on top; then: the peg hand opens and lifts away, the socket hand opens while
pulling down along the set's axis at `speed` m/s. Result: joined in the bin or not, per variant.
  python3 final/dev_job.py final/releasetest.py --bench --arg shape=round"""
import numpy as np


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
    # the set as inserted (canonical hands, as in the runs: centre (0.46, 0, 1.05), yaw 0, the first roll that solves)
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
    R_up = kin.rodrigues([1.0, 0, 0], np.radians(-90))                     # opening (-y) -> up
    torsos = [(0.2, -0.4, 1.3), (0.1, -0.2, 1.4), (0.3, -0.6, 1.3), (0.3, -0.6, 1.45)]
    views = {k: RigidPrim(f"/World/Parts/{shape}_{k}") for k in ("peg", "socket")}
    out = []
    for tilt in (float(t) for t in job.get("tilts", "30,0").split(",")):
        hold = None
        for (x, y), yaw, rc, t in [(p, yw, r, tt) for p in ((0.68, 0.0), (0.66, 0.0), (0.70, -0.04)) for yw in range(0, 360, 30) for r in range(0, 360, 45) for tt in torsos]:
            R = kin.rodrigues([0, 0, 1.0], np.radians(yaw)) @ kin.rodrigues([0, 1.0, 0], np.radians(tilt)) @ R_up @ kin.rodrigues(u0, np.radians(rc))
            G = np.eye(4)
            G[:3, :3], G[:3, 3] = R, np.array([x, y, 1.10]) - R @ joint
            qq = {**q0, "torso_1": t[0], "torso_2": t[1], "torso_3": t[2]}
            a = ik.solve("left", G @ Tl, qq)
            b = ik.solve("right", G @ Tr, {**qq, **a}) if a else None
            if b:
                hold = ({**qq, **a, **b}, G)
                break
        if hold is None:
            out.append(f"tilt {tilt:.0f}: no two-hand hold found")
            continue
        for speed in (float(v) for v in job.get("speeds", "1.0,0.5").split(",")):
            dev_run.reset(bench, 1, only=shape, test=True)
            for v in views.values():
                v.initialize()
            q, G = dict(hold[0]), hold[1]
            for side, kind in (("left", "socket"), ("right", "peg")):
                w = grasp.SPEC[kind]["width"]
                f1, f2 = RB.FINGERS[side]
                q[f1], q[f2] = -(w / 2 - 0.004), w / 2 - 0.004                  # pressing 4 mm in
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
                bench.arm.set_joint_position_targets(np.array([qd.get(n, q.get(n, bench.home[k])) for k, n in enumerate(names)], np.float32)[None])

            # 1. the peg hand opens and lifts 10 cm
            fr1, fr2 = RB.FINGERS["right"]
            q[fr1], q[fr2] = -0.05, 0.05
            cmd(q)
            bench.advance(40)
            T_r = ik.ee_pose("right", q)
            T_r[2, 3] += 0.10
            sr = ik.solve("right", T_r, q)
            if sr:
                for k in range(1, 21):
                    cmd({**q, **{n: q[n] + k / 20 * (sr[n] - q[n]) for n in sr}})
                    bench.advance(2)
                q.update(sr)
            # 2. the socket hand opens and pulls down along the axis, 15 cm at `speed`
            fl1, fl2 = RB.FINGERS["left"]
            q[fl1], q[fl2] = -0.05, 0.05
            # the left arm snaps back to its working pose in joint space (folding in and down, away from under the set): `speed` is the fraction of the
            # joints' speed limit used (1.0 = 2 rad/s on the joint that moves most)
            cmd({**q})
            bench.advance(int(job.get("open_ticks", 4)))                 # fingers start opening
            # first straight away from under the set along its axis, 6 cm in a few ticks (position-only IK: the orientation may drift), then fold back
            axis = (G @ T_s)[:3, 2]
            T_l = ik.ee_pose("left", q)
            qs = dict(q)
            n_drop = max(2, int(0.06 / (speed * 1.5) * 120))
            for k in range(1, n_drop + 1):
                Tk = T_l.copy()
                Tk[:3, 3] -= axis * 0.06 * k / n_drop
                sk = ik.solve("left", Tk, qs, w_rot=0.0)
                if sk is None:
                    break
                qs.update(sk)
                cmd(qs)
                bench.advance(1)
            bench.advance(int(job.get("drop_wait", 20)))
            q.update({n: qs[n] for n in ik.ARM["left"]})
            qa = dict(q)
            span = max(abs(RB.WORK[n] - q[n]) for n in ik.ARM["left"])
            ticks = max(3, int(span / (2.0 * speed) * 120))
            for k in range(1, ticks + 1):
                cmd({**qa, **{n: q[n] + k / ticks * (RB.WORK[n] - q[n]) for n in ik.ARM["left"]}})
                bench.advance(1)
            bench.advance(300)
            (ps,), (qsock,) = views["socket"].get_world_poses()
            (pp,), (qpeg,) = views["peg"].get_world_poses()
            zs = Rotation.from_quat(np.asarray(qsock)[[1, 2, 3, 0]]).apply([0, 0, 1])
            zp = Rotation.from_quat(np.asarray(qpeg)[[1, 2, 3, 0]]).apply([0, 0, 1])
            d = np.linalg.norm(np.asarray(pp) - np.asarray(ps))
            inbin = 0.60 < ps[0] < 0.81 and abs(ps[1]) < 0.17 and ps[2] < 0.9
            joined = abs(d - 0.060) < 0.006 and zs @ zp < -0.97
            hand = ik.ee_pose("left", dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]])))[:3, 3]
            out.append(f"tilt {tilt:.0f}, pull-out {speed:.1f} m/s: socket at {np.round(np.asarray(ps), 3)} (left hand at {np.round(hand, 3)}), in bin {inbin}, "
                       f"origins {d * 1000:.0f} mm, axes {zs @ zp:+.2f} -> {'JOINED' if inbin and joined else 'no'}")
    bench.arm.set_joint_position_targets(np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None])
    bench.advance(120)
    return "\n".join(out)
