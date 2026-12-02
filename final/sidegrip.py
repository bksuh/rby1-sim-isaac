"""Bench script (peg variant below): a socket lying on a side, taken from above by the side grasp (grasp.grasps), lifted and turned about the closing axis until its opening faces up.
Measures (ground truth) how far the socket tilts / slips in the fingers. The robot is driven directly (joint targets), no policy.
  python3 final/dev_job.py final/sidegrip.py --bench --arg shape=keyed"""
import numpy as np


def run(bench, job):
    import dev_run
    import grasp
    import ik
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE, body_corners
    from scipy.spatial.transform import Rotation
    shape = job.get("shape", "keyed")
    names = list(bench.names)
    name = f"{shape}_socket"
    view = RigidPrim(f"/World/Parts/{name}")
    inv = np.linalg.inv
    out = []

    def true_T():
        (p,), (qw,) = view.get_world_poses()
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(np.asarray(qw)[[1, 2, 3, 0]]).as_matrix()
        T[:3, 3] = p
        return T

    def q_now():
        return dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))

    def drive(q_from, q_to, ticks):
        for k in range(1, ticks + 1):
            u = k / ticks
            qq = {n: q_from.get(n, 0.0) + u * (q_to.get(n, q_from.get(n, 0.0)) - q_from.get(n, 0.0)) for n in set(q_from) | set(q_to)}
            bench.arm.set_joint_position_targets(np.array([qq.get(n, bench.home[i]) for i, n in enumerate(names)], np.float32)[None])
            bench.advance(1)
        bench.world.render()

    f1, f2 = RB.FINGERS["left"]
    for rest in (job.get("rests") or "x90,x-90,y90,y-90").split(","):
        for yaw in (0, 60):
            dev_run.reset(bench, 1, only=shape, test=True)
            view.initialize()
            R = Rotation.from_euler("z", yaw, degrees=True) * Rotation.from_euler(rest[0], float(rest[1:]), degrees=True)
            lo = R.apply(body_corners(name)).min(axis=0)
            view.set_world_poses(np.array([[0.42, 0.20, TABLE - lo[2] + 0.001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
            view.set_velocities(np.zeros((1, 6), np.float32))
            bench.advance(60)
            T0 = true_T()
            cands, width = grasp.grasps("socket", T0)
            pres = grasp.grasps("socket", T0, standoff=0.08)[0]
            q0 = {**q_now(), **RB.WORK}
            sol = None
            for Tp, Tg in zip(pres, cands):
                a = ik.solve("left", Tp, q0)
                b = ik.solve("left", Tg, {**q0, **a}) if a else None
                if b:
                    sol = (Tg, a, b)
                    break
            tag = f"{rest:>5} yaw {yaw:2d}"
            if sol is None:
                out.append(f"{tag}: no side grasp in reach")
                continue
            Tg, a, b = sol
            q = q_now()
            q_open = {**q, **RB.WORK, f1: -0.05, f2: 0.05}
            drive(q, q_open, 90)
            drive(q_open, {**q_open, **a}, 90)
            q = {**q_open, **a}
            drive(q, {**q, **b}, 90)
            q = {**q, **b}
            q_cl = {**q, f1: -(width / 2 - 0.015), f2: width / 2 - 0.015}
            drive(q, q_cl, 25)
            bench.advance(40)
            gap_mm = (q_now()[f2] - q_now()[f1]) * 1000
            held = inv(ik.ee_pose("left", q_now())) @ true_T()               # the socket in the hand right after closing (truth)
            ideal = inv(Tg) @ T0
            d = held[:3, 3] - ideal[:3, 3]
            out.append(f"    grasp off the planned one by {np.linalg.norm(d) * 1000:.1f} mm (hand frame {np.round(d * 1000, 1)} mm; ee z = towards the palm), "
                       f"hand reached {(ik.ee_pose('left', q_now())[:3, 3] - Tg[:3, 3]) * 1000} mm off target")
            # lift 15 cm
            T_up = ik.ee_pose("left", q_cl)
            T_up[2, 3] += 0.15
            s = ik.solve("left", T_up, q_cl)
            if s is None:
                out.append(f"{tag}: gap {gap_mm:.0f} mm, lift IK failed")
                continue
            drive(q_cl, {**q_cl, **s}, 60)
            q = {**q_cl, **s}
            # turn about the closing axis (ee x) until the socket opening points up, moved to (0.43, 0.06, 1.0)
            T_ee = ik.ee_pose("left", q)
            z_s = (T_ee @ held)[:3, 2]
            c = T_ee[:3, 0]
            ang = min((np.radians(d) for d in (90, -90)), key=lambda t: -(kin.rodrigues(c, t) @ z_s)[2])
            Rt = kin.rodrigues(c, ang)
            T_t = T_ee.copy()
            T_t[:3, :3] = Rt @ T_ee[:3, :3]
            T_t[:3, 3] = np.array([0.43, 0.06, 1.0]) - Rt @ T_ee[:3, :3] @ held[:3, 3] + (T_t[:3, 3] - T_t[:3, 3])
            qq = None
            for tor in (None, (0.1, -0.2, 0.2), (0.2, -0.4, 0.3)):
                q_s = dict(q) if tor is None else {**q, "torso_1": tor[0], "torso_2": tor[1], "torso_3": q["torso_3"] + tor[2]}
                st = ik.solve("left", T_t, q_s)
                if st:
                    qq = {**q_s, **st}
                    break
            if qq is None:
                out.append(f"{tag}: gap {gap_mm:.0f} mm, upright pose IK failed")
                continue
            if job.get("trace"):
                ee0 = ik.ee_pose("left", q_now())
                for k in range(1, 151):
                    u = k / 150
                    qk = {n: q.get(n, 0.0) + u * (qq.get(n, q.get(n, 0.0)) - q.get(n, 0.0)) for n in set(q) | set(qq)}
                    bench.arm.set_joint_position_targets(np.array([qk.get(n, bench.home[i]) for i, n in enumerate(names)], np.float32)[None])
                    bench.advance(1)
                    if k % 15 == 0:
                        qn = q_now()
                        ee = ik.ee_pose("left", qn)
                        h = inv(ee) @ true_T()
                        hand_turn = np.degrees(np.arccos(np.clip((np.trace(ee0[:3, :3].T @ ee[:3, :3]) - 1) / 2, -1, 1)))
                        part_turn = np.degrees(np.arccos(np.clip(h[:3, 2] @ held[:3, 2], -1, 1)))
                        eff = bench.arm.get_measured_joint_efforts()[0] if hasattr(bench.arm, "get_measured_joint_efforts") else None
                        fe = "" if eff is None else f" finger effort {eff[names.index(f1)]:+.1f} / {eff[names.index(f2)]:+.1f} N"
                        out.append(f"    tick {k:3d}: hand turned {hand_turn:5.1f} deg, socket turned in hand {part_turn:5.1f} deg, slip {np.linalg.norm(h[:3, 3] - held[:3, 3]) * 1000:5.1f} mm,"
                                   f" fingers {qn[f1] * 1000:+.1f} / {qn[f2] * 1000:+.1f} mm{fe}")
            else:
                drive(q, qq, 150)
            bench.advance(240)
            T_end = true_T()
            tilt = np.degrees(np.arccos(np.clip(T_end[2, 2], -1, 1)))
            held_end = inv(ik.ee_pose("left", q_now())) @ T_end
            slip = np.linalg.norm(held_end[:3, 3] - held[:3, 3]) * 1000
            turn = np.degrees(np.arccos(np.clip(held_end[:3, 2] @ held[:3, 2], -1, 1)))
            out.append(f"{tag}: closed on {width * 1000:.0f} mm face (gap {gap_mm:.0f}), upright: opening {tilt:.1f} deg off vertical, "
                       f"slipped {slip:.1f} mm / turned {turn:.1f} deg in the hand, socket z {T_end[2, 3]:.3f}")
    bench.arm.set_joint_position_targets(np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None])
    bench.advance(120)
    return "\n".join(out)
