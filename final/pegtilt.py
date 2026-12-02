"""Bench script: why does a held peg turn in the fingers? A face-down peg is back-grasped by the right hand (shallow or deep), lifted, then the hand is tilted about the
closing axis in 15 deg steps to 90 deg. Logged per step (ground truth): the peg's turn in the hand, finger efforts, and the finger-peg contact points (PhysX contact report).
  python3 final/dev_job.py final/pegtilt.py --bench --arg shape=keyed"""
import numpy as np


def run(bench, job):
    import dev_run
    import importlib
    import grasp
    importlib.reload(grasp)
    import ik
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE, body_corners
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysxSchema
    from scipy.spatial.transform import Rotation
    shape = job.get("shape", "keyed")
    names = list(bench.names)
    name = f"{shape}_peg"
    path = f"/World/Parts/{name}"
    view = RigidPrim(path)
    inv = np.linalg.inv
    out = []
    prim = bench.stage.GetPrimAtPath(path)
    cr = PhysxSchema.PhysxContactReportAPI.Apply(prim)
    cr.CreateThresholdAttr().Set(0.0)
    sim = get_physx_simulation_interface()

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

    def contacts():
        """Finger-peg contact points of the last step: [(body, point, normal, impulse)]."""
        headers, data = sim.get_contact_report()
        pts = []
        for h in headers:
            a, b = str(h.actor0), str(h.actor1)
            if name not in a and name not in b:
                continue
            other = b if name in a else a
            for i in range(h.contact_data_offset, h.contact_data_offset + h.num_contact_data):
                c = data[i]
                pts.append((other.split("/")[-1], np.array(c.position), np.array(c.normal), np.linalg.norm(np.array(c.impulse))))
        return pts

    f1, f2 = RB.FINGERS["right"]
    for deep in (False, True):
        dev_run.reset(bench, 1, only=shape, test=True)
        view.initialize()
        R = Rotation.from_euler("z", 20, degrees=True) * Rotation.from_euler("x", 180, degrees=True)
        lo = R.apply(body_corners(name)).min(axis=0)
        view.set_world_poses(np.array([[0.42, -0.20, TABLE - lo[2] + 0.001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
        view.set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(60)
        T0 = true_T()
        cands, width = grasp.grasps("peg", T0, deep=deep)
        pres = grasp.grasps("peg", T0, standoff=0.08, deep=deep)[0]
        q0 = {**q_now(), **RB.WORK}
        sol = None
        for Tp, Tg in zip(pres, cands):
            a = ik.solve("right", Tp, q0)
            b = ik.solve("right", Tg, {**q0, **a}) if a else None
            if b:
                sol = (Tg, a, b)
                break
        if sol is None:
            out.append(f"deep {deep}: no grasp in reach")
            continue
        Tg, a, b = sol
        q = {**q_now(), **RB.WORK, f1: -0.05, f2: 0.05}
        drive(q_now(), q, 90)
        drive(q, {**q, **a}, 90)
        q = {**q, **a}
        drive(q, {**q, **b}, 90)
        q = {**q, **b}
        q_cl = {**q, f1: -(width / 2 - 0.015), f2: width / 2 - 0.015}
        drive(q, q_cl, 25)
        bench.advance(40)
        T_up = ik.ee_pose("right", q_cl)
        T_up[2, 3] += 0.20
        s = ik.solve("right", T_up, q_cl)
        drive(q_cl, {**q_cl, **s}, 60)
        q = {**q_cl, **s}
        bench.advance(30)
        held = inv(ik.ee_pose("right", q_now())) @ true_T()
        T_ee = ik.ee_pose("right", q)
        c = T_ee[:3, 0]                                     # closing axis
        out.append(f"deep {deep}: pads {'mid-plate' if deep else 'top of the plate'}; peg mass 0.118 kg")
        for deg in (0, 15, 30, 45, 60, 75, 90):
            T_t = T_ee.copy()
            T_t[:3, :3] = kin.rodrigues(c, np.radians(deg)) @ T_ee[:3, :3]
            st = ik.solve("right", T_t, q)
            if st is None:
                out.append(f"  {deg:2d} deg: IK failed")
                break
            drive(q, {**q, **st}, 40)
            q = {**q, **st}
            bench.advance(30)
            h = inv(ik.ee_pose("right", q_now())) @ true_T()
            turn = np.degrees(np.arccos(np.clip((np.trace(held[:3, :3].T @ h[:3, :3]) - 1) / 2, -1, 1)))
            eff = bench.arm.get_measured_joint_efforts()[0]
            pts = contacts()
            fing = [p for p in pts if "finger" in p[0]]
            # contact points in the hand frame, to see where the fingers touch
            Tee = ik.ee_pose("right", q_now())
            loc = [np.round((inv(Tee) @ np.r_[p[1], 1.0])[:3] * 1000, 1).tolist() for p in fing]
            out.append(f"  hand tilted {deg:2d} deg: peg turned {turn:5.1f} deg in the hand, finger effort {eff[names.index(f1)]:+.0f}/{eff[names.index(f2)]:+.0f} N, "
                       f"{len(fing)} finger contacts {[p[0] for p in fing]} at (hand mm) {loc}")
    bench.arm.set_joint_position_targets(np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None])
    bench.advance(120)
    return "\n".join(out)
