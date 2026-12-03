"""Bench script: can position control put a socket on its bin slot to the mm? Both sockets laid face-up in the socket zone (the other parts moved off the table), the
left hand takes each from above (grasp.top_grasp), carries it to its slot (skills.SLOTS, either way round) and lets go 2 mm over the floor. The part's pose comes
from the truth (est=truth) or the stereo 6D (est=stereo); placement scored against the slot with the truth. Watch in RViz: final/rviz/launch.sh live.
  python3 final/dev_job.py final/placetest.py --bench --arg seed=1 [--arg est=stereo]"""
import importlib

import numpy as np


def run(bench, job):
    importlib.invalidate_caches()
    import dev_run
    import grasp
    import ik
    import kin
    import robot as RB
    import rviz_live
    import skills
    import stereo6d
    import stereo_view
    for m in (grasp, skills, rviz_live, stereo6d, stereo_view):
        importlib.reload(m)
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS, TABLE, body_corners
    from scipy.spatial.transform import Rotation
    inv = np.linalg.inv
    names = list(bench.names)
    rng = np.random.default_rng(int(job.get("seed", 1)))
    dev_run.reset(bench, int(job.get("seed", 1)), test=True)
    for k, n in enumerate(p for p in PARTS if not p.endswith("socket") or p.split("_")[0] not in skills.SLOTS):
        v = RigidPrim("/World/Parts/" + n)
        v.initialize()
        v.set_world_poses(np.array([[2.0 + 0.2 * k, 2.0, 0.1]], np.float32))
    spots = {"round": (0.40, 0.14), "keyed": (0.48, 0.28)}
    for shape, (x, y) in spots.items():
        n = f"{shape}_socket"
        v = RigidPrim("/World/Parts/" + n)
        v.initialize()
        R = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi))
        lo = R.apply(body_corners(n)).min(axis=0)
        v.set_world_poses(np.array([[x, y, TABLE - lo[2] + 0.001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
        v.set_velocities(np.zeros((1, 6), np.float32))
    full = np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(120)
    bench.world.render()
    f1, f2 = RB.FINGERS["left"]
    out = []
    state = {"targets": {}, "note": ""}

    def q_now():
        return dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))

    comp = {}                                   # sag compensation [rad] added to the commanded arm / torso joints: the PD drives stop short under gravity (~1 cm at the hand)
    LOOP = [n for n in names if n.startswith(("torso", "left_arm"))]

    def drive(q_from, q_to, ticks, learn=0.0):
        for k in range(1, ticks + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * k / ticks)                         # smooth start and stop
            qq = {n: q_from.get(n, 0.0) + u * (q_to.get(n, q_from.get(n, 0.0)) - q_from.get(n, 0.0)) for n in set(q_from) | set(q_to)}
            bench.arm.set_joint_position_targets(np.array([qq.get(n, bench.home[i]) + comp.get(n, 0.0) for i, n in enumerate(names)], np.float32)[None])
            bench.advance(1)
            if k % 8 == 0 or k == ticks:
                bench.world.render()
                rviz_live.snapshot(bench, targets=state["targets"], note=state["note"])
        qm = q_now()
        for n in LOOP:                                                         # learn the sag where the arm is now (it changes slowly along a path)
            if n in q_to:
                comp[n] = float(np.clip(comp.get(n, 0.0) + learn * (q_to[n] - qm[n]), -0.15, 0.15))
        return dict(q_to)

    def settle(q, rounds=12, tol=np.radians(0.04)):
        """Hold q until the measured joints match it (the sag compensation converged here)."""
        for _ in range(rounds):
            drive(q, q, 30, learn=0.5)                                        # held still: a slow update, no shaking
            r = max(abs(q[n] - q_now()[n]) for n in LOOP if n in q)
            if r < tol:
                break
        return r

    def true_T(n):
        return np.array(rviz_live.truth([n])[n])

    def estimate(n):
        if job.get("est", "truth") == "truth":
            return true_T(n)
        import sam_client
        import scan
        import stereo6d
        import stereo_client
        import stereo_view
        from rig import STEREO
        left, right, _, K, T_cam = stereo_view.capture(bench, {**q_now(), **RB.SCAN})
        depth = stereo_client.depth(left, right, K, STEREO["head"])
        small = left.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        Ks = K.copy()
        Ks[:2] /= 2
        Ks[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5
        inst = sam_client.parts(small)
        sam_client.close()
        found = [d for d in scan.scan(small, Ks, T_cam, instances=inst) if d["kind"] == "socket"]
        Tt = true_T(n)                                                     # which scanned socket is this one: the nearest (bench bookkeeping only)
        d = min(found, key=lambda d: np.linalg.norm(d["T"][:2, 3] - Tt[:2, 3]))
        import cv2
        sil = scan._full_silhouette("socket", d["T"], Ks, T_cam, small.shape[:2])
        m = max((i for i in inst if i["kind"] == "socket"), key=lambda i: (i["mask"] & sil).sum())["mask"]
        m = cv2.erode(cv2.resize(m.astype(np.uint8), (1280, 960), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
        T, _, _, _ = stereo6d.fit(depth, K, T_cam, m, n.split("_")[0], "socket", d["T"])
        return T

    LIFT = 0.15

    def line(A, B, step=0.015, turn=np.radians(5)):
        """Poses on the straight line A -> B, the turn spread evenly (slerp), every `step` m / `turn` rad."""
        from scipy.spatial.transform import Slerp
        n_ = max(1, int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / step,
                                    Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude() / turn))))
        sl = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
        out_ = []
        for u in np.linspace(0, 1, n_ + 1)[1:]:
            E = np.eye(4)
            E[:3, :3] = sl(u).as_matrix()
            E[:3, 3] = A[:3, 3] + u * (B[:3, 3] - A[:3, 3])
            out_.append(E)
        return out_

    def ik_path(poses, q):
        path = []
        for E in poses:
            s_ = ik.solve("left", E, q, margin=0.01, iters=400)                       # the plan may already sit inside the default 0.05 rad margin
            if s_ is None:
                np.save("/tmp/rt758_dev/ik_fail.npy", {"E": E, "q": q}, allow_pickle=True)
                raise RuntimeError("no IK on the way")
            q = {**q, **s_}
            path.append(q)
        return path

    looks = []

    def aim_head(target, q):
        """head_0 / head_1 that point the head pair's centre line at `target` (grid search; the torso as in q)."""
        lo = dict(zip(names, bench.low))
        hi = dict(zip(names, bench.high))
        best = None
        for h0 in np.linspace(max(-0.9, lo["head_0"]), min(0.9, hi["head_0"]), 37):
            for h1 in np.linspace(max(-0.3, lo["head_1"]), min(1.4, hi["head_1"]), 35):
                qq = {**q, "head_0": h0, "head_1": h1}
                Tl, Tr = kin.camera_pose("head", qq), kin.camera_pose("head_r", qq)
                c = (Tl[:3, 3] + Tr[:3, 3]) / 2
                v = target - c
                score = Tl[:3, 2] @ (v / np.linalg.norm(v))
                if best is None or score > best[0]:
                    best = (score, h0, h1)
        return {"head_0": best[1], "head_1": best[2]}

    def measure(n, T_pred, q):
        """The socket's pose: the truth (est=truth) or a head stereo look (FoundationStereo + CAD ICP from T_pred); the truth only scores the look."""
        if job.get("est", "truth") == "truth":
            return true_T(n)
        import cv2
        import stereo6d
        import stereo_client
        import vision
        from rig import STEREO
        q = drive(q, {**q, **aim_head(T_pred[:3, 3] + T_pred[:3, :3] @ np.array([0, 0, 0.02]), q)}, 40)
        bench.advance(20)
        for _ in range(6):
            bench.world.render()
        left, right = (np.ascontiguousarray(bench.cameras[k].get_rgba()[:, :, :3]) for k in ("head", "head_r"))
        K = np.asarray(bench.cameras["head"].get_intrinsics_matrix(), float)
        T_cam = kin.camera_pose("head", q_now())
        depth = stereo_client.depth(left, right, K, STEREO["head"])
        m = cv2.erode(vision.masks(left)["socket"], np.ones((5, 5), np.uint8)) > 0
        T, rms, npts = stereo6d.track(depth, m, K, T_cam, n.split("_")[0], "socket", T_pred)
        Tt = true_T(n)
        if T is None:
            looks.append(f"stereo look: only {npts} points, kept the prediction")
            return T_pred
        e = (T[:3, 3] - Tt[:3, 3]) * 1000
        looks.append(f"stereo look: {npts} pts, rms {rms * 1000:.2f} mm, off the truth {np.round(e, 2)} mm / "
                     f"{np.degrees(np.arccos(np.clip((np.trace(T[:3, :3].T @ Tt[:3, :3]) - 1) / 2, -1, 1))):.2f} deg")
        return T

    def follow(q, path, op_cl, ticks_per=6):
        for qq in path:
            q = drive(q, {**qq, **op_cl}, ticks_per)
        return q

    torsos = [(sq, lean) for lean in (0.5, 0.65, 0.35) for sq in (0.6, 0.75, 0.85)]
    for shape, (sx, sy) in skills.SLOTS.items():
        n = f"{shape}_socket"
        q = drive(q_now(), {**RB.WORK, f1: -0.05, f2: 0.05}, 60)              # back to the working posture, hand open (the scan pose for est=stereo is set there)
        T0 = estimate(n)
        cands, axis = grasp.top_grasp("socket", T0)
        pres = grasp.top_grasp("socket", T0, standoff=0.08)[0]
        plan = None
        for sq, lean in torsos:
            qt = {**q, "torso_1": sq, "torso_2": -2 * sq, "torso_3": sq + lean}
            for Tg, Tp in zip(cands, pres):
                held = inv(Tg) @ T0
                for yaw in (0.0, np.pi):
                    T_slot = np.eye(4)
                    T_slot[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                    T_slot[:3, 3] = [sx, sy, skills.BIN_FLOOR + 0.002]
                    E_place = T_slot @ inv(held)
                    E_lift = Tg.copy()
                    E_lift[2, 3] += LIFT
                    E_pre = E_place.copy()
                    E_pre[2, 3] = E_lift[2, 3]                               # over the slot at the carry height: the socket bottom 15 cm up, clear of the bin wall
                    legs = [line(Tp, Tg), line(Tg, E_lift), line(E_lift, E_pre), line(E_pre, E_place)]
                    sol, qq = [], dict(qt)
                    s = ik.solve("left", Tp, qq)
                    if s is None:
                        continue
                    qq = {**qq, **s}
                    for leg in legs:
                        path = []
                        for E in leg:
                            s = ik.solve("left", E, qq)
                            if s is None or max(abs(s[k] - qq[k]) for k in s) > 0.35:        # no IK, or a joint jumps (a different arm branch)
                                break
                            qq = {**qq, **s}
                            path.append(dict(qq))
                        else:
                            sol.append(path)
                            continue
                        break
                    if len(sol) == 4:
                        plan = (sol, T_slot, held, Tg, {**qt, **ik.solve("left", Tp, qt)})
                        break
                if plan:
                    break
            if plan:
                break
        if plan is None:
            out.append(f"{shape}: no torso / grasp / turn reaches both the socket and its slot")
            continue
        (p_down, p_lift, p_carry, p_place), T_slot, held, Tg, q_pre = plan
        state["targets"][f"{n}:target"] = T_slot
        state["note"] = f"{shape} socket -> slot"
        op, cl = {f1: -0.05, f2: 0.05}, {f1: -(0.084 / 2 - 0.015), f2: 0.084 / 2 - 0.015}
        phases = []

        def note(label):
            h = inv(ik.ee_pose("left", q_now())) @ true_T(n)
            phases.append(f"{label}: in hand {np.round((h[:3, 3] - held[:3, 3]) * 1000, 1)} mm, turned "
                          f"{np.degrees(np.arccos(np.clip((np.trace(h[:3, :3].T @ held[:3, :3]) - 1) / 2, -1, 1))):.1f} deg, socket z {true_T(n)[2, 3]:.3f}")
        q = drive(q, {**q_pre, **op}, 150)                                   # torso leaned and hand over the socket, high
        q = follow(q, p_down, op, 8)
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        held_true = inv(ik.ee_pose("left", q_now())) @ true_T(n)
        note("closed")
        q = follow(q, p_lift, cl, 6)
        note("lifted")
        # re-aim with the socket as it actually sits in the hand (here the truth; on the robot a stereo look), then carry, hover 1 cm up, correct once more, set down
        E_now = ik.ee_pose("left", q_now())
        held_m = inv(E_now) @ (true_T(n) if job.get("est", "truth") == "truth" else E_now @ held)   # stereo: the planned grasp (a held socket shows one face)
        E_place = T_slot @ inv(held_m)
        E_pre = E_place.copy()
        E_pre[2, 3] = E_now[2, 3]
        E_hover = E_place.copy()
        E_hover[2, 3] += 0.010
        q = follow(q, ik_path(line(ik.ee_pose("left", q), E_pre), q), cl, 8)
        note("over slot")
        q = follow(q, ik_path(line(E_pre, E_hover), q), cl, 10)
        resid = settle(q)
        phases.append(f"hover: joints within {np.degrees(resid):.2f} deg of the command after the sag loop")
        Tm = measure(n, ik.ee_pose("left", q_now()) @ held_m, q)
        resid = settle(q)
        err = T_slot[:3, 3] - Tm[:3, 3]
        dyaw = np.arctan2(Tm[:3, 0] @ T_slot[:3, 1] - Tm[:3, 1] @ T_slot[:3, 0], Tm[:3, 0] @ T_slot[:3, 0] + Tm[:3, 1] @ T_slot[:3, 1])
        if np.hypot(err[0], err[1]) > 0.006 or abs(dyaw) > np.radians(3):                # a correction this big is the look's error, not the hand's
            phases.append(f"hover look ignored (asked {np.round(err[:2] * 1000, 1)} mm, {np.degrees(dyaw):+.1f} deg)")
            err[:2], dyaw = 0.0, 0.0
        E_now = ik.ee_pose("left", q)                                         # the commanded pose (the loop made the measured one match it)
        Rz = Rotation.from_euler("z", dyaw).as_matrix()
        E_fix = E_now.copy()                                                  # turn about the socket's own vertical axis, shift by the xy error, then down
        E_fix[:3, :3] = Rz @ E_now[:3, :3]
        E_fix[:3, 3] = Rz @ (E_now[:3, 3] - Tm[:3, 3]) + Tm[:3, 3] + np.array([err[0], err[1], 0.0])
        phases.append(f"hover: socket off the slot by {np.round(err[:2] * 1000, 2)} mm, yaw {np.degrees(dyaw):+.2f} deg -> corrected")
        try:
            q = follow(q, ik_path(line(E_now, E_fix), q), cl, 8)
        except RuntimeError as e:
            q_cmd = ik.ee_pose("left", q)
            return "\n".join(out + phases + [f"{e}: E_now {np.round(E_now[:3, 3], 4)} commanded ee {np.round(q_cmd[:3, 3], 4)} E_fix {np.round(E_fix[:3, 3], 4)} "
                                              f"dyaw {np.degrees(dyaw):.2f} err {np.round(err * 1000, 1)}"])
        E_down = E_fix.copy()
        E_down[2, 3] -= Tm[2, 3] - (skills.BIN_FLOOR + 0.004)                   # bottom 4 mm over the floor: no contact before the fingers open
        phases.append(f"   E_now {np.round(E_now[:3, 3], 4)} E_fix {np.round(E_fix[:3, 3], 4)} E_down {np.round(E_down[:3, 3], 4)} Tm z {Tm[2, 3]:.4f}")
        try:
            q = follow(q, ik_path(line(E_fix, E_down), q), cl, 10)
            settle(q)
        except RuntimeError as e:
            return "\n".join(out + phases + [str(e)])
        bench.advance(30)
        note("down")
        q = drive(q, {**q, f1: q[f1] - 0.006, f2: q[f2] + 0.006}, 40)       # open a little, slowly: the pads let go without dragging the socket
        bench.advance(60)
        note("released")
        q_place = dict(q)
        q = drive(q, {**q, **op}, 30)                                       # then wide open before the hand moves, so no pad rubs the socket on the way up
        bench.advance(30)
        T_rel = true_T(n)
        E_up = ik.ee_pose("left", q)
        E_up[2, 3] += 0.10
        q = follow(q, ik_path(line(ik.ee_pose("left", q), E_up), q), op, 6)
        bench.advance(120)
        moved = (true_T(n)[:3, 3] - T_rel[:3, 3]) * 1000
        phases.append(f"hand away: socket moved {np.round(moved, 2)} mm while the hand left")
        if job.get("est", "truth") != "truth":                                # the socket alone on the bin floor, opening up: the pose the peg will be aimed at
            measure(n, T_slot, q)
            looks[-1] = "after placing, " + looks[-1]
        out.extend("   " + x for x in phases + looks)
        looks.clear()
        Tt = true_T(n)
        d = (Tt[:3, 3] - T_slot[:3, 3]) * 1000
        yaw_err = np.degrees(np.arctan2(T_slot[:3, 0] @ Tt[:3, 1] - T_slot[:3, 1] @ Tt[:3, 0], T_slot[:3, 0] @ Tt[:3, 0] + T_slot[:3, 1] @ Tt[:3, 1]))
        tilt = np.degrees(np.arccos(np.clip(Tt[2, 2], -1, 1)))
        slip = (held_true[:3, 3] - held[:3, 3]) * 1000
        out.append(f"{shape}: placed off the slot by x {d[0]:+.2f} y {d[1]:+.2f} mm (|xy| {np.hypot(d[0], d[1]):.2f}), z {d[2] - 0:+.2f} mm over the slot "
                   f"(released 2 mm up), yaw {yaw_err:+.2f} deg, tilt {tilt:.2f} deg; in the hand after closing it sat {np.round(slip, 2)} mm off the plan")
        state["note"] = f"{shape}: |xy| {np.hypot(d[0], d[1]):.1f} mm, yaw {yaw_err:+.1f} deg"
        rviz_live.snapshot(bench, targets=state["targets"], note=state["note"])
    drive(q_now(), {**RB.WORK, f1: -0.05, f2: 0.05}, 90)
    return "\n".join(out)
