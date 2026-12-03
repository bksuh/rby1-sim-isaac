"""Bench script: the bin assembly with both arms at once. The two target sockets (face-up) and pegs (face-down) are laid at random spots in their zones (the other
parts moved off); one head stereo scan at the start (the robot drives to the scan posture, no teleport); sockets go to the two bin slots, each arm taking the one
it reaches, both at once when one torso pose serves both; then the pegs the same way onto the socket of their shape (keyed: if the pin stops short, up and the
other turn). Poses from the truth (est=truth) or stereo (est=stereo: scan + one head look at the placed sockets); the truth scores. RViz: rviz/launch.sh live.
  python3 final/dev_job.py final/dualtest.py --bench --arg seed=1 [--arg est=stereo]"""
import importlib
import time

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
    for m in (ik, grasp, skills, rviz_live, stereo6d, stereo_view):
        importlib.reload(m)
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS, TABLE, body_corners
    from scipy.spatial.transform import Rotation, Slerp
    inv = np.linalg.inv
    names = list(bench.names)
    seed = int(job.get("seed", 1))
    stereo = job.get("est", "truth") == "stereo"
    rng = np.random.default_rng(seed)
    dev_run.reset(bench, seed, test=True)
    SHAPES = ("round", "keyed")
    SLOT = {"left": (0.665, 0.085), "right": (0.665, -0.085)}       # the slot on each arm's side of the bin
    keep = {f"{sh}_{k}" for sh in SHAPES for k in ("socket", "peg")}
    for k, n in enumerate(p for p in PARTS if p not in keep):
        v = RigidPrim("/World/Parts/" + n)
        v.initialize()
        v.set_world_poses(np.array([[2.0 + 0.2 * k, 2.0, 0.1]], np.float32))
    for kind, sgn in (("socket", 1), ("peg", -1)):                    # random spots in the zone, 12 cm apart
        while True:
            spots = [(rng.uniform(0.32, 0.54), sgn * rng.uniform(0.08, 0.32)) for _ in SHAPES]
            if np.hypot(spots[0][0] - spots[1][0], spots[0][1] - spots[1][1]) > 0.12:
                break
        for sh, (x, y) in zip(SHAPES, spots):
            n = f"{sh}_{kind}"
            v = RigidPrim("/World/Parts/" + n)
            v.initialize()
            R = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)) * (Rotation.identity() if kind == "socket" else Rotation.from_euler("x", 180, degrees=True))
            lo = R.apply(body_corners(n)).min(axis=0)
            v.set_world_poses(np.array([[x, y, TABLE - lo[2] + 0.001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
            v.set_velocities(np.zeros((1, 6), np.float32))
    full = np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(120)
    t_start, wall0 = bench.ticks, time.time()
    FING = {s: RB.FINGERS[s] for s in ("left", "right")}
    out, notes = [], {"note": ""}

    def opened(side):
        a, b = FING[side]
        return {a: -0.05, b: 0.05}

    def closed(side, width):
        a, b = FING[side]
        return {a: -(width / 2 - 0.015), b: width / 2 - 0.015}

    def q_now():
        return dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))

    comp = {}
    LOOP = [n for n in names if n.startswith(("torso", "left_arm", "right_arm"))]

    def drive(q_from, q_to, ticks, learn=0.0):
        for k in range(1, ticks + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * k / ticks)
            qq = {n: q_from.get(n, 0.0) + u * (q_to.get(n, q_from.get(n, 0.0)) - q_from.get(n, 0.0)) for n in set(q_from) | set(q_to)}
            bench.arm.set_joint_position_targets(np.array([qq.get(n, bench.home[i]) + comp.get(n, 0.0) for i, n in enumerate(names)], np.float32)[None])
            bench.advance(1)
            if k % 8 == 0 or k == ticks:
                bench.world.render()
                rviz_live.snapshot(bench, note=notes["note"])
        qm = q_now()
        for n in LOOP:
            if n in q_to:
                comp[n] = float(np.clip(comp.get(n, 0.0) + learn * (q_to[n] - qm[n]), -0.15, 0.15))
        return dict(q_to)

    def settle(q, rounds=12, tol=np.radians(0.04)):
        for _ in range(rounds):
            drive(q, q, 30, learn=0.5)
            if max(abs(q[n] - q_now()[n]) for n in LOOP if n in q) < tol:
                break

    def line(A, B, step=0.015, turn=np.radians(5)):
        n_ = max(1, int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / step, Rotation.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude() / turn))))
        sl = Slerp([0, 1], Rotation.from_matrix([A[:3, :3], B[:3, :3]]))
        res = []
        for u in np.linspace(0, 1, n_ + 1)[1:]:
            E = np.eye(4)
            E[:3, :3] = sl(u).as_matrix()
            E[:3, 3] = A[:3, 3] + u * (B[:3, 3] - A[:3, 3])
            res.append(E)
        return res

    def plan_legs(side, q0, first, poses):
        """IK along straight legs first -> poses...; an item {"E", "free"} keeps only the tool axis (turn free). (start q, [path per leg]) or None."""
        s0 = ik.solve(side, first, q0)
        if s0 is None:
            return None
        qq, legs, prev = {**q0, **s0}, [], first
        start = dict(qq)
        for E_ in poses:
            free = isinstance(E_, dict)
            E_ = E_["E"] if free else E_
            path = []
            for E in line(prev, E_):
                s_ = ik.solve(side, E, qq, free_yaw=free)
                if s_ is None or max(abs(s_[k] - qq[k]) for k in s_) > 0.35:
                    return None
                qq = {**qq, **s_}
                path.append(dict(qq))
            legs.append(path)
            prev = ik.ee_pose(side, qq) if free else E_
        return start, legs

    def true_T(n):
        return np.array(rviz_live.truth([n])[n])

    ARM = {s: [n for n in names if n.startswith(s + "_arm")] for s in ("left", "right")}

    def together(q, legs, extra, ticks=6):
        """Both arms along their paths at once (resampled to the longer one); legs {side: [q]}; the torso is the same in both plans."""
        n_ = max(len(p_) for p_ in legs.values())
        for i in range(n_):
            tgt = dict(q)
            for side, p_ in legs.items():
                qq = p_[min(len(p_) - 1, int((i + 1) * len(p_) / n_) - 1 if n_ else 0)]
                tgt.update({k: qq[k] for k in ARM[side]})
                tgt.update({k: qq[k] for k in ("torso_1", "torso_2", "torso_3")})
            q = drive(q, {**tgt, **extra}, ticks)
        return q

    # ---- one head scan at the start: drive to the scan posture, look, drive back
    est = {}
    notes["note"] = "scan"
    q = drive(q_now(), {**RB.SCAN, **opened("left"), **opened("right")}, 150)
    settle(q)
    if stereo:
        import cv2
        import sam_client
        import scan
        import stereo_client
        from rig import STEREO
        left, right, _, K, T_cam = stereo_view.capture(bench)
        depth = stereo_client.depth(left, right, K, STEREO["head"])
        rviz_live.cloud(depth, left, K, T_cam)
        small = left.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        Ks = K.copy()
        Ks[:2] /= 2
        Ks[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5
        inst = sam_client.parts(small)
        sam_client.close()
        found = scan.scan(small, Ks, T_cam, instances=inst)
        for n in keep:                                                     # which scanned part is which: by shape fit (the truth only to name it in this bench)
            sh, kind = n.split("_")
            Tt = true_T(n)
            d = min((d for d in found if d["kind"] == kind), key=lambda d: np.linalg.norm(d["T"][:2, 3] - Tt[:2, 3]))
            sil = scan._full_silhouette(kind, d["T"], Ks, T_cam, small.shape[:2])
            m = max((i for i in inst if i["kind"] == kind), key=lambda i: (i["mask"] & sil).sum())["mask"]
            m = cv2.erode(cv2.resize(m.astype(np.uint8), (1280, 960), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
            T, lab, _, sure = stereo6d.fit(depth, K, T_cam, m, sh, kind, d["T"])
            est[n] = T
            out.append(f"scan {n}: {lab} ({'sure' if sure else 'unsure'}), off the truth {np.round((T[:3, 3] - Tt[:3, 3]) * 1000, 2)} mm")
    else:
        est = {n: true_T(n) for n in keep}
    q = drive(q, {**RB.WORK, **opened("left"), **opened("right")}, 120)

    torsos = [(sq, lean) for lean in (0.5, 0.65, 0.35) for sq in (0.6, 0.75, 0.85)]
    LIFT = 0.15

    def socket_plan(side, T0, slot, torso):
        sq, lean = torso
        qt = {**q, "torso_1": sq, "torso_2": -2 * sq, "torso_3": sq + lean}
        cands = grasp.top_grasp("socket", T0)[0]
        pres = grasp.top_grasp("socket", T0, standoff=0.08)[0]
        for Tg, Tp in zip(cands, pres):
            held = inv(Tg) @ T0
            for yaw in (0.0, np.pi):
                T_slot = np.eye(4)
                T_slot[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
                T_slot[:3, 3] = [slot[0], slot[1], skills.BIN_FLOOR + 0.004]
                E_place = T_slot @ inv(held)
                E_lift = Tg.copy()
                E_lift[2, 3] += LIFT
                E_pre = E_place.copy()
                E_pre[2, 3] = E_lift[2, 3]
                r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_pre}, E_pre, E_place])
                if r:
                    return r, held, T_slot
        return None

    def peg_plan(side, T0, Ts, torso, turn_list):
        sq, lean = torso
        qt = {**q, "torso_1": sq, "torso_2": -2 * sq, "torso_3": sq + lean}
        cands = grasp.grasps("peg", T0, deep=True)[0]
        pres = grasp.grasps("peg", T0, standoff=0.08, deep=True)[0]
        for turn in turn_list:
            for Tg, Tp in zip(cands, pres):
                held = inv(Tg) @ T0
                E_over = over(Ts, 0.045, turn) @ inv(held)
                E_lift = Tg.copy()
                E_lift[2, 3] += LIFT
                E_high = E_over.copy()
                E_high[2, 3] = max(E_lift[2, 3], E_over[2, 3])
                r = plan_legs(side, qt, Tp, [Tg, E_lift, {"E": E_high}, E_high, E_over])
                if r:
                    return r, held, turn
        return None

    def over(Ts, gap, turn):
        M = np.eye(4)
        M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + gap
        Rt = np.eye(4)
        Rt[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
        return Ts @ M @ Rt

    def schedule(items, planner):
        """items: [(part, target...)]; returns phases [[(side, part, plan)...]]: a phase holds one job per arm, both on one torso pose."""
        for torso in torsos:                                               # both at once, either assignment
            for sides in (("left", "right"), ("right", "left")):
                plans = [planner(s, it, torso) for s, it in zip(sides, items)]
                if all(plans):
                    return [[(s, it, p) for s, it, p in zip(sides, items, plans)]]
        phases = []                                                        # one after the other, whichever arm reaches
        for it in items:
            for torso in torsos:
                for s in ("left", "right"):
                    p = planner(s, it, torso)
                    if p:
                        phases.append([(s, it, p)])
                        break
                else:
                    continue
                break
            else:
                phases.append([(None, it, None)])
        return phases

    # ---- sockets to the slots
    placed, slot_of = {}, {}
    sock_items = [f"{sh}_socket" for sh in SHAPES]
    used = set()

    def sock_planner(side, n, torso):
        return socket_plan(side, est[n], SLOT[side], torso)

    phases = schedule(sock_items, sock_planner)
    for ph in phases:
        if any(s is None for s, _, _ in ph):
            out.append(f"{ph[0][1]}: no arm / torso reaches it and a slot")
            continue
        sides = [s for s, _, _ in ph]
        if len(ph) == 1 and SLOT[sides[0]] in used:                        # that arm's slot is taken: the other slot
            s, n, _ = ph[0]
            other = "right" if s == "left" else "left"
            for torso in torsos:
                p = socket_plan(s, est[n], SLOT[other], torso)
                if p:
                    ph = [(s, n, p)]
                    break
        notes["note"] = " + ".join(f"{s}: {n}" for s, n, _ in ph) + " -> slot"
        out.append(f"sockets: {'both at once' if len(ph) == 2 else 'one arm'}: " + ", ".join(f"{s} arm {n}" for s, n, _ in ph))
        starts = {s: p[0][0] for s, n, p in ph}
        legs = {s: p[0][1] for s, n, p in ph}
        op = {k: v for s in starts for k, v in opened(s).items()}
        cl = {k: v for s in starts for k, v in closed(s, 0.084).items()}
        tgt = dict(q)
        for s, st in starts.items():
            tgt.update({k: st[k] for k in ARM[s] + ["torso_1", "torso_2", "torso_3"]})
        q = drive(q, {**tgt, **op}, 150)
        q = together(q, {s: legs[s][0] for s in legs}, op, 8)
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        for i in range(1, 5):
            q = together(q, {s: legs[s][i] for s in legs}, cl, 6 if i != 4 else 10)
        settle(q)
        q = drive(q, {**q, **{k: v + (0.006 if v > 0 else -0.006) for k, v in cl.items()}}, 40)
        bench.advance(60)
        q = drive(q, {**q, **op}, 30)
        ups = {}
        for s, n, p in ph:
            E_up = ik.ee_pose(s, q)
            E_up[2, 3] += 0.10
            ups[s] = [{**q, **ik.solve(s, E, q, margin=0.01, iters=400)} for E in line(ik.ee_pose(s, q), E_up)]
            used.add(SLOT[s] if p[2][:3, 3][1] * SLOT[s][1] > 0 else SLOT["right" if s == "left" else "left"])
            slot_of[n] = p[2]
        q = together(q, ups, op, 6)
        q = drive(q, {**q, **{k: RB.WORK[k] for s in ups for k in ARM[s]}}, 90)
    bench.advance(60)
    for n, T_slot in slot_of.items():                                      # where the sockets now are: one head look at the bin (or the truth)
        placed[n] = T_slot
    if stereo and slot_of:
        import cv2
        import stereo_client
        import vision
        from rig import STEREO
        tgt = np.mean([T[:3, 3] for T in slot_of.values()], axis=0)
        best = None
        for h0 in np.linspace(-0.9, 0.9, 37):
            for h1 in np.linspace(-0.3, 1.4, 35):
                qq = {**q, "head_0": h0, "head_1": h1}
                Tc = kin.camera_pose("head", qq)
                v_ = tgt - Tc[:3, 3]
                sc = Tc[:3, 2] @ (v_ / np.linalg.norm(v_))
                if best is None or sc > best[0]:
                    best = (sc, h0, h1)
        q = drive(q, {**q, "head_0": best[1], "head_1": best[2]}, 40)
        bench.advance(30)
        left, right, _, K, T_cam = stereo_view.capture(bench)
        depth = stereo_client.depth(left, right, K, STEREO["head"])
        rviz_live.cloud(depth, left, K, T_cam)
        m = cv2.erode(vision.masks(left)["socket"], np.ones((5, 5), np.uint8)) > 0
        for n, T_slot in slot_of.items():
            sh = n.split("_")[0]
            res = [r_ for H in ((np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])) if sh == "keyed" else (np.eye(4),))
                   for r_ in [stereo6d.track(depth, m, K, T_cam, sh, "socket", T_slot @ H)] if r_[0] is not None]
            if res:
                placed[n] = min(res, key=lambda r_: r_[1])[0]
            Tt = true_T(n)
            out.append(f"after placing {n}: look off the truth {np.round((placed[n][:3, 3] - Tt[:3, 3]) * 1000, 2)} mm")
    else:
        placed = {n: true_T(n) for n in slot_of}
    for n in slot_of:
        Tt = true_T(n)
        d = (Tt[:3, 3] - slot_of[n][:3, 3]) * 1000
        out.append(f"{n}: on the bin floor {np.hypot(d[0], d[1]):.2f} mm off its slot")

    # ---- pegs onto the socket of their shape
    peg_items = [f"{sh}_peg" for sh in SHAPES if f"{sh}_socket" in placed]

    def peg_planner(side, n, torso):
        sh = n.split("_")[0]
        turns = (0.0, np.pi) if sh == "keyed" else tuple(np.radians(range(0, 360, 30)))
        return peg_plan(side, est[n], placed[f"{sh}_socket"], torso, turns)

    for ph in schedule(peg_items, peg_planner):
        if any(s is None for s, _, _ in ph):
            out.append(f"{ph[0][1]}: no arm / torso reaches it and its socket")
            continue
        notes["note"] = " + ".join(f"{s}: {n}" for s, n, _ in ph) + " -> socket"
        out.append(f"pegs: {'both at once' if len(ph) == 2 else 'one arm'}: " + ", ".join(f"{s} arm {n}" for s, n, _ in ph))
        starts = {s: p[0][0] for s, n, p in ph}
        legs = {s: p[0][1] for s, n, p in ph}
        op = {k: v for s in starts for k, v in opened(s).items()}
        cl = {k: v for s in starts for k, v in closed(s, 0.054).items()}
        tgt = dict(q)
        for s, st in starts.items():
            tgt.update({k: st[k] for k in ARM[s] + ["torso_1", "torso_2", "torso_3"]})
        q = drive(q, {**tgt, **op}, 150)
        q = together(q, {s: legs[s][0] for s in legs}, op, 8)
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        for i in range(1, 5):
            q = together(q, {s: legs[s][i] for s in legs}, cl, 6 if i < 4 else 8)
        settle(q)
        downs = {}
        for s, n, p in ph:
            sh = n.split("_")[0]
            held, turn = p[1], p[2]
            Ts = placed[f"{sh}_socket"]
            downs[s] = (n, sh, held, turn, Ts)
        paths = {s: [] for s in downs}
        for s, (n, sh, held, turn, Ts) in downs.items():
            qq = dict(q)
            for E in line(over(Ts, 0.045, turn) @ inv(held), over(Ts, 0.017, turn) @ inv(held), step=0.001):
                qq = {**qq, **ik.solve(s, E, qq, margin=0.01, iters=400)}
                paths[s].append(qq)
        q = together(q, paths, cl, 5)
        bench.advance(30)
        for s, (n, sh, held, turn, Ts) in list(downs.items()):
            short = ik.ee_pose(s, q_now())[2, 3] - (over(Ts, 0.017, turn) @ inv(held))[2, 3]
            out.append(f"   {n}: hand {short * 1000:+.1f} mm from where it was sent")
            if short > 0.004 and sh == "keyed":                            # the key is the other way: up, turn, down again (this arm alone)
                for E in line(ik.ee_pose(s, q), over(Ts, 0.045, turn) @ inv(held)):
                    q = drive(q, {**q, **ik.solve(s, E, q, margin=0.01, iters=400)}, 6)
                for E in line(over(Ts, 0.045, turn) @ inv(held), over(Ts, 0.045, turn + np.pi) @ inv(held)):
                    q = drive(q, {**q, **ik.solve(s, E, q, margin=0.01, iters=400)}, 8)
                for E in line(over(Ts, 0.045, turn + np.pi) @ inv(held), over(Ts, 0.017, turn + np.pi) @ inv(held), step=0.001):
                    q = drive(q, {**q, **ik.solve(s, E, q, margin=0.01, iters=400)}, 5)
                out.append(f"   {n}: turned 180 deg and tried again")
        q = drive(q, {**q, **{k: v + (0.006 if v > 0 else -0.006) for k, v in cl.items()}}, 40)
        bench.advance(60)
        q = drive(q, {**q, **op}, 30)
        ups = {}
        for s in downs:
            E_up = ik.ee_pose(s, q)
            E_up[2, 3] += 0.10
            ups[s] = [{**q, **ik.solve(s, E, q, margin=0.01, iters=400)} for E in line(ik.ee_pose(s, q), E_up)]
        q = together(q, ups, op, 6)
        q = drive(q, {**q, **{k: RB.WORK[k] for s in ups for k in ARM[s]}}, 90)
    bench.advance(120)
    seat = skills.SOCKET_DEPTH + skills.PLATE
    done = 0
    for sh in SHAPES:
        rel = inv(true_T(f"{sh}_socket")) @ true_T(f"{sh}_peg")
        ok = abs(rel[2, 3] - seat) < 0.003 and rel[2, 2] < -0.99
        done += ok
        out.append(f"{sh} SET: peg {rel[2, 3] * 1000:.1f} mm above the socket base (seated {seat * 1000:.0f}), axes {rel[2, 2]:+.3f} -> {'SEATED' if ok else 'not seated'}")
    out.append(f"{done}/2 sets; robot time {(bench.ticks - t_start) / 120:.1f} s (sim), wall {time.time() - wall0:.0f} s (incl. planning / vision)")
    notes["note"] = f"{done}/2 sets"
    rviz_live.snapshot(bench, note=notes["note"])
    return "\n".join(out)
