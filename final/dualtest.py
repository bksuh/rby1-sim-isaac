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
    import motion_client
    import stereo_client
    for m in (ik, grasp, skills, rviz_live, stereo6d, stereo_view, motion_client, stereo_client):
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
    out = []
    SHAPES = tuple(job.get("shapes", "round,keyed").split(","))
    full = job.get("layout") == "full"
    SLOT = {"left": (0.665, 0.085), "right": (0.665, -0.085)}       # the slot on each arm's side of the bin
    keep = {f"{sh}_{k}" for sh in SHAPES for k in ("socket", "peg")}
    if full:                                                               # all ten parts as the seed lays them; the two easiest sets by priority whose socket
        bench.advance(60)
        pri = ["square", "round", "keyed"]                                 # ponytail: the truth names the shapes; on the robot: what the scan / bin look shows
        out.append(f"full layout: target sets {pri[:2]} (priority square, round, keyed; dual never)")
        SHAPES = tuple(pri[:2])
        keep = {f"{sh}_{k}" for sh in SHAPES for k in ("socket", "peg")}
    for k, n in enumerate(p for p in PARTS if p not in keep and not full):
        v = RigidPrim("/World/Parts/" + n)
        v.initialize()
        v.set_world_poses(np.array([[2.0 + 0.2 * k, 2.0, 0.1]], np.float32))
    for kind, sgn in (() if full else (("socket", 1), ("peg", -1))):     # random spots in the zone, 12 cm apart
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
    notes = {"note": ""}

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

    def drive(q_from, q_to, ticks, learn=0.0, ease=True):
        for k in range(1, ticks + 1):
            u = 0.5 - 0.5 * np.cos(np.pi * k / ticks) if ease else k / ticks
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

    def plan(fn, *args):
        """A motion-server call while the simulator keeps running (the robot holds its last targets), as the real robot waits for its planner."""
        import threading
        import motion_client
        box = {}
        def work():
            try:
                box["r"] = motion_client.call(fn, *args)
            except Exception as e:                                         # noqa: BLE001
                box["e"] = e
        th = threading.Thread(target=work, daemon=True)
        th.start()
        k = 0
        while th.is_alive():
            bench.advance(1)
            k += 1
            if k % 4 == 0:
                bench.world.render()
        if "e" in box:
            raise box["e"]
        return box["r"]

    def arrive(q, sides, tol=0.003, rounds=8):
        """Hold the commanded q until every listed hand is within tol of where q puts it (the drives lag and sag); returns the worst gap [m]."""
        gap = 0.0
        for _ in range(rounds):
            qm = q_now()
            gap = max(np.linalg.norm(ik.ee_pose(s_, qm)[:3, 3] - ik.ee_pose(s_, q)[:3, 3]) for s_ in sides)
            if gap < tol:
                break
            drive(q, q, 15, learn=0.5)
        return gap

    def obstacles(ignore=()):
        """Every part where it lies now as an obstacle for the planners (ours and cuRobo); `ignore`: the ones the next motions may touch."""
        poses = {m: true_T(m) for m in PARTS}                              # ponytail: truth poses; on the robot, the latest scan / looks
        plan("set_obstacles", poses, list(ignore))
        show, labels = {}, {}                                              # RViz: every known part's 6D pose (axes + numbers)
        for m, T_ in poses.items():
            if abs(T_[0, 3]) > 1.5:                                         # parked off the table
                continue
            r_, p_, y_ = Rotation.from_matrix(T_[:3, :3]).as_euler("xyz", degrees=True)
            show[f"{m}:pose"] = T_
            labels[f"{m}:pose"] = f"{m}|({T_[0, 3] * 1000:.0f},{T_[1, 3] * 1000:.0f},{T_[2, 3] * 1000:.0f})mm|rpy({r_:.0f},{p_:.0f},{y_:.0f})"
        rviz_live.write(est=show, labels=labels)
        import curobo_client
        curobo_client.scene(poses, list(ignore))

    def go(q, goal, extra, held=None):
        """Free-space move (approach, retreat, park) to the joint values `goal` by a cuRobo collision-free path among the table, bin and parts; the path
        is then timed by our spline (speed limit) and checked again. Falls back to the old direct spline if cuRobo finds nothing."""
        import curobo_client
        t0 = time.time()
        r = None
        def work():
            nonlocal r
            r = curobo_client.plan_js(q, goal)
        import threading
        th = threading.Thread(target=work, daemon=True)
        th.start()
        while th.is_alive():                                               # the simulator keeps running while it plans
            bench.advance(1)
        if r is None:
            out.append("   (cuRobo found no path: direct spline)")
            sides_ = [s_ for s_ in ("left", "right") if any(k.startswith(s_ + "_arm") and abs(goal[k] - q.get(k, 0.0)) > 1e-4 for k in goal)]
            return move(q, {s_: [{**q, **goal}] for s_ in sides_}, extra, held)
        names_, dt_, P, ms = r
        wps = [{**q, **dict(zip(names_, row))} for row in P[::max(1, len(P) // 25)]] + [{**q, **dict(zip(names_, P[-1]))}]
        cu_ms.append(ms)
        return move(q, {"left": wps, "right": wps}, extra, held)

    cu_ms = []
    blocked = []

    def true_T(n):
        return np.array(rviz_live.truth([n])[n])

    ARM = {s: [n for n in names if n.startswith(s + "_arm")] for s in ("left", "right")}

    def play(q, samples, extra):
        """Stream a sampled trajectory (60 Hz) to the drives, the sag compensation held fixed while moving. RViz: the hands' planned paths as ribbons ahead of
        the robot, the part behind the hand greyed out as it is travelled."""
        tgt = dict(q)
        sides_ = [s_ for s_ in ("left", "right") if any(k.startswith(s_ + "_arm") for k in samples[0])] if samples else []
        rviz_live.write(paths={s_: [ik.ee_pose(s_, {**q, **smp})[:3, 3].round(4).tolist() for smp in samples[::3]] for s_ in sides_}, progress=0)
        for i, smp in enumerate(samples):
            tgt = {**q, **smp, **extra}
            bench.arm.set_joint_position_targets(np.array([tgt.get(n, bench.home[k]) + comp.get(n, 0.0) for k, n in enumerate(names)], np.float32)[None])
            bench.advance(2)
            if i % 4 == 3 or i == len(samples) - 1:
                bench.world.render()
            if i % 8 == 7:
                rviz_live.write(progress=i // 3)
                rviz_live.snapshot(bench, note=notes["note"])
        rviz_live.write(paths={}, progress=0)
        return tgt

    def move(q, segs, extra, held=None, tmin=0.0):
        """Both arms along their waypoints on one spline clock, collision checked in the planner; if the merged motion collides, one arm after the other."""
        segs = {s_: w for s_, w in segs.items() if w}
        if not segs:
            return q
        tr = plan("trajectory", q, segs, held, 1.0, 1.0 / 60, tmin)
        if tr is not None:
            return play(q, tr, extra)
        hit = plan("last_hit")
        if "obst_" in hit or "held_" in hit:                               # a part in the way: up, across high, down onto the same end
            via = {}
            for s_, w in segs.items():
                A, B = ik.ee_pose(s_, q), ik.ee_pose(s_, w[-1])
                pts, qq = [], dict(q)
                for E in (A, B):
                    E = E.copy()
                    E[2, 3] = max(E[2, 3], A[2, 3], B[2, 3], 1.02)
                    sol = ik.solve(s_, E, qq, margin=0.01, iters=400)
                    if sol is None:
                        break
                    qq = {**qq, **sol}
                    pts.append(qq)
                via[s_] = pts + [w[-1]] if len(pts) == 2 else None
            if all(v is not None for v in via.values()):
                tr = plan("trajectory", q, via, held, 1.0, 1.0 / 60, tmin)
                if tr is not None:
                    out.append(f"   (went over a part: {hit})")
                    return play(q, tr, extra)
            out.append(f"   BLOCKED: {hit} (motion not executed)")         # never drive into a part
            blocked.append(hit)
            return q
        out.append(f"   (spline between checked waypoints touches: {hit}; played as the waypoints were checked)")
        return play(q, plan("trajectory", q, segs, held, 1.0, 1.0 / 60, tmin, False), extra)   # ponytail: the hulls are generous; denser waypoints if this shows up a lot


    import curobo_client
    importlib.reload(curobo_client)
    curobo_client.start()
    # ---- one head scan at the start: drive to the scan posture, look, drive back
    est = {}
    notes["note"] = "scan"
    q = q_now()
    obstacles([])                                                          # every part an obstacle from the first motion on
    q = go(q, {k: v for k, v in RB.SCAN.items() if k.startswith(("left_arm", "right_arm", "torso"))}, {**opened("left"), **opened("right")})
    q = drive(q, {**q, **{k: v for k, v in RB.SCAN.items() if k.startswith("head")}}, 40)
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
        t_lab = time.time()
        est_show, labels = {}, {}
        for i, d in enumerate(found):                                      # every part seen: CAD fit over the shapes -> what it is, or "unknown"
            kind = d["kind"]
            sil = scan._full_silhouette(kind, d["T"], Ks, T_cam, small.shape[:2])
            same = [x for x in inst if x["kind"] == kind]
            if not same:
                continue
            mk = max(same, key=lambda x: (x["mask"] & sil).sum())["mask"]
            mk = cv2.erode(cv2.resize(mk.astype(np.uint8), (1280, 960), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0
            sh, T, lab, sure, best = stereo6d.fit_any(depth, K, T_cam, mk, kind, d["T"])
            order = sorted(best, key=best.get)
            shape_sure = len(order) < 2 or best[order[1]] - best[sh] > stereo6d.SURE_GAP
            yaw = np.degrees(np.arctan2(T[1, 0], T[0, 0]))
            where = f"({T[0, 3] * 1000:.0f}, {T[1, 3] * 1000:.0f}, {T[2, 3] * 1000:.0f}) mm, yaw {yaw:.0f}"
            if shape_sure:
                key = f"{sh}_{kind}:{i}"
                labels[key] = f"{sh} {kind}{'' if sure else ' (turn ?)'}  {where}"
            else:
                key = f"unknown_{kind}:{i}"
                labels[key] = f"unknown {kind} ({sh}?)  {where}"
            est_show[key] = T
        rviz_live.snapshot(bench, est=est_show, labels=labels, note=f"scan: {len(found)} parts")
        out.append(f"scan labels ({time.time() - t_lab:.1f} s): " + "; ".join(v.split("  ")[0] for v in labels.values()))
        for n in keep:                                                     # which scanned part is which: by shape fit (the truth only to name it in this bench)
            sh, kind = n.rsplit("_", 1)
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
    q = go(q, {k: v for k, v in RB.WORK.items() if k.startswith(("left_arm", "right_arm", "torso"))}, {**opened("left"), **opened("right")})
    q = drive(q, {**q, **{k: v for k, v in RB.WORK.items() if k.startswith("head")}}, 40)

    def over(Ts, gap, turn):
        M = np.eye(4)
        M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + gap
        Rt = np.eye(4)
        Rt[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
        return Ts @ M @ Rt

    # ---- parts that do not lie the way the bin flow needs: turned at a station first (sockets opening up, pegs pin down)
    PARK = {s_: {k: v for k, v in RB.SCAN.items() if k.startswith(s_ + "_arm")} for s_ in ("left", "right")}

    def rest_of(n):
        z = est[n][2, 2]
        return "up" if z > 0.9 else "down" if z < -0.9 else "side"

    def turn_part(n, side, want, stations=None, table=None):
        """One 90 deg turn of part n at a free station by arm `side` (the other parked); est[n] measured again afterwards. stations / table: turn over
        given spots (e.g. a bin slot, table = the bin floor) instead of the zone's empty cell."""
        nonlocal q
        kind = n.rsplit("_", 1)[1]
        others = {m: true_T(m) for m in PARTS if m != n}                    # ponytail: the truth tells where the other parts lie; on the robot: the scan
        from layout import PICKUP
        xmin, xmax, ymin, ymax = PICKUP[kind]                             # the layout fills 5 of the zone's 2 x 3 cells: the empty one is the station
        cells = [(xmin + 0.075 + 0.15 * (c // 3), ymin + 0.055 + 0.11 * (c % 3)) for c in range(6)]
        free = [c for c in cells if all(abs(T_[0, 3] - c[0]) > 0.06 or abs(T_[1, 3] - c[1]) > 0.045 for T_ in others.values())]
        free.sort(key=lambda c: np.hypot(*(np.array(c) - est[n][:2, 3])))
        if stations is not None:
            free = list(stations)
        obstacles([n])
        r = None
        for st in free:
            r = plan("turn_plan", side, q, est[n], kind, st, want, table if table is not None else TABLE)
            if r:
                break
        if r is None:
            out.append(f"   {n}: no turn plan at a free station ({len(free)} free)")
            return False
        (start, legs_), held, T_after = r
        other = "right" if side == "left" else "left"
        notes["note"] = f"{side}: turn {n} -> {want} at station ({st[0]:.2f}, {st[1]:+.2f})"
        rviz_live.write(stations={"station": [st[0], st[1], TABLE]}, targets={f"{n}:turned": T_after})
        op, cl = opened(side), closed(side, grasp.WIDTH[kind][grasp.top_grasp(kind, est[n])[1]])
        q = go(q, {**PARK[other], **{k: v for k, v in start.items() if k.startswith(side + "_arm") or k.startswith("torso")}}, op)
        comp.clear()
        settle(q, rounds=3)
        q = move(q, {side: legs_[0]}, op, tmin=1.0)
        arrive(q, [side])
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        q = move(q, {side: legs_[1]}, cl, tmin=0.8)
        q = move(q, {side: legs_[2] + legs_[3]}, cl)
        q = move(q, {side: legs_[4]}, cl, tmin=2.0)                        # the turn, slow
        q = move(q, {side: legs_[5]}, cl, tmin=0.8)
        bench.advance(20)
        q = drive(q, {**q, **op}, 25)                                      # let go ~3.5 cm over the table
        bench.advance(60)
        E_up = ik.ee_pose(side, q)
        E_up[2, 3] += 0.08
        pth = plan("straight", side, q, ik.ee_pose(side, q), E_up)
        if pth:
            q = move(q, {side: pth}, op, tmin=0.6)
        obstacles([])
        q = go(q, {k: RB.WORK[k] for k in ARM[side] + ARM[other]}, op)
        est[n] = true_T(n)                                                 # ponytail: the truth; a head look at the station on the robot
        got = rest_of(n)
        out.append(f"   {n}: turned at ({st[0]:.2f}, {st[1]:+.2f}) -> lies {got} (wanted {want})")
        return got == want

    # ---- sockets only (job arg sockets=1): every socket but dual into the bin, opening up: the face-up ones first (two at once when possible), then the ones
    # on a side (one turn), then the face-down ones (two turns). Pegs are not touched. Scored per socket against its slot (truth).
    if job.get("sockets"):
        import motion_client                                               # noqa: F811
        SLOTS4 = [(0.665, 0.04), (0.665, -0.04), (0.665, 0.12), (0.665, -0.12)]
        socks = [f"{sh}_socket" for sh in ("square", "round", "keyed", "d_flat")]
        for n in socks:
            est[n] = true_T(n)                                             # ponytail: truth poses; stereo scan next
        used, placed_at, report = [], {}, {}

        def place_phase(ph):
            nonlocal q
            starts = {s_: p_[0][0] for s_, n_, p_ in ph}
            legs = {s_: p_[0][1] for s_, n_, p_ in ph}
            op = {k: v for s_ in starts for k, v in opened(s_).items()}
            cl = {k: v for s_ in starts for k, v in closed(s_, 0.084).items()}
            notes["note"] = " + ".join(f"{s_}: {n_}" for s_, n_, _ in ph) + " -> bin"
            obstacles([n_ for _, n_, _ in ph])
            q = go(q, {k: v for s_ in starts for k, v in starts[s_].items() if k.startswith(s_ + "_arm") or k.startswith("torso")}, op)
            comp.clear()
            settle(q, rounds=3)
            q = move(q, {s_: legs[s_][0] for s_ in legs}, op, tmin=1.0)
            arrive(q, list(legs))
            q = drive(q, {**q, **cl}, 25)
            bench.advance(40)
            boxes = {s_: p_[3] for s_, n_, p_ in ph}
            q = move(q, {s_: legs[s_][1] for s_ in legs}, cl, boxes, tmin=0.8)
            q = move(q, {s_: legs[s_][2] + legs[s_][3] for s_ in legs}, cl, boxes)
            settle(q, rounds=4)
            q = move(q, {s_: legs[s_][4] for s_ in legs}, cl, boxes, tmin=0.8)
            bench.advance(15)
            q = drive(q, {**q, **op}, 20)
            bench.advance(20)
            ups = {}
            for s_, n_, p_ in ph:
                E_up = ik.ee_pose(s_, q)
                E_up[2, 3] += 0.10
                pth = plan("straight", s_, q, ik.ee_pose(s_, q), E_up)
                if pth:
                    ups[s_] = pth
                placed_at[n_] = p_[2]
                used.append(tuple(p_[2][:2, 3].round(3)))
            q = move(q, ups, op, tmin=0.6)
            obstacles([])
            q = go(q, {k: RB.WORK[k] for s_ in ARM for k in ARM[s_]}, op)
            bench.advance(40)
            for _, n_, p_ in ph:
                Tt = true_T(n_)
                est[n_] = Tt
                d = np.hypot(*(Tt[:2, 3] - p_[2][:2, 3])) * 1000
                ok = d < 10 and Tt[2, 2] > 0.95 and abs(Tt[2, 3] - skills.BIN_FLOOR) < 0.01
                report[n_] = f"{'IN BIN' if ok else 'MISSED'} ({d:.1f} mm off its slot, up {Tt[2, 2]:+.2f})"
                out.append(f"   {n_}: {report[n_]}")

        def to_bin(names_):
            """Plan (both at once if the planner finds it) and place."""
            t0 = time.time()
            phases = plan("schedule", "socket", q, est, None, names_, [tuple(SLOTS4[i]) for i in range(4) if tuple(np.round(SLOTS4[i], 3)) in used],
                          True, tuple(n_.rsplit("_", 1)[0] for n_ in names_), SLOTS4)
            out.append(f"   planned in {time.time() - t0:.1f} s: " + "; ".join(", ".join(f"{s_ or '-'} {n_}" for s_, n_, _ in ph) for ph in phases))
            for ph in phases:
                if any(s_ is None for s_, _, _ in ph):
                    for _, n_, _ in ph:
                        report[n_] = f"NO PLAN to a slot (at {np.round(est[n_][:3, 3], 3)})"
                        out.append(f"   {n_}: {report[n_]}")
                    continue
                place_phase(ph)

        up = [n for n in socks if rest_of(n) == "up"]
        out.append(f"sockets: face-up {up}; side {[n for n in socks if rest_of(n) == 'side']}; down {[n for n in socks if rest_of(n) == 'down']}")
        for i in range(0, len(up), 2):                                     # face-up first, in pairs
            to_bin(up[i:i + 2])
        for n in sorted([n for n in socks if n not in up], key=lambda n: rest_of(n) != "side"):
            if rest_of(n) == "side":                                       # on a side: turned over a free bin slot and let go into it (one motion)
                free_slots = [sl for sl in SLOTS4 if tuple(np.round(sl, 3)) not in used]
                for arm in ("left", "right"):
                    if turn_part(n, arm, "up", stations=free_slots, table=skills.BIN_FLOOR):
                        Tt = true_T(n)
                        sl = min(free_slots, key=lambda v: np.hypot(v[0] - Tt[0, 3], v[1] - Tt[1, 3]))
                        d = np.hypot(sl[0] - Tt[0, 3], sl[1] - Tt[1, 3]) * 1000
                        ok = d < 15 and Tt[2, 2] > 0.95 and abs(Tt[2, 3] - skills.BIN_FLOOR) < 0.01
                        report[n] = f"{'IN BIN' if ok else 'MISSED'} (turned into the slot, {d:.1f} mm off it, up {Tt[2, 2]:+.2f})"
                        out.append(f"   {n}: {report[n]}")
                        used.append(tuple(np.round(sl, 3)))
                        break
                if n in report:
                    continue
            for _ in range(2):                                             # side -> up; down -> side -> up (at the zone's empty cell)
                r_ = rest_of(n)
                if r_ == "up":
                    break
                if not turn_part(n, "left", "up" if r_ == "side" else "side"):
                    break
            if rest_of(n) == "up":
                to_bin([n])
            else:
                report[n] = f"NOT TURNED UP (lies {rest_of(n)})"
                out.append(f"   {n}: {report[n]}")
        n_in = sum(v.startswith("IN BIN") for v in report.values())
        out.append(f"SOCKETS {n_in}/4 in the bin; " + "; ".join(f"{k}: {v}" for k, v in report.items()))
        if cu_ms:
            out.append(f"cuRobo: {len(cu_ms)} paths, {np.mean(cu_ms):.0f} ms on average; blocked motions {len(blocked)}")
        out.append(f"robot time {(bench.ticks - t_start) / 120:.1f} s (sim), wall {time.time() - wall0:.0f} s")
        notes["note"] = f"sockets {n_in}/4 in the bin"
        rviz_live.snapshot(bench, note=notes["note"])
        return "\n".join(out)

    for n in [f"{sh}_socket" for sh in SHAPES] + [f"{sh}_peg" for sh in SHAPES]:
        kind = n.rsplit("_", 1)[1]
        side = "left" if kind == "socket" else "right"
        goal = "up" if kind == "socket" else "down"
        for _ in range(3):
            r_ = rest_of(n)
            if r_ == goal:
                break
            want = goal if r_ == "side" else "side"
            out.append(f"{n}: lies {r_} -> turn to {want}")
            if not turn_part(n, side, want):
                break

    # ---- sockets to the slots
    placed, slot_of = {}, {}
    import motion_client
    plan_s = 0.0
    todo = [f"{sh}_socket" for sh in SHAPES]
    for attempt in range(2):                                               # a socket not found on its slot afterwards is taken again (once)
      if not todo:
        break
      obstacles(todo)
      t_plan = time.time()
      phases = plan("schedule", "socket", q, est, None, todo, [tuple(T[:2, 3]) for n_, T in slot_of.items() if n_ not in todo], not stereo, SHAPES)
      plan_s += time.time() - t_plan
      new = []
      for ph in phases:
          if any(s is None for s, _, _ in ph):
              n_ = ph[0][1]
              out.append(f"{n_}: no arm / torso reaches it and a slot (at {np.round(est[n_][:3, 3], 3)}, axis z {est[n_][2, 2]:+.2f})")
              continue
          notes["note"] = " + ".join(f"{s}: {n}" for s, n, _ in ph) + " -> slot"
          out.append(f"sockets: {'both at once' if len(ph) == 2 else 'one arm'}: " + ", ".join(f"{s} arm {n}" for s, n, _ in ph))
          starts = {s: p[0][0] for s, n, p in ph}
          legs = {s: p[0][1] for s, n, p in ph}
          op = {k: v for s in starts for k, v in opened(s).items()}
          cl = {k: v for s in starts for k, v in closed(s, 0.084).items()}
          obstacles(todo)
          q = go(q, {k: v for s in starts for k, v in starts[s].items() if k.startswith(s + "_arm") or k.startswith("torso")}, op)
          comp.clear()                                                       # the sag learned elsewhere does not hold here: learn it again over the part
          settle(q, rounds=3)
          q = move(q, {s: legs[s][0] for s in legs}, op, tmin=1.0)
          g = arrive(q, list(legs))
          if g > 0.003:
              out.append(f"   hands still {g * 1000:.1f} mm off the grasp when closing")
          q = drive(q, {**q, **cl}, 25)
          bench.advance(40)
          for s, n, p in ph:                                                 # what the hand holds now (truth, for the record)
              Tn = true_T(n)
              Ee = ik.ee_pose(s, q_now())
              out.append(f"   {n}: before lift, hand {np.round(Ee[:3, 3], 3)} vs planned grasp {np.round((ik.ee_pose(s, legs[s][0][-1]))[:3, 3], 3)}; part at {np.round(Tn[:3, 3], 3)}")
          boxes = {s: p[3] for s, n, p in ph}
          q = move(q, {s: legs[s][1] for s in legs}, cl, boxes, tmin=0.8)
          for s, n, p in ph:
              out.append(f"   {n}: after lift, part z {true_T(n)[2, 3]:.3f} ({'held' if true_T(n)[2, 3] > 0.82 else 'NOT held'})")
          q = move(q, {s: legs[s][2] + legs[s][3] for s in legs}, cl, boxes)    # carry, turn over the slot: one spline
          settle(q, rounds=4)                                                # sag learned up here, once
          q = move(q, {s: legs[s][4] for s in legs}, cl, boxes, tmin=0.8)       # straight down, one go
          bench.advance(15)
          q = drive(q, {**q, **op}, 20)
          bench.advance(20)
          ups = {}
          for s, n, p in ph:
              E_up = ik.ee_pose(s, q)
              E_up[2, 3] += 0.10
              pth = plan("straight", s, q, ik.ee_pose(s, q), E_up)
              if pth:
                  ups[s] = pth
              slot_of[n] = p[2]
          q = move(q, ups, op, tmin=0.6)
          obstacles([])
          q = go(q, {k: RB.WORK[k] for s in ups for k in ARM[s]}, op)
      bench.advance(60)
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
              sh = n.rsplit("_", 1)[0]
              res = [r_ for H in ((np.eye(4), np.diag([-1.0, -1.0, 1.0, 1.0])) if sh == "keyed" else (np.eye(4),))
                     for r_ in [stereo6d.track(depth, m, K, T_cam, sh, "socket", T_slot @ H)] if r_[0] is not None]
              placed.pop(n, None)
              if res:
                  placed[n] = min(res, key=lambda r_: r_[1])[0]
                  out.append(f"after placing {n}: look off the truth {np.round((placed[n][:3, 3] - true_T(n)[:3, 3]) * 1000, 2)} mm")
              else:
                  out.append(f"after placing {n}: not seen on its slot")
      else:
          placed = {n: true_T(n) for n in slot_of}
      for n in slot_of:
          Tt = true_T(n)
          d = (Tt[:3, 3] - slot_of[n][:3, 3]) * 1000
          out.append(f"{n}: on the bin floor {np.hypot(d[0], d[1]):.2f} mm off its slot")
      for n in list(slot_of):                                              # is it really on its slot? (as measured: the look, or the truth)
          Tm = placed.get(n)
          ok = Tm is not None and np.hypot(*(Tm[:2, 3] - slot_of[n][:2, 3])) < 0.02 and abs(Tm[2, 3] - skills.BIN_FLOOR) < 0.015 and Tm[2, 2] > 0.95
          if not ok:
              out.append(f"{n}: not on its slot -> " + ("taken again" if attempt == 0 else "given up"))
              del slot_of[n]
              placed.pop(n, None)
              if not stereo:
                  est[n] = true_T(n)                                       # ponytail: stereo keeps the first scan's pose (a new look at the table next)
      todo = [n for n in todo if n not in slot_of]

    # ---- pegs onto the socket of their shape
    obstacles([f"{sh}_peg" for sh in SHAPES] + [f"{sh}_socket" for sh in SHAPES])
    t_plan = time.time()
    peg_phases = plan("schedule", "peg", q, est, placed, None, (), not stereo, SHAPES)
    plan_s += time.time() - t_plan
    for ph in peg_phases:
        if any(s is None for s, _, _ in ph):
            out.append(f"{ph[0][1]}: no arm / torso reaches it and its socket")
            continue
        notes["note"] = " + ".join(f"{s}: {n}" for s, n, _ in ph) + " -> socket"
        out.append(f"pegs: {'both at once' if len(ph) == 2 else 'one arm'}: " + ", ".join(f"{s} arm {n}" for s, n, _ in ph))
        starts = {s: p[0][0] for s, n, p in ph}
        legs = {s: p[0][1] for s, n, p in ph}
        op = {k: v for s in starts for k, v in opened(s).items()}
        cl = {k: v for s in starts for k, v in closed(s, 0.054).items()}
        obstacles([f"{sh}_peg" for sh in SHAPES] + [f"{sh}_socket" for sh in SHAPES])
        q = go(q, {k: v for s in starts for k, v in starts[s].items() if k.startswith(s + "_arm") or k.startswith("torso")}, op)
        comp.clear()                                                       # the sag learned elsewhere does not hold here: learn it again over the part
        settle(q, rounds=3)
        q = move(q, {s: legs[s][0] for s in legs}, op, tmin=1.0)
        g = arrive(q, list(legs))
        if g > 0.003:
            out.append(f"   hands still {g * 1000:.1f} mm off the grasp when closing")
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        q = move(q, {s: legs[s][1] for s in legs}, cl, {s: p[3] for s, n, p in ph}, tmin=0.8)     # lifted
        settle(q)
        tails = {}
        for s, n, p in ph:                                                 # the peg as it actually sits in the hand: the rest of the way planned again with it
            sh = n.rsplit("_", 1)[0]
            held = inv(ik.ee_pose(s, q_now())) @ true_T(n) if not stereo else p[1]           # ponytail: stereo keeps the planned grasp (a look at the held peg next)
            box = (held @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0255], [0, 0, 0, 1.0]]), (0.072, 0.054, 0.051))
            turns = plan("turns_of", sh, not stereo)                       # keyed: known key side -> one turn; a guess -> both
            tails[s] = (n, plan("peg_tail", s, q, held, placed[f"{sh}_socket"], turns, box))
        for s, (n, t) in list(tails.items()):
            if t is None:
                out.append(f"   {n}: no way from the lift to its socket with the grasp as it is; put back later")
                del tails[s]
        plans = {s: t for s, (n, t) in tails.items()}
        boxes = {s: pl[3] for s, pl in plans.items()}
        q = move(q, {s: pl[0][1][0] + pl[0][1][1] + pl[0][1][2] for s, pl in plans.items()}, cl, boxes)   # carry, turn, over the socket
        settle(q)
        downs = {s: (tails[s][0], tails[s][0].rsplit("_", 1)[0], pl[1], pl[2], placed[tails[s][0].rsplit('_', 1)[0] + '_socket']) for s, pl in plans.items()}
        paths = {}
        for s, (n, sh, held, turn, Ts) in downs.items():
            pth = plan("straight", s, q, over(Ts, 0.045, turn) @ inv(held), over(Ts, 0.017, turn) @ inv(held), 0.001)
            if pth:
                paths[s] = pth
        if paths:
            q = move(q, paths, cl, boxes, tmin=1.5)                         # pin-first descent, slow
        bench.advance(30)
        for s, (n, sh, held, turn, Ts) in list(downs.items()):
            short = ik.ee_pose(s, q_now())[2, 3] - (over(Ts, 0.017, turn) @ inv(held))[2, 3]
            out.append(f"   {n}: hand {short * 1000:+.1f} mm from where it was sent")
            if short > 0.004 and sh == "keyed":                            # the key is the other way: up, turn, down again (this arm alone)
                seq = [(ik.ee_pose(s, q), over(Ts, 0.045, turn) @ inv(held), 0.015), (over(Ts, 0.045, turn) @ inv(held), over(Ts, 0.045, turn + np.pi) @ inv(held), 0.015),
                       (over(Ts, 0.045, turn + np.pi) @ inv(held), over(Ts, 0.017, turn + np.pi) @ inv(held), 0.001)]
                for A, B, st in seq:
                    pth = plan("straight", s, q, A, B, st)
                    if pth is None:
                        out.append(f"   {n}: the turned retry is out of reach")
                        break
                    q = move(q, {s: pth}, cl, boxes, tmin=1.0)
                else:
                    out.append(f"   {n}: turned 180 deg and tried again")
        q = drive(q, {**q, **{k: v + (0.006 if v > 0 else -0.006) for k, v in cl.items()}}, 40)
        bench.advance(60)
        q = drive(q, {**q, **op}, 30)
        ups = {}
        for s in downs:
            E_up = ik.ee_pose(s, q)
            E_up[2, 3] += 0.10
            pth = plan("straight", s, q, ik.ee_pose(s, q), E_up)
            if pth:
                ups[s] = pth
        if ups:
            q = move(q, ups, op, tmin=0.6)
        obstacles([])
        q = go(q, {k: RB.WORK[k] for s in ups for k in ARM[s]}, op)
    bench.advance(120)
    seat = skills.SOCKET_DEPTH + skills.PLATE
    done = 0
    for sh in SHAPES:
        rel = inv(true_T(f"{sh}_socket")) @ true_T(f"{sh}_peg")
        ok = abs(rel[2, 3] - seat) < 0.003 and rel[2, 2] < -0.99
        done += ok
        out.append(f"{sh} SET: peg {rel[2, 3] * 1000:.1f} mm above the socket base (seated {seat * 1000:.0f}), axes {rel[2, 2]:+.3f} -> {'SEATED' if ok else 'not seated'}")
    if cu_ms:
        out.append(f"cuRobo: {len(cu_ms)} free-space paths, planning {np.mean(cu_ms):.0f} ms on average (max {max(cu_ms):.0f})")
    out.append(f"{done}/2 sets; robot time {(bench.ticks - t_start) / 120:.1f} s (sim), wall {time.time() - wall0:.0f} s, of which planning {plan_s:.1f} s")
    notes["note"] = f"{done}/2 sets"
    rviz_live.snapshot(bench, note=notes["note"])
    return "\n".join(out)
