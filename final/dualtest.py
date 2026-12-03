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
            q = drive(q, {**tgt, **extra}, ticks if 0 < i < n_ - 1 else 2 * ticks, ease=False)     # constant speed along the path, gentler first / last step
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

    def over(Ts, gap, turn):
        M = np.eye(4)
        M[:3, :3] = np.diag([1.0, -1.0, -1.0])
        M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + gap
        Rt = np.eye(4)
        Rt[:3, :3] = Rotation.from_euler("z", turn).as_matrix()
        return Ts @ M @ Rt

    # ---- sockets to the slots
    placed, slot_of = {}, {}
    import motion_client
    plan_s = 0.0
    todo = [f"{sh}_socket" for sh in SHAPES]
    for attempt in range(2):                                               # a socket not found on its slot afterwards is taken again (once)
      if not todo:
        break
      t_plan = time.time()
      phases = plan("schedule", "socket", q, est, None, todo, [tuple(T[:2, 3]) for n_, T in slot_of.items() if n_ not in todo])
      plan_s += time.time() - t_plan
      new = []
      for ph in phases:
          if any(s is None for s, _, _ in ph):
              out.append(f"{ph[0][1]}: no arm / torso reaches it and a slot")
              continue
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
          comp.clear()                                                       # the sag learned elsewhere does not hold here: learn it again over the part
          settle(q, rounds=3)
          q = together(q, {s: legs[s][0] for s in legs}, op, 8)
          g = arrive(q, list(legs))
          if g > 0.003:
              out.append(f"   hands still {g * 1000:.1f} mm off the grasp when closing")
          q = drive(q, {**q, **cl}, 25)
          bench.advance(40)
          for s, n, p in ph:                                                 # what the hand holds now (truth, for the record)
              Tn = true_T(n)
              Ee = ik.ee_pose(s, q_now())
              out.append(f"   {n}: before lift, hand {np.round(Ee[:3, 3], 3)} vs planned grasp {np.round((ik.ee_pose(s, legs[s][0][-1]))[:3, 3], 3)}; part at {np.round(Tn[:3, 3], 3)}")
          q = together(q, {s: legs[s][1] for s in legs}, cl, 6)
          for s, n, p in ph:
              out.append(f"   {n}: after lift, part z {true_T(n)[2, 3]:.3f} ({'held' if true_T(n)[2, 3] > 0.82 else 'NOT held'})")
          for i in range(2, 4):                                              # carry, turn over the slot
              q = together(q, {s: legs[s][i] for s in legs}, cl, 6)
          settle(q, rounds=4)                                                # sag learned up here, once
          q = together(q, {s: legs[s][4] for s in legs}, cl, 3)              # straight down, one go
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
          q = together(q, ups, op, 6)
          q = drive(q, {**q, **{k: RB.WORK[k] for s in ups for k in ARM[s]}}, 90)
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
              sh = n.split("_")[0]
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
    t_plan = time.time()
    peg_phases = plan("schedule", "peg", q, est, placed)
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
        tgt = dict(q)
        for s, st in starts.items():
            tgt.update({k: st[k] for k in ARM[s] + ["torso_1", "torso_2", "torso_3"]})
        q = drive(q, {**tgt, **op}, 150)
        comp.clear()                                                       # the sag learned elsewhere does not hold here: learn it again over the part
        settle(q, rounds=3)
        q = together(q, {s: legs[s][0] for s in legs}, op, 8)
        g = arrive(q, list(legs))
        if g > 0.003:
            out.append(f"   hands still {g * 1000:.1f} mm off the grasp when closing")
        q = drive(q, {**q, **cl}, 25)
        bench.advance(40)
        q = together(q, {s: legs[s][1] for s in legs}, cl, 6)                # lifted
        settle(q)
        tails = {}
        for s, n, p in ph:                                                 # the peg as it actually sits in the hand: the rest of the way planned again with it
            sh = n.split("_")[0]
            held = inv(ik.ee_pose(s, q_now())) @ true_T(n) if not stereo else p[1]           # ponytail: stereo keeps the planned grasp (a look at the held peg next)
            box = (held @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0.0255], [0, 0, 0, 1.0]]), (0.072, 0.054, 0.051))
            turns = (0.0, np.pi) if sh == "keyed" else tuple(np.radians(range(0, 360, 30)))
            tails[s] = (n, plan("peg_tail", s, q, held, placed[f"{sh}_socket"], turns, box))
        for s, (n, t) in list(tails.items()):
            if t is None:
                out.append(f"   {n}: no way from the lift to its socket with the grasp as it is; put back later")
                del tails[s]
        plans = {s: t for s, (n, t) in tails.items()}
        if len(plans) == 2 and plan("pair_free", q, plans):
            for i in range(3):
                q = together(q, {s: plans[s][0][1][i] for s in plans}, cl, 8)
        else:
            for s, pl in plans.items():                                     # one arm after the other
                for i in range(3):
                    q = together(q, {s: pl[0][1][i]}, cl, 8)
        settle(q)
        downs = {s: (tails[s][0], tails[s][0].split("_")[0], pl[1], pl[2], placed[f"{tails[s][0].split('_')[0]}_socket"]) for s, pl in plans.items()}
        paths = {}
        for s, (n, sh, held, turn, Ts) in downs.items():
            pth = plan("straight", s, q, over(Ts, 0.045, turn) @ inv(held), over(Ts, 0.017, turn) @ inv(held), 0.001)
            if pth:
                paths[s] = pth
        if paths:
            q = together(q, paths, cl, 5)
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
                    q = together(q, {s: pth}, cl, 5)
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
    out.append(f"{done}/2 sets; robot time {(bench.ticks - t_start) / 120:.1f} s (sim), wall {time.time() - wall0:.0f} s, of which planning {plan_s:.1f} s")
    notes["note"] = f"{done}/2 sets"
    rviz_live.snapshot(bench, note=notes["note"])
    return "\n".join(out)
