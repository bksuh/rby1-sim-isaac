"""Bench script: how often does the low side view (skills.side_decide) get the shape and the way a part lies right? A round / keyed part is laid in its zone (socket on a
side, the 66 mm face up; peg face down) at a random spot and turn; the head's guess is the truth turned by a random box symmetry plus a little noise; the arm is set
(not driven) to the side view of that guess; the decision is scored against the truth. Every view is saved (rgb, camera, truth, guess) for training a classifier later.
  python3 final/dev_job.py final/sideeval.py --bench --arg count=40 --arg out=/tmp/rt758_dev/side_raw"""
import importlib
import time
from pathlib import Path

import numpy as np


def run(bench, job):
    import dev_run
    import grasp
    import kin
    import robot as RB
    import skills
    for m in (grasp, skills):
        importlib.reload(m)
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE, body_corners
    from scipy.spatial.transform import Rotation
    count, start = int(job.get("count", 40)), int(job.get("start", 0))
    out = Path(job.get("out", "/tmp/rt758_dev/side_raw"))
    out.mkdir(parents=True, exist_ok=True)
    kinds = job.get("kinds", "socket,peg").split(",")
    rng = np.random.default_rng(start)
    names = list(bench.names)
    t0 = time.time()
    tally = {}
    lines = []
    F = np.diag([1.0, -1.0, -1.0, 1.0])
    F[2, 3] = 2 * grasp.MID["socket"]
    roll = np.diag([-1.0, -1.0, 1.0, 1.0])
    if job.get("clutter"):                                          # the real thing: all ten parts as the seed lays them; every round / keyed part lying the
        return _clutter(bench, job, skills, grasp, kin, RB, out)      # way the side view is for is scored where it lies
    for i in range(count):
        kind = kinds[i % len(kinds)]
        shape = ("round", "keyed")[rng.integers(2)]
        dev_run.reset(bench, start + i, only=shape, test=True)
        name = f"{shape}_{kind}"
        view = RigidPrim("/World/Parts/" + name)
        view.initialize()
        other = RigidPrim(f"/World/Parts/{shape}_{'peg' if kind == 'socket' else 'socket'}")
        other.initialize()
        other.set_world_poses(np.array([[2.0, 2.0, 0.1]], np.float32))
        rest = Rotation.from_euler("x", 90 if rng.random() < 0.5 else -90, degrees=True) if kind == "socket" else Rotation.from_euler("x", 180, degrees=True)
        R = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)) * rest
        lo = R.apply(body_corners(name)).min(axis=0)
        x, y = rng.uniform(0.36, 0.50), rng.uniform(0.12, 0.28) * (1 if kind == "socket" else -1)
        view.set_world_poses(np.array([[x, y, TABLE - lo[2] + 0.001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
        view.set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(40)
        (p,), (qw,) = view.get_world_poses()
        T_true = np.eye(4)
        T_true[:3, :3] = Rotation.from_quat(np.asarray(qw)[[1, 2, 3, 0]]).as_matrix()
        T_true[:3, 3] = p
        # the head's guess: the truth up to the box symmetry, plus scan-like noise
        e_end, e_roll = (rng.random() < 0.5) and kind == "socket", rng.random() < 0.5
        T_est = T_true @ (F if e_end else np.eye(4)) @ (roll if e_roll else np.eye(4))
        T_est = T_est.copy()
        T_est[:3, :3] = Rotation.from_rotvec([0, 0, rng.normal() * np.radians(2)]).as_matrix() @ T_est[:3, :3]
        T_est[:2, 3] += rng.normal(size=2) * 0.002
        side = "left" if kind == "socket" else "right"
        v = skills.side_view_reach(side, kind, T_est)
        key = f"{shape} {kind}"
        tally.setdefault(key, [0, 0, 0, 0])                                # right, wrong, undecided, no view
        if v is None:
            tally[key][3] += 1
            continue
        q = {**RB.WORK, **v[1]}
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        bench.advance(2)
        for _ in range(6):
            bench.world.render()
        q_true = dict(zip(names, [float(v_) for v_ in bench.arm.get_joint_positions()[0]]))
        rgb = np.ascontiguousarray(bench.cameras[side].get_rgba()[:, :, :3])
        K = bench.cameras[side].get_intrinsics_matrix()
        T_cam = kin.camera_pose(side, q_true)
        np.savez_compressed(out / f"s_{start + i:05d}.npz", rgb=rgb, K=K, T_cam=T_cam, T_true=T_true, T_est=T_est, kind=kind, shape=shape, side=side)
        costs, best = skills.side_decide(rgb, K, T_cam, kind, T_est)
        if best is None:
            tally[key][2] += 1
            verdict = "undecided"
        else:
            lab, Tb, sb = best
            ok_axis = Tb[:3, 2] @ T_true[:3, 2] > 0.9
            ok_roll = shape == "round" or Tb[:3, 0] @ T_true[:3, 0] > 0.5
            ok = ok_axis and ok_roll and sb == shape
            tally[key][0 if ok else 1] += 1
            verdict = f"{'RIGHT' if ok else 'WRONG'} ({lab}; axis {'ok' if ok_axis else 'wrong'}, turn {'ok' if ok_roll else 'wrong'}, shape {sb})"
        lines.append(f"{i:3d} {key:14s} guess {'end-flipped ' if e_end else ''}{'turned ' if e_roll else ''}-> {verdict}   "
                     + ", ".join(f"{k} {c:.2f}" for k, c in sorted(costs.items(), key=lambda kv: kv[1])))
    summary = [f"{k}: right {r}, wrong {w}, undecided {u}, no view {n}" for k, (r, w, u, n) in tally.items()]
    return "\n".join(lines + summary + [f"{count} samples in {time.time() - t0:.0f} s -> {out}"])


def _clutter(bench, job, skills, grasp, kin, RB, out):
    import dev_run
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    names = list(bench.names)
    F = np.diag([1.0, -1.0, -1.0, 1.0])
    F[2, 3] = 2 * grasp.MID["socket"]
    roll = np.diag([-1.0, -1.0, 1.0, 1.0])
    rng = np.random.default_rng(7)
    lines, tally = [], {}
    for seed in range(int(job.get("start", 1)), int(job.get("start", 1)) + int(job.get("count", 20))):
        dev_run.reset(bench, seed, test=True)
        for shape in ("round", "keyed"):
            for kind in ("socket", "peg"):
                view = RigidPrim(f"/World/Parts/{shape}_{kind}")
                view.initialize()
                (p,), (qw,) = view.get_world_poses()
                T_true = np.eye(4)
                T_true[:3, :3] = Rotation.from_quat(np.asarray(qw)[[1, 2, 3, 0]]).as_matrix()
                T_true[:3, 3] = p
                if skills.side_view_plan(kind, T_true) is None or (kind == "socket" and not grasp.grasps(kind, T_true)[0]):
                    continue
                e_end, e_roll = (rng.random() < 0.5) and kind == "socket", rng.random() < 0.5
                T_est = T_true @ (F if e_end else np.eye(4)) @ (roll if e_roll else np.eye(4))
                side = "left" if kind == "socket" else "right"
                key = f"{shape} {kind}"
                tally.setdefault(key, [0, 0, 0, 0])
                v = skills.side_view_reach(side, kind, T_est)
                if v is None:
                    tally[key][3] += 1
                    lines.append(f"seed {seed:2d} {key:14s} no view in reach")
                    continue
                q = {**RB.WORK, **v[1]}
                full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
                bench.arm.set_joint_positions(full)
                bench.arm.set_joint_position_targets(full)
                bench.arm.set_joint_velocities(np.zeros_like(full))
                bench.advance(2)
                for _ in range(6):
                    bench.world.render()
                q_true = dict(zip(names, [float(x) for x in bench.arm.get_joint_positions()[0]]))
                rgb = np.ascontiguousarray(bench.cameras[side].get_rgba()[:, :, :3])
                K = bench.cameras[side].get_intrinsics_matrix()
                T_cam = kin.camera_pose(side, q_true)
                np.savez_compressed(out / f"c_{seed:03d}_{shape}_{kind}.npz", rgb=rgb, K=K, T_cam=T_cam, T_true=T_true, T_est=T_est, kind=kind, shape=shape, side=side)
                costs, T_end, best = skills.side_decide(rgb, K, T_cam, kind, T_est)
                end_ok = None if T_end is None else bool(T_end[:3, 2] @ T_true[:3, 2] > 0.9)
                if best is None:
                    tally[key][2] += 1
                    verdict = f"undecided (end {'?' if end_ok is None else 'ok' if end_ok else 'WRONG'})"
                else:
                    lab, Tb, sb = best
                    ok = Tb[:3, 2] @ T_true[:3, 2] > 0.9 and (shape == "round" or Tb[:3, 0] @ T_true[:3, 0] > 0.5) and sb == shape
                    tally[key][0 if ok else 1] += 1
                    verdict = f"{'RIGHT' if ok else 'WRONG'} ({lab})"
                lines.append(f"seed {seed:2d} {key:14s} -> {verdict}")
                bench.arm.set_joint_positions(np.array([RB.WORK.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None])
    summary = [f"{k}: right {r}, wrong {w}, undecided {u}, no view {n}" for k, (r, w, u, n) in tally.items()]
    return "\n".join(lines + summary)
