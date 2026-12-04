"""Bench script: training crops for the bin view. Four sockets set into the bin slots (random shapes, each either way round, a few mm / deg off), the left wrist
camera put over the bin as the peg phase's bin look puts it (straight down, the same height rule, jittered), the image rendered, each socket's top face cropped
as bin_identify crops it, saved with its shape and its +x side (key / flat) in the camera frame (the truth is the label: training data only).
  python3 final/dev_job.py final/bingen.py --bench --arg n=400 --arg out=/tmp/rt758_dev/bingen"""
import importlib
import os
import time

import numpy as np


def run(bench, job):
    import benchkit
    import dev_run
    import ik
    import kin
    import robot as RB
    import shape as shape_mod
    import skills
    for m in (benchkit, ik):
        importlib.reload(m)
    import part_net
    importlib.reload(part_net)
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE
    from numpy.linalg import inv
    from rig import MOUNTS
    from scipy.spatial.transform import Rotation as R

    n_want = int(job.get("n", 400))                                    # images; four crops each
    out_dir = job.get("out", "/tmp/rt758_dev/bingen")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(int(job.get("seed", 0)))
    dev_run.reset(bench, int(job.get("seed", 1)), test=True)
    names = list(bench.names)
    prims = {sh: RigidPrim(f"/World/Parts/{sh}_socket") for sh in shape_mod.SHAPES}
    for v in prims.values():
        v.initialize()
    slots = [tuple(v) for v in skills.SLOTS.values()]
    cam = bench.cameras["left"]
    Kw = np.asarray(cam.get_intrinsics_matrix(), float)
    saved, t0 = 0, time.time()
    for it in range(n_want):
        shapes = list(rng.permutation(shape_mod.SHAPES))
        Ts = {}
        for k, sh in enumerate(shapes):
            v = prims[sh]
            if k < 4:
                xy = np.array(slots[k]) + rng.uniform(-0.004, 0.004, 2)
                yaw = rng.choice([0.0, np.pi]) + rng.uniform(-0.05, 0.05)
                T = np.eye(4)
                T[:3, :3] = R.from_euler("z", yaw).as_matrix()
                T[:3, 3] = [xy[0], xy[1], skills.BIN_FLOOR + 0.0005]
                Ts[sh] = T
                v.set_world_poses(np.array([T[:3, 3]], np.float32), np.array([R.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]], np.float32))
            else:
                v.set_world_poses(np.array([[2.0, 2.0, 0.1]], np.float32))
            v.set_velocities(np.zeros((1, 6), np.float32))
        # the left wrist over the bin, as wrist_over aims it (centre / height rule of the four sockets), jittered
        P_ = np.array([T[:2, 3] for T in Ts.values()])
        c_ = (P_.min(axis=0) + P_.max(axis=0)) / 2 + rng.uniform(-0.01, 0.01, 2)
        ext_ = (P_.max(axis=0) - P_.min(axis=0)) / 2 + 0.07
        h_ = float(np.clip(max(ext_[1] * Kw[0, 0] / 320, ext_[0] * Kw[1, 1] / 240) * 1.15 + 0.06, 0.28, 0.60)) + rng.uniform(-0.03, 0.06)
        sol = None
        for xs_ in ((0, -1.0, 0), (0, 1.0, 0)):
            for roll_ in (0.0, 0.35, -0.35):
                roll_ += rng.uniform(-0.1, 0.1)
                xc = np.array([np.sin(roll_), np.cos(roll_) * xs_[1], 0.0])
                zc = np.array([0, 0, -1.0])
                Tc = np.eye(4)
                Tc[:3, :3] = np.column_stack([xc, np.cross(zc, xc), zc])
                Tc[:3, 3] = [c_[0], c_[1], TABLE + h_]
                sol = ik.solve("left", Tc @ inv(MOUNTS["left"]), {**RB.WORK}, iters=150)
                if sol is not None:
                    break
            if sol is not None:
                break
        if sol is None:
            continue
        q = {**RB.WORK, **sol}
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.advance(3)                                               # a physics step: the render shows these poses
        for _ in range(6):
            bench.world.render()
        img = np.ascontiguousarray(cam.get_rgba()[:, :, :3])
        T_cam = kin.camera_pose("left", q)
        for sh, T0 in Ts.items():
            P, Q = prims[sh].get_world_poses()                         # the truth as the simulator has it now
            T = np.eye(4)
            T[:3, :3] = R.from_quat(np.asarray(Q[0], float)[[1, 2, 3, 0]]).as_matrix()
            T[:3, 3] = P[0]
            Te = T0.copy()                                             # the crop as bin_identify makes it: the top face of the (estimated) pose
            Te[:3, 3] += np.r_[rng.uniform(-0.003, 0.003, 2), 0]
            Pt = (Te @ np.array([[sx * 0.042, sy * 0.033, 0.039, 1.0] for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]).T).T[:, :3]
            pc = (inv(T_cam) @ np.c_[Pt, np.ones(4)].T).T[:, :3]
            if (pc[:, 2] < 0.05).any():
                continue
            uv = np.c_[Kw[0, 0] * pc[:, 0] / pc[:, 2] + Kw[0, 2], Kw[1, 1] * pc[:, 1] / pc[:, 2] + Kw[1, 2]].astype(np.int32)
            if (uv < 0).any() or (uv[:, 0] >= 640).any() or (uv[:, 1] >= 480).any():
                continue
            import cv2
            m = np.zeros(img.shape[:2], np.uint8)
            cv2.fillConvexPoly(m, uv, 1)
            crop = part_net.crop(img, m > 0)
            xaxis = inv(T_cam)[:3, :3] @ T[:3, 0]
            np.savez_compressed(os.path.join(out_dir, f"show_{saved:05d}.npz"), crop=crop, cls=part_net.CLASSES.index(f"{sh}_socket"),
                                axis=(inv(T_cam)[:3, :3] @ T[:3, 2]).astype(np.float32), xaxis=xaxis.astype(np.float32))
            saved += 1
        if it % 50 == 0:
            print(f"{it} images, {saved} crops, {time.time() - t0:.0f} s", flush=True)
    return f"bingen: {saved} crops saved to {out_dir} ({time.time() - t0:.0f} s)"
