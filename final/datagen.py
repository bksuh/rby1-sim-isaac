"""Bench script (a dev_server.py job): training data for the head-camera part model. For each seed: that seed's course layout, the robot put straight into the scan posture
(joints set, not driven), the viewpoint jittered a little, the head image saved with the TRUE camera pose and part poses (offline training data only; the policy never sees these).
  python3 final/dev_job.py final/datagen.py --bench --arg start=1000 --arg count=500 --arg out=/tmp/rt758_dev/datagen"""
import time
from pathlib import Path

import numpy as np


def run(bench, job):
    import calib
    import dev_run
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    out = Path(job.get("out", "/tmp/rt758_dev/datagen"))
    out.mkdir(parents=True, exist_ok=True)
    start, count = int(job.get("start", 1000)), int(job.get("count", 100))
    rng = np.random.default_rng(start)
    names = list(bench.names)
    views = {}
    t0, checks = time.time(), []
    for i in range(count):
        seed = start + i
        dev_run.reset(bench, seed)
        q = dict(RB.SCAN)
        q["head_1"] += rng.uniform(-0.08, 0.08)
        q["head_0"] = rng.uniform(-0.06, 0.06)
        for n in ("torso_0", "torso_4", "torso_5"):
            q[n] = rng.uniform(-0.02, 0.02)
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        bench.advance(8)
        for _ in range(int(job.get("renders", 12))):     # the camera image lags the pose by a few rendered frames
            bench.world.render()
        cam = bench.cameras["head"]
        rgb = np.ascontiguousarray(cam.get_rgba()[:, :, :3])
        K = cam.get_intrinsics_matrix()
        q_true = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
        T_cam = kin.camera_pose("head", q_true)
        if not views:
            for n in PARTS:
                views[n] = RigidPrim("/World/Parts/" + n)
                views[n].initialize()
        pos, quat = [], []
        for n in PARTS:
            p, o = views[n].get_world_poses()
            pos.append(p[0])
            quat.append(o[0])
        if i < 3:                                         # the image belongs to that camera pose: bench markers reproject with the true joints
            found = calib.detect(rgb)
            err = [np.abs(kin.project(K, T_cam, kin.corners(m)) - c).max() for m, c in found.items()]
            checks.append(f"{len(found)} markers, worst corner {max(err, default=float('nan')):.1f} px")
        np.savez_compressed(out / f"scan_{seed}.npz", rgb=rgb, K=K, T_cam=T_cam, names=np.array(PARTS), pos=np.array(pos), quat=np.array(quat))
    return f"{count} samples in {time.time() - t0:.0f} s -> {out}; image/pose check: " + "; ".join(checks)
