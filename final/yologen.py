"""Bench script: training images for the YOLO shape detector. The robot at the look pose (meet_pose.json: both hands at once), a random-shape peg in the right hand and a
random-shape socket in the left, each placed as a back grasp holds it with grasp-like errors (off-centre, turned, tilted) and the arms a little off the pose; the table
layout behind changes every `reseed_every` samples. Saves both wrist images with the true camera and part poses (labels are made offline: yolo_shape.py).
  python3 final/dev_job.py final/yologen.py --bench --arg count=1500 --arg start=0 --arg out=/tmp/rt758_dev/yolo_raw"""
import json
import time
from pathlib import Path

import numpy as np

SHAPES = ("round", "square", "d_flat", "keyed", "dual")


def run(bench, job):
    import dev_run
    import grasp
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    meet = json.load(open(Path(__file__).resolve().parent / "meet_pose.json"))
    out = Path(job.get("out", "/tmp/rt758_dev/yolo_raw"))
    out.mkdir(parents=True, exist_ok=True)
    count, start = int(job.get("count", 100)), int(job.get("start", 0))
    reseed = int(job.get("reseed_every", 50))
    jit_m, jit_deg = float(job.get("jitter_mm", 6)) / 1000, float(job.get("jitter_deg", 10))
    arm_noise = np.radians(float(job.get("arm_noise_deg", 1.5)))
    rng = np.random.default_rng(1000 + start)
    names = list(bench.names)
    dev_run.reset(bench, start)
    views = {}
    t0 = time.time()

    def view(name):
        if name not in views:
            views[name] = RigidPrim("/World/Parts/" + name)
            views[name].initialize()
        return views[name]

    for i in range(count):
        if reseed and i and i % reseed == 0:
            dev_run.reset(bench, start + i)
        q = {**RB.WORK, **meet["q"]}
        for n in [f"{s}_arm_{j}" for s in ("right", "left") for j in range(7)]:
            q[n] += rng.normal() * arm_noise
        placed = {}
        for holder, kind in (("right", "peg"), ("left", "socket")):
            shape = SHAPES[rng.integers(5)]
            T_ee = kin.CHAINS[holder].pose(q)
            tool = -T_ee[:3, 2]
            R = np.column_stack([np.cross(T_ee[:3, 0], tool), T_ee[:3, 0], tool])
            if rng.random() < 0.5:
                R = R @ np.diag([-1.0, -1.0, 1.0])
            T_nom = np.eye(4)
            T_nom[:3, :3], T_nom[:3, 3] = R, T_ee[:3, 3] + tool * RB.PAD - R[:, 2] * grasp.SPEC[kind]["depth"]
            ex = T_ee[:3, 0]
            rv = rng.normal(size=3) / np.sqrt(3) * np.radians(jit_deg * 0.6) + ex * rng.uniform(-1, 1) * np.radians(jit_deg)
            T_part = np.eye(4)
            T_part[:3, :3] = Rotation.from_rotvec(rv).as_matrix() @ R
            off = rng.uniform(-jit_m * 0.6, jit_m * 0.6, 3)
            off += ex * (rng.uniform(-jit_m, jit_m) - off @ ex)
            T_part[:3, 3] = T_nom[:3, 3] + off
            width = grasp.SPEC[kind]["width"]
            f1, f2 = RB.FINGERS[holder]
            c = (T_part[:3, 3] - T_ee[:3, 3]) @ ex
            q[f1] = float(np.clip(-(c + width / 2), -0.05, 0.0))
            q[f2] = float(np.clip(width / 2 - c, 0.0, 0.05))
            placed[kind] = (shape, T_part)
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        bench.advance(3)
        q_true = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
        for kind, (shape, T_part) in placed.items():
            quat = Rotation.from_matrix(T_part[:3, :3]).as_quat()[[3, 0, 1, 2]]
            v = view(f"{shape}_{kind}")
            v.set_world_poses(np.array([T_part[:3, 3]], np.float32), np.array([quat], np.float32))
            v.set_velocities(np.zeros((1, 6), np.float32))
        for _ in range(int(job.get("renders", 6))):
            bench.world.render()
        for cam, kind in (("left", "peg"), ("right", "socket")):     # each camera looks at the other hand's part
            rgb = np.ascontiguousarray(bench.cameras[cam].get_rgba()[:, :, :3])
            shape, T_part = placed[kind]
            other = "socket" if kind == "peg" else "peg"
            np.savez_compressed(out / f"y_{start + i:05d}_{cam}.npz", rgb=rgb, K=bench.cameras[cam].get_intrinsics_matrix(), T_cam=kin.camera_pose(cam, q_true),
                                kind=kind, shape=shape, T_part=T_part, other_kind=other, other_shape=placed[other][0], T_other=placed[other][1])
        for kind, (shape, _) in placed.items():
            view(f"{shape}_{kind}").set_world_poses(np.array([[2.0, 2.0 + (kind == 'peg'), 0.0]], np.float32))
    return f"{count} steps ({2 * count} images) in {time.time() - t0:.0f} s -> {out}"
