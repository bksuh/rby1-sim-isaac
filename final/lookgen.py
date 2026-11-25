"""Bench script (a dev_server.py job): ground-truth data for in-hand pose / depth work at the two look poses. The robot is set into the look pose (socket: meet pose, the right
camera looks at the socket in the left hand; peg: second look, the left camera looks at the peg in the right hand), a part of a random shape is put where a back grasp would hold
it, jittered (+-4 mm, +-6 deg), the fingers closed to its width; the observing wrist camera's RGB, its TRUE depth (distance to the image plane), the true camera and part poses
are saved (offline data only: the policy never sees any of it).
  python3 final/dev_job.py final/lookgen.py --bench --arg count=200 --arg out=/tmp/rt758_dev/lookgen"""
import json
import time
from pathlib import Path

import numpy as np


def run(bench, job):
    import dev_run
    import grasp
    import kin
    import robot as RB
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    meet = json.load(open(Path(__file__).resolve().parent / "meet_pose.json"))
    out = Path(job.get("out", "/tmp/rt758_dev/lookgen"))
    out.mkdir(parents=True, exist_ok=True)
    count, start = int(job.get("count", 50)), int(job.get("start", 0))
    rng = np.random.default_rng(start)
    names = list(bench.names)
    dev_run.reset(bench, 1)
    cams = {k: bench.cameras[k] for k in ("left", "right")}
    for c in cams.values():
        c.add_distance_to_image_plane_to_frame()
    for _ in range(20):                                                # the depth annotator needs a few frames before it delivers
        bench.world.render()
    views = {}
    t0 = time.time()
    jit_m, jit_deg = float(job.get("jitter_mm", 4)) / 1000, float(job.get("jitter_deg", 6))
    arm_noise = np.radians(float(job.get("arm_noise_deg", 0)))
    reseed = int(job.get("reseed_every", 0))
    for i in range(count):
        if reseed and i and i % reseed == 0:                           # another layout behind the hands
            dev_run.reset(bench, start + i)
        kind = ("peg", "socket")[i % 2]
        shape = ("round", "square", "d_flat", "keyed", "dual")[rng.integers(5)]
        holder, cam = ("right", "left") if kind == "peg" else ("left", "right")
        q = {**RB.WORK, **(meet["second_look"]["q"] if kind == "peg" else meet["q"])}
        width = grasp.SPEC[kind]["width"]
        f1, f2 = RB.FINGERS[holder]
        for n in [f"{s_}_arm_{j}" for s_ in ("right", "left") for j in range(7)]:      # the arms never sit exactly at the look pose
            q[n] += rng.normal() * arm_noise
        T_ee = kin.CHAINS[holder].pose(q)
        # the part as a back grasp holds it: z along the tool (-z of the ee), y along the closing axis (ee x), pads `depth` in from its back
        tool = -T_ee[:3, 2]
        R = np.column_stack([np.cross(T_ee[:3, 0], tool), T_ee[:3, 0], tool])
        if rng.random() < 0.5:                                         # either way round about its axis
            R = R @ np.diag([-1.0, -1.0, 1.0])
        pads = T_ee[:3, 3] + tool * RB.PAD
        T_nom = np.eye(4)
        T_nom[:3, :3], T_nom[:3, 3] = R, pads - R[:, 2] * grasp.SPEC[kind]["depth"]
        # jitter as real grasps go wrong: off-centre between the fingers (the closing axis, ee x) and turned about the finger axis most
        ex = T_ee[:3, 0]
        rv = rng.normal(size=3) / np.sqrt(3) * np.radians(jit_deg * 0.6) + ex * rng.uniform(-1, 1) * np.radians(jit_deg * 1.25)
        T_part = np.eye(4)
        T_part[:3, :3] = Rotation.from_rotvec(rv).as_matrix() @ R
        off = rng.uniform(-jit_m * 0.6, jit_m * 0.6, 3)
        off += ex * (rng.uniform(-jit_m * 1.2, jit_m * 1.2) - off @ ex)
        T_part[:3, 3] = T_nom[:3, 3] + off
        # each finger touches its side of the part (finger 1 on +x of the ee, finger 2 on -x; inner faces at -q1 and -q2 along ee x)
        c = (T_part[:3, 3] - T_ee[:3, 3]) @ ex
        q[f1] = float(np.clip(-(c + width / 2), -0.05, 0.0))
        q[f2] = float(np.clip(width / 2 - c, 0.0, 0.05))
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        bench.advance(4)
        q_true = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
        name = f"{shape}_{kind}"
        if name not in views:
            views[name] = RigidPrim("/World/Parts/" + name)
            views[name].initialize()
        quat = Rotation.from_matrix(T_part[:3, :3]).as_quat()[[3, 0, 1, 2]]
        views[name].set_world_poses(np.array([T_part[:3, 3]], np.float32), np.array([quat], np.float32))
        views[name].set_velocities(np.zeros((1, 6), np.float32))
        for _ in range(int(job.get("renders", 10))):
            bench.world.render()
        rgb = np.ascontiguousarray(cams[cam].get_rgba()[:, :, :3])
        depth = np.asarray(cams[cam].get_depth() if job.get("getdepth", "1") == "1" else cams[cam].get_current_frame()["distance_to_image_plane"], np.float32)
        if depth.shape != rgb.shape[:2]:
            continue
        T_cam = kin.camera_pose(cam, q_true)
        np.savez_compressed(out / f"look_{start + i:05d}.npz", rgb=rgb, depth=depth, K=cams[cam].get_intrinsics_matrix(), T_cam=T_cam, T_part=T_part, T_nom=T_nom,
                            kind=kind, shape=shape, cam=cam)
        views[name].set_world_poses(np.array([[2.0 + i * 0.0, 2.0, 0.0]], np.float32))          # out of the way for the next sample
    return f"{count} samples in {time.time() - t0:.0f} s -> {out}"
