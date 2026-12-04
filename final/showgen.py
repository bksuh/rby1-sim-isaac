"""Bench script: training crops for the held-peg view. A hand holds a peg at the handover spot in front of the chest (tool level, towards the other hand) as the
peg phase shows a peg to the head camera; the robot and the peg are set (not driven), the head is aimed at the spot, the head image rendered, SAM 3 masks it,
and the peg's crop is saved with its shape (the truth is the label here: training data only). Varied: shape, hand, grip (pin along the tool = a pin-down
peg's back grasp, pin against it = a pin-up peg's top grasp), the pair held and the offset along it, the turn of the tool, the spot and the head.
  python3 final/dev_job.py final/showgen.py --bench --arg n=600 --arg out=/tmp/rt758_dev/showgen"""
import importlib
import os
import time

import numpy as np


def run(bench, job):
    import benchkit
    import dev_run
    import grasp
    import ik
    import kin
    import robot as RB
    import sam_client
    import shape as shape_mod
    import stereo_client  # noqa: F401
    for m in (benchkit, grasp, ik):
        importlib.reload(m)
    import part_net
    importlib.reload(part_net)
    from isaacsim.core.prims import RigidPrim
    from layout import TABLE  # noqa: F401
    from numpy.linalg import inv
    from scipy.spatial.transform import Rotation as R

    n_want = int(job.get("n", 600))
    out_dir = job.get("out", "/tmp/rt758_dev/showgen")
    os.makedirs(out_dir, exist_ok=True)
    rng = np.random.default_rng(int(job.get("seed", 0)))
    dev_run.reset(bench, int(job.get("seed", 1)), test=True)
    kit = benchkit.Kit(bench, [])
    names = list(bench.names)
    H0 = np.array([0.42, 0.0, 1.05])
    K0 = np.array([[400.0, 0, 320], [0, 400.0, 240], [0, 0, 1]])
    prims = {sh: RigidPrim(f"/World/Parts/{sh}_peg") for sh in shape_mod.SHAPES}
    for v in prims.values():
        v.initialize()
    away = {sh: np.array([2.0 + 0.3 * k, 2.0, 0.1]) for k, sh in enumerate(shape_mod.SHAPES)}
    saved, tried, t0 = 0, 0, time.time()
    while saved < n_want and tried < n_want * 4:
        tried += 1
        sh = str(rng.choice(shape_mod.SHAPES))
        side = str(rng.choice(["left", "right"]))
        sy = 1.0 if side == "left" else -1.0
        pin_along = True                                               # the pin-down peg's back grasp (the pin along the tool): the view the peg phase uses
        pair = str(rng.choice(["x", "y"]))
        off = rng.uniform(-0.015, 0.015)
        # the peg in the hand frame (x: closing, z: -tool, the pads at (0, 0, -PAD)): pin along the tool (back grasp, pads at the plate's middle) or against it
        # (top grasp, pads 28 mm up from the plate's back); the hand closes on the peg's x (72) or y (54) pair; either way round; shifted along the faces
        z_ph = np.array([0, 0, -1.0]) if pin_along else np.array([0, 0, 1.0])
        if pair == "x":
            x_ph = np.array([1.0, 0, 0])
            y_ph = np.cross(z_ph, x_ph)
        else:
            y_ph = np.array([1.0, 0, 0])
            x_ph = np.cross(y_ph, z_ph)
        Rph = np.column_stack([x_ph, y_ph, z_ph])
        if rng.random() < 0.5:
            Rph = Rph @ np.diag([-1.0, -1.0, 1.0])                     # turned 180 about the pin
        pad_zp = grasp.DEEP["peg"] if pin_along else 0.028
        Tp_h = np.eye(4)
        Tp_h[:3, :3] = Rph
        Tp_h[:3, 3] = np.array([0, off, -RB.PAD]) - Rph[:, 2] * pad_zp
        # the hand at the handover spot, tool level towards the other hand, jittered
        H = H0 + rng.uniform([-0.03, -0.03, -0.03], [0.03, 0.03, 0.03])
        tool = np.array([-rng.uniform(0.0, 0.6), -sy, rng.uniform(0.0, 1.4)])   # level towards the other hand .. tipped up and back towards the camera
        tool /= np.linalg.norm(tool)
        tool = R.from_euler("zy", [rng.uniform(-0.12, 0.12), rng.uniform(-0.12, 0.12)]).apply(tool)
        clos = [np.array([1.0, 0, 0]), np.array([0, 0, 1.0]), np.array([-1.0, 0, 0]), np.array([0, 0, -1.0])][int(rng.integers(4))]
        clos = clos - (clos @ tool) * tool
        if np.linalg.norm(clos) < 0.3:
            continue
        clos /= np.linalg.norm(clos)
        clos = R.from_rotvec(tool * rng.uniform(-0.4, 0.4)).apply(clos)
        E = grasp._ee(clos, tool, H, 0.0)
        torso = {k: RB.WORK[k] for k in ("torso_1", "torso_2", "torso_3")}
        sol = ik.solve(side, E, {**RB.WORK, **torso}, iters=150)
        if sol is None:
            continue
        q = {**RB.WORK, **torso, **sol, **kit.closed(side, grasp.WIDTH["peg"][pair]), **kit.opened("left" if side == "right" else "right")}
        T_peg = ik.ee_pose(side, q) @ Tp_h
        h_ = {"head_0": 0.0, "head_1": RB.SCAN["head_1"]}
        aim = T_peg[:3, 3] + rng.uniform(-0.04, 0.04, 3)
        for _ in range(2):
            for j_, c_, rng_ in (("head_0", 0, np.arange(-0.6, 0.61, 0.01)), ("head_1", 1, np.arange(-0.3, 1.31, 0.01))):
                h_[j_] = float(min(rng_, key=lambda v_: np.nan_to_num(abs(kin.project(K0, kin.camera_pose("head", {**q, **h_, j_: v_}), [aim])[0][c_] - K0[c_, 2]), nan=1e9)))
        q.update(h_)
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        for s2, v in prims.items():
            if s2 == sh:
                v.set_world_poses(np.array([T_peg[:3, 3]], np.float32), np.array([R.from_matrix(T_peg[:3, :3]).as_quat()[[3, 0, 1, 2]]], np.float32))
            else:
                v.set_world_poses(np.array([away[s2]], np.float32))
            v.set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(2)                                               # a physics step: the render shows this sample's poses, not the last one's
        for s2, v in prims.items():                                    # (and put the peg back exactly where the hand holds it)
            if s2 == sh:
                v.set_world_poses(np.array([T_peg[:3, 3]], np.float32), np.array([R.from_matrix(T_peg[:3, :3]).as_quat()[[3, 0, 1, 2]]], np.float32))
                v.set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(1)
        for _ in range(6):
            bench.world.render()
        cam = bench.cameras["head"]
        rgb = np.ascontiguousarray(cam.get_rgba()[:, :, :3])
        small = rgb.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)
        K = np.asarray(cam.get_intrinsics_matrix(), float)
        T_cam = kin.camera_pose("head", q)
        c = inv(T_cam) @ np.r_[T_peg[:3, 3] + T_peg[:3, 2] * 0.0255, 1.0]
        uv = np.array([K[0, 0] * c[0] / c[2] + K[0, 2], K[1, 1] * c[1] / c[2] + K[1, 2]]) / 2
        inst = sam_client.parts(small)
        m_peg = part_net.peg_mask([d0["mask"] for d0 in inst], K, T_cam, T_peg, 0.5)   # SAM's pieces of the peg joined (plate + pins)
        if m_peg is None:
            continue
        d = {"mask": m_peg, "kind": "peg"}
        lab = None                                                     # the label from the truth: the peg whose real (simulator) pose projects into this mask
        for s2, v in prims.items():
            P_, Q_ = v.get_world_poses()
            Tg = np.eye(4)
            Tg[:3, :3] = R.from_quat(np.asarray(Q_[0], float)[[1, 2, 3, 0]]).as_matrix()
            Tg[:3, 3] = P_[0]
            cg = inv(T_cam) @ np.r_[Tg[:3, 3] + Tg[:3, 2] * 0.0255, 1.0]
            if cg[2] <= 0.05:
                continue
            ug = np.array([K[0, 0] * cg[0] / cg[2] + K[0, 2], K[1, 1] * cg[1] / cg[2] + K[1, 2]]) / 2
            if 0 <= ug[0] < 640 and 0 <= ug[1] < 480 and d["mask"][int(ug[1]), int(ug[0])]:
                lab = s2
        if lab != sh:                                                  # not the peg that was put there (a stale render): not saved
            continue
        crop = part_net.crop(small, d["mask"])
        axis = inv(T_cam)[:3, :3] @ T_peg[:3, 2]
        xaxis = inv(T_cam)[:3, :3] @ T_peg[:3, 0]                      # the key / flat side (peg +x) in the camera frame: the held net learns it
        np.savez_compressed(os.path.join(out_dir, f"show_{saved:05d}.npz"), crop=crop, cls=part_net.CLASSES.index(f"{sh}_peg"), axis=axis.astype(np.float32), xaxis=xaxis.astype(np.float32),
                            kind=str(d["kind"]), pin_along=pin_along, side=side)
        saved += 1
        if saved % 50 == 0:
            print(f"{saved} saved / {tried} tried, {time.time() - t0:.0f} s", flush=True)
    return f"showgen: {saved} crops saved to {out_dir} ({tried} tried, {time.time() - t0:.0f} s)"
