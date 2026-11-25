"""Bench script (dev_server job): what the wrist cameras see with the current camera brackets. The robot is set (not driven) into (1) the insertion pre-pose with a peg in
the right hand and a socket in the left, 2 cm apart, fingers closed on them; (2) a pre-grasp 8 cm above a face-down peg. Saves <out>/camview_<tag>.png.
  python3 final/dev_job.py final/camview.py --bench --arg tag=A"""
import json
from pathlib import Path

import numpy as np


CANDIDATES = {          # name: (position in the wrist link frame [m], tilt in towards the tool axis [deg]); None = the course's original bracket
    "O": None,
    "A": ((0.020, 0.067, -0.048), 20),
    "B": ((0.0, 0.045, -0.085), 20),
    "C": ((0.0, 0.045, -0.085), 10),
    "D": ((0.0, 0.060, -0.110), 25),
    "E": ((0.0, 0.090, -0.070), 30),
}


def bracket(side, cand):
    """3x3 optical axes (x right, y down, z forward) and position in the wrist link frame."""
    import kin
    import rig
    if cand is None:
        home = rig.forward(rig.HOME)
        link = rig.FRAMES[side]
        sign = 1 if side == "left" else -1
        pos = np.array([.020, -sign * .067, -.048])
        aim = np.array([.445, sign * .155, .78])
        z = aim - (home[link] @ np.r_[pos, 1])[:3]
        z /= np.linalg.norm(z)
        x = np.cross(z, [0, 0, 1])
        x /= np.linalg.norm(x)
        return home[link][:3, :3].T @ np.column_stack((x, np.cross(z, x), z)), pos
    (px, py, pz), tilt = cand
    pos = np.array([px, py if side == "right" else -py, pz])
    tool = np.array([0, 0, -1.0])
    inward = -np.array([pos[0], pos[1], 0.0])
    inward /= np.linalg.norm(inward)
    t = np.radians(tilt)
    z = np.cos(t) * tool + np.sin(t) * inward
    x = np.array([1.0, 0, 0]) - z[0] * z
    x /= np.linalg.norm(x)
    return np.column_stack((x, np.cross(z, x), z)), pos


def run(bench, job):
    if job.get("candidates"):
        return run_candidates(bench, job)
    import dev_run
    import grasp
    import ik
    import kin
    import robot as RB
    import cv2
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    from skills import assembly
    out = Path(job.get("out", "/tmp/rt758_dev"))
    tag = job.get("tag", "x")
    names = list(bench.names)
    dev_run.reset(bench, 1)
    views = {n: RigidPrim("/World/Parts/" + n) for n in ("keyed_peg", "keyed_socket", "round_peg")}
    for v in views.values():
        v.initialize()

    def put(name, T):
        quat = Rotation.from_matrix(T[:3, :3]).as_quat()[[3, 0, 1, 2]]
        views[name].set_world_poses(np.array([T[:3, 3]], np.float32), np.array([quat], np.float32))
        views[name].set_velocities(np.zeros((1, 6), np.float32))

    def set_q(q):
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
        bench.advance(2)

    def shot():
        for _ in range(10):
            bench.world.render()
        return {k: np.ascontiguousarray(bench.cameras[k].get_rgba()[:, :, :3]) for k in ("left", "right")}

    q0 = dict(RB.WORK)
    T_s, T_p = assembly(np.array([0.46, 0.0, 1.05]), 0.0, np.radians(90), 0.02)
    Tl = grasp.back_grasp("socket", T_s)[0]
    Tr = grasp.back_grasp("peg", T_p)[0]
    sl = ik.solve("left", Tl, q0) or ik.solve("left", grasp.back_grasp("socket", T_s)[1], q0)
    sr = ik.solve("right", Tr, {**q0, **sl}) or ik.solve("right", grasp.back_grasp("peg", T_p)[1], {**q0, **sl})
    q = {**q0, **sl, **sr}
    for side, kind in (("left", "socket"), ("right", "peg")):
        w = grasp.SPEC[kind]["width"]
        f1, f2 = RB.FINGERS[side]
        q[f1], q[f2] = -w / 2, w / 2
    set_q(q)
    q_true = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
    # the parts exactly where the hands hold them
    for side, kind, name in (("left", "socket", "keyed_socket"), ("right", "peg", "keyed_peg")):
        T_ee = kin.CHAINS[side].pose(q_true)
        tool = -T_ee[:3, 2]
        R = np.column_stack([np.cross(T_ee[:3, 0], tool), T_ee[:3, 0], tool])
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R, T_ee[:3, 3] + tool * RB.PAD - tool * grasp.SPEC[kind]["depth"]
        put(name, T)
    ins = shot()
    # pre-grasp above a face-down peg
    import parts_model as PM
    T_peg = PM.pose("peg", "down", 0.45, -0.20, 0.3)
    put("round_peg", T_peg)
    put("keyed_peg", np.eye(4) @ np.diag([1, 1, 1, 1.0]) + np.array([[0, 0, 0, 2.0], [0, 0, 0, 2.0], [0, 0, 0, 0], [0, 0, 0, 0]]))
    Tg = grasp.back_grasp("peg", T_peg, standoff=0.08)[0]
    s_ = ik.solve("right", Tg, q0) or ik.solve("right", grasp.back_grasp("peg", T_peg, standoff=0.08)[1], q0)
    q2 = {**q0, **s_}
    w = 0.09
    q2["gripper_finger_r1"], q2["gripper_finger_r2"] = -w / 2, w / 2
    set_q(q2)
    pre = shot()
    img = np.vstack([np.hstack([ins["left"], ins["right"]]), np.hstack([pre["right"], np.full_like(pre["right"], 255)])])
    for txt, xy in ((f"{tag}: insertion pre-pose, left wrist", (8, 22)), ("right wrist", (648, 22)), ("pre-grasp, right wrist", (8, 502))):
        cv2.putText(img, txt, xy, cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 0, 0), 2, cv2.LINE_AA)
    cv2.imwrite(str(out / f"camview_{tag}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return f"saved {out / f'camview_{tag}.png'}"


def run_candidates(bench, job):
    """Every bracket candidate in turn: the camera prims moved in place (no scene rebuild), the same two scenes shot; one picture per candidate and a sheet of all."""
    import cv2
    import omni.usd
    from pxr import Gf, UsdGeom
    from scipy.spatial.transform import Rotation
    from scene import CAMERAS
    stage = omni.usd.get_context().get_stage()
    out = Path(job.get("out", "/tmp/rt758_dev"))
    sheets = []
    cands = CANDIDATES
    if job.get("pos"):                                       # one custom bracket from the slider tool: pos=x,y,z (m, right-hand side), tilt=deg
        cands = {"custom": (tuple(float(v) for v in job["pos"].split(",")), float(job.get("tilt", 20)))}
    for name, cand in cands.items():
        for side in ("left", "right"):
            R, pos = bracket(side, cand)
            prim = stage.GetPrimAtPath(CAMERAS[side])
            xf = UsdGeom.Xformable(prim)
            ops = {op.GetOpName(): op for op in xf.GetOrderedXformOps()}
            x, y, z, w = Rotation.from_matrix(R @ np.diag([1, -1, -1])).as_quat()
            ops["xformOp:translate"].Set(Gf.Vec3d(*[float(v) for v in pos]))
            ops["xformOp:orient"].Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
        job2 = dict(job, tag=name, candidates="")
        run(bench, job2)
        img = cv2.imread(str(out / f"camview_{name}.png"))
        sheets.append(cv2.resize(img, (img.shape[1] // 2, img.shape[0] // 2)))
    # back to the brackets the scene was built with (rig.MOUNTS), so later runs see what the kinematics assume
    import kin
    for side in ("left", "right"):
        M = kin.MOUNTS[side]
        prim = stage.GetPrimAtPath(CAMERAS[side])
        ops = {op.GetOpName(): op for op in UsdGeom.Xformable(prim).GetOrderedXformOps()}
        x, y, z, w = Rotation.from_matrix(M[:3, :3] @ np.diag([1, -1, -1])).as_quat()
        ops["xformOp:translate"].Set(Gf.Vec3d(*[float(v) for v in M[:3, 3]]))
        ops["xformOp:orient"].Set(Gf.Quatf(float(w), Gf.Vec3f(float(x), float(y), float(z))))
    if len(sheets) == 1:
        return f"saved {out / ('camview_' + list(cands)[0] + '.png')}"
    sheet = np.vstack([np.hstack(sheets[i:i + 3]) for i in range(0, len(sheets), 3)])
    cv2.imwrite(str(out / "camview_all.png"), sheet)
    return f"saved {len(sheets)} candidates -> {out / 'camview_all.png'}"
