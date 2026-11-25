"""Bench script: close-up pictures of a set lying in the bin as the last run left it, and the same set with the peg pushed in to seated (60 mm), side by side.
  python3 final/dev_job.py final/closeup.py --bench --arg shape=dual"""
from pathlib import Path

import numpy as np


def run(bench, job):
    import cv2
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    shape = job.get("shape", "dual")
    out = Path(job.get("out", "/tmp/rt758_dev"))
    views = {k: RigidPrim(f"/World/Parts/{shape}_{k}") for k in ("peg", "socket")}
    for v in views.values():
        v.initialize()
    P = {k: v.get_world_poses() for k, v in views.items()}
    pos = {k: P[k][0][0].astype(float) for k in P}
    rot = {k: Rotation.from_quat(P[k][1][0][[1, 2, 3, 0]]) for k in P}
    centre = (pos["peg"] + pos["socket"]) / 2
    # the head camera (a free camera prim kept rendering a default view), tilted at the set, picture cropped around it and enlarged
    import kin
    names = list(bench.names)
    q = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
    K = np.array([[396.9, 0, 320], [0, 396.9, 240], [0, 0, 1]])
    best = min(np.arange(-0.4, 1.0, 0.02), key=lambda h: abs(kin.project(K, kin.camera_pose("head", {**q, "head_0": 0.0, "head_1": h}), centre[None])[0][1] - 240))
    q.update(head_0=0.0, head_1=float(best))
    full = np.array([q[n] for n in names], np.float32)[None]
    bench.arm.set_joint_positions(full)
    bench.arm.set_joint_position_targets(full)
    bench.advance(30)
    uv = kin.project(K, kin.camera_pose("head", q), centre[None])[0]
    eye = None

    def shot(label):
        for _ in range(20):
            bench.world.render()
        img = np.ascontiguousarray(bench.cameras["head"].get_rgba()[:, :, :3])
        u, v = int(np.clip(uv[0], 100, 540)), int(np.clip(uv[1], 75, 405))
        img = cv2.resize(img[v - 75:v + 75, u - 100:u + 100], (800, 600), interpolation=cv2.INTER_CUBIC)
        d = np.linalg.norm(views["peg"].get_world_poses()[0][0] - views["socket"].get_world_poses()[0][0]) * 1000
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)
        cv2.putText(img, f"{label}: origins {d:.0f} mm apart (60 = seated)", (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (0, 0, 255), 2, cv2.LINE_AA)
        return img

    a = shot("as the run left it")
    # the peg pushed along its own axis until the origins are 60 mm apart (seated), nothing else moved
    z = rot["peg"].apply([0, 0, 1.0])
    d_now = np.linalg.norm(pos["peg"] - pos["socket"])
    new = pos["peg"] + z * (d_now - 0.060) * np.sign(np.dot(z, pos["socket"] - pos["peg"]))
    views["peg"].disable_gravities()
    views["socket"].disable_gravities()
    views["peg"].set_world_poses(np.array([new], np.float32), P["peg"][1])
    views["peg"].set_velocities(np.zeros((1, 6), np.float32))
    views["socket"].set_velocities(np.zeros((1, 6), np.float32))
    b = shot("pushed in to seated")
    views["peg"].enable_gravities()
    views["socket"].enable_gravities()
    cv2.imwrite(str(out / "gap_closeup.png"), np.hstack([a, b]))
    return f"saved {out / 'gap_closeup.png'} (gap {d_now * 1000 - 60:.0f} mm) centre {centre.round(3)}"


def _look(eye, target):
    """World rotation of a USD camera at eye looking at target (USD camera: -z forward, y up)."""
    f = target - eye
    f /= np.linalg.norm(f)
    right = np.cross(f, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, f)
    return np.column_stack([right, up, -f])
