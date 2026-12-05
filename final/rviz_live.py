"""Writer side of the RViz live view (rviz/live.py polls the file): robot joints, every part's true pose, estimates and the bin slots, written atomically as JSON.
Bench scripts call snapshot(bench, ...) as they go; the GUI is not needed to watch."""
import json
import os

import numpy as np

PATH = os.environ.get("RT758_RVIZ_LIVE", "/tmp/rt758_dev/live.json")
MV_STATUS = None
EST_STATUS = None


def write(**kw):
    """Merge the given keys into the live file."""
    try:
        data = json.load(open(PATH))
    except (OSError, ValueError):
        data = {}
    data.update({k: (v.tolist() if isinstance(v, np.ndarray) else v) for k, v in kw.items()})
    tmp = PATH + ".tmp"
    json.dump(data, open(tmp, "w"), default=lambda o: np.asarray(o).tolist())       # numpy anywhere in the structure
    os.replace(tmp, PATH)


_VIEWS = {}


def truth(names=None):
    """{part name: 4x4 list} of the parts' true poses (Isaac side)."""
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    from scipy.spatial.transform import Rotation
    out = {}
    for n in names or PARTS:
        v = _VIEWS.get(n)
        if v is None:                                                  # made once (re-creating and initialising ten prims per snapshot cost seconds)
            v = _VIEWS[n] = RigidPrim("/World/Parts/" + n)
            v.initialize()
        (p,), (qw,) = v.get_world_poses()
        T = np.eye(4)
        T[:3, :3] = Rotation.from_quat(np.asarray(qw)[[1, 2, 3, 0]]).as_matrix()
        T[:3, 3] = p
        out[n] = T.tolist()
    return out


def snapshot(bench, est=None, note=None, targets=None, labels=None):
    """Joints and true part poses now; est {name: 4x4} (drawn green), targets {label: 4x4} (part outlines where a part should go), note (text over the robot)."""
    import skills
    # RViz's robot and blue/yellow parts both depict physical ground truth.
    # Encoder adapters replace instance methods; call the class method here
    # only for display, so injected encoder offsets cannot deform that overlay.
    physical_get = getattr(type(bench.arm),'get_joint_positions',None)
    visual_q = physical_get(bench.arm) if physical_get is not None else bench.arm.get_joint_positions()
    kw = {"q": dict(zip(bench.names, [float(v) for v in visual_q[0]])), "parts": truth(),
          "slots": {k: [x, y, skills.BIN_FLOOR] for k, (x, y) in skills.SLOTS.items()}}
    if est is not None:
        kw["est"] = {k: np.asarray(v).tolist() for k, v in est.items()}
    if note is not None:
        kw["note"] = note
    if labels is not None:
        kw["labels"] = labels
    if targets is not None:
        kw["targets"] = {k: np.asarray(v).tolist() for k, v in targets.items()}
    if MV_STATUS is not None:
        kw["mv_hud"] = MV_STATUS()
    if EST_STATUS is not None:
        kw.update(EST_STATUS())
    write(**kw)
    # Output-only diagnostics for controlled comparisons. Never consumed by the
    # policy, pose estimator, classifier, or trajectory planner.
    audit = os.environ.get('RT758_POSE_AUDIT')
    if audit:
        import time
        with open(audit, 'a') as f:
            f.write(json.dumps({'wall':time.time(), 'ticks':bench.ticks, **kw},
                default=lambda o:np.asarray(o).tolist())+'\n')


def cloud(depth, rgb, K, T_cam, step=4, zmax=1.5):
    """A stereo look as coloured base-frame points for RViz (/stereo_cloud via rviz/live.py): every `step`-th pixel, float32 (x, y, z, rgb packed)."""
    v, u = np.mgrid[0:depth.shape[0]:step, 0:depth.shape[1]:step]
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0.05) & (z < zmax)
    u, v, z = u[ok], v[ok], z[ok]
    p = np.stack([(u - K[0, 2]) * z / K[0, 0], (v - K[1, 2]) * z / K[1, 1], z], 1) @ T_cam[:3, :3].T + T_cam[:3, 3]
    c = rgb[v, u].astype(np.uint32)
    packed = ((c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]).view(np.float32)
    path = os.path.join(os.path.dirname(PATH), "cloud.npy")
    np.save(path + ".tmp.npy", np.column_stack([p.astype(np.float32), packed]))
    os.replace(path + ".tmp.npy", path)
