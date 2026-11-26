"""Bench script: does a seated set survive being dropped upright (socket below, opening up, peg on top) into the bin? The parts are placed seated at a drop height
with a small random tilt, let fall, and the result checked (origins 60 +- 6 mm, axes opposite).  python3 final/dev_job.py final/droptest.py --bench --arg shape=round"""
import numpy as np


def run(bench, job):
    import dev_run
    from isaacsim.core.prims import RigidPrim
    from scipy.spatial.transform import Rotation
    shape = job.get("shape", "round")
    dev_run.reset(bench, 1, only=shape, test=True)
    v = {k: RigidPrim(f"/World/Parts/{shape}_{k}") for k in ("peg", "socket")}
    for x in v.values():
        x.initialize()
    rng = np.random.default_rng(0)
    out = []
    tilt_deg = float(job.get("tilt", 0))
    for h in (0.10, 0.20, 0.27):
        ok = 0
        for trial in range(4):
            tilt = Rotation.from_rotvec(rng.normal(size=3) * np.radians(4)) * Rotation.from_euler("y", tilt_deg, degrees=True)
            R_s = tilt * Rotation.from_euler("z", rng.uniform(0, 360), degrees=True)            # socket z (opening) up
            p_s = np.array([0.70, 0.0, 0.786 + h])
            R_p = R_s * Rotation.from_euler("x", 180, degrees=True)                              # peg z opposite, pin down into the socket
            p_p = p_s + R_s.apply([0, 0, 0.060])                                                  # seated: origins 60 mm apart along the axis
            for k, (p, R) in (("socket", (p_s, R_s)), ("peg", (p_p, R_p))):
                v[k].set_world_poses(np.array([p], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
                v[k].set_velocities(np.zeros((1, 6), np.float32))
            bench.advance(240)                                                                   # 2 s
            (ps,), (qs,) = v["socket"].get_world_poses()
            (pp,), (qp,) = v["peg"].get_world_poses()
            zs = Rotation.from_quat(np.asarray(qs)[[1, 2, 3, 0]]).apply([0, 0, 1])
            zp = Rotation.from_quat(np.asarray(qp)[[1, 2, 3, 0]]).apply([0, 0, 1])
            d = np.linalg.norm(np.asarray(pp) - np.asarray(ps))
            good = abs(d - 0.060) < 0.006 and zs @ zp < -0.97
            ok += good
        out.append(f"tilt {tilt_deg:.0f} deg, drop {h * 100:.0f} cm: {ok}/4 stayed joined")
    return "\n".join(out)
