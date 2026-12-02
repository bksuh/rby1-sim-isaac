"""Bench script: how right is the head-camera scan's 6D pose (scan.scan: SAM 3 instances + part_net axis + CAD silhouette fit)? All ten parts as each seed lays them,
the robot set at the scan posture; every part found is matched to the nearest true part of its kind and scored: rest (up / down / side), mating axis direction, and
for round / keyed the turn about the axis (keyed: the key side). Ground truth for scoring only.
  python3 final/dev_job.py final/scaneval.py --bench --arg count=10"""
import importlib

import numpy as np


def run(bench, job):
    import dev_run
    import kin
    import robot as RB
    import sam_client
    import scan
    importlib.reload(scan)
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    from scipy.spatial.transform import Rotation
    names = list(bench.names)
    tally, lines = {}, []

    def rest(T):
        return "up" if T[2, 2] > 0.8 else "down" if T[2, 2] < -0.8 else "side"

    for seed in range(int(job.get("start", 1)), int(job.get("start", 1)) + int(job.get("count", 10))):
        dev_run.reset(bench, seed, test=True)
        q = dict(RB.SCAN)
        full = np.array([q.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.advance(30)
        for _ in range(8):
            bench.world.render()
        qt = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
        rgb = np.ascontiguousarray(bench.cameras["head"].get_rgba()[:, :, :3])
        K = bench.cameras["head"].get_intrinsics_matrix()
        found = scan.scan(rgb, K, kin.camera_pose("head", qt), instances=sam_client.parts(rgb))
        truth = {}
        for n in PARTS:
            v = RigidPrim("/World/Parts/" + n)
            v.initialize()
            (p,), (qw,) = v.get_world_poses()
            T = np.eye(4)
            T[:3, :3] = Rotation.from_quat(np.asarray(qw)[[1, 2, 3, 0]]).as_matrix()
            T[:3, 3] = p
            truth[n] = T
        for d in found:
            cands = [n for n in truth if n.endswith(d["kind"])]
            n = min(cands, key=lambda m: np.linalg.norm(truth[m][:2, 3] - d["T"][:2, 3]))
            Tt, Te = truth[n], d["T"]
            if np.linalg.norm(Tt[:2, 3] - Te[:2, 3]) > 0.05:
                continue
            shape = n.rsplit("_", 1)[0]
            r = rest(Tt)
            key = f"{d['kind']} {r}"
            t = tally.setdefault(key, [0, 0, 0, 0])                  # n, rest right, axis right, turn right (round/keyed)
            t[0] += 1
            t[1] += rest(Te) == r
            ax = Te[:3, 2] @ Tt[:3, 2] > 0.9
            t[2] += ax
            if shape == "keyed":
                k2 = tally.setdefault(f"keyed {d['kind']} {r} (turn)", [0, 0, 0, 0])
                k2[0] += 1
                k2[3] += ax and Te[:3, 0] @ Tt[:3, 0] > 0.5
            if not ax:
                lines.append(f"seed {seed:2d} {n:14s} {r:4s}: axis WRONG (est z {np.round(Te[:3, 2], 2)}, true {np.round(Tt[:3, 2], 2)}, face {d['face']})")
    sam_client.close()                                              # the SAM server serves one client: do not keep the policy waiting
    out = [f"{k}: {n} parts, rest right {a}, axis direction right {b}, axis + turn right (round/keyed only) {c}" for k, (n, a, b, c) in sorted(tally.items())]
    return "\n".join(lines + out)
