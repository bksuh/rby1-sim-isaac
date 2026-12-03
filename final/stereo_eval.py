"""Bench script: how right is the stereo 6D (FoundationStereo head depth + stereo6d CAD ICP, seeded by the head scan) on the real layouts? All ten parts as each seed
lays them, robot set at the scan posture. Every scanned part is matched to the nearest true part of its kind; scored: position, mating axis, full turn (keyed) or
turn up to the box's 180 deg (round), the shape when the CAD is chosen by the fit, and whether a wrong answer was flagged unsure. Ground truth for scoring only.
  python3 final/dev_job.py final/stereo_eval.py --bench --arg count=5"""
import importlib
import time

import numpy as np


def run(bench, job):
    importlib.invalidate_caches()                     # modules written after the server started
    import cv2
    import dev_run
    import robot as RB
    import sam_client
    import scan
    import stereo6d
    import stereo_client
    import stereo_view
    for m in (scan, stereo6d, stereo_view):
        importlib.reload(m)
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    from rig import STEREO
    from scipy.spatial.transform import Rotation
    stereo_client.start()
    lines, rows = [], []

    def ang(Ra, Rb):
        return np.degrees(np.arccos(np.clip((np.trace(Ra.T @ Rb) - 1) / 2, -1, 1)))

    def rest(T):
        return "up" if T[2, 2] > 0.8 else "down" if T[2, 2] < -0.8 else "side"

    try:
        for seed in range(int(job.get("start", 1)), int(job.get("start", 1)) + int(job.get("count", 5))):
            dev_run.reset(bench, seed, test=True)
            left, right, gt, K, T_cam = stereo_view.capture(bench, RB.SCAN)
            depth = stereo_client.depth(left, right, K, STEREO["head"])
            small = left.reshape(480, 2, 640, 2, 3).mean(axis=(1, 3)).astype(np.uint8)       # as robot.Robot.obs gives "head"
            Ks = K.copy()
            Ks[:2] /= 2
            Ks[:2, 2] = (K[:2, 2] + 0.5) / 2 - 0.5
            inst = sam_client.parts(small)
            found = scan.scan(small, Ks, T_cam, instances=inst)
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
                n = min((m for m in truth if m.endswith(d["kind"])), key=lambda m: np.linalg.norm(truth[m][:2, 3] - d["T"][:2, 3]))
                Tt = truth[n]
                if np.linalg.norm(Tt[:2, 3] - d["T"][:2, 3]) > 0.05:
                    continue
                shape_t, kind = n.rsplit("_", 1)
                if shape_t not in ("round", "keyed"):
                    continue
                sil = scan._full_silhouette(kind, d["T"], Ks, T_cam, small.shape[:2])
                same = [i for i in inst if i["kind"] == kind]
                if not same:
                    continue
                m = max(same, key=lambda i: (i["mask"] & sil).sum())["mask"]
                m = cv2.resize(m.astype(np.uint8), (1280, 960), interpolation=cv2.INTER_NEAREST)
                m = cv2.erode(m, np.ones((5, 5), np.uint8)) > 0                # depth edges are the noisy part
                t0 = time.time()
                Tf, lab, costs, sure = stereo6d.fit(depth, K, T_cam, m, shape_t, kind, d["T"])
                s_any, Ta, lab_a, sure_a, _ = stereo6d.fit_any(depth, K, T_cam, m, kind, d["T"])
                dt = time.time() - t0
                for tag, T_, sh, sr in (("given shape", Tf, shape_t, sure), ("shape by fit", Ta, s_any, sure_a)):
                    dp = np.linalg.norm(T_[:3, 3] - Tt[:3, 3]) * 1000
                    da = ang(T_[:3, :3], Tt[:3, :3])
                    if shape_t == "round":
                        da = min(da, ang(T_[:3, :3] @ np.diag([-1.0, -1, 1]), Tt[:3, :3]))
                    ok = dp < 3 and da < 3 and sh == shape_t
                    rows.append((tag, f"{kind} {rest(Tt)}", shape_t, ok, sr, dp, da))
                    lines.append(f"seed {seed:2d} {n:13s} {rest(Tt):4s} {tag:12s} {'OK ' if ok else 'n/s' if not sr else 'BAD'} {dp:6.2f} mm {da:6.2f} deg "
                                 f"shape {sh:6s} {lab:20s} scan was off {np.linalg.norm(d['T'][:3, 3] - Tt[:3, 3]) * 1000:5.1f} mm / {ang(d['T'][:3, :3], Tt[:3, :3]):5.1f} deg  ({dt:.1f} s)")
    finally:
        sam_client.close()
    summary = []
    for tag in ("given shape", "shape by fit"):
        r = [x for x in rows if x[0] == tag]
        if not r:
            continue
        ok = sum(x[3] for x in r)
        sure_bad = sum(x[4] and not x[3] for x in r)
        unsure = sum(not x[4] for x in r)
        good = [x for x in r if x[3]]
        summary.append(f"{tag}: right {ok}/{len(r)}, sure-but-wrong {sure_bad}, unsure {unsure}; when right: position median {np.median([x[5] for x in good]):.2f} mm, "
                       f"max {max(x[5] for x in good):.2f} mm, angle median {np.median([x[6] for x in good]):.2f} deg" if good else f"{tag}: none right of {len(r)}")
        for g in sorted({x[1] for x in r}):
            rg = [x for x in r if x[1] == g]
            summary.append(f"   {g:12s} right {sum(x[3] for x in rg)}/{len(rg)}, sure-but-wrong {sum(x[4] and not x[3] for x in rg)}")
    return "\n".join(lines + summary)
