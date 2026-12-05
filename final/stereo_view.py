"""Bench script: the robot set to the scan pose, the head stereo pair rendered, FoundationStereo depth (stereo_client) against Isaac's ground-truth depth, both saved with
the camera pose for RViz (rviz/pub_cloud.py) and for the 6D fit.
  python3 final/dev_job.py final/stereo_view.py --bench --arg seed=1 --arg out=/tmp/rt758_dev/stereo_view.npz"""
import time

import numpy as np


def run(bench, job):
    import dev_run
    import robot as RB
    import stereo_client
    from rig import STEREO
    stereo_client.start()                                                # loads while the scene settles
    seed = int(job.get("seed", 1))
    dev_run.reset(bench, seed, test=True)
    left, right, gt, K, T_cam = capture(bench, RB.SCAN)
    t0 = time.time()
    depth = stereo_client.depth(left, right, K, STEREO["head"]).astype(np.float32)
    dt = time.time() - t0
    out = job.get("out", "/tmp/rt758_dev/stereo_view.npz")
    np.savez_compressed(out, left=left, right=right, depth=depth, gt=gt, K=K, T_cam=T_cam)
    ok = np.isfinite(depth) & np.isfinite(gt) & (gt < 3)
    err = np.abs(depth[ok] - gt[ok]) * 1000
    near = ok & (gt < 1.0)                                               # the table and the parts, not the floor beyond
    e2 = np.abs(depth[near] - gt[near]) * 1000
    return (f"{left.shape[1]}x{left.shape[0]}, depth in {dt:.1f} s (first call includes the model load); fx {K[0, 0]:.1f}\n"
            f"|stereo - truth| all valid: median {np.median(err):.2f} mm, 90% {np.percentile(err, 90):.2f} mm\n"
            f"within 1 m (table + parts): median {np.median(e2):.2f} mm, 90% {np.percentile(e2, 90):.2f} mm, 99% {np.percentile(e2, 99):.1f} mm  -> {out}")


def capture(bench, q_set=None, cam="head"):
    """The head pair rendered, the robot first set (not driven) to q_set if given (None: as it stands): (left, right, ground-truth depth, K, T_cam of the left eye)."""
    import kin
    names = list(bench.names)
    if q_set is not None:
        full = np.array([q_set.get(n, bench.home[k]) for k, n in enumerate(names)], np.float32)[None]
        bench.arm.set_joint_positions(full)
        bench.arm.set_joint_position_targets(full)
        bench.arm.set_joint_velocities(np.zeros_like(full))
    cams = [bench.cameras[k] for k in (cam, cam + "_r")]
    for c in cams:
        c.add_distance_to_image_plane_to_frame()
    bench.advance(30)
    for _ in range(8):
        bench.world.render()
    q = dict(zip(names, [float(v) for v in bench.arm.get_joint_positions()[0]]))
    h, w = cams[0].get_rgba().shape[:2]
    for _ in range(30):                                                  # the depth annotator fills a few frames after it is attached and lags the colour
        if np.asarray(cams[0].get_depth()).shape == (h, w):
            break
        bench.world.render()
    else:
        raise RuntimeError("no ground-truth depth frame")
    for _ in range(6):                                                   # still scene: let the depth catch up with the colour, then read both
        bench.world.render()
    left, right = (np.ascontiguousarray(c.get_rgba()[:, :, :3]) for c in cams)
    gt = np.asarray(cams[0].get_depth(), np.float32)                     # read off the annotator now (get_current_frame() held a stale frame)
    K = np.asarray(cams[0].get_intrinsics_matrix(), float)
    import calibration_mv
    T_cam, _ = calibration_mv.observed_camera(cam, left, K, q)
    return left, right, gt, K, T_cam
