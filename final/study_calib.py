"""Offline: calibration poses in which every camera sees bench markers. Each wrist camera is aimed at a marker (25-35 cm away, from several directions and turns), the arm solved
by IK; the head pans / tilts over the bench; the torso is varied a little. Per pose both arms move together, so N poses give N views per camera (the random poses around the
working posture gave 18 views from 12 poses: the wrist cameras rarely saw a marker and the arm offsets stayed nearly as wrong as before calibration).
Writes calib_poses.json (a short path through the poses).   /isaac-sim/python.sh final/study_calib.py [N]"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("RT758", "/home/hyoseok/rt758-assembly") + "/sim")
import ik  # noqa: E402
import kin  # noqa: E402
import robot as RB  # noqa: E402

K = {"head": np.array([[396.9, 0, 320], [0, 396.9, 240], [0, 0, 1]]), "left": np.array([[305.3, 0, 320], [0, 305.3, 240], [0, 0, 1]])}
K["right"] = K["left"]
MARKERS = {"right": (0, 1, 2, 6, 7), "left": (3, 4, 5, 6, 7)}


def look_at(eye, target, roll):
    z = target - eye
    z /= np.linalg.norm(z)
    x0 = np.cross(z, [0, 0, 1.0])
    if np.linalg.norm(x0) < 1e-6:
        x0 = np.array([1.0, 0, 0])
    x0 /= np.linalg.norm(x0)
    x = kin.rodrigues(z, roll) @ x0
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = np.column_stack([x, np.cross(z, x), z]), eye
    return T


def visible(key, q, min_markers=1, margin=20):
    T = kin.camera_pose(key, q)
    n = 0
    for m in kin.rig.MARKS:
        uv = kin.project(K[key], T, kin.corners(m))
        if not np.isnan(uv).any() and (uv[:, 0] > margin).all() and (uv[:, 0] < 640 - margin).all() and (uv[:, 1] > margin).all() and (uv[:, 1] < 480 - margin).all():
            n += 1
    return n


def candidates(side, q_base, rng):
    """IK solutions of the `side` arm whose wrist camera looks at one of its markers."""
    out = []
    for m, d, az, el, roll in itertools.product(MARKERS[side], (0.25, 0.32), np.radians(range(0, 360, 60)), np.radians((20, 40)), np.radians((0, 90, 180, 270))):
        tgt = np.array(kin.rig.MARKS[m])
        eye = tgt + d * np.array([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)])
        T_ee = look_at(eye, tgt, roll) @ np.linalg.inv(kin.MOUNTS[side])
        sol = ik.solve(side, T_ee, q_base)
        if sol is not None and visible(side, {**q_base, **sol}) >= 1:
            out.append(sol)
    rng.shuffle(out)
    return out


def farthest(sols, n):
    """n solutions spread out in joint space."""
    if not sols:
        return []
    X = np.array([[s[k] for k in sorted(s)] for s in sols])
    pick = [0]
    d = np.linalg.norm(X - X[0], axis=1)
    while len(pick) < min(n, len(sols)):
        i = int(np.argmax(d))
        pick.append(i)
        d = np.minimum(d, np.linalg.norm(X - X[i], axis=1))
    return [sols[i] for i in pick]


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    rng = np.random.default_rng(3)
    base = dict(RB.WORK)
    arms = {s: farthest(candidates(s, base, rng), N) for s in ("right", "left")}
    print({s: len(v) for s, v in arms.items()}, "spread arm poses")
    poses = []
    for k in range(min(len(arms["right"]), len(arms["left"]))):
        q = {**base, **arms["right"][k], **arms["left"][k]}
        for n in ("torso_0", "torso_4", "torso_5"):
            q[n] = float(rng.uniform(-0.08, 0.08))
        best = None
        for h0, h1 in itertools.product(np.linspace(-0.4, 0.4, 9), np.linspace(0.2, 0.9, 8)):
            qq = {**q, "head_0": float(h0), "head_1": float(h1)}
            v = visible("head", qq, margin=10)
            if best is None or v > best[0] or (v == best[0] and rng.random() < 0.3):
                best = (v, qq)
        q = best[1]
        # the torso turn may have moved the wrist cameras off their markers: re-solve both arms for the same camera aim
        views = {key: visible(key, q) for key in ("head", "left", "right")}
        if views["left"] and views["right"]:
            poses.append({n: float(q[n]) for n in kin.ROTARY})
        print(f"pose {k}: markers seen {views}")
    # a short path: nearest neighbour from the working posture
    order, cur, left = [], base, list(range(len(poses)))
    while left:
        i = min(left, key=lambda j: sum(abs(poses[j][n] - cur.get(n, 0)) for n in kin.ROTARY))
        order.append(poses[i])
        cur = poses[i]
        left.remove(i)
    json.dump(order, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_poses.json"), "w"), indent=0)
    print(len(order), "poses written")
