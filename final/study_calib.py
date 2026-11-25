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


Z_LOW = 0.89        # fingertips and elbow at least this high: parts on the table stand up to 0.864 m (the poses near the table pushed blocks off it)
_NAMES = [c for _, _, _, c, _, _ in kin.rig.JOINTS]
ELBOW = {s: kin.Chain(next(n for n in _NAMES if f"{s}_arm_3" in n)) for s in ("left", "right")}


def high_enough(side, q):
    T = ik.ee_pose(side, q)
    tip = T[:3, 3] - T[:3, 2] * (RB.PAD + 0.025)                   # fingertips: the tool is -z of the ee
    return tip[2] >= Z_LOW and ELBOW[side].pose(q)[2, 3] >= Z_LOW


_LINK = {n: kin.Chain(n) for n in ("link_torso_3", "link_torso_5", "link_head_2")}
for _s in ("left", "right"):
    for _k in (2, 3, 4):
        _LINK[f"{_s}{_k}"] = kin.Chain(next(n for n in _NAMES if n == f"link_{_s}_arm_{_k}"))
R_ARM, R_TRUNK, R_HEAD, MARGIN = 0.055, 0.13, 0.10, 0.02      # capsule radii: the sim has self-collision off, so arms pass through each other and the body


def _arm(side, q):
    """Upper arm, forearm and gripper of one arm as segments (shoulder, elbow, wrist, ee, fingertips)."""
    T = ik.ee_pose(side, q)
    pts = [_LINK[f"{side}{k}"].pose(q)[:3, 3] for k in (2, 3, 4)] + [T[:3, 3], T[:3, 3] - T[:3, 2] * (RB.PAD + 0.025)]
    return list(zip(pts, pts[1:]))


def _dist(a, b):
    """Closest distance of two segments (sampled; ponytail: 11 samples each, ~5 mm resolution on these lengths)."""
    t = np.linspace(0, 1, 11)[:, None]
    pa, pb = a[0] + t * (a[1] - a[0]), b[0] + t * (b[1] - b[0])
    return np.linalg.norm(pa[:, None] - pb[None], axis=2).min()


def clear(q, sides=("left", "right")):
    """No arm touches the other arm, the trunk or the head (the shoulder-elbow link is skipped against the trunk: it starts on it)."""
    trunk = (_LINK["link_torso_3"].pose(q)[:3, 3], _LINK["link_torso_5"].pose(q)[:3, 3])
    head = _LINK["link_head_2"].pose(q)[:3, 3]
    arms = {s: _arm(s, q) for s in sides}
    for s, segs in arms.items():
        for seg in segs[1:]:
            if _dist(seg, trunk) < R_ARM + R_TRUNK + MARGIN or _dist(seg, (head, head)) < R_ARM + R_HEAD + MARGIN:
                return False
    if len(arms) == 2:
        return all(_dist(a, b) >= 2 * R_ARM + MARGIN for a in arms["left"] for b in arms["right"])
    return True


def candidates(side, q_base, rng):
    """IK solutions of the `side` arm whose wrist camera looks at one of its markers."""
    out = []
    for m, d, az, el, roll in itertools.product(MARKERS[side], (0.35, 0.42), np.radians(range(0, 360, 60)), np.radians((15, 30)), np.radians((0, 90, 180, 270))):
        tgt = np.array(kin.rig.MARKS[m])
        eye = tgt + d * np.array([np.sin(el) * np.cos(az), np.sin(el) * np.sin(az), np.cos(el)])
        T_ee = look_at(eye, tgt, roll) @ np.linalg.inv(kin.MOUNTS[side])
        sol = ik.solve(side, T_ee, q_base)
        if sol is not None and visible(side, {**q_base, **sol}) >= 1 and high_enough(side, {**q_base, **sol}) and clear({**q_base, **sol}, (side,)):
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
    lefts = list(arms["left"])
    for k in range(len(arms["right"])):
        # a left pose that keeps clear of this right pose (the arms passed through each other when paired blindly)
        j = next((j for j, l in enumerate(lefts) if clear({**base, **arms["right"][k], **l})), None)
        if j is None:
            continue
        q = {**base, **arms["right"][k], **lefts.pop(j)}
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
        if views["left"] and views["right"] and clear(q):
            poses.append({n: float(q[n]) for n in kin.ROTARY})
        print(f"pose {k}: markers seen {views}")
    # a short path: nearest neighbour from the working posture, only through moves that keep both hands high all the way (joint interpolation, 10 samples)
    def move_ok(a, b):
        for t in np.linspace(0, 1, 11):
            qm = {n: a.get(n, 0) + t * (b.get(n, 0) - a.get(n, 0)) for n in kin.ROTARY}
            if not (high_enough("left", qm) and high_enough("right", qm) and clear(qm)):
                return False
        return True
    order, cur, left = [], base, list(range(len(poses)))
    while left:
        ok_next = [j for j in left if move_ok(cur, poses[j])]
        if not ok_next:
            print(f"{len(left)} poses dropped: no high path to them")
            break
        left_ = left
        left = ok_next
        i = min(left, key=lambda j: sum(abs(poses[j][n] - cur.get(n, 0)) for n in kin.ROTARY))
        left = left_
        order.append(poses[i])
        cur = poses[i]
        left.remove(i)
    json.dump(order, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "calib_poses.json"), "w"), indent=0)
    print(len(order), "poses written")
