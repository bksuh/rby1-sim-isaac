"""Nominal RB-Y1 kinematics for the final project, from the course's rig.py (URDF chain, camera mounts, marker coordinates): forward kinematics of a chain with joint
offsets taken off, camera projection. numpy only (rig.py itself needs scipy)."""
import numpy as np

import rig
from rig import FRAMES, MOUNTS, corners  # noqa: F401

ROTARY = ([f"torso_{i}" for i in range(6)] + [f"right_arm_{i}" for i in range(7)] + [f"left_arm_{i}" for i in range(7)] + ["head_0", "head_1"])
FINGERS = ["gripper_finger_r1", "gripper_finger_r2", "gripper_finger_l1", "gripper_finger_l2"]
_BY_CHILD = {child: (name, typ, parent, fixed, axis) for name, typ, parent, child, fixed, axis in rig.JOINTS}


def rodrigues(axis, angle):
    a = np.asarray(axis, float)
    n = np.linalg.norm(a)
    if n < 1e-12 or abs(angle) < 1e-15:
        return np.eye(3)
    k = a / n
    K = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + np.sin(angle) * K + (1 - np.cos(angle)) * K @ K


class Chain:
    """Joints from the base to `link`: pose(q) = 4x4 of the link in the base frame for joint values q = {name: rad or m}."""

    def __init__(self, link):
        steps, cur = [], link
        while cur in _BY_CHILD:
            name, typ, parent, fixed, axis = _BY_CHILD[cur]
            steps.append((name, typ, fixed, axis))
            cur = parent
        self.steps = steps[::-1]
        self.joints = [s[0] for s in self.steps if s[1] in ("revolute", "prismatic")]

    def pose(self, q):
        T = np.eye(4)
        for name, typ, fixed, axis in self.steps:
            T = T @ fixed
            v = q.get(name, 0.0)
            if typ == "revolute" and v:
                M = np.eye(4)
                M[:3, :3] = rodrigues(axis, v)
                T = T @ M
            elif typ == "prismatic" and v:
                M = np.eye(4)
                M[:3, 3] = np.asarray(axis, float) * v
                T = T @ M
        return T


CHAINS = {key: Chain(link) for key, link in FRAMES.items()}


def camera_pose(key, q):
    """T_base_camera (optical frame: x right, y down, z forward) of the camera 'head' / 'left' / 'right' (or its right eye 'head_r' ...) for the TRUE joint values q."""
    return CHAINS[key.removesuffix("_r")].pose(q) @ MOUNTS[key]       # "<key>_r": the right eye of that stereo pair


def project(K, T_base_cam, points):
    """Pixels (n, 2) of base-frame points; NaN for points behind the camera."""
    Tc = np.linalg.inv(T_base_cam)
    p = (Tc[:3, :3] @ np.asarray(points, float).T + Tc[:3, 3:4])
    z = p[2]
    uv = (K @ p)[:2] / np.where(z > 1e-6, z, np.nan)
    return uv.T
