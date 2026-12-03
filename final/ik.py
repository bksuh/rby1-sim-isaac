"""Inverse kinematics of one arm by damped least squares on the nominal chain (kin.py), joint limits from the URDF, other joints (torso, head) held at the values given."""
import numpy as np

import kin
import rig


def _limits():
    out = {}
    for j in rig.ROBOT.findall("joint"):
        lim = j.find("limit")
        if lim is not None and j.get("type") == "revolute":
            out[j.get("name")] = (float(lim.get("lower")), float(lim.get("upper")))
    return out


LIMITS = _limits()
ARM = {s: [f"{s}_arm_{i}" for i in range(7)] for s in ("left", "right")}
EE = {"left": kin.Chain("ee_left"), "right": kin.Chain("ee_right")}


def rotvec(R):
    c = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    a = np.arccos(c)
    if a < 1e-9:
        return np.zeros(3)
    v = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    return v / (2 * np.sin(a)) * a if a < np.pi - 1e-3 else v / max(np.linalg.norm(v), 1e-9) * a


def ee_pose(side, q):
    return EE[side].pose(q)


def solve(side, T, q, margin=0.05, iters=120, w_rot=1.0, tol=(5e-4, np.radians(0.3)), free_yaw=False):
    """Arm joint values {name: rad} (physical) that bring the ee frame to the 4x4 pose T, starting from the full joint dict q; None if it does not converge within the tolerances.
    `w_rot` weights the orientation error (0: position only). free_yaw: only the ee z axis must match T's (tool vertical for a top-down move); the turn about it is
    the arm's choice (5 constraints, one spare degree of freedom)."""
    names = ARM[side]
    lo = np.array([LIMITS[n][0] for n in names]) + margin
    hi = np.array([LIMITS[n][1] for n in names]) - margin
    x = np.clip([q.get(n, 0.0) for n in names], lo, hi)
    full = dict(q)
    for it in range(iters):
        full.update(zip(names, x))
        P = EE[side].pose(full)
        e = np.r_[T[:3, 3] - P[:3, 3], w_rot * (np.cross(T[:3, 2], P[:3, 2]) if free_yaw else rotvec(T[:3, :3] @ P[:3, :3].T))]
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1] * max(w_rot, 1e-9) + (1e9 if w_rot == 0 else 0):
            return dict(zip(names, x))
        if it == 40 and np.linalg.norm(e[:3]) > 0.03:                 # still 3 cm off after 40 steps: out of reach (saves the other 80 on hopeless targets)
            return None
        J = np.zeros((6, 7))
        for i, n in enumerate(names):
            d = dict(full)
            d[n] = full[n] + 1e-5
            Pd = EE[side].pose(d)
            J[:3, i] = (Pd[:3, 3] - P[:3, 3]) / 1e-5
            J[3:, i] = w_rot * (np.cross(Pd[:3, 2] - P[:3, 2], T[:3, 2]) if free_yaw else rotvec(Pd[:3, :3] @ P[:3, :3].T)) / 1e-5
        dx = J.T @ np.linalg.solve(J @ J.T + 0.005 * np.eye(6), e)
        x = np.clip(x + np.clip(dx, -0.25, 0.25), lo, hi)
    return None
