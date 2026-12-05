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


# Optional process boundary for Isaac, which cannot load Pinocchio. The native
# planning process never installs this callback, so calls cannot recurse.
REMOTE_SOLVER = None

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


try:                                                                    # Pinocchio (C++ kinematics) on the same URDF when it is installed; the numpy chain otherwise
    import pinocchio as _pin
    _MODEL = _pin.buildModelFromUrdf(str(__import__("pathlib").Path(__file__).resolve().parent / "rviz" / "rby1_abs.urdf"))   # the course URDF with absolute mesh paths (its <mobile> tag trips urdfdom)
    _DATA = _MODEL.createData()
    _FID = {s: _MODEL.getFrameId(f"ee_{s}") for s in ("left", "right")}
    _QI = {n: _MODEL.joints[_MODEL.getJointId(n)].idx_q for n in _MODEL.names[1:] if _MODEL.joints[_MODEL.getJointId(n)].nq == 1}
    _VI = {s: [_MODEL.joints[_MODEL.getJointId(n)].idx_v for n in ARM[s]] for s in ARM}
except Exception:                                                       # noqa: BLE001
    _pin = None


def solve(side, Tt, q, margin=0.05, iters=120, w_rot=1.0, tol=(5e-4, np.radians(0.3)), free_yaw=False):
    """Arm joint values {name: rad} (physical) that bring the ee frame to the 4x4 pose T, starting from the full joint dict q; None if it does not converge within the tolerances.
    `w_rot` weights the orientation error (0: position only). free_yaw: only the ee z axis must match T's (tool vertical for a top-down move); the turn about it is
    the arm's choice (5 constraints, one spare degree of freedom)."""
    if _pin is None and REMOTE_SOLVER is not None:
        return REMOTE_SOLVER(side, Tt, q, margin=margin, iters=iters,
                             w_rot=w_rot, tol=tol, free_yaw=free_yaw)
    names = ARM[side]
    lo = np.array([LIMITS[n][0] for n in names]) + margin
    hi = np.array([LIMITS[n][1] for n in names]) - margin
    x = np.clip([q.get(n, 0.0) for n in names], lo, hi)
    if _pin is not None:
        return _solve_pin(side, Tt, q, x, lo, hi, iters, w_rot, tol, free_yaw)
    steps = EE[side].steps
    k0 = next(i for i, st in enumerate(steps) if st[0] in names)
    T0 = kin.Chain.__new__(kin.Chain)                                   # the chain up to the first arm joint: fixed during the solve (torso held)
    T0.steps = steps[:k0]
    T0 = T0.pose(q)
    idx = {n: i for i, n in enumerate(names)}
    arm_steps = steps[k0:]
    J = np.zeros((6, 7))
    for it in range(iters):
        T = T0.copy()
        axes, pos = np.zeros((7, 3)), np.zeros((7, 3))
        for name, typ, fixed, axis in arm_steps:                        # forward kinematics and the geometric Jacobian in one pass
            T = T @ fixed
            i = idx.get(name)
            if i is not None:
                a = T[:3, :3] @ axis
                axes[i] = a / np.linalg.norm(a)
                pos[i] = T[:3, 3]
                M = np.eye(4)
                M[:3, :3] = kin.rodrigues(axis, x[i])
                T = T @ M
        P = T
        if free_yaw:
            e = np.r_[Tt[:3, 3] - P[:3, 3], w_rot * np.cross(Tt[:3, 2], P[:3, 2])]
        else:
            e = np.r_[Tt[:3, 3] - P[:3, 3], w_rot * rotvec(Tt[:3, :3] @ P[:3, :3].T)]
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1] * max(w_rot, 1e-9) + (1e9 if w_rot == 0 else 0):
            return dict(zip(names, x))
        if it == 40 and np.linalg.norm(e[:3]) > 0.03:                 # still 3 cm off after 40 steps: out of reach (saves the other 80 on hopeless targets)
            return None
        J[:3] = np.cross(axes, P[:3, 3] - pos).T
        if free_yaw:                                                    # d/dq of cross(Pz, Tz) (the residual whose negative is e)
            J[3:] = w_rot * np.cross(np.cross(axes, P[:3, 2]), Tt[:3, 2]).T
        else:
            J[3:] = w_rot * axes.T
        dx = J.T @ np.linalg.solve(J @ J.T + 0.005 * np.eye(6), e)
        x = np.clip(x + np.clip(dx, -0.25, 0.25), lo, hi)
    return None


def _solve_pin(side, Tt, q, x, lo, hi, iters, w_rot, tol, free_yaw, early_stop_80=True):
    """solve() with Pinocchio's forward kinematics and frame Jacobian (world-aligned at the ee origin)."""
    names = ARM[side]
    qv = _pin.neutral(_MODEL)
    for n, i in _QI.items():
        if n in q:
            qv[i] = q[n]
    qi = [_QI[n] for n in names]
    fid, vi = _FID[side], _VI[side]
    for it in range(iters):
        qv[qi] = x
        _pin.forwardKinematics(_MODEL, _DATA, qv)
        P = _pin.updateFramePlacement(_MODEL, _DATA, fid).homogeneous
        if free_yaw:
            e = np.r_[Tt[:3, 3] - P[:3, 3], w_rot * np.cross(Tt[:3, 2], P[:3, 2])]
        else:
            e = np.r_[Tt[:3, 3] - P[:3, 3], w_rot * rotvec(Tt[:3, :3] @ P[:3, :3].T)]
        if np.linalg.norm(e[:3]) < tol[0] and np.linalg.norm(e[3:]) < tol[1] * max(w_rot, 1e-9) + (1e9 if w_rot == 0 else 0):
            return dict(zip(names, x))
        if it == 40 and np.linalg.norm(e[:3]) > 0.03 or early_stop_80 and it == 80 and (np.linalg.norm(e[:3]) > 0.005 or np.linalg.norm(e[3:]) > np.radians(10) * max(w_rot, 1e-9)):
            return None                                                # not converging: give up instead of running all the iterations
        Jf = _pin.computeFrameJacobian(_MODEL, _DATA, qv, fid, _pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)[:, vi]
        J = np.vstack([Jf[:3], w_rot * (np.cross(np.cross(Jf[3:].T, P[:3, 2]), Tt[:3, 2]).T if free_yaw else Jf[3:])])
        dx = J.T @ np.linalg.solve(J @ J.T + 0.005 * np.eye(6), e)
        x = np.clip(x + np.clip(dx, -0.25, 0.25), lo, hi)
    return None


def solve_numpy_contract(side, Tt, q, margin=.05, iters=120, w_rot=1.,
                         tol=(5e-4, np.radians(.3)), free_yaw=False):
    """Native implementation of the Isaac NumPy solver's stopping conditions.

    This endpoint changes only FK/Jacobian evaluation, not convergence budgets,
    tolerances, joint margins, or collision checks. It reads no scene or seed ID.
    """
    if _pin is None:
        raise RuntimeError('Native IK requires Pinocchio in the motion process')
    names = ARM[side]
    lo = np.array([LIMITS[n][0] for n in names])+margin
    hi = np.array([LIMITS[n][1] for n in names])-margin
    x = np.clip([q.get(n, 0.) for n in names], lo, hi)
    return _solve_pin(side, Tt, q, x, lo, hi, iters, w_rot, tol, free_yaw,
                      early_stop_80=False)
