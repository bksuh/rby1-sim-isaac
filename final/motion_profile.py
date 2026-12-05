"""Turbo's motion/gripper settings, copied locally so Turbo stays independent.

Source: rby1_astra_turbo/sim/fast_assembly/{config,controller}.py and _2_scene.py.
Joint targets use radians; finger targets use metres. Physical finger velocity
remains the robot asset's 0.05 m/s per jaw; FINGER_V is the command profile cap.
"""
import numpy as np

ARM_V, ARM_A = 4.5, 14.0
LOAD_V, LOAD_A = 2.55, 6.8
TORSO_V, TORSO_A = 1.8, 5.0
INSERT_V, INSERT_A = .72, 2.4
FINGER_V = .26
FINGER_FORCE, FINGER_KP, FINGER_KD = 120.0, 12000.0, 220.0   # Turbo force per finger; stiffness/damping unchanged
STATIC_FRICTION, DYNAMIC_FRICTION = 2.2, 1.8                 # Turbo gripper material
GAP_RATE = .105


# Populated from the running articulation, for the socket phase only.
_ROBOT_VELOCITY_CAPS = {}


def set_joint_velocity_caps(caps):
    global _ROBOT_VELOCITY_CAPS
    checked = {str(n):float(v) for n,v in caps.items() if '_arm_' in str(n)}
    if any(not np.isfinite(v) or v<=0 for v in checked.values()):
        raise ValueError('Physical arm velocity caps must be finite and positive')
    previous = dict(_ROBOT_VELOCITY_CAPS)
    _ROBOT_VELOCITY_CAPS = checked
    return previous


def smooth(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 - 15*u + 6*u*u)


def limits(names, v=ARM_V, a=ARM_A):
    velocity = np.array([FINGER_V if 'finger' in n else min(v, TORSO_V) if n.startswith('torso') else v for n in names],float)
    acceleration = np.array([np.inf if 'finger' in n else min(a, TORSO_A) if n.startswith('torso') else a for n in names],float)
    velocity = np.minimum(velocity,[_ROBOT_VELOCITY_CAPS.get(n,np.inf) for n in names])
    return velocity, acceleration


def duration(points, names, v=ARM_V, a=ARM_A):
    """Minimum-jerk path duration, including torso and finger command limits."""
    delta = np.abs(np.diff(np.asarray(points), axis=0))
    if not len(delta):
        return .06
    vv, aa = limits(names, v, a)
    length = delta.sum(axis=0)
    return max(.06, float(np.max(1.875*length/vv)), float(np.max(np.sqrt(5.774*length/aa))))


def sampled_scale(points, names, dt, v=ARM_V, a=ARM_A):
    """Time stretch needed for finite-difference velocity/acceleration caps."""
    vv, aa = limits(names, v, a)
    # Include stationary endpoints so abrupt start/stop is not overlooked.
    points = np.asarray(points)
    velocity = np.diff(np.vstack((points[:1], points, points[-1:])), axis=0)/dt
    acceleration = np.diff(velocity, axis=0)/dt
    return max(1., float(np.max(np.abs(velocity)/vv)),
               float(np.sqrt(np.max(np.abs(acceleration)/aa))))


def limit_samples(q, samples, dt=1/60, v=ARM_V, a=ARM_A):
    """Slow down an existing sampled path when needed; never shortcut it."""
    if not samples:
        return samples
    names = sorted(set().union(*(s.keys() for s in samples)))
    first = {}
    for s in samples:
        for n, value in s.items():
            first.setdefault(n, value)
    q = {**first, **q}            # a joint only the path names (e.g. a wheel from cuRobo): start from its first sample
    points = np.array([[q[n] for n in names]] + [[s.get(n, q[n]) for n in names] for s in samples])
    original = points.copy()
    total = (len(points)-1)*dt
    for _ in range(12):
        scale = sampled_scale(points, names, dt, v, a)
        if scale <= 1.001:
            return [dict(zip(names, row)) for row in points[1:]]
        total *= scale*1.02
        count = int(np.ceil(total/dt))
        old_t = np.linspace(0, 1, len(original))
        new_t = np.linspace(0, 1, count+1)
        points = np.column_stack([np.interp(new_t, old_t, original[:, j]) for j in range(len(names))])
    raise ValueError('Cannot retime path within Turbo motion limits')
