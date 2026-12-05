"""Learn small stationary load offsets, independently of encoder calibration."""
import math


def update(current, commanded, before, measured, names, seconds, gain):
    """Position-only arrival cannot identify tool roll or moving-joint lag.

    Use the existing hold interval, never add a settling wait. A stationary
    error above two degrees is a blocked/invalid target, not sag to integrate.
    """
    changes = {}
    skipped = []
    if seconds <= 0 or before is None:
        return changes, skipped
    for name in names:
        if name not in commanded or name not in before or name not in measured:
            continue
        error = commanded[name] - measured[name]
        motion = measured[name] - before[name]
        if not all(math.isfinite(v) for v in (error, motion)):
            continue
        reason = None
        if name.endswith('_arm_6'):
            reason = 'tool roll unobservable in position arrival'
        elif abs(motion)/seconds > .02:
            reason = 'joint still moving'
        elif abs(error) > math.radians(2.):
            reason = 'error exceeds stationary sag range'
        if reason:
            if abs(error) > math.radians(2.):
                skipped.append((name, error, reason))
            continue
        limit = math.radians(2.)
        changes[name] = max(-limit, min(limit, current.get(name, 0.) + gain*error))
    return changes, skipped
