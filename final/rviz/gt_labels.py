"""Display-only GT comparison. Never imported by perception or control.

Associate physical body centres without using predicted shape names, then check
the assigned names. Origin-only matching would penalise inverted 39/51 mm parts.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment

MATCH = (0.1, 0.95, 0.2)
MISMATCH = (1.0, 0.15, 0.15)
UNAVAILABLE = (0.65, 0.65, 0.65)
CENTRE_Z = {'peg': 0.0255, 'socket': 0.0195}
MAX_DISTANCE = 0.06  # Display association gate, metres; not a pose accuracy tolerance.


def part_name(name):
    return name.split(':', 1)[0]


def _pose(value):
    T = np.asarray(value, dtype=float)
    return T if T.shape == (4, 4) and np.isfinite(T).all() else None


def comparisons(estimates, truth):
    """One-to-one spatial matching per role, including unmatched dummy columns."""
    result = {name: {'color': UNAVAILABLE, 'status': 'GT unavailable'} for name in estimates}
    for role, z in CENTRE_Z.items():
        es = [(n, _pose(t)) for n, t in estimates.items() if part_name(n).endswith('_' + role)]
        gs = [(n, _pose(t)) for n, t in truth.items() if part_name(n).endswith('_' + role)]
        es = [(n, t) for n, t in es if t is not None]
        gs = [(n, t) for n, t in gs if t is not None]
        if not es or not gs:
            continue
        ec = np.array([t[:3, 3] + t[:3, 2] * z for _, t in es])
        gc = np.array([t[:3, 3] + t[:3, 2] * z for _, t in gs])
        dist = np.linalg.norm(ec[:, None] - gc[None, :], axis=2)
        cost = np.column_stack((np.where(dist <= MAX_DISTANCE, dist, 1e6),
                                np.full((len(es), len(es)), MAX_DISTANCE + 1e-6)))
        for i, j in zip(*linear_sum_assignment(cost)):
            name, T = es[i]
            if j >= len(gs):
                result[name] = {'color': MISMATCH, 'status': 'GT unmatched (>60mm or duplicate)'}
                continue
            gt_name, G = gs[j]
            same = part_name(name) == part_name(gt_name)
            axis = np.clip(np.dot(T[:3, 2], G[:3, 2]) /
                           max(1e-12, np.linalg.norm(T[:3, 2]) * np.linalg.norm(G[:3, 2])), -1, 1)
            result[name] = {'color': MATCH if same else MISMATCH, 'status': 'ID OK' if same else 'ID WRONG',
                            'gt': gt_name, 'centre_mm': float(dist[i, j] * 1000),
                            'axis_deg': float(np.degrees(np.arccos(axis)))}
    return result


def suffix(comparison):
    if 'gt' not in comparison:
        return comparison['status']
    return (f"{comparison['status']} GT:{part_name(comparison['gt'])} "
            f"d:{comparison['centre_mm']:.1f}mm axis:{comparison['axis_deg']:.1f}deg")
