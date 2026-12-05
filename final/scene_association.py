"""Keep physical object tracks through a turnover and temporary occlusion.

Inputs are estimated poses, current detections and the last held-pose release
centre. A release centre is an association hint, never an invented new pose.
"""
import numpy as np
from scipy.optimize import linear_sum_assignment


def centre(T, kind):
    T = np.asarray(T)
    return T[:2, 3] + T[:2, 2] * (.0195 if kind == 'socket' else .0255)


def associate(detections, estimates, free_names, classes, pending_drop=None):
    pending_drop = pending_drop or {}
    updates = {}
    for kind in ('socket', 'peg'):
        names = [n for n in free_names if n.endswith('_' + kind)]
        rows = [(np.asarray(T), np.asarray(pr)) for kd, T, _, pr in detections
                if kd == kind and np.asarray(T)[0, 3] <= .60]
        if not names or not rows:
            continue
        taken = set()
        # A manipulated object already has a track identity, even if the CNN
        # now recognizes a different class. Keep that identity until bin ID.
        anchors = [n for n in names if n in pending_drop or n in estimates]
        if anchors:
            xy = np.array([pending_drop[n] if n in pending_drop else centre(estimates[n], kind)
                           for n in anchors])
            distance = np.linalg.norm(xy[:, None] - np.array([centre(T, kind) for T, _ in rows])[None], axis=2)
            gate = np.array([.10 if n in pending_drop else .05 for n in anchors])
            cost = np.column_stack((np.where(distance <= gate[:, None], distance, 1e3),
                                    np.full((len(anchors), len(anchors)), .101)))
            for i, j in zip(*linear_sum_assignment(cost)):
                if j < len(rows) and distance[i, j] <= gate[i]:
                    updates[anchors[i]] = rows[j][0].copy()
                    taken.add(j)
        remaining = [n for n in names if n not in updates]
        new = [j for j in range(len(rows)) if j not in taken]
        if remaining and new:
            cost = [[-np.log(max(1e-6, rows[j][1][classes.index(n)])) for n in remaining] for j in new]
            for i, j in zip(*linear_sum_assignment(cost)):
                updates[remaining[j]] = rows[new[i]][0].copy()
    return updates
