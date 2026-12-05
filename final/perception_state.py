"""Publish CNN evidence separately from inventory-assigned identities; no GT."""
import time
import numpy as np
import rviz_live

SHAPES = ('round','square','d_flat','keyed','dual')
_state = {}


def reset():
    _state.clear()
    rviz_live.write(perception={})


def record(kind, rows, view, replace=True):
    now = time.time()
    entries = []
    for row in rows:
        p = np.asarray(row['probs'],float)
        p = p[:5] if kind=='peg' else p[5:10]
        j = int(p.argmax())
        entries.append({'track':row.get('track','?'), 'assigned':row.get('assigned','?'),
            'cnn':SHAPES[j], 'confidence':float(p[j]), 'probs':p.tolist(), 'view':view, 'time':now})
    if not replace:
        old = {r['track']:r for r in _state.get(kind,[])}
        old.update({r['track']:r for r in entries})
        entries = list(old.values())
    _state[kind] = entries
    rviz_live.write(perception=_state)


def scan(detections, estimates, view):
    for kind in ('socket','peg'):
        rows=[]
        for kd,T,_,probs in detections:
            if kd!=kind:
                continue
            near=sorted((np.linalg.norm(T[:2,3]-Tp[:2,3]),name) for name,Tp in estimates.items() if name.endswith('_'+kind))
            assigned=near[0][1] if near and near[0][0]<.05 else '?'
            rows.append({'track':assigned if assigned!='?' else f'{kind}_{len(rows)+1}',
                         'assigned':assigned.removesuffix('_'+kind), 'probs':probs})
        if rows or view=='head':
            record(kind,rows,view)
