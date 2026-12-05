"""Confirm measured socket arrival before release; no perception calls or GT.

The 20 mm position and 3 degree orientation gates use bounded settling and, only near the target,
one caller-supplied collision-checked correction. Normal arrivals do not wait.
"""
import numpy as np


def confirm(kit, commanded, got, aims, holding, repair=None):
    waited = 0
    action = 'none'

    def measure():
        qm = kit.q_now()
        rows = {}
        for side, (name, width, held) in got.items():
            T = kit.ik.ee_pose(side, qm) @ held
            delta = T[:3, 3] - aims[side][:3, 3]
            finite = bool(np.isfinite(T).all())
            off = max(float(np.linalg.norm(delta[:2])), float(delta[2])) if finite else float('inf')
            relative=T[:3,:3].T @ aims[side][:3,:3]
            angle=float(np.arccos(np.clip((np.trace(relative)-1.)/2.,-1.,1.))) if finite else float('inf')
            rows[side] = dict(pose=T, delta=delta, off=off, angle=angle, held=holding(side, width))
        return qm, rows

    def pending(rows):
        return [s for s, r in rows.items() if r['held'] and (r['off'] > .02 or r['angle'] > np.radians(3.))]

    def settle(rows):
        nonlocal waited
        # Hold the already checked endpoint. No extra force/compensation, no
        # minimum wait on successful arrivals; 24 physics ticks = 0.2 s max.
        qm = None
        for _ in range(3):
            if not pending(rows):
                break
            kit.drive(commanded, commanded, 8, learn=0.)
            waited += 8
            qm, rows = measure()
        return qm, rows

    qm, rows = measure()
    before = {s: r['delta'].copy() for s, r in rows.items()}
    angles_before = {s: r['angle'] for s, r in rows.items()}
    newer, rows = settle(rows)
    qm = qm if newer is None else newer
    correctable = []
    for side in pending(rows):
        row = rows[side]
        relative = row['pose'][:3, :3].T @ aims[side][:3, :3]
        angle = np.arccos(np.clip((np.trace(relative) - 1.) / 2., -1., 1.))
        if np.linalg.norm(row['delta']) <= .06 and angle <= np.radians(15.):
            correctable.append(side)
    if repair is not None and correctable:
        corrected = repair(qm, correctable)
        action = 'blocked' if corrected is None else 'local'
        if corrected is not None:
            commanded = corrected
            qm, rows = measure()
            _, rows = settle(rows)
    ready = {s: r['pose'].copy() for s, r in rows.items() if r['held'] and r['off'] <= .02 and r['angle'] <= np.radians(3.)}
    for side, (name, _, _) in got.items():
        row = rows[side]
        decision = 'READY' if side in ready else 'REJECT' if row['held'] else 'LOST'
        commanded_pose = kit.ik.ee_pose(side,commanded) @ got[side][2]
        comp = getattr(kit,'comp',{})
        applied = {k:v+comp.get(k,0.) for k,v in commanded.items()}
        applied_pose = kit.ik.ee_pose(side,applied) @ got[side][2]
        kit.out.append(f'SLOT RELEASE {decision} {name} {side}: '
                       f'initial_xyz_mm={np.round(before[side]*1000,1).tolist()}, '
                       f'xyz_mm={np.round(row["delta"]*1000,1).tolist()}, '
                       f'angle_deg={np.degrees(row["angle"]):.1f}, initial_angle_deg={np.degrees(angles_before[side]):.1f}, '
                       f'settle_ms={waited/120*1000:.0f}, correction={action}, '
                       f'command_xyz_mm={np.round((commanded_pose[:3,3]-aims[side][:3,3])*1000,1).tolist()}, '
                       f'applied_xyz_mm={np.round((applied_pose[:3,3]-aims[side][:3,3])*1000,1).tolist()}')
    return commanded, ready
