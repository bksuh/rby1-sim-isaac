"""Offline, evaluation-only pose scoring. Never imported by the controller.

Associate by physical centre and role before checking identity. Keep CAD pose
error separate from mating symmetry: a round pin's yaw is free for insertion,
but its rectangular grasp plate is not. GT never selects a perception estimate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'final/rviz'))
from gt_labels import comparisons


def orientation_errors(estimate, truth, shape):
    relative = np.asarray(truth)[:3, :3].T @ np.asarray(estimate)[:3, :3]
    axis = float(np.degrees(np.arctan2(np.linalg.norm(relative[:2, 2]), relative[2, 2])))
    full = float(np.degrees(Rotation.from_matrix(relative).magnitude()))
    # Swing-twist decomposition around the CAD +Z mating axis. Undefined at
    # an exact axis reversal; do not confuse an upside-down part with yaw 180.
    quat = Rotation.from_matrix(relative).as_quat()
    twist = None
    if np.hypot(quat[2], quat[3]) > 1e-6:
        twist = float((np.degrees(2 * np.arctan2(quat[2], quat[3])) + 180) % 360 - 180)
    mating = full
    if shape == 'round':
        mating = axis
    elif shape == 'square':
        mating = min(float(np.degrees(Rotation.from_matrix(
            Rotation.from_euler('z', k * 90, degrees=True).as_matrix().T @ relative
        ).magnitude())) for k in range(4))
    return dict(cad_deg=full, mating_deg=mating, axis_deg=axis, twist_deg=twist,
                reversed_180=bool(shape in ('d_flat', 'keyed') and axis <= 10
                    and twist is not None and abs(abs(twist) - 180) <= 15))


def score(estimates, truth, distance_mm=3.0, angle_deg=5.0):
    rows = []
    for name, match in comparisons(estimates, truth).items():
        row = dict(estimate=name, matched='gt' in match, joint_success=False)
        if 'gt' in match:
            gt_name = match['gt']
            shape = gt_name.rsplit('_', 1)[0]
            row.update(gt=gt_name, identity_correct=match['status'] == 'ID OK',
                       centre_mm=match['centre_mm'])
            row.update(orientation_errors(estimates[name], truth[gt_name], shape))
            row['origin_mm'] = float(1000 * np.linalg.norm(
                np.asarray(estimates[name])[:3, 3] - np.asarray(truth[gt_name])[:3, 3]))
            row['joint_success'] = bool(row['identity_correct']
                and row['origin_mm'] <= distance_mm and row['mating_deg'] <= angle_deg)
        rows.append(row)
    matched = {r['gt'] for r in rows if r['matched']}
    return dict(rows=rows, gt_count=len(truth), estimate_count=len(estimates),
                missing_gt=sorted(set(truth) - matched),
                identity_correct=sum(r.get('identity_correct', False) for r in rows),
                joint_success=sum(r['joint_success'] for r in rows),
                d_key_reversed=sum(r.get('reversed_180', False) and r.get('identity_correct', False) for r in rows),
                thresholds=dict(origin_mm=distance_mm, mating_deg=angle_deg),
                interpretation='Diagnostic perception thresholds, not measured grasp/assembly success.')


def initial_frame(records):
    # No score-dependent selection. First snapshot containing any estimates,
    # including incomplete detections, so missing objects are not hidden.
    return next((record for record in records if record.get('est')), None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('audits', type=Path, nargs='+')
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    report = {'gt_use': 'evaluation only', 'trials': {}}
    for path in args.audits:
        frame = initial_frame([json.loads(s) for s in path.read_text().splitlines()])
        if frame is None:
            report['trials'][path.parent.name] = {'error': 'no perception snapshot'}
            continue
        report['trials'][path.parent.name] = dict(source=str(path.resolve()),
            wall=frame['wall'], note=frame['note'], **score(frame['est'], frame['parts']))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2))
    for name, trial in report['trials'].items():
        print(name, {k: trial.get(k) for k in ('gt_count', 'estimate_count', 'identity_correct', 'joint_success', 'd_key_reversed', 'error')})


if __name__ == '__main__':
    main()
