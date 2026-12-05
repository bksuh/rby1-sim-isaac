"""CPU-only replay of saved calibration RGB; no Isaac or GPU services.

Starts empty CNN evidence from saved estimated body centres, never GT centres.
This isolates view accumulation, not the full detection/depth/pose pipeline.
GT is loaded for association and scoring only after all predictions are saved.
"""
import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

os.environ['CUDA_VISIBLE_DEVICES'] = ''
ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'final'), str(ROOT / 'runtime/course/sim')]
import cv2
import numpy as np
import torch
import torchvision  # Fail immediately if unavailable; do not spawn a fallback worker.
import calibration_mv as calibration
from astra_mv.identifier import MultiViewIdentifier, centre_from_pose, crop_part
from score_calibration_perception import initial_frame, comparisons


def serializable(rows):
    return {tid: {k: v.tolist() if isinstance(v, np.ndarray) else v for k, v in row.items()}
            for tid, row in rows.items()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--calibration', type=Path, required=True)
    parser.add_argument('--audit', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(4)
    cv2.setNumThreads(1)
    records = [json.loads(s) for s in args.audit.read_text().splitlines()]
    initial = initial_frame(records)
    if initial is None:
        raise ValueError('No saved estimated object centres to replay')
    net = MultiViewIdentifier(device='cpu')
    if net.net is None or net.device != 'cpu':
        net.close()
        raise RuntimeError('Replay requires in-process CPU inference')
    mapping = {}
    for i, (name, T) in enumerate(initial['est'].items()):
        role = name.split(':', 1)[0].rsplit('_', 1)[1]
        tid = f'E{i}'
        mapping[tid] = name
        net.set_track(tid, role, centre_from_pose(role, T))
    report_path = args.calibration / 'report.json'
    calibration.reset()
    calibration.BIAS.update(json.loads(report_path.read_text()).get('bias', {}))
    stages = []
    crops = {}
    t0 = time.perf_counter()
    try:
        for view in range(6):
            for cam in calibration.CAMS:
                path = args.calibration / f'view{view:02d}_{cam}.npz'
                if not path.exists():
                    continue
                with np.load(path) as sample:
                    rgb, K = sample['rgb'], sample['K']
                    q = dict(zip(sample['joint_names'], sample['joint_values']))
                Tcam, method = calibration.observed_camera(cam, rgb, K, q)
                net.observe({cam: rgb}, {cam: K}, {cam: Tcam})
                if cam in ('head', 'right'):
                    for tid, track in net.tracks.items():
                        crop = crop_part(rgb, K, Tcam, track.centre, track.role)
                        if crop is not None:
                            crops[tid, view, cam] = crop['X']
                if view == 0 and cam == 'head':
                    stages.append(dict(label='head_only', rows=serializable(net.assignment())))
            stages.append(dict(label=f'anchor_{view}', rows=serializable(net.assignment())))
            print(f'anchor {view}: {net.obs_views_added} views retained, {time.perf_counter()-t0:.1f}s CPU', flush=True)
        elapsed = time.perf_counter() - t0
        args.output.mkdir(parents=True, exist_ok=True)
        # Persist perception before GT scoring, making the separation auditable.
        (args.output / 'predictions.json').write_text(json.dumps(dict(
            input='saved estimated body centres + RGB + ArUco/FK cameras; empty CNN evidence',
            estimated_tracks=mapping, stages=stages), indent=2))
    finally:
        net.close()
    associations = comparisons(initial['est'], initial['parts'])
    scored = []
    for stage in stages:
        rows = []
        for tid, row in stage['rows'].items():
            match = associations[mapping[tid]]
            if 'gt' not in match:
                rows.append(dict(tid=tid, matched=False, correct=False))
                continue
            name = match['gt']
            axis = np.asarray(initial['parts'][name])[:3, 2]
            facing = row['facing']
            error = None if facing is None else float(np.degrees(np.arccos(np.clip(
                axis @ np.asarray(facing), -1, 1))))
            rows.append(dict(tid=tid, gt=name, predicted=row['shape'] + '_' + row['role'],
                correct=name == row['shape'] + '_' + row['role'], confidence=row['p'],
                axis_error_deg=error, views=row['views'], independent_p=row['p_independent']))
        scored.append(dict(label=stage['label'], rows=rows,
            correct=sum(row['correct'] for row in rows), gt_count=len(initial['parts']),
            correct_and_axis10=sum(row['correct'] and row.get('axis_error_deg') is not None
                and row['axis_error_deg'] <= 10 for row in rows)))
    report = dict(calibration=str(args.calibration.resolve()), audit=str(args.audit.resolve()),
        model_sha256=hashlib.sha256(Path(net.ckpt).read_bytes()).hexdigest(),
        device='cpu', elapsed_cpu_s=elapsed, stages=scored,
        limits=['Fixed saved estimated centres; not a full end-to-end replay.',
                'CNN predicts shape and mating axis, no yaw; does not measure FoundationPose success.',
                'CPU replay latency is not the production GPU wall-clock budget.',
                'Only the old captured route is evaluated. Candidate route has no captured RGB yet.'])
    (args.output / 'report.json').write_text(json.dumps(report, indent=2))
    # Evaluation-only crop sheet: GT determines which diagnostics to display,
    # after inference has finished, and is never used to crop or classify.
    chosen = [tid for tid, name in mapping.items() if associations[name].get('gt') in ('keyed_peg', 'd_flat_peg')]
    sheet = np.full((len(chosen)*2*148, 6*144, 3), 24, np.uint8)
    for k, tid in enumerate(chosen):
        gt = associations[mapping[tid]]['gt']
        for j, cam in enumerate(('head', 'right')):
            y = (2*k+j)*148
            for view in range(6):
                x = view*144
                img = crops.get((tid, view, cam))
                if img is not None:
                    sheet[y+32:y+144, x+16:x+128] = img
                cv2.putText(sheet, f'{gt} {view}', (x+3, y+12), cv2.FONT_HERSHEY_SIMPLEX, .34, (220,220,220), 1)
                cv2.putText(sheet, cam, (x+3, y+26), cv2.FONT_HERSHEY_SIMPLEX, .35, (180,200,255), 1)
    if chosen:
        cv2.imwrite(str(args.output / 'd_key_views.png'), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
    print('stage accuracy', [(s['label'], s['correct'], s['correct_and_axis10']) for s in scored])


if __name__ == '__main__':
    main()
