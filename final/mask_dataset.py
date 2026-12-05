"""Simulator-only offline evaluation capture. GT never enters a mask model."""
import json
from pathlib import Path
import cv2
import numpy as np


def run(bench, job):
    import dev_run
    import robot
    import rviz_live
    import stereo_view
    root = Path(job['dataset'])
    root.mkdir(parents=True, exist_ok=True)
    seeds = [int(x) for x in job.get('seeds', '8,21,42').split(',')]
    for name in ('head','left','right'):
        bench.cameras[name].add_instance_id_segmentation_to_frame()
    records = []
    for seed in seeds:
        dev_run.reset(bench, seed, test=True)
        for view in ('head','left','right'):
            rgb, right, depth, K, T = stereo_view.capture(bench, robot.SCAN if view == 'head' else None, cam=view)
            cam = bench.cameras[view]
            data = cam.get_current_frame()['instance_id_segmentation']
            ids = np.asarray(data['data'])
            mapping = data['info']['idToLabels']
            masks = {}
            for key, label in mapping.items():
                label = str(label)
                if '/World/Parts/' not in label:
                    continue
                name = label.split('/World/Parts/')[1].split('/')[0].split("'")[0]
                masks[name] = masks.get(name, np.zeros(ids.shape, bool)) | (ids == int(key))
            names = sorted(masks)
            if not names:
                raise RuntimeError(f'No GT part instance IDs: {mapping}')
            stem = f'seed{seed:03d}_{view}'
            # Keep native stereo pairs for depth diagnosis; all masks evaluated at
            # the same 640x480 size used by the controller segmentation request.
            np.savez_compressed(root/f'{stem}.npz', rgb=rgb, right=right, gt_depth=depth,
                K=K, T_cam=T, names=np.array(names), masks=np.stack([masks[n] for n in names]))
            cv2.imwrite(str(root/f'{stem}.png'), cv2.cvtColor(cv2.resize(rgb,(640,480)), cv2.COLOR_RGB2BGR))
            records.append({'seed':seed,'view':view,'file':stem+'.npz','parts':names})
            rviz_live.snapshot(bench, est={}, note=f'Mask comparison: capture seed {seed} / {view}')
    for name in ('head','left','right'):
        bench.cameras[name].remove_instance_id_segmentation_from_frame()
    (root/'manifest.json').write_text(json.dumps(records, indent=2))
    return json.dumps({'frames':len(records),'dataset':str(root)})
