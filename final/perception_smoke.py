"""One stationary observation: real stereo, masks, CNN; GT used for metrics only."""
import json
import time

import cv2
import numpy as np


def run(bench, job):
    import astra_config as config
    import dev_run
    import part_net
    import mv_client
    import robot
    import rviz_live
    import sam_client
    import stereo_client
    import stereo_view
    from rig import STEREO
    dev_run.reset(bench, int(job.get('seed',8)), test=True)
    left, right, gt, K, T = stereo_view.capture(bench, robot.SCAN)
    t = time.perf_counter()
    depth = stereo_client.depth(left, right, K, STEREO['head'])
    depth_ms = (time.perf_counter()-t)*1000
    small = cv2.resize(left, (640,480), interpolation=cv2.INTER_AREA)
    t = time.perf_counter()
    instances = sam_client.parts(small)
    mv_client.reset()
    preds = mv_client.from_masks(left, depth, K, T, instances, 'head')
    rviz_live.MV_STATUS = lambda: mv_client.hud({})
    inference_ms = (time.perf_counter()-t)*1000
    masks = np.array([d['mask'] for d in instances])
    np.savez_compressed(config.OUT / 'perception_smoke.npz', left=left, right=right, depth=depth, gt=gt, K=K, T_cam=T, masks=masks)
    valid = np.isfinite(depth) & np.isfinite(gt) & (gt>0.05) & (gt<1.5)
    rviz_live.cloud(depth, left, K, T)
    np.save(config.OUT / 'head.npy', left)
    rviz_live.snapshot(bench, note=f'FFS + {len(instances)} masks; GT blue/yellow; estimates green')
    report = {'seed':int(job.get('seed',8)), 'resolution':list(left.shape[:2]), 'baseline':STEREO['head'],
        'depth_first_ms':depth_ms, 'masks_cnn_first_ms':inference_ms, 'instances':len(instances),
        'depth_median_mm':float(np.median(abs(depth[valid]-gt[valid]))*1000),
        'rejected_depth_masks':sum(p is None for p in preds),
        'classes':[{'kind':d['kind'],'label':part_net.CLASSES[int(np.argmax(p['probs']))], 'p':max(p['probs'])} for d,p in zip(instances,preds) if p is not None]}
    (config.OUT/'perception_smoke.json').write_text(json.dumps(report,indent=2))
    sam_client.close()
    return json.dumps(report,indent=2)
