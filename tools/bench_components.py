"""Same real frame for warm FFS, masks, CNN and image-seeded FoundationPose."""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'),str(ROOT/'runtime/course/sim'),str(ROOT)]
import astra_config as config
import fast_masks
import fp_bridge
import part_net
import sam_server
from stereo.ffs_trt import FFSTrt


def timed(fn, repeat=5):
    result = fn()
    samples = []
    for _ in range(repeat):
        t = time.perf_counter(); result = fn(); samples.append((time.perf_counter()-t)*1000)
    return result, {'median_ms':float(np.median(samples)), 'p90_ms':float(np.percentile(samples,90))}


def main():
    data = np.load(config.OUT / 'perception_smoke.npz')
    rgb = cv2.resize(data['left'],(640,480),interpolation=cv2.INTER_AREA)
    right = cv2.resize(data['right'],(640,480),interpolation=cv2.INTER_AREA)
    report = {'source':'perception_smoke.npz', 'frame':'seed 8 head', 'samples':5}
    ffs = FFSTrt(os.environ['RT758_FFS_ENGINE'])
    _, report['ffs_640x480'] = timed(lambda: ffs.disparity(rgb,right))
    prompts = ('yellow block','blue block')
    instances, report['color'] = timed(lambda: fast_masks.proposals(rgb,prompts))
    efficient = fast_masks.EfficientMasks()
    refined, report['efficientvit_l0_torch'] = timed(lambda: efficient(rgb,prompts))
    detected, report['yolo'] = timed(lambda: sam_server.shape(rgb))
    report['yolo_detections'] = detected
    _, report['efficientvit_with_yolo'] = timed(lambda: efficient(rgb,prompts,sam_server.shape))
    crops = [part_net.crop(rgb,d['mask']) for d in instances]
    preds, report['cnn_batch'] = timed(lambda: sam_server.classify(crops))
    report['mask_counts'] = {'color':len(instances), 'efficientvit':len(refined)}
    # Pose prior comes from colour silhouette and CNN axis, never from GT.
    import scan
    K = data['K'].copy(); K[:2] /= 2; K[:2,2] = (data['K'][:2,2]+.5)/2-.5
    for d,pred in zip(instances,preds):
        j = int(np.argmax(pred['probs']))
        if max(pred['probs']) < .85 or d['prompt'] != 'yellow block':
            continue
        prior = scan.fit_blob('socket', d['mask'], K, data['T_cam'], axis=data['T_cam'][:3,:3] @ pred['axis'])[-1]
        refined_pose = fp_bridge.refine(data['left'],data['depth'],data['K'],data['T_cam'],d['mask'],part_net.CLASSES[j],prior)
        entries = [json.loads(line) for line in (config.OUT/'fp_refinements.jsonl').read_text().splitlines()]
        report['foundationpose'] = entries[-1]
        report['foundationpose']['prior_source'] = 'CNN axis and silhouette fit'
        break
    (config.OUT/'components.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__ == '__main__':
    main()
