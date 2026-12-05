"""Frozen image A/B: identical masks, FS at two sizes, FFS at engine size."""
import json
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'final'))
os.environ.setdefault('RT758_FS_REPO', str(ROOT.parents[1]/'FoundationStereo'))
import stereo_server as fs


def errors(depth, gt, mask):
    valid = mask & np.isfinite(depth) & np.isfinite(gt) & (gt>.05) & (gt<1.5)
    error = abs(depth[valid]-gt[valid])*1000
    return {'valid_pixels':int(valid.sum()), 'median_mm':float(np.median(error)),
            'p90_mm':float(np.percentile(error,90)), 'bias_mm':float(np.median(depth[valid]-gt[valid])*1000)}


def main():
    out = ROOT/'runs/live'
    data = np.load(out/'perception_smoke.npz')
    left,right,K,gt = (data[k] for k in ('left','right','K','gt'))
    masks = [cv2.resize(m.astype(np.uint8),(1280,960),interpolation=cv2.INTER_NEAREST)>0 for m in data['masks']]
    interior = [cv2.erode(m.astype(np.uint8), np.ones((9,9),np.uint8))>0 for m in masks]
    report = {'source':'seed 8 fixed head RGB pair', 'mask':'same color masks for all backends', 'baseline_m':.12, 'results':{}}
    path = Path(os.environ['RT758_FS_REPO'])/'pretrained_models/23-51-11/model_best_bp2.pth'
    net = fs.load(str(path))
    maps = {'ffs640':data['depth']}
    for width,height in ((640,480),(1280,960)):
        a,b = [cv2.resize(x,(width,height),interpolation=cv2.INTER_AREA) for x in (left,right)]
        torch.cuda.synchronize(); start=time.perf_counter()
        try:
            disp = fs.disparity(net,a,b,32)
            torch.cuda.synchronize()
            elapsed=(time.perf_counter()-start)*1000
            if width!=1280:
                disp = cv2.resize(disp,(1280,960),interpolation=cv2.INTER_LINEAR)*(1280/width)
            with np.errstate(divide='ignore',invalid='ignore'):
                depth=np.where(disp>.5,K[0,0]*.12/disp,np.nan)
            maps[f'fs{width}']=depth
            report['results'][f'fs{width}']={'first_ms':elapsed}
        except torch.cuda.OutOfMemoryError as e:
            report['results'][f'fs{width}']={'error':str(e)}
            torch.cuda.empty_cache()
    for name,depth in maps.items():
        report['results'].setdefault(name,{}).update({
            'all_near':errors(depth,gt,np.ones(gt.shape,bool)),
            'parts_interior':errors(depth,gt,np.logical_or.reduce(interior)),
            'per_instance':[errors(depth,gt,m) for m in interior]})
    np.savez_compressed(out/'depth_comparison.npz', **maps)
    (out/'depth_comparison.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':
    main()
