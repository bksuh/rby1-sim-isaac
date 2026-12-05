"""Read-only FS depth check on frozen stereo inputs, GT restricted to scoring."""
import json
import sys
import time
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import stereo_client
from rig import STEREO


def main():
    root=ROOT/'runs/mask_comparison'
    report=[]
    try:
        for seed in (8,21,42):
            for view in ('head','left','right'):
                path=root/'dataset'/f'seed{seed:03d}_{view}.npz'
                d=np.load(path)
                t=time.perf_counter()
                depth=stereo_client.depth(d['rgb'],d['right'],d['K'],STEREO[view])
                dt=time.perf_counter()-t
                rows=[]
                for name,m in zip(d['names'],d['masks']):
                    if m.sum()<150:continue
                    interior=cv2.erode(m.astype(np.uint8),np.ones((5,5),np.uint8))>0
                    valid=interior & np.isfinite(depth) & np.isfinite(d['gt_depth']) & (d['gt_depth']>0)
                    error=(depth[valid]-d['gt_depth'][valid])*1000
                    rows.append({'part':str(name),'valid_pixels':int(valid.sum()),
                        'valid_fraction':float(valid.sum()/max(1,interior.sum())),
                        'signed_median_mm':float(np.median(error)) if len(error) else None,
                        'absolute_median_mm':float(np.median(abs(error))) if len(error) else None,
                        'p90_mm':float(np.percentile(abs(error),90)) if len(error) else None})
                np.save(root/'dataset'/f'seed{seed:03d}_{view}_fs_depth.npy',depth)
                report.append({'seed':seed,'view':view,'seconds':dt,'parts':rows})
                (root/'fs_depth_check.json').write_text(json.dumps(report,indent=2))
                print(seed,view,round(dt,2),flush=True)
    finally:
        if stereo_client._proc is not None:
            stereo_client._proc.terminate();stereo_client._proc.wait(timeout=10)


if __name__=='__main__':main()
