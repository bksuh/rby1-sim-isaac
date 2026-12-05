"""Frozen RGB/GT instance replay; run one backend at a time, no controller GT."""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from scipy.optimize import linear_sum_assignment

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'final'))
from mask_backends import Segmenter, NAMES
from sam_client import merge_parts


def metrics(items, masks, names):
    iou = np.zeros((len(masks), len(items)))
    for i,(g,name) in enumerate(zip(masks,names)):
        for j,p in enumerate(items):
            if p['kind'] == name.rsplit('_',1)[-1]:
                iou[i,j] = (g & p['mask']).sum()/max(1,(g | p['mask']).sum())
    scores = np.zeros(len(masks))
    if iou.size:
        for i,j in zip(*linear_sum_assignment(-iou)):
            scores[i] = iou[i,j]
    tp = int((scores >= .5).sum())
    return dict(gt=len(masks), predicted=len(items), tp=tp, fp=len(items)-tp,
                fn=len(masks)-tp, ious=scores.tolist(), mean_iou=float(scores.mean()) if len(scores) else None)


def overlay(rgb, items, title, detail):
    im = rgb.copy()
    for k,d in enumerate(items):
        m = d['mask']
        col = np.array([(37*k+30)%210+40,(83*k+60)%210+40,(127*k+90)%210+40])
        im[m] = (im[m]*.55+col*.45).astype(np.uint8)
        contours,_ = cv2.findContours(m.astype(np.uint8),cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(im, contours,-1,tuple(map(int,col)),2)
    im = cv2.copyMakeBorder(im,55,0,0,0,cv2.BORDER_CONSTANT,value=(20,20,20))
    cv2.putText(im,title,(8,23),cv2.FONT_HERSHEY_SIMPLEX,.62,(255,255,255),1,cv2.LINE_AA)
    cv2.putText(im,detail,(8,45),cv2.FONT_HERSHEY_SIMPLEX,.43,(230,230,230),1,cv2.LINE_AA)
    return im


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--backend',choices=NAMES,required=True)
    ap.add_argument('--root',type=Path,default=ROOT/'runs/mask_comparison')
    ap.add_argument('--repeat',type=int,default=3)
    args=ap.parse_args()
    out=args.root/args.backend;out.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.root/'dataset/manifest.json').read_text())
    t=time.perf_counter();model=Segmenter(args.backend);torch.cuda.synchronize()
    load_ms=(time.perf_counter()-t)*1000
    warm=np.load(args.root/'dataset'/manifest[0]['file'])['rgb']
    warm=cv2.resize(warm,(640,480),interpolation=cv2.INTER_AREA)
    t=time.perf_counter();merge_parts(model(warm));torch.cuda.synchronize()
    first_ms=(time.perf_counter()-t)*1000
    rows=[]
    for row in manifest:
        data=np.load(args.root/'dataset'/row['file'])
        rgb=cv2.resize(data['rgb'],(640,480),interpolation=cv2.INTER_AREA)
        gt=[cv2.resize(m.astype(np.uint8),(640,480),interpolation=cv2.INTER_NEAREST)>0 for m in data['masks']]
        names=[str(n) for n,m in zip(data['names'],gt) if m.sum()>=150]
        gt=[m for m in gt if m.sum()>=150]
        ms=[]
        for _ in range(args.repeat):
            torch.cuda.synchronize();t=time.perf_counter()
            items=merge_parts(model(rgb));torch.cuda.synchronize()
            ms.append((time.perf_counter()-t)*1000)
        met=metrics(items,gt,names)
        result={**row,**met,'ms':ms,'median_ms':float(np.median(ms))}
        rows.append(result)
        stem=Path(row['file']).stem
        np.savez_compressed(out/f'{stem}.npz',masks=np.stack([d['mask'] for d in items]) if items else np.empty((0,480,640),bool),
                            kinds=np.array([d['kind'] for d in items]))
        im=overlay(rgb,items,args.backend,f"seed {row['seed']} / {row['view']}  {np.median(ms):.1f} ms  IoU {met['mean_iou'] or 0:.3f}  TP/FP/FN {met['tp']}/{met['fp']}/{met['fn']}")
        cv2.imwrite(str(out/f'{stem}.png'),cv2.cvtColor(im,cv2.COLOR_RGB2BGR))
        (out/'frames.json').write_text(json.dumps(rows,indent=2))
        print(args.backend,stem,round(np.median(ms),1),met['tp'],met['fp'],met['fn'],flush=True)
    tp=sum(r['tp'] for r in rows);fp=sum(r['fp'] for r in rows);fn=sum(r['fn'] for r in rows)
    times=[v for r in rows for v in r['ms']]
    report={'backend':args.backend,'frames':len(rows),'load_ms':load_ms,'first_ms':first_ms,
        'median_ms':float(np.median(times)),'p90_ms':float(np.percentile(times,90)),
        'mean_gt_iou':float(np.mean([v for r in rows for v in r['ious']])),
        'tp':tp,'fp':fp,'fn':fn,'precision':tp/max(1,tp+fp),'recall':tp/max(1,tp+fn),
        'peak_cuda_mb':torch.cuda.max_memory_allocated()/1024**2}
    (out/'summary.json').write_text(json.dumps(report,indent=2))
    print(json.dumps(report,indent=2))


if __name__=='__main__':main()
