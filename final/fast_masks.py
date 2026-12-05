"""Course colour proposals, optionally refined by box-prompted EfficientViT-SAM.

CNN classifiers identify shape/axis; they do not produce instance masks. The
colour path is specific to this course's blue pegs and yellow sockets.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np

PROMPTS = {'blue block': 'peg', 'yellow block': 'socket'}
RANGES = {'peg': ((88, 70, 45), (125, 255, 255)),
          'socket': ((12, 70, 45), (40, 255, 255))}


def proposals(rgb, prompts):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    out = []
    for prompt in prompts:
        if prompt not in PROMPTS:
            raise ValueError(f'Colour proposals support only {tuple(PROMPTS)}, got {prompt!r}')
        kind = PROMPTS[prompt]
        mask = cv2.inRange(hsv, *map(np.array, RANGES[kind]))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
        for i in range(1, n):
            if stats[i, cv2.CC_STAT_AREA] < 100:
                continue
            component = (labels == i).astype(np.uint8)
            # Fill internal dark pin/hole pixels for a complete object silhouette.
            contours, _ = cv2.findContours(component, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            cv2.drawContours(component, contours, -1, 1, cv2.FILLED)
            distance = cv2.distanceTransform(component, cv2.DIST_L2, 5)
            peaks = (distance > 0.60 * distance.max()).astype(np.uint8)
            count, markers, peak_stats, _ = cv2.connectedComponentsWithStats(peaks)
            seeds = [j for j in range(1, count) if peak_stats[j, cv2.CC_STAT_AREA] >= 60]
            pieces = [component.astype(bool)]
            if len(seeds) >= 2:
                markers2 = np.zeros_like(markers, np.int32)
                for j, seed in enumerate(seeds, 1):
                    markers2[markers == seed] = j
                markers2[component == 0] = len(seeds) + 1
                regions = cv2.watershed(np.ascontiguousarray(rgb[:, :, ::-1]), markers2)
                split = [(regions == j) & (component > 0) for j in range(1, len(seeds) + 1)]
                # Avoid splitting a small pin from its own plate.
                if all(p.sum() >= max(150, component.sum() * 0.2) for p in split):
                    pieces = split
            for m in pieces:
                ys, xs = np.nonzero(m)
                out.append(dict(prompt=prompt, score=1.0, box=[int(xs.min()), int(ys.min()), int(xs.max()+1), int(ys.max()+1)], mask=m))
    return out


class EfficientMasks:
    def __init__(self):
        root = Path(__file__).resolve().parents[1]
        sys.path.insert(0, str(root / 'third_party/efficientvit'))
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from efficientvit.models.efficientvit.sam import EfficientViTSamPredictor
        weight = os.environ.get('RT758_EFFICIENT_SAM_WEIGHT', str(root / 'models/efficientvit/l0.pt'))
        model = create_efficientvit_sam_model(name='efficientvit-sam-l0', pretrained=True, weight_url=weight).cuda().eval()
        self.predictor = EfficientViTSamPredictor(model)

    def __call__(self, rgb, prompts, yolo=None):
        import torch
        found = proposals(rgb, prompts)
        # YOLO is trained on wrist views. Colour boxes remain the universal fallback.
        if yolo is not None:
            for d in yolo(rgb):
                kind = 'peg' if d['cls'].startswith('peg_') else 'socket' if d['cls'].startswith('socket_') else None
                prompt = {'peg': 'blue block', 'socket': 'yellow block'}.get(kind)
                if prompt not in prompts or d['conf'] < 0.5:
                    continue
                box = np.asarray(d['box'], float)
                x0, y0, x1, y1 = np.rint(box).astype(int)
                x0, x1 = np.clip([x0, x1], 0, rgb.shape[1])
                y0, y1 = np.clip([y0, y1], 0, rgb.shape[0])
                if x1 <= x0 or y1 <= y0:
                    continue
                candidates = [f for f in found if f['prompt'] == prompt and f['mask'][y0:y1, x0:x1].any()]
                if candidates:
                    closest = max(candidates, key=lambda f: f['mask'][y0:y1, x0:x1].sum())
                    closest['box'] = box.tolist()
        if not found:
            return []
        with torch.inference_mode():
            self.predictor.set_image(rgb)
            boxes = torch.as_tensor([f['box'] for f in found], device='cuda', dtype=torch.float32)
            boxes = self.predictor.apply_boxes_torch(boxes)
            masks, scores, _ = self.predictor.predict_torch(point_coords=None, point_labels=None, boxes=boxes, multimask_output=False)
            for f, m, score in zip(found, masks[:, 0].cpu().numpy(), scores[:, 0].cpu().numpy()):
                # Reject a refinement which leaks or discards most of the proposal.
                overlap = np.logical_and(m, f['mask']).sum() / max(1, f['mask'].sum())
                if overlap >= 0.65 and m.sum() < 2.0 * f['mask'].sum():
                    f['mask'], f['score'] = m.astype(bool), float(score)
        return found
