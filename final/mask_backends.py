"""Mask ablations; never receives depth, object identities or simulation truth.

SAM3 uses the colleague's text prompts and model family. EfficientViT AMG
generates masks without HSV proposals; colour is only a role filter afterwards.
Hybrids keep HSV instance proposals and accept learned refinements with the
same coverage/area guard, falling back explicitly to the HSV silhouette.
"""
import os
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

from fast_masks import PROMPTS, RANGES, EfficientMasks, proposals

ROOT = Path(__file__).resolve().parents[1]
NAMES = ('color', 'sam3', 'efficientvit_amg', 'hsv_sam3', 'hsv_efficientvit',
         'hsv_efficientvit_points', 'hsv_efficientvit_box_points', 'hsv_sam3_boxes')


def update_box(item):
    y, x = np.nonzero(item['mask'])
    if len(x):
        item['box'] = [int(x.min()), int(y.min()), int(x.max()+1), int(y.max()+1)]
    return item


class Sam3Masks:
    def __init__(self):
        from transformers import Sam3Model, Sam3Processor
        from transformers.utils.logging import disable_progress_bar
        disable_progress_bar()
        path = os.environ.get('RT758_SAM3_MODEL', str(ROOT/'models/sam3'))
        self.model = Sam3Model.from_pretrained(path, local_files_only=True).cuda().eval()
        self.processor = Sam3Processor.from_pretrained(path, local_files_only=True)
        self.text = {}

    @torch.inference_mode()
    def __call__(self, rgb, prompts, threshold=.4):
        from PIL import Image
        if not prompts:
            return []
        result = []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            px = self.processor(images=Image.fromarray(rgb), return_tensors='pt').to('cuda')
            vis = self.model.get_vision_features(pixel_values=px.pixel_values)
            for prompt in prompts:
                if prompt not in self.text:
                    t = self.processor(text=prompt, return_tensors='pt').to('cuda')
                    # Transformers 5.2 returns CLIPTextModelOutput; its pooled
                    # field contains the projected sequence used by SAM3.
                    features = self.model.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask, return_dict=True)
                    self.text[prompt] = (features.pooler_output, t.attention_mask)
                te, am = self.text[prompt]
                output = self.model(vision_embeds=vis, text_embeds=te, attention_mask=am)
                masks = self.processor.post_process_instance_segmentation(output, threshold=threshold, mask_threshold=.5, target_sizes=[rgb.shape[:2]])[0]
                for m, s, b in zip(masks['masks'], masks['scores'], masks['boxes']):
                    result.append(dict(prompt=prompt, score=float(s), box=b.tolist(), mask=m.bool().cpu().numpy()))
        return result

    @torch.inference_mode()
    def boxes(self, rgb, found, threshold=.4):
        """One concept pass using all HSV boxes as visual examples, no colour text.

        SAM3 boxes are concept exemplars, not one guaranteed output per box;
        learned instances must still be associated with the HSV proposals.
        """
        from PIL import Image
        if not found:return []
        with torch.autocast('cuda', dtype=torch.bfloat16):
            inputs=self.processor(images=Image.fromarray(rgb),input_boxes=[[d['box'] for d in found]],
                input_boxes_labels=[[1]*len(found)],return_tensors='pt').to('cuda')
            output=self.model(**{k:v for k,v in inputs.items() if k!='original_sizes'})
            r=self.processor.post_process_instance_segmentation(output,threshold=threshold,
                mask_threshold=.5,target_sizes=[rgb.shape[:2]])[0]
        return [dict(prompt=None,score=float(s),box=b.tolist(),mask=m.bool().cpu().numpy())
                for m,s,b in zip(r['masks'],r['scores'],r['boxes'])]


class EfficientAMG:
    def __init__(self):
        sys.path.insert(0, str(ROOT/'third_party/efficientvit'))
        from efficientvit.sam_model_zoo import create_efficientvit_sam_model
        from efficientvit.models.efficientvit.sam import EfficientViTSamAutomaticMaskGenerator
        model = create_efficientvit_sam_model(name='efficientvit-sam-l0', pretrained=True,
            weight_url=os.environ.get('RT758_EFFICIENT_SAM_WEIGHT', str(ROOT/'models/efficientvit/l0.pt'))).cuda().eval()
        self.generator = EfficientViTSamAutomaticMaskGenerator(model, points_per_side=32,
            # Official EfficientViT demo defaults; inherited SAM-H .88/.95
            # rejects all L0 predictions on this scene (scores around .75-.82).
            points_per_batch=64, pred_iou_thresh=.8, stability_score_thresh=.85,
            crop_n_layers=0, min_mask_region_area=0)

    @torch.inference_mode()
    def __call__(self, rgb, prompts):
        # No HSV boxes, points, crops or GT enter the mask generator.
        generated = self.generator.generate(rgb)
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        colours = {p:cv2.inRange(hsv, *map(np.array, RANGES[PROMPTS[p]])) > 0 for p in prompts}
        out = []
        for d in generated:
            m = d['segmentation'].astype(bool)
            if m.sum() < 150 or not prompts:
                continue
            purity, prompt = max((float((m & c).sum()/m.sum()), p) for p,c in colours.items())
            if purity < .45:
                continue
            out.append(update_box(dict(prompt=prompt, score=float(d['predicted_iou']), mask=m,
                source='efficientvit_amg', colour_purity=purity)))
        return out


def interior_points(found, positive_count=3, negative_count=4):
    """Distance-transform interior seeds; no bounding-box midpoint assumption."""
    centres=[];positives=[]
    for f in found:
        distance=cv2.distanceTransform(f['mask'].astype(np.uint8),cv2.DIST_L2,5)
        work=distance.copy();points=[]
        radius=max(3,int(distance.max()*.8))
        for _ in range(positive_count):
            y,x=np.unravel_index(work.argmax(),work.shape)
            if work[y,x]<=0:
                points.append(points[0]);continue
            points.append([int(x),int(y)])
            cv2.circle(work,(int(x),int(y)),radius,0,-1)
        centres.append(points[0]);positives.append(points)
    coordinates=[];labels=[]
    for i,p in enumerate(positives):
        neighbours=sorted((j for j in range(len(found)) if j!=i),
            key=lambda j:np.linalg.norm(np.array(centres[j])-centres[i]))[:negative_count]
        negative=[centres[j] for j in neighbours]
        pad=negative_count-len(negative)
        coordinates.append(p+negative+[[0,0]]*pad)
        labels.append([1]*positive_count+[0]*len(negative)+[-1]*pad)
    return np.array(coordinates,np.float32),np.array(labels,np.int64)


class EfficientPointMasks(EfficientMasks):
    def __init__(self, with_boxes):
        super().__init__();self.with_boxes=with_boxes

    @torch.inference_mode()
    def __call__(self,rgb,prompts):
        found=proposals(rgb,prompts)
        if not found:return []
        self.predictor.set_image(rgb)
        coords,labels=interior_points(found)
        coords=self.predictor.apply_coords_torch(torch.as_tensor(coords,device='cuda'))
        labels=torch.as_tensor(labels,device='cuda')
        boxes=self.predictor.apply_boxes_torch(torch.tensor([f['box'] for f in found],device='cuda',dtype=torch.float32)) if self.with_boxes else None
        masks,scores,_=self.predictor.predict_torch(point_coords=coords,point_labels=labels,
            boxes=boxes,multimask_output=False)
        for f,m,s in zip(found,masks[:,0].cpu().numpy(),scores[:,0].cpu().numpy()):
            coverage=(m & f['mask']).sum()/max(1,f['mask'].sum())
            f['source']='hsv_fallback'
            if coverage>=.65 and m.sum()<2*f['mask'].sum():
                f.update(mask=m.astype(bool),score=float(s),source='points_box' if self.with_boxes else 'points')
                update_box(f)
        return found


class Segmenter:
    def __init__(self, name):
        self.name = 'hsv_efficientvit' if name == 'efficientvit' else name
        if self.name not in NAMES:
            raise ValueError(f'Unknown mask backend: {name}')
        self.model = (Sam3Masks() if self.name in ('sam3', 'hsv_sam3', 'hsv_sam3_boxes') else
                      EfficientAMG() if self.name == 'efficientvit_amg' else
                      EfficientPointMasks(with_boxes=self.name.endswith('box_points')) if self.name in ('hsv_efficientvit_points','hsv_efficientvit_box_points') else
                      EfficientMasks() if self.name == 'hsv_efficientvit' else None)

    def __call__(self, rgb, prompts=('yellow block','blue block'), threshold=.4):
        if self.name == 'color':
            return proposals(rgb, prompts)
        if self.name == 'sam3':
            return self.model(rgb, prompts, threshold)
        if self.name == 'efficientvit_amg':
            return self.model(rgb, prompts)
        if self.name in ('hsv_efficientvit', 'hsv_efficientvit_points', 'hsv_efficientvit_box_points'):
            return [update_box(d) for d in self.model(rgb, prompts)]
        found = proposals(rgb, prompts)
        if not found:
            return []
        learned = self.model.boxes(rgb,found,threshold) if self.name == 'hsv_sam3_boxes' else self.model(rgb, prompts, threshold)
        # One-to-one matching prevents a merged SAM mask replacing two parts.
        from scipy.optimize import linear_sum_assignment
        ious = np.zeros((len(found), len(learned)))
        for i,f in enumerate(found):
            for j,m in enumerate(learned):
                if m['prompt'] is None or f['prompt'] == m['prompt']:
                    ious[i,j] = (f['mask'] & m['mask']).sum()/max(1,(f['mask'] | m['mask']).sum())
        for f in found:
            f['source'] = 'hsv_fallback'
        if learned:
            for i,j in zip(*linear_sum_assignment(-ious)):
                f, m = found[i], learned[j]
                coverage = (f['mask'] & m['mask']).sum()/max(1,f['mask'].sum())
                if ious[i,j] > 0 and coverage >= .65 and m['mask'].sum() < 2*f['mask'].sum():
                    f.update(mask=m['mask'], score=m['score'], source='sam3_refinement')
                    update_box(f)
        return found
