"""Create reproducible GT/mask comparison video from the frozen replay outputs."""
import json
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
from compare_masks import overlay


def main():
    root=ROOT/'runs/mask_comparison'
    names=['color','sam3','efficientvit_amg','hsv_sam3','hsv_sam3_boxes',
           'hsv_efficientvit','hsv_efficientvit_points','hsv_efficientvit_box_points']
    manifest=json.loads((root/'dataset/manifest.json').read_text())
    path=root/'mask_comparison_60frames.mp4'
    cmd=['ffmpeg','-hide_banner','-loglevel','error','-y','-f','rawvideo','-pix_fmt','rgb24',
         '-s','1920x1605','-r','10','-i','-','-vf','pad=1920:1606','-an','-c:v','libx264',
         '-crf','22','-preset','fast','-pix_fmt','yuv420p',str(path)]
    p=subprocess.Popen(cmd,stdin=subprocess.PIPE)
    for r in manifest:
        stem=Path(r['file']).stem;data=np.load(root/'dataset'/r['file'])
        rgb=cv2.resize(data['rgb'],(640,480),interpolation=cv2.INTER_AREA)
        gt=[dict(mask=cv2.resize(m.astype(np.uint8),(640,480),interpolation=cv2.INTER_NEAREST)>0) for m in data['masks']]
        tiles=[overlay(rgb,gt,'GT visible instances (evaluation only)',f"seed {r['seed']} / {r['view']}")]
        for n in names:
            im=cv2.imread(str(root/n/f'{stem}.png'))
            if im is None:raise RuntimeError(f'Missing {n}/{stem}')
            tiles.append(cv2.cvtColor(im,cv2.COLOR_BGR2RGB))
        frame=np.vstack([np.hstack(tiles[k:k+3]) for k in (0,3,6)])
        if r['seed']==8 and r['view']=='head':
            cv2.imwrite(str(root/'seed8_mask_grid.png'),cv2.cvtColor(frame,cv2.COLOR_RGB2BGR))
        for _ in range(20):p.stdin.write(frame.tobytes())
    p.stdin.close()
    if p.wait()!=0:raise RuntimeError('Video encoding failed')
    print(path)


if __name__=='__main__':main()
