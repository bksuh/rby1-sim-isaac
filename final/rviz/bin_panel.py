"""Draw placement decisions already made by the policy; no planning here."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))

import cv2
import numpy as np
import bin_slots

SHORT = {'left':'L','left2':'L2','right':'R','right2':'R2',
         'Top-left-middle':'TL-M','Top-middle':'TM','Top-right-middle':'TR-M'}


def draw(im, state, y0=48):
    def uv(xy):
        return int(165-xy[1]*680), int(y0+143-(xy[0]-.60)*680)
    def text(s,x,y,scale=.45,color=(166,183,198)):
        cv2.putText(im,str(s),(x,y),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    selected = [d for d in state.get('selected',[]) if d.get('slot') in bin_slots.SLOTS]
    chosen = {d['slot'] for d in selected}
    occupied = set(state.get('occupied',[])) & bin_slots.SLOTS.keys()
    cv2.rectangle(im,uv((.805,.174)),uv((.601,-.174)),(61,75,86),1)
    for name in occupied|chosen:
        if name not in bin_slots.SLOTS:
            continue
        xy = np.array(bin_slots.SLOTS[name]); half = bin_slots.footprint(xy)
        color = (240,201,70) if name in chosen else (55,145,155)
        cv2.rectangle(im,uv(xy+half),uv(xy-half),color,2)
    for name,xy in bin_slots.SLOTS.items():
        x,y = uv(xy)
        color = (255,225,85) if name in chosen else (80,195,205) if name in occupied else (101,119,135)
        cv2.circle(im,(x,y),4 if name in chosen else 2,color,-1)
        label = SHORT[name]
        text(label,x-int(len(label)*3.5),y+16,.34,color)
    text('BIN TARGET',325,y0+23,.56,(240,222,125))
    text(state.get('state','waiting').upper(),325,y0+47,.42)
    for i,d in enumerate(selected[:2]):
        name = d['slot'].replace('Top-','Top ').replace('-middle','-M')
        text(f"{d['hand']}: {name}",325,y0+70+i*34,.45,(255,225,85))
        text(d['part'],325,y0+85+i*34,.37)
    if not selected:
        text('Waiting for placement',325,y0+76,.43)
    text('yellow: target   cyan: occupied',325,y0+144,.35)
    cv2.line(im,(16,y0+154),(634,y0+154),(65,77,88),1)
