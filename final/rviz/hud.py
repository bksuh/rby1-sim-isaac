"""Original fa_multiview exact-posterior matrix in the existing RViz Image dock."""
import time
import cv2
import numpy as np
from job_clock import label as clock_label
from bin_panel import draw as draw_bin

SHORT={'round':'rnd','square':'sqr','d_flat':'dfl','keyed':'key','dual':'duo'}

def render(data):
    offset=208
    im=np.full((590+offset,650,3),(17,24,31),np.uint8)
    cv2.putText(im,clock_label(data.get('job_clock')),(16,29),cv2.FONT_HERSHEY_SIMPLEX,
                .55,(240,222,125),1,cv2.LINE_AA)
    cv2.line(im,(16,44),(634,44),(65,77,88),1)
    draw_bin(im,data.get('placement',{}))
    def text(s,x,y,scale=.59,color=(205,218,230)):
        cv2.putText(im,str(s),(x,y+offset),cv2.FONT_HERSHEY_SIMPLEX,scale,color,1,cv2.LINE_AA)
    state=data.get('mv_hud',{})
    if state.get('model')!='fa_multiview':
        text('Waiting for fa_multiview CNN',20,40,.72)
        return im
    text(f"CNN fa_multiview ({state.get('device','?')})  {state.get('ms',0):.1f} ms",16,30,.65,(105,220,228))
    age=max(0,time.time()-state.get('time',0))
    text(f"frames={state.get('frames',0)}   views={state.get('views',0)}   age={age:.0f}s",16,56,.52)
    text('CNN + exact one-of-each posterior',16,79,.49,(145,162,178))
    tracks=state.get('tracks',{});held=state.get('held',[])
    for role,y0,tint in [('socket',117,(236,213,102)),('peg',354,(81,194,232))]:
        text('SOCKETS (L)' if role=='socket' else 'PEGS (R)',16,y0,.62,tint)
        for j,label in enumerate(('R','S','D','K','2')):text(label,196+j*66,y0,.56)
        text('ST  V',541,y0,.55)
        rows=sorted(((tid,d) for tid,d in tracks.items() if d['role']==role),key=lambda kv:kv[0])
        for i,(tid,d) in enumerate(rows[:5]):
            y=y0+18+i*38
            text(f"{tid}:{SHORT.get(d['shape'],'?')}",17,y+21,.62)
            if tid in held:
                cv2.rectangle(im,(185,y+offset),(513,y+offset+29),(91,71,21),-1)
                text('HELD',314,y+22,.60,(250,220,105))
            else:
                for j,p in enumerate(d['marginals']):
                    x=185+j*66
                    c=(28,int(48+157*p),int(38+52*p)) if p>.5 else (29,37,46)
                    cv2.rectangle(im,(x,y+offset),(x+61,y+offset+29),c,-1)
                    text(f'{min(100,round(100*p)):02d}',x+15,y+21,.57)
            st={'up':'U','down':'D','side':'S'}.get(d.get('state'),'?')
            text(f"{st}   v{d.get('views',0)}",543,y+21,.52)
    text('R round   S square   D d_flat   K keyed   2 dual',16,581,.46,(145,162,178))
    return im
