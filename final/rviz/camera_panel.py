"""Dedicated head RGB panel; independent of wrist/perception screenshots."""
import time
import json

import cv2
import numpy as np


def enabled(directory):
    try:
        return json.loads((directory/'camera_preview.json').read_text()).get('enabled') is True
    except (OSError,ValueError):
        return False


def disabled_panel():
    return labelled(np.zeros((120,640,3),np.uint8),'CAMERAS OFF | enable with --cam')


def labelled(rgb, text, width=640, color=(245,245,245)):
    height = max(1,round(rgb.shape[0]*width/rgb.shape[1]))
    tile = cv2.resize(rgb,(width,height),interpolation=cv2.INTER_AREA)
    bar = np.full((28,width,3),24,np.uint8)
    cv2.putText(bar,text,(8,20),cv2.FONT_HERSHEY_SIMPLEX,.48,color,1,cv2.LINE_AA)
    return np.vstack((bar,tile))


def render(directory, now=None):
    now = time.time() if now is None else now
    tiles = []
    raw = None
    try:
        with np.load(directory/'head_preview.npz',allow_pickle=False) as frame:
            raw = np.array(frame['rgb'],dtype=np.uint8,copy=True)
            age = max(0.,now-float(frame['captured_wall']))
        state = 'LIVE' if age < 1.5 else 'STALE'
        color = (110,240,150) if state == 'LIVE' else (255,170,70)
        tiles.append(labelled(raw,f'HEAD RGB | {state} | {age:.1f}s ago',color=color))
    except (OSError,ValueError,KeyError):
        tiles.append(labelled(np.zeros((480,640,3),np.uint8),'HEAD RGB | waiting for simulator preview'))
    return np.vstack(tiles),raw
