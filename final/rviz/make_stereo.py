"""Writes stereo.json for show_cams.py: the robot at the working posture with the head pitched as for the scan, every stereo eye (rig.MOUNTS: "<key>" left eye,
"<key>_r" right eye) as a TF frame with its frustum.
  PYTHONPATH=$RT758/sim:final <python with numpy+scipy> final/rviz/make_stereo.py; final/rviz/launch.sh stereo.json"""
import json
import os

import kin
import robot as RB
from rig import FRAMES, MOUNTS, RESOLUTION


q = {**RB.WORK, "head_1": RB.SCAN["head_1"]}
cams = {}
for key, M in MOUNTS.items():
    base = key.removesuffix("_r")
    w, h = RESOLUTION.get(key, (640, 480))
    cams[key] = {"parent": FRAMES[base], "R": M[:3, :3].tolist(), "p": M[:3, 3].tolist(), "fx": (13 if base == "head" else 10) / 20.96 * w, "w": w, "h": h,
                 "depth": 0.85 if base == "head" else 0.25, "color": (0.1, 0.8, 0.2) if key == base else (0.9, 0.2, 0.8), "label": key}
parts = {}                                                         # the bin slots are drawn live (live.py, skills.SLOTS), not frozen here
out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo.json")
json.dump({"q": {n: float(v) for n, v in q.items() if n in kin.ROTARY}, "cams": cams, "parts": parts}, open(out, "w"), indent=1)
print(out)
