"""Live pictures for the dashboard (final/dashboard.py): the policy process writes jpgs and state.json into the folder $RT758_LIVE (set by dev_run.py); with it unset
(the course harness) every call returns at once. Pictures are drawn with cv2 (the cv2 here has no window support; the dashboard shows them).
  cam_<head|left|right>.jpg   the camera images with the estimated parts drawn in (box outline + mating axis)
  proc_<name>.jpg             what a vision step is working on (scan masks and fits, shape matching, markers)
  state.json                  {"parts": [...], "events": [...], "captions": {proc name: text}}"""
import json
import os

import numpy as np

LIVE = os.environ.get("RT758_LIVE")
COLORS = {"peg": (60, 140, 255), "socket": (255, 190, 40)}          # RGB
_state = {"parts": [], "events": [], "captions": {}}
_marks = {}
_count = 0


def _write(name, data):
    tmp = os.path.join(LIVE, "." + name)
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, os.path.join(LIVE, name))          # atomic: the dashboard never reads half a file


def _jpg(name, rgb):
    import cv2
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(np.ascontiguousarray(rgb), cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    _write(name, buf.tobytes())


def _save_state():
    _write("state.json", json.dumps(_state, default=float).encode())


def show(name, rgb, caption=""):
    """A picture (RGB uint8) of what a vision step is doing, for the dashboard's processing panel."""
    if not LIVE:
        return
    _jpg(f"proc_{name}.jpg", rgb)
    _state["captions"][name] = caption
    _save_state()


def event(msg, t=None):
    if not LIVE:
        return
    _state["events"].append(msg if t is None else f"t={t:5.1f}s  {msg}")
    _save_state()


def parts(found):
    """The part estimates [{"kind", "T" (4x4), "face", "shape"?, "where"?}] for the map and the camera overlays."""
    if not LIVE:
        return
    _state["parts"] = [{"kind": p["kind"], "T": np.asarray(p["T"]).tolist(), "face": p.get("face", ""), "shape": p.get("shape", ""), "where": p.get("where", "table")} for p in found]
    _save_state()


_EDGES = [(a, a | b) for a in range(8) for b in (1, 2, 4) if not a & b]     # box corners are indexed by (x, y, z) sign bits (parts_model.corners)
AXES = ((255, 70, 70), (70, 230, 90), (80, 150, 255))                       # x, y, z: RGB


def triad(img, T, K, T_cam, length=0.04, width=2):
    """The frame's x / y / z axes (red / green / blue) drawn at its origin; returns the origin's pixel or None."""
    import cv2
    import kin
    o = T[:3, 3]
    uv = kin.project(K, T_cam, np.array([o] + [o + T[:3, i] * length for i in range(3)]))
    if np.isnan(uv).any():
        return None
    uv = uv.astype(int)
    for i in range(3):
        cv2.line(img, tuple(uv[0]), tuple(uv[i + 1]), AXES[i], width, cv2.LINE_AA)
    cv2.circle(img, tuple(uv[0]), 3, (255, 255, 255), -1, cv2.LINE_AA)
    return uv[0]


def tag(img, text, xy, color):
    """A label on a dark plate (readable on any background)."""
    import cv2
    (w, h), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
    x, y = int(xy[0]), int(xy[1])
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 3), (15, 20, 28), -1)
    cv2.rectangle(img, (x - 2, y - h - 4), (x + w + 2, y + 3), color, 1)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (235, 240, 245), 1, cv2.LINE_AA)


def draw_part(img, kind, T, K, T_cam, color=None, label=""):
    """6D pose of a part drawn into img (in place): wireframe of its CAD boxes (parts_model) and its frame's axes (z = mating axis)."""
    import cv2
    import kin
    import parts_model as PM
    color = color or COLORS[kind]
    for c in PM.corners(kind):
        uv = kin.project(K, T_cam, c @ T[:3, :3].T + T[:3, 3])
        if np.isnan(uv).any():
            return
        for a, b in _EDGES:
            cv2.line(img, tuple(uv[a].astype(int)), tuple(uv[b].astype(int)), color, 1, cv2.LINE_AA)
    o = triad(img, T, K, T_cam)
    if o is not None and label:
        tag(img, label, (o[0] + 8, o[1] - 8), color)


def cameras(obs, q, every=3):
    """Every `every` policy steps: the three camera images with the current part estimates drawn in (camera poses from the estimated joints q)."""
    global _count
    if not LIVE:
        return
    _count += 1
    if _count % every:
        return
    import cv2
    import kin
    for key in ("head", "left", "right"):
        img = obs["rgb"][key].copy()
        T_cam = kin.camera_pose(key, q)
        if key in _marks:                                   # calibrating: every bench marker where the kinematics puts it (red) and the ones detected (green, id)
            for i in kin.rig.MARKS:
                uv = kin.project(obs["K"][key], T_cam, kin.corners(i))
                if not np.isnan(uv).any():
                    cv2.polylines(img, [uv.astype(np.int32)], True, (255, 60, 60), 1, cv2.LINE_AA)
            for i, c in _marks[key].items():
                cv2.polylines(img, [c.astype(np.int32)], True, (60, 255, 120), 2, cv2.LINE_AA)
                for u, v in c.astype(int):
                    cv2.circle(img, (u, v), 3, (60, 255, 120), -1, cv2.LINE_AA)
                tag(img, f"ID {i}", c.min(axis=0) - (0, 4), (60, 255, 120))
        for p in _state["parts"]:
            draw_part(img, p["kind"], np.array(p["T"]), obs["K"][key], T_cam, label=" ".join(x for x in (p["kind"], p["shape"]) if x))
        _jpg(f"cam_{key}.jpg", img)
    _state["time"] = float(obs["time"])
    _save_state()


def calib_marks(key, found):
    """Markers detected by `key` at the current calibration pose (drawn on the live camera pictures); calib_marks(None, None) ends the calibration overlay."""
    if not LIVE:
        return
    if key is None:
        _marks.clear()
        _state["t0"] = _state.get("time", 0.0)              # the attempt clock starts after calibration (calibration time is not counted)
        _save_state()
    else:
        _marks[key] = found


def markers(rgb, found, K, T_cam):
    """Calibration picture: detected marker corners (green) and where the nominal kinematics puts them (red)."""
    import cv2
    import kin
    img = rgb.copy()
    for i in kin.rig.MARKS:
        uv = kin.project(K, T_cam, kin.corners(i))
        if not np.isnan(uv).any():
            cv2.polylines(img, [uv.astype(np.int32)], True, (255, 0, 0), 1, cv2.LINE_AA)
    for c in found.values():
        cv2.polylines(img, [c.astype(np.int32)], True, (0, 255, 0), 2, cv2.LINE_AA)
    return img
