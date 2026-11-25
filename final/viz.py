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


def draw_part(img, kind, T, K, T_cam, color=None, label=""):
    """Outline of the part's boxes (parts_model) and its mating axis drawn into img (in place)."""
    import cv2
    import kin
    import parts_model as PM
    color = color or COLORS[kind]
    for c in PM.corners(kind):
        uv = kin.project(K, T_cam, c @ T[:3, :3].T + T[:3, 3])
        if np.isnan(uv).any():
            return
        hull = cv2.convexHull(uv.astype(np.float32)).astype(np.int32)
        cv2.polylines(img, [hull], True, color, 1, cv2.LINE_AA)
    o = T[:3, 3]
    a, b = kin.project(K, T_cam, np.array([o, o + T[:3, 2] * 0.06]))
    if not (np.isnan(a).any() or np.isnan(b).any()):
        cv2.arrowedLine(img, tuple(int(v) for v in a), tuple(int(v) for v in b), (255, 40, 40), 1, cv2.LINE_AA, tipLength=0.25)
        if label:
            cv2.putText(img, label, (int(a[0]) + 4, int(a[1]) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1, cv2.LINE_AA)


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
        for p in _state["parts"]:
            draw_part(img, p["kind"], np.array(p["T"]), obs["K"][key], T_cam, label=p["shape"])
        cv2.putText(img, f"{key}  t={obs['time']:.1f}s", (6, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 0), 1, cv2.LINE_AA)
        _jpg(f"cam_{key}.jpg", img)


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
