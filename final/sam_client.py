"""Policy side of the SAM 3 service (sam_server.py): instances(rgb, prompts) -> [{"prompt", "score", "box", "mask" (bool h x w)}]. Starts the server when none answers
(model loading takes ~15 s: call start() early, e.g. at import, so it loads while the robot calibrates)."""
import json
import os
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np

SOCK = os.environ.get("RT758_SAM_SOCK", "/tmp/rt758_sam.sock")
PYTHON = os.environ.get("RT758_SAM_PYTHON", "/home/hyoseok/go2w_vision/.venv/bin/python")
_conn = None
_proc = None


def start():
    """Launch the server in the background unless one is already listening."""
    global _proc
    if _proc is not None or os.path.exists(SOCK) and _try_connect():
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CARB", "EXP_PATH", "ISAAC"))}     # not Isaac's Python setup
    _proc = subprocess.Popen([PYTHON, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam_server.py"), SOCK], env=clean, start_new_session=True,
                             stdout=open("/tmp/rt758_sam.log", "w"), stderr=subprocess.STDOUT)


def _try_connect():
    global _conn
    try:
        _conn = Client(SOCK, family="AF_UNIX")
        return True
    except (FileNotFoundError, ConnectionRefusedError):
        return False


def instances(rgb, prompts=("yellow block", "blue block"), threshold=0.4, wait=60.0):
    """Instance masks of the prompts in an RGB image (uint8 h x w x 3)."""
    global _conn
    if _conn is None:
        start()
        t0 = time.time()
        while not (os.path.exists(SOCK) and _try_connect()):
            if time.time() - t0 > wait:
                raise RuntimeError("SAM 3 server did not come up (see /tmp/rt758_sam.log)")
            time.sleep(0.2)
    h, w = rgb.shape[:2]
    _conn.send_bytes(json.dumps({"h": h, "w": w, "prompts": list(prompts), "threshold": threshold}).encode())
    _conn.send_bytes(np.ascontiguousarray(rgb, np.uint8).tobytes())
    out = json.loads(_conn.recv_bytes())
    for d in out:
        d["mask"] = np.unpackbits(np.frombuffer(_conn.recv_bytes(), np.uint8))[:h * w].reshape(h, w).astype(bool)
    return out


def parts(rgb, min_area=150):
    """One mask per part: SAM 3 instances for the two colours, a mask mostly inside a bigger one of the same prompt (a peg's pin found on its own) merged into it."""
    kind = {"yellow block": "socket", "blue block": "peg"}
    found = sorted(instances(rgb, tuple(kind)), key=lambda d: -d["mask"].sum())
    keep = []
    for d in found:
        a = d["mask"].sum()
        if a < min_area:
            continue
        for k in keep:
            if k["prompt"] == d["prompt"] and (k["mask"] & d["mask"]).sum() > 0.5 * a:
                k["mask"] |= d["mask"]
                break
        else:
            keep.append(dict(d, kind=kind[d["prompt"]]))
    # a small piece touching a bigger mask of its colour (a pin cut off its base) joins it
    import cv2
    for kd in set(kind.values()):
        same = [k for k in keep if k["kind"] == kd]
        if len(same) < 2:
            continue
        med = np.median([k["mask"].sum() for k in same])
        for small in sorted(same, key=lambda k: k["mask"].sum()):
            if small["mask"].sum() > 0.5 * med:
                break
            grown = cv2.dilate(small["mask"].astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
            big = max((k for k in same if k is not small and k in keep), key=lambda k: (grown & k["mask"]).sum(), default=None)
            if big is not None and (grown & big["mask"]).any():
                big["mask"] |= small["mask"]
                keep.remove(small)
    return keep


def classify(crops, model="part"):
    """part_net on crops (list of 128 x 128 x 3 uint8, part_net.crop): [{"probs", "axis" (camera frame)}]. model "held": the held-peg view's net."""
    if not crops:
        return []
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())          # connect (starting the server if needed)
    _conn.send_bytes(json.dumps({"op": "classify", "n": len(crops), "model": model}).encode())
    _conn.send_bytes(np.ascontiguousarray(np.stack(crops), np.uint8).tobytes())
    return json.loads(_conn.recv_bytes())


def hand(crops):
    """hand_net on look crops (hand_net.crop): [{"dp" [m], "z"}] in the observing camera's frame."""
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())
    _conn.send_bytes(json.dumps({"op": "hand", "n": len(crops)}).encode())
    _conn.send_bytes(np.ascontiguousarray(np.stack(crops), np.uint8).tobytes())
    return json.loads(_conn.recv_bytes())


def shape(rgb):
    """YOLO shape detections on a wrist image: [{"cls": "peg_keyed", "conf", "box": [x0, y0, x1, y1]}], best first."""
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())
    rgb = np.ascontiguousarray(rgb, np.uint8)
    _conn.send_bytes(json.dumps({"op": "shape", "h": rgb.shape[0], "w": rgb.shape[1]}).encode())
    _conn.send_bytes(rgb.tobytes())
    return json.loads(_conn.recv_bytes())


def close():
    """Drop the connection: the server serves one client at a time (a bench script inside the simulator holding it open blocks the policy's calls)."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None
