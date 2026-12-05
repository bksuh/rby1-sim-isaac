"""Policy side of the SAM 3 service (sam_server.py): instances(rgb, prompts) -> [{"prompt", "score", "box", "mask" (bool h x w)}]. Starts the server when none answers
(model loading takes ~15 s: call start() early, e.g. at import, so it loads while the robot calibrates)."""
import json
import os
import subprocess
import time
import threading
from functools import wraps
from multiprocessing.connection import Client

import numpy as np
import astra_config

SOCK = os.environ.get("RT758_SAM_SOCK", "/tmp/rt758_sam.sock")
PYTHON = os.environ.get("RT758_SAM_PYTHON", "/home/hyoseok/go2w_vision/.venv/bin/python")
_conn = None
_proc = None
RPC_LOCK = threading.RLock()


def serialized(fn):
    """Keep a complete request/reply together on the shared service connection."""
    @wraps(fn)
    def call(*args, **kwargs):
        with RPC_LOCK:
            return fn(*args, **kwargs)
    return call


@serialized
def start():
    """Launch the server in the background unless one is already listening."""
    global _proc
    if _proc is not None or os.path.exists(SOCK) and _try_connect():
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CARB", "EXP_PATH", "ISAAC"))}     # not Isaac's Python setup
    _proc = subprocess.Popen([PYTHON, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "sam_server.py"), SOCK], env=clean,
                             stdout=open(astra_config.OUT / "segmentation.log", "w"), stderr=subprocess.STDOUT)


def _try_connect():
    global _conn
    try:
        _conn = Client(SOCK, family="AF_UNIX")
        return True
    except (FileNotFoundError, ConnectionRefusedError):
        return False


@serialized
def instances(rgb, prompts=("yellow block", "blue block"), threshold=0.4, wait=60.0, backend=None):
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
    _conn.send_bytes(json.dumps({"h": h, "w": w, "prompts": list(prompts), "threshold": threshold,
                                **({'backend':backend} if backend is not None else {})}).encode())
    _conn.send_bytes(np.ascontiguousarray(rgb, np.uint8).tobytes())
    if not _conn.poll(wait):
        close()
        raise TimeoutError('Segmentation response timed out')
    out = json.loads(_conn.recv_bytes())
    if isinstance(out, dict) and 'error' in out:
        raise RuntimeError(out['error'] + '\n' + out.get('trace',''))
    for d in out:
        d["mask"] = np.unpackbits(np.frombuffer(_conn.recv_bytes(), np.uint8))[:h * w].reshape(h, w).astype(bool)
    return out


def parts(rgb, min_area=150, backend=None):
    """One mask per part: SAM 3 instances for the two colours, a mask mostly inside a bigger one of the same prompt (a peg's pin found on its own) merged into it."""
    return merge_parts(instances(rgb,backend=backend), min_area)


def merge_parts(items, min_area=150):
    """Shared instance postprocessing for offline and live comparisons."""
    kind = {"yellow block": "socket", "blue block": "peg"}
    found = sorted(items, key=lambda d: -d["mask"].sum())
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


@serialized
def classify(crops, model="part"):
    """part_net on crops (list of 128 x 128 x 3 uint8, part_net.crop): [{"probs", "axis" (camera frame)}]. model "held": the held-peg view's net."""
    if not crops:
        return []
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())          # connect (starting the server if needed)
    _conn.send_bytes(json.dumps({"op": "classify", "n": len(crops), "model": model}).encode())
    _conn.send_bytes(np.ascontiguousarray(np.stack(crops), np.uint8).tobytes())
    return json.loads(_conn.recv_bytes())


@serialized
def hand(crops):
    """hand_net on look crops (hand_net.crop): [{"dp" [m], "z"}] in the observing camera's frame."""
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())
    _conn.send_bytes(json.dumps({"op": "hand", "n": len(crops)}).encode())
    _conn.send_bytes(np.ascontiguousarray(np.stack(crops), np.uint8).tobytes())
    return json.loads(_conn.recv_bytes())


@serialized
def shape(rgb):
    """YOLO shape detections on a wrist image: [{"cls": "peg_keyed", "conf", "box": [x0, y0, x1, y1]}], best first."""
    if _conn is None:
        instances(np.zeros((8, 8, 3), np.uint8), prompts=())
    rgb = np.ascontiguousarray(rgb, np.uint8)
    _conn.send_bytes(json.dumps({"op": "shape", "h": rgb.shape[0], "w": rgb.shape[1]}).encode())
    _conn.send_bytes(rgb.tobytes())
    return json.loads(_conn.recv_bytes())


@serialized
def close():
    """Drop the connection: the server serves one client at a time (a bench script inside the simulator holding it open blocks the policy's calls)."""
    global _conn
    if _conn is not None:
        _conn.close()
        _conn = None


@serialized
def configure_backend(name, log=''):
    if _conn is None:
        instances(np.zeros((8,8,3), np.uint8), prompts=())
    _conn.send_bytes(json.dumps({'op':'segmenter','name':name,'log':str(log)}).encode())
    result = json.loads(_conn.recv_bytes())
    if not result.get('ok'):
        raise RuntimeError(result)
    return result
