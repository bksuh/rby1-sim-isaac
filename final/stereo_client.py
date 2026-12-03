"""Policy side of the stereo depth service (stereo_server.py, FoundationStereo): disparity(left, right) -> float32 disparity [px] of the left eye. One connection per
request (a client never holds the server, unlike the SAM socket that once stalled the policy). start() early: loading takes ~10 s."""
import json
import os
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np

SOCK = os.environ.get("RT758_FS_SOCK", "/tmp/rt758_stereo.sock")
PYTHON = os.environ.get("RT758_FS_PYTHON", "/home/hyoseok/foundation_stereo/.venv/bin/python")
_proc = None


def start():
    global _proc
    if (_proc is not None and _proc.poll() is None) or _connect() is not None:      # alive (a killed server is started again)
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CARB", "EXP_PATH", "ISAAC"))}     # not Isaac's Python setup
    _proc = subprocess.Popen([PYTHON, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), "stereo_server.py"), SOCK], env=clean, start_new_session=True,
                             stdout=open("/tmp/rt758_stereo.log", "w"), stderr=subprocess.STDOUT)


def _connect():
    try:
        return Client(SOCK, family="AF_UNIX")
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def disparity(left, right, iters=32, hiera=False, wait=90.0):
    """Disparity [px] of a rectified pair (uint8 h x w x 3 each), left eye."""
    conn, t0 = _connect(), time.time()
    while conn is None:
        start()
        if time.time() - t0 > wait:
            raise RuntimeError("stereo server did not come up (see /tmp/rt758_stereo.log)")
        time.sleep(0.2)
        conn = _connect()
    h, w = left.shape[:2]
    with conn:
        conn.send_bytes(json.dumps({"h": h, "w": w, "iters": iters, "hiera": hiera}).encode())
        conn.send_bytes(np.ascontiguousarray(left, np.uint8).tobytes())
        conn.send_bytes(np.ascontiguousarray(right, np.uint8).tobytes())
        return np.frombuffer(conn.recv_bytes(), np.float32).reshape(h, w)


def depth(left, right, K, baseline, **kw):
    """Metric depth [m] of the left eye (NaN where unmatched)."""
    d = disparity(left, right, **kw)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0.5, K[0, 0] * baseline / d, np.nan)
