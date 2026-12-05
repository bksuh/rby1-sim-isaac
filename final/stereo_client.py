"""Policy side of the stereo depth service (stereo_server.py, FoundationStereo): disparity(left, right) -> float32 disparity [px] of the left eye. One connection per
request (a client never holds the server, unlike the SAM socket that once stalled the policy). start() early: loading takes ~10 s."""
import json
import os
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np
import astra_config

SOCK = os.environ.get("RT758_FS_SOCK", "/tmp/rt758_stereo.sock")
PYTHON = os.environ.get("RT758_FS_PYTHON", "/home/hyoseok/foundation_stereo/.venv/bin/python")
_proc = None
_observer_proc = None


def start():
    global _proc
    if (_proc is not None and _proc.poll() is None) or _connect() is not None:      # alive (a killed server is started again)
        return
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("PYTHON", "LD_LIBRARY", "CARB", "EXP_PATH", "ISAAC"))}     # not Isaac's Python setup
    server = "ffs_server.py" if os.environ.get("RT758_DEPTH") == "ffs" else "stereo_server.py"
    python = PYTHON
    if server == "ffs_server.py":
        from pathlib import Path
        metadata = json.loads(Path(os.environ['RT758_FFS_ENGINE'] + '.meta.json').read_text())
        default = str(astra_config.ROOT / '.venv_ffs/bin/python') if metadata.get('trt_version','').startswith('10.') else PYTHON
        python = os.environ.get('RT758_FFS_PYTHON', default)
    _proc = subprocess.Popen([python, "-I", os.path.join(os.path.dirname(os.path.abspath(__file__)), server), SOCK], env=clean,
                             stdout=open(astra_config.OUT / "stereo.log", "w"), stderr=subprocess.STDOUT)


def _connect(sock=None):
    try:
        return Client(sock or SOCK, family="AF_UNIX")
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def disparity(left, right, iters=32, hiera=False, wait=90.0, backend=None):
    """Disparity [px] of a rectified pair (uint8 h x w x 3 each), left eye."""
    global _observer_proc
    separate_fs = backend == 'fs' and os.environ.get('RT758_DEPTH') == 'ffs'
    sock = SOCK + '_head_fs' if separate_fs else SOCK
    conn, t0 = _connect(sock), time.time()
    while conn is None:
        if separate_fs:
            if _observer_proc is None or _observer_proc.poll() is not None:
                clean = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','LD_LIBRARY','CARB','EXP_PATH','ISAAC'))}
                with open(astra_config.OUT/'head_fs.log','w') as log:
                    _observer_proc = subprocess.Popen([PYTHON, '-I', os.path.join(os.path.dirname(__file__), 'stereo_server.py'), sock],
                        env=clean, stdout=log, stderr=subprocess.STDOUT)
        else:
            start()
        if time.time() - t0 > wait:
            raise RuntimeError("stereo server did not come up (see /tmp/rt758_stereo.log)")
        time.sleep(0.2)
        conn = _connect(sock)
    h, w = left.shape[:2]
    with conn:
        conn.send_bytes(json.dumps({"h": h, "w": w, "iters": iters, "hiera": hiera}).encode())
        conn.send_bytes(np.ascontiguousarray(left, np.uint8).tobytes())
        conn.send_bytes(np.ascontiguousarray(right, np.uint8).tobytes())
        if not conn.poll(wait):
            raise TimeoutError('Stereo response timed out')
        return np.frombuffer(conn.recv_bytes(), np.float32).reshape(h, w)


def depth(left, right, K, baseline, **kw):
    """Metric depth [m] of the left eye (NaN where unmatched)."""
    d = disparity(left, right, **kw)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(d > 0.5, K[0, 0] * baseline / d, np.nan)
