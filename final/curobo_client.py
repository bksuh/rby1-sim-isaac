"""Client of the cuRobo planning service (curobo_server.py): scene(parts, ignore) and plan(q, goals). JSON over a Unix socket, one connection per call; the
server is started on first use (start() early: building and warming it takes ~40 s)."""
import json
import os
import subprocess
import time
from multiprocessing.connection import Client

import numpy as np

SOCK = os.environ.get("RT758_CUROBO_SOCK", "/tmp/rt758_curobo.sock")
PYTHON = os.environ.get("RT758_CUROBO_PYTHON", "/home/hyoseok/curobo/.venv/bin/python")
HERE = os.path.dirname(os.path.abspath(__file__))
_proc = None


def start():
    global _proc
    if (_proc is not None and _proc.poll() is None) or _connect() is not None:
        return
    keep = ("HOME", "USER", "PATH", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    _proc = subprocess.Popen([PYTHON, os.path.join(HERE, "curobo_server.py"), SOCK], env=env, start_new_session=True,
                             stdout=open("/tmp/rt758_curobo.log", "w"), stderr=subprocess.STDOUT)


def _connect():
    try:
        return Client(SOCK, family="AF_UNIX")
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def _call(req, wait=180.0):
    conn, t0 = _connect(), time.time()
    while conn is None:
        start()
        if time.time() - t0 > wait:
            raise RuntimeError("cuRobo server did not come up (see /tmp/rt758_curobo.log)")
        time.sleep(0.5)
        conn = _connect()
    with conn:
        conn.send_bytes(json.dumps(req).encode())
        return json.loads(conn.recv_bytes())


def scene(parts, ignore=()):
    """Every part where it lies now ({name: 4x4}), minus the ones the next motions may touch."""
    return _call({"fn": "scene", "parts": {k: np.asarray(v).tolist() for k, v in parts.items()}, "ignore": list(ignore)})


def plan(q, goals, attempts=4):
    """Collision-free path from joint values q to the tool poses goals {"ee_left": 4x4, "ee_right": 4x4}: (joint names, dt, positions [T x n]) or None."""
    r = _call({"fn": "plan", "q": {k: float(v) for k, v in q.items()}, "goals": {k: np.asarray(v).tolist() for k, v in goals.items()}, "attempts": attempts})
    if not r.get("ok"):
        return None
    return r["names"], r["dt"], np.array(r["pos"]), r["ms"]


LAST = {}


def plan_js(q, goal, attempts=8):
    """Collision-free path from joint values q to the joint values goal (joints not named keep q): (names, dt, positions, ms) or None (LAST: why)."""
    r = _call({"fn": "plan_js", "q": {k: float(v) for k, v in q.items()}, "goal": {k: float(v) for k, v in goal.items()}, "attempts": attempts})
    LAST.clear()
    LAST.update(r)
    if not r.get("ok"):
        return None
    return r["names"], r["dt"], np.array(r["pos"]), r["ms"]


def ik(q, goals):
    """Joint values reaching the tool poses goals {"ee_left": 4x4, "ee_right": 4x4} (global, collision free), or None. q seeds the locked joints."""
    r = _call({"fn": "ik", "q": {k: float(v) for k, v in q.items()}, "goals": {k: np.asarray(v).tolist() for k, v in goals.items()}})
    if not r.get("ok"):
        return None
    return dict(zip(r["names"], r["q"]))


def valid(qs):
    """[bool]: each joint configuration (dict) collision free for cuRobo (scene and self)?"""
    r = _call({"fn": "valid", "qs": [{k: float(v) for k, v in c.items()} for c in qs]})
    return r.get("valid")
