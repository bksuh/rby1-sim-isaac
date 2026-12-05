"""Client of the cuRobo planning service (curobo_server.py): scene(parts, ignore) and plan(q, goals). JSON over a Unix socket, one connection per call; the
server is started on first use (start() early: building and warming it takes ~40 s)."""
import json
import os
import subprocess
import time
import threading
from multiprocessing.connection import Client

import numpy as np
import astra_config

SOCK = os.environ.get("RT758_CUROBO_SOCK", "/tmp/rt758_curobo.sock")
PYTHON = os.environ.get("RT758_CUROBO_PYTHON", "/home/hyoseok/curobo/.venv/bin/python")
HERE = os.path.dirname(os.path.abspath(__file__))
_proc = None
_pending_scene = None
_applied_scene = None
_scene_lock = threading.RLock()
_scene_counts = {"staged": 0, "superseded": 0, "applied": 0}


def start():
    global _proc
    if (_proc is not None and _proc.poll() is None) or _connect() is not None:
        return
    keep = ("HOME", "USER", "PATH", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    _proc = subprocess.Popen([PYTHON, os.path.join(HERE, "curobo_server.py"), SOCK], env=env,
                             stdout=open(astra_config.OUT / "curobo.log", "w"), stderr=subprocess.STDOUT)


def _connect():
    try:
        return Client(SOCK, family="AF_UNIX")
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def _transport(req, wait=180.0):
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


def _call(req, wait=180.0):
    # Scene update and query form one ordered transaction. Every cuRobo entry
    # point passes here, including direct IK/valid calls outside BenchKit.
    global _pending_scene, _applied_scene
    with _scene_lock:
        if req['fn'] == 'scene':
            result = _transport(req, wait)
            if not result.get('ok'):
                raise RuntimeError('cuRobo scene update failed: '+repr(result))
            _pending_scene = None
            _applied_scene = req
            return result
        if _pending_scene is not None:
            pending = _pending_scene
            result = _transport(pending, wait)  # keep pending intact if update fails
            if not result.get('ok'):
                raise RuntimeError('cuRobo scene update failed: '+repr(result))
            _pending_scene = None
            _applied_scene = pending
            _scene_counts['applied'] += 1
        return _transport(req, wait)


def _scene_request(parts, ignore):
    return {"fn": "scene", "parts": {k: np.asarray(v).tolist() for k, v in parts.items()}, "ignore": list(ignore)}


def stage_scene(parts, ignore=()):
    """Save the newest immutable world; apply before the next cuRobo query.

    Local mesh collision checking remains synchronous in BenchKit. This only
    avoids GPU scene uploads between local motions that never query cuRobo.
    """
    global _pending_scene
    request = _scene_request(parts, ignore)
    with _scene_lock:
        replaced = _pending_scene is not None
        _pending_scene = request
        _scene_counts['staged'] += 1
        _scene_counts['superseded'] += int(replaced)
    return {'deferred': True, 'superseded': replaced}


def scene(parts, ignore=()):
    """Immediately apply a scene, superseding any pending snapshot."""
    return _call(_scene_request(parts, ignore))


def scene_counts():
    with _scene_lock:
        return dict(_scene_counts)


def valid_in_scene(parts, ignore, qs):
    """Prospective grasp world, queried atomically; restore the real world lazily."""
    global _pending_scene, _applied_scene
    requested = _scene_request(parts, ignore)
    with _scene_lock:
        original = _pending_scene if _pending_scene is not None else _applied_scene
        if original is None:
            raise RuntimeError('No current world to restore after placement preflight')
        try:
            result = _transport(requested)
            if not result.get('ok'):
                raise RuntimeError('cuRobo preflight scene failed: '+repr(result))
            _applied_scene = requested
            result = _transport({'fn':'valid','qs':[{k:float(v) for k,v in q.items()} for q in qs]})
            return result.get('valid')
        finally:
            # Even a failed query may have changed the server scene. Every
            # later ordinary query must first restore this actual snapshot.
            _pending_scene = original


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
