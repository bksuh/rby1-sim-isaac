"""Client of the motion planning service (motion_server.py): call("schedule", ...) runs motion.schedule(...) in the planner process and returns its result.
One connection per call; the server is started on first use (Isaac's python, outside the Kit process: Pinocchio / hpp-fcl load there)."""
import os
import pickle
import subprocess
import time
from multiprocessing.connection import Client
import astra_config

SOCK = os.environ.get("RT758_MOTION_SOCK", "/tmp/rt758_motion.sock")
HERE = os.path.dirname(os.path.abspath(__file__))
RT758 = os.environ.get("RT758", "/home/hyoseok/rt758-assembly")
_proc = None


def start():
    global _proc
    if (_proc is not None and _proc.poll() is None) or _connect() is not None:      # alive (a killed server is started again)
        return
    keep = ("HOME", "USER", "PATH", "DISPLAY", "LANG")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    env.update(PYTHONPATH=f"{RT758}/sim:{HERE}", RT758=RT758)
    _proc = subprocess.Popen([os.environ["RT758_MOTION_PYTHON"], os.path.join(HERE, "motion_server.py"), SOCK], env=env,
                             stdout=open(astra_config.OUT / "motion.log", "w"), stderr=subprocess.STDOUT)


def _connect():
    try:
        return Client(SOCK, family="AF_UNIX")
    except (FileNotFoundError, ConnectionRefusedError):
        return None


def call(fn, *args, wait=60.0, **kw):
    conn, t0 = _connect(), time.time()
    while conn is None:
        if _proc is not None and _proc.poll() is not None:
            raise RuntimeError(f"motion server exited ({_proc.returncode}); see {astra_config.OUT / 'motion.log'}")
        start()
        if time.time() - t0 > wait:
            raise RuntimeError(f"motion server did not come up; see {astra_config.OUT / 'motion.log'}")
        time.sleep(0.2)
        conn = _connect()
    with conn:
        conn.send_bytes(pickle.dumps((fn, args, kw)))
        if not conn.poll(wait):
            raise TimeoutError(f'motion request timed out: {fn}')
        status, res = pickle.loads(conn.recv_bytes())
    if status != "ok":
        raise RuntimeError("motion server: " + res)
    return res
