"""Motion planning service (motion.py in its own process): one request per connection = a pickled (function name, args, kwargs); the pickled result goes back.
  /isaac-sim/python.sh final/motion_server.py SOCK   (motion_client.py starts it)"""
import os
import pickle
import sys
import traceback
from multiprocessing.connection import Listener

import motion

sock = sys.argv[1]
if os.path.exists(sock):
    os.unlink(sock)
lst = Listener(sock, family="AF_UNIX")
print("ready (pinocchio %s)" % ("on" if motion.ik._pin is not None else "off"), flush=True)
while True:
    conn = lst.accept()
    try:
        try:
            fn, args, kw = pickle.loads(conn.recv_bytes())
            res = ("ok", getattr(motion, fn)(*args, **kw))
        except Exception:                                               # noqa: BLE001
            res = ("error", traceback.format_exc())
        conn.send_bytes(pickle.dumps(res))
    except (EOFError, OSError):
        pass
    finally:
        conn.close()
