"""The policy side of the dev harness: a spawned process (like the course's team process) that imports the policy file and answers observations; a {"__report__": truth} message
asks the policy's optional report(truth, out_dir) for text (the truth is the harness's evaluation data, sent only at the end)."""
import importlib.util
import sys
from pathlib import Path


def serve(pipe, path, here):
    sys.path.insert(0, here)
    spec = importlib.util.spec_from_file_location("student_policy", path)
    policy = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(policy)
    try:
        while True:
            msg = pipe.recv()
            if isinstance(msg, dict) and "__report__" in msg:
                truth, out = msg["__report__"]
                pipe.send(policy.report(truth, Path(out)) if hasattr(policy, "report") else "")
                continue
            pipe.send(policy.act(msg))
    except EOFError:
        return
