"""Development harness for the final project: the course bench (headless) with the policy in a SPAWNED process (as in the course's _2_scene.py: the policy imports cv2/scipy, which
crash inside Kit), no GUI clock. The harness knows the injected offsets and part poses and hands them to the policy's report() at the end, for evaluation only.
  RT758=/home/hyoseok/rt758-assembly /isaac-sim/python.sh -u final/dev_run.py POLICY.py [--seed N] [--steps N] [--out DIR] [--gui]
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("RT758", "/home/hyoseok/rt758-assembly")) / "sim"
HERE = Path(__file__).resolve().parent


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600, help="policy steps (1/30 s of simulation each)")
    ap.add_argument("--out", default="/tmp/rt758_dev")
    ap.add_argument("--gui", action="store_true", help="open the Isaac Sim window to watch (DISPLAY must be set); slower than headless")
    args = ap.parse_args()
    args.module = str(Path(args.module).resolve())      # before the chdir into the course folder
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    os.environ.setdefault("ISAAC_ROOT", "/isaac-sim")
    Path(args.out).mkdir(parents=True, exist_ok=True)
    scene = __import__("_2_scene")
    app = scene.launch(not args.gui)
    bench = scene.Bench(app, seed=args.seed)
    ctx = mp.get_context("spawn")
    sim_pipe, team_pipe = ctx.Pipe()
    import dev_worker
    worker = ctx.Process(target=dev_worker.serve, args=(team_pipe, args.module, str(HERE)), daemon=True)
    worker.start()
    team_pipe.close()
    t0 = time.time()
    done = 0
    for done in range(1, args.steps + 1):
        sim_pipe.send(bench.observe())
        cmd = sim_pipe.recv()
        finished = cmd.pop("__done__", False)
        bench.command(cmd)
        bench.step()
        if finished:
            break
    wall = time.time() - t0
    print(f"{done} policy steps in {wall:.1f} s wall ({done / wall:.1f} steps/s, sim time {bench.ticks / 120:.1f} s)", flush=True)
    from isaacsim.core.prims import RigidPrim
    parts = {}
    for name in scene.__dict__.get("PARTS", None) or __import__("layout").PARTS:
        view = RigidPrim("/World/Parts/" + name)
        view.initialize()
        pos, quat = view.get_world_poses()
        parts[name] = {"pos": [float(v) for v in pos[0]], "quat": [float(v) for v in quat[0]]}
    sim_pipe.send({"__report__": ({"names": list(bench.names), "bias": [float(b) for b in bench.bias], "parts": parts}, args.out)})
    print(sim_pipe.recv(), flush=True)
    worker.terminate()
    app.close()


if __name__ == "__main__":
    main()
