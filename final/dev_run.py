"""Development harness for the final project: the course bench (headless) with the policy in a SPAWNED process (as in the course's _2_scene.py: the policy imports cv2/scipy, which
crash inside Kit), no GUI clock. The harness knows the injected offsets and part poses and hands them to the policy's report() at the end, for evaluation only.
  RT758=/home/hyoseok/rt758-assembly /isaac-sim/python.sh -u final/dev_run.py POLICY.py [--seed N] [--steps N] [--out DIR] [--gui]
To keep the simulator open between runs, use final/dev_server.py (it reuses the functions here).
"""
import argparse
import multiprocessing as mp
import os
import sys
import time
from pathlib import Path
import astra_config

ROOT = Path(os.environ.get("RT758", "/home/hyoseok/rt758-assembly")) / "sim"
HERE = Path(__file__).resolve().parent


def prepare(out, seed, calibrate=False, test=False):
    """Environment the policy process inherits: offsets cached per seed (the scene draws them from the seed), the seed for dev file names.
    test=True: the hidden offsets are zero (reset) and the policy skips calibration (RT758_NO_CALIB)."""
    Path(out).mkdir(parents=True, exist_ok=True)
    (Path(out) / "ABORT").unlink(missing_ok=True)               # a Stop pressed while nothing ran must not end this run
    cache = Path(out) / f"offsets_seed{seed}.json"
    if calibrate:
        cache.unlink(missing_ok=True)
    os.environ["RT758_CALIB_CACHE"] = str(cache)
    os.environ["RT758_SEED"] = str(seed)
    os.environ.pop("RT758_NO_CALIB", None)
    if test:
        os.environ["RT758_NO_CALIB"] = "1"


def clear_live(live):
    """Empty the dashboard folder for a new run (the dashboard itself stays)."""
    live.mkdir(parents=True, exist_ok=True)
    for f in live.iterdir():
        if f.name != "dashboard.pid":
            f.unlink(missing_ok=True)
    os.environ["RT758_LIVE"] = str(live)


def start_dashboard(live):
    """The dashboard window (final/dashboard.py, system python3 with PyQt5) on the live folder; the previous one is closed."""
    import subprocess
    live.mkdir(parents=True, exist_ok=True)
    pid = live / "dashboard.pid"
    if pid.exists():
        try:
            os.kill(int(pid.read_text()), 15)
        except (ProcessLookupError, ValueError):
            pass
    clear_live(live)
    clean = {k: v for k, v in os.environ.items() if k in ("DISPLAY", "HOME", "USER", "XAUTHORITY", "XDG_RUNTIME_DIR", "LANG")}     # not Isaac's PYTHONPATH / PYTHONHOME
    dash = subprocess.Popen(["/usr/bin/python3", str(HERE / "dashboard.py"), str(live)], env={**clean, "PATH": "/usr/bin:/bin"}, start_new_session=True)
    pid.write_text(str(dash.pid))


def reset(bench, seed, only=None, test=False):
    """Put an open bench into the state a fresh Bench(seed) starts in: the course's restore() re-lays the parts from the rng and homes the robot; the rng is re-seeded first and the
    offsets drawn after the layout, in Bench.__init__'s order, so the layout and the offsets are those of `seed`.
    only="round" (test runs): every other part is parked far behind the robot, gravity off, so the table holds just that one pair.
    test=True: no hidden offsets; with `only`, the pair lies face down or on a side at a random spot and turn in its zone (drawn from the seed: every seed a new layout)."""
    import numpy as np
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    views = {n: RigidPrim("/World/Parts/" + n) for n in PARTS}
    for v in views.values():
        v.initialize()
        v.enable_gravities()
    bench.rng = np.random.default_rng(seed)
    bench.restore()
    amplitudes = [0.0003 if n.startswith("gripper") else np.deg2rad(1.) for n in bench.names]
    bench.bias = bench.rng.uniform(-1., 1., len(bench.names)) * amplitudes
    if test:
        bench.bias = np.zeros(len(bench.names))
    if only and test:
        from layout import PICKUP, TABLE, body_corners
        from scipy.spatial.transform import Rotation
        rng = np.random.default_rng(1000 + seed)
        for role, (xmin, xmax, ymin, ymax) in PICKUP.items():
            name = f"{only}_{role}"
            rest = ["x180", "x90", "x-90", "y90", "y-90"][rng.integers(5)]                                         # face down or on one of the four sides
            R = Rotation.from_euler("z", rng.uniform(-np.pi, np.pi)) * Rotation.from_euler(rest[0], float(rest[1:]), degrees=True)
            c = R.apply(body_corners(name))
            lo, hi = c.min(axis=0), c.max(axis=0)
            xy = rng.uniform([xmin - lo[0] + .01, ymin - lo[1] + .01], [xmax - hi[0] - .01, ymax - hi[1] - .01])
            views[name].set_world_poses(np.array([[*xy, TABLE - lo[2] + .001]], np.float32), np.array([R.as_quat()[[3, 0, 1, 2]]], np.float32))
            views[name].set_velocities(np.zeros((1, 6), np.float32))
    if only:
        for i, n in enumerate(n for n in PARTS if not n.startswith(only + "_")):
            views[n].disable_gravities()
            views[n].set_world_poses(np.array([[-3.0, -2.0 + 0.3 * i, 0.5]], np.float32))
            views[n].set_velocities(np.zeros((1, 6), np.float32))
        bench.advance(10)
        for _ in range(6):
            bench.world.render()


def run(bench, module, steps, out):
    """One policy run on the bench (policy in a fresh spawned process, so edited code is picked up); returns the summary and the policy's report text."""
    from isaacsim.core.prims import RigidPrim
    from layout import PARTS
    ctx = mp.get_context("spawn")
    sim_pipe, team_pipe = ctx.Pipe()
    import dev_worker
    worker = ctx.Process(target=dev_worker.serve, args=(team_pipe, module, str(HERE)), daemon=True)
    worker.start()
    team_pipe.close()
    t0, t_sim = time.time(), bench.ticks
    done = 0
    import numpy as np
    names = list(bench.names)
    tgt = {n: float(v) for n, v in zip(names, bench.arm.get_joint_positions()[0] + bench.bias)}
    part_views = {n: RigidPrim("/World/Parts/" + n) for n in PARTS}
    for pv in part_views.values():
        pv.initialize()
    trace = []                                            # (time, targets, actual) in encoder coordinates: <out>/trace.npz shows where the body sags or drops
    import job_control

    def receive():
        while not sim_pipe.poll(.1):
            job_control.check()
        job_control.check()
        return sim_pipe.recv()

    try:
        for done in range(1, steps + 1):
            job_control.check('policy step',bench.ticks)
            sim_pipe.send(bench.observe())
            cmd = receive()
            finished = cmd.pop("__done__", False)
            bench.command(cmd)
            tgt.update({k: float(v) for k, v in cmd.items()})
            bench.step()
            if finished or (done % 15 == 0 and (Path(out) / "ABORT").exists()):    # dashboard Stop: end the run here (the report still comes)
                finished = True
            trace.append((bench.ticks / 120, [tgt[n] for n in names], bench.arm.get_joint_positions()[0] + bench.bias,
                          [pv.get_world_poses()[0][0] for pv in part_views.values()], [pv.get_world_poses()[1][0] for pv in part_views.values()]))
            if finished:
                break
        wall = time.time() - t0
        np.savez(os.path.join(out, "trace.npz"), names=names, t=[r[0] for r in trace], target=[r[1] for r in trace], actual=[r[2] for r in trace], part_names=list(part_views), parts=[r[3] for r in trace], parts_q=[r[4] for r in trace])
        lines = [f"{done} policy steps in {wall:.1f} s wall ({done / wall:.1f} steps/s, sim time {(bench.ticks - t_sim) / 120:.1f} s)"]
        parts = {}
        for name in PARTS:
            view = RigidPrim("/World/Parts/" + name)
            view.initialize()
            pos, quat = view.get_world_poses()
            parts[name] = {"pos": [float(v) for v in pos[0]], "quat": [float(v) for v in quat[0]]}
        sim_pipe.send({"__report__": ({"names": list(bench.names), "bias": [float(b) for b in bench.bias], "parts": parts}, out)})
        lines.append(receive())
    except (EOFError, BrokenPipeError):
        lines = [f"policy process died after {done} steps (traceback above)"]
    finally:
        worker.terminate()
        worker.join()
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("module")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--steps", type=int, default=600, help="policy steps (1/30 s of simulation each)")
    ap.add_argument("--out", default="/tmp/rt758_dev")
    ap.add_argument("--gui", action="store_true", help="open the Isaac Sim window and the dashboard to watch (DISPLAY must be set); slower than headless")
    ap.add_argument("--calibrate", action="store_true", help="calibrate even when offsets fitted on an earlier run of this seed are cached")
    args = ap.parse_args()
    args.module = str(Path(args.module).resolve())      # before the chdir into the course folder
    sys.path.insert(0, str(ROOT))
    os.chdir(ROOT)
    os.environ.setdefault("ISAAC_ROOT", "/isaac-sim")
    prepare(args.out, args.seed, args.calibrate)
    if args.gui:
        start_dashboard(Path(args.out) / "live")
    scene = __import__("_2_scene")
    app = scene.launch(not args.gui)
    bench = scene.Bench(app, seed=args.seed)
    print(run(bench, args.module, args.steps, args.out), flush=True)
    app.close()


if __name__ == "__main__":
    main()
