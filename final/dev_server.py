"""The simulator stays open: Isaac Sim (window) and the dashboard start once, then every job resets the bench to its seed (the course's restore(): parts re-laid, robot homed,
offsets of that seed) and runs the policy in a fresh process (edited code is picked up). Jobs come from final/dev_job.py through files in <out>/jobs.
  DISPLAY=:1 RT758=/home/hyoseok/rt758-assembly /isaac-sim/python.sh -u final/dev_server.py [--headless] [--out DIR]
  python3 final/dev_job.py final/policy_pair.py --seed 4            (prints the report when the run ends)
"""
import argparse
import importlib.util
import json
import os
import sys
import time
import traceback
from pathlib import Path

import dev_run


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/tmp/rt758_dev")
    ap.add_argument("--headless", action="store_true")
    args = ap.parse_args()
    sys.path.insert(0, str(dev_run.ROOT))
    sys.path.insert(1, str(dev_run.HERE))                # final/ modules (kin, ik, robot) for bench scripts
    os.chdir(dev_run.ROOT)
    os.environ.setdefault("ISAAC_ROOT", "/isaac-sim")
    jobs = Path(args.out) / "jobs"
    jobs.mkdir(parents=True, exist_ok=True)
    import job_control
    job_control.recover_interrupted(jobs)
    live = Path(args.out) / "live"
    if not args.headless:
        dev_run.start_dashboard(live)
    scene = __import__("_2_scene")
    app = scene.launch(args.headless)
    import turbo_dynamics
    bench = scene.Bench(app, seed=1)
    import camera_preview
    camera_preview.install(bench)
    dynamics = turbo_dynamics.apply(bench)
    print('TURBO DYNAMICS '+json.dumps(dynamics), flush=True)
    print(f"dev server ready: submit with python3 final/dev_job.py POLICY.py --seed N   (jobs folder {jobs})", flush=True)
    import rviz_live
    rviz_live.snapshot(bench, note="ready; GT meshes blue/yellow, perception green")
    Path(args.out, "ready.json").write_text(json.dumps({"pid": os.getpid(), "seed":1, "dynamics": dynamics}))
    while app.is_running():
        pending = sorted(jobs.glob("*.json"))
        if not pending:
            bench.world.render()                         # keeps the window alive while idle
            time.sleep(0.03)
            continue
        job_file = pending[0]
        job = json.loads(job_file.read_text())
        running = job_file.with_suffix(".running")
        job_file.rename(running)
        if job.get("type") == "bench":                   # a bench script (e.g. datagen.py): run(bench, job) -> text, the file re-imported every job so edits apply
            print(f"job {job_file.stem}: bench script {Path(job['module']).name}", flush=True)
            try:
                from omni.ext._impl.stat_cache import reset_stat_cache
                reset_stat_cache()
                importlib.invalidate_caches()
                spec = importlib.util.spec_from_file_location("bench_script", job["module"])
                mod = importlib.util.module_from_spec(spec)
                spec.loader.exec_module(mod)
                text = str(mod.run(bench, job))
            except Exception:
                text = traceback.format_exc()
        else:
            print(f"job {job_file.stem}: {Path(job['module']).name} seed {job['seed']} steps {job['steps']}", flush=True)
            importlib.reload(dev_run)              # edited reset / run code picked up without restarting the simulator
            dev_run.prepare(args.out, job["seed"], job.get("calibrate", False), job.get("test", False))
            if not args.headless:
                dev_run.clear_live(live)
            dev_run.reset(bench, job["seed"], job.get("only"), job.get("test", False))
            text = dev_run.run(bench, job["module"], job["steps"], args.out)
        print(text, flush=True)
        tmp = jobs / f".{job_file.stem}.txt"
        tmp.write_text(text)
        tmp.rename(jobs / f"{job_file.stem}.txt")
        running.unlink(missing_ok=True)
    app.close()


if __name__ == "__main__":
    main()
