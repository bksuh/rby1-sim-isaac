"""Submit a run to the open simulator (final/dev_server.py) and print its report when it ends.
  python3 final/dev_job.py POLICY.py [--seed N] [--steps N] [--calibrate] [--out DIR]"""
import argparse
import json
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("module")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--steps", type=int, default=1800)
ap.add_argument("--calibrate", action="store_true")
ap.add_argument("--test", action="store_true", help="test run: zero hidden offsets, no calibration; with --only the pair is laid out at random from the seed")
ap.add_argument("--only", default="", help="test runs: keep one pair on the table (round, square, d_flat, keyed, dual)")
ap.add_argument("--out", default="/tmp/rt758_dev")
ap.add_argument("--bench", action="store_true", help="MODULE is a bench script: run(bench, job) inside the simulator (datagen.py)")
ap.add_argument("--arg", action="append", default=[], help="key=value for a bench script (repeatable)")
args = ap.parse_args()
jobs = Path(args.out) / "jobs"
jobs.mkdir(parents=True, exist_ok=True)
name = time.strftime("%Y%m%d-%H%M%S") + f"-{time.time_ns() % 1000000:06d}"
tmp = jobs / f".{name}.json"
tmp.write_text(json.dumps({"module": str(Path(args.module).resolve()), "seed": args.seed, "steps": args.steps, "calibrate": args.calibrate, "only": args.only, "test": args.test,
                          "type": "bench" if args.bench else "policy", **dict(a.split("=", 1) for a in args.arg)}))
tmp.rename(jobs / f"{name}.json")
print(f"submitted {name}; waiting for the simulator...", flush=True)
result = jobs / f"{name}.txt"
while not result.exists():
    time.sleep(0.5)
print(result.read_text())
