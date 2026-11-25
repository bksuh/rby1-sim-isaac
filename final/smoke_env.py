"""Smoke test of the course environment (github.com/yuri7579/RT758-RBY1-Assembly, sim/): headless, builds the bench, steps it, saves the three camera views.
  RT758=/home/hyoseok/rt758-assembly /isaac-sim/python.sh -u final/smoke_env.py [out_dir]
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RT758", "/home/hyoseok/rt758-assembly")) / "sim"
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_smoke")
OUT.mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(ROOT))
os.chdir(ROOT)
os.environ.setdefault("ISAAC_ROOT", "/isaac-sim")

import numpy as np  # noqa: E402

scene = __import__("_2_scene")
app = scene.launch(True)
bench = scene.Bench(app, seed=1)
for _ in range(10):
    bench.step()
obs = bench.observe()
print("joints", len(obs["q"]), "time", obs["time"], flush=True)
print("K head", np.round(obs["K"]["head"], 1).tolist(), flush=True)
print("bias (deg, finger m)", {n: round(float(b), 5) for n, b in zip(bench.names, bench.bias)}, flush=True)
from PIL import Image  # noqa: E402
for name, img in obs["rgb"].items():
    Image.fromarray(img).save(OUT / f"{name}.png")
    print("saved", OUT / f"{name}.png", img.shape, float(img.mean()), flush=True)
app.close()
