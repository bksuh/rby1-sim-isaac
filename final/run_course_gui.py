"""The course's own GUI scene (practice mode, Start attempt / Prepare second attempt buttons and the 2-minute clock) with OUR policy: final/policy.py is put first on the path, the spawned
policy process imports it instead of the stub in the course folder.
  ISAAC_ROOT=/isaac-sim RT758=/home/hyoseok/rt758-assembly /isaac-sim/python.sh -u final/run_course_gui.py
"""
import os
import sys
from pathlib import Path

ROOT = Path(os.environ.get("RT758", "/home/hyoseok/rt758-assembly")) / "sim"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))      # final/policy.py before the course's policy.py
os.chdir(ROOT)
os.environ.setdefault("ISAAC_ROOT", "/isaac-sim")
os.environ["CARB_APP_PATH"] = os.environ.get("CARB_APP_PATH", "/isaac-sim/kit")      # enter_isaac() must not start a second Isaac process
scene = __import__("_2_scene")
scene.main()
