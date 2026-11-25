"""Dev policy: go to the scan posture and save what the scan needs (head image, K, camera pose from the estimated joints) with the true part poses, for offline work on scan.py.
Writes <out>/scanlog_seed<N>.npz."""
import os

import numpy as np

import kin
from robot import SCAN, WORK, Robot

ROBOT = Robot()
SAVED = {}


def flow():
    yield from ROBOT.move(dict(WORK), steps=90, settle=10)
    yield from ROBOT.calibrate(12)
    yield from ROBOT.move(dict(SCAN), steps=60, settle=30)
    SAVED.update(rgb=ROBOT.obs["rgb"]["head"].copy(), K=ROBOT.obs["K"]["head"], T_cam=kin.camera_pose("head", ROBOT.q_est()))
    yield {}


GEN = flow()


def act(obs):
    ROBOT.obs = obs
    try:
        return next(GEN)
    except StopIteration:
        return {"__done__": True}


def report(truth, out):
    names = sorted(truth["parts"])
    np.savez(out / f"scanlog_seed{os.environ.get('RT758_SEED', 'x')}.npz", **SAVED, names=np.array(names),
             pos=np.array([truth["parts"][n]["pos"] for n in names]), quat=np.array([truth["parts"][n]["quat"] for n in names]))
    return f"saved {len(names)} true part poses"
