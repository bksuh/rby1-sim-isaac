"""cuRobo check on the RB-Y1 (17 free joints: torso_1..3 + both arms; wheels, head, torso_0/4/5 and fingers locked at the working posture): the table, the bin
walls and ten part boxes as obstacles; plan the left hand from the working posture to over a socket (tool down) with the right hand kept where it is.
Prints success and the planning time after warm-up.
  /home/hyoseok/curobo/.venv/bin/python final/curobo/test_plan.py"""
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.types import GoalToolPose, JointState, Pose

HERE = Path(__file__).resolve().parent
work = json.load(open(HERE / "work.json"))
W = work["WORK"]
cfg = yaml.safe_load(open(HERE / "rby1.yml"))
LOCK = ["right_wheel", "left_wheel", "torso_0", "torso_4", "torso_5", "head_0", "head_1",
        "gripper_finger_r1", "gripper_finger_r2", "gripper_finger_l1", "gripper_finger_l2"]
cfg["kinematics"]["lock_joints"] = {j: float(W.get(j, 0.0)) for j in LOCK}

TABLE = 0.780
BIN_C, BIN_S = (0.705, 0.0), (0.220, 0.360)


def box(x, y, z, dx, dy, dz):
    return {"dims": [dx, dy, dz], "pose": [x, y, z, 1.0, 0.0, 0.0, 0.0]}


scene = {"cuboid": {
    "table": box(0.57, 0.0, TABLE - 0.022, 0.61, 0.88, 0.044),
    "bin_near": box(BIN_C[0] - BIN_S[0] / 2 + 0.003, 0.0, TABLE + 0.023, 0.006, BIN_S[1], 0.046),
    "bin_far": box(BIN_C[0] + BIN_S[0] / 2 - 0.003, 0.0, TABLE + 0.023, 0.006, BIN_S[1], 0.046),
    "bin_left": box(BIN_C[0], BIN_S[1] / 2 - 0.003, TABLE + 0.023, BIN_S[0], 0.006, 0.046),
    "bin_right": box(BIN_C[0], -BIN_S[1] / 2 + 0.003, TABLE + 0.023, BIN_S[0], 0.006, 0.046),
}}
rng = np.random.default_rng(0)
for i, (x, y) in enumerate([(0.355 + 0.15 * (c // 3), 0.095 + 0.11 * (c % 3)) for c in range(6)][:5]):
    scene["cuboid"][f"socket{i}"] = box(x, y, TABLE + 0.0195, 0.084, 0.066, 0.039)
    scene["cuboid"][f"peg{i}"] = box(x, -y, TABLE + 0.0255, 0.072, 0.054, 0.051)

if __name__ != "__main__":
    raise SystemExit
t0 = time.time()
planner = MotionPlanner(MotionPlannerCfg.create(robot=cfg, scene_model=scene, collision_cache={"cuboid": 24}, use_cuda_graph=True))
print(f"planner built in {time.time() - t0:.1f} s; dof {len(planner.joint_names)}: {planner.joint_names}; tools {planner.tool_frames}")
t0 = time.time()
planner.warmup(enable_graph=True, num_warmup_iterations=3)
print(f"warm-up {time.time() - t0:.1f} s")

q0 = torch.tensor([[W[n] for n in planner.joint_names]], device="cuda", dtype=torch.float32)
start = JointState.from_position(q0, joint_names=planner.joint_names)


def pose(T):
    T = np.asarray(T)
    from scipy.spatial.transform import Rotation as R
    x, y, z, w = R.from_matrix(T[:3, :3]).as_quat()
    return Pose.from_list([*T[:3, 3].tolist(), w, x, y, z])


for trial, (gx, gy) in enumerate([(0.42, 0.20), (0.50, 0.10), (0.36, 0.30), (0.665, 0.04)]):
    TL = np.array(work["ee_left"])
    TL[:3, 3] = [gx, gy, 0.93]                                         # over a part, tool down as in the working posture
    goal = GoalToolPose.from_poses({"ee_left": pose(TL), "ee_right": pose(work["ee_right"])})
    t0 = time.time()
    res = planner.plan_pose(goal, start, max_attempts=2)
    torch.cuda.synchronize()
    dt = time.time() - t0
    ok = res is not None and bool(res.success.any())
    n = res.get_interpolated_plan().position.shape[-2] if ok else 0
    print(f"trial {trial}: left hand to ({gx:.2f}, {gy:.2f}, 0.93): {'OK' if ok else 'FAIL'} in {dt * 1000:.0f} ms, {n} waypoints")
