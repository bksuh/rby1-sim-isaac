"""cuRobo planning service for the RB-Y1 (its own venv: /home/hyoseok/curobo/.venv): collision-free whole-body paths (torso_1..3 + both arms; wheels, head,
torso_0/4/5 and fingers locked as in the working posture) among the table, the bin walls and every part, as boxes. One JSON request per connection:
  {"fn": "scene", "parts": {name: 4x4 list}, "ignore": [names]}          -> {"ok": true, "n": boxes}
  {"fn": "plan", "q": {joint: rad}, "goals": {"ee_left": 4x4, "ee_right": 4x4}} -> {"ok": bool, "names": [...], "dt": s, "pos": [[...], ...], "ms": planning time}
  {"fn": "plan_js", "q": {joint: rad}, "goal": {joint: rad}}                -> the same, to a joint configuration
Built and warmed once at start (~40 s); a plan then takes tens of ms.
  /home/hyoseok/curobo/.venv/bin/python final/curobo_server.py SOCK"""
import json
import os
import sys
import time
from multiprocessing.connection import Listener
from pathlib import Path

import numpy as np
import torch
import yaml
from scipy.spatial.transform import Rotation as R

from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
from curobo.scene import Scene
from curobo.types import GoalToolPose, JointState, Pose

HERE = Path(__file__).resolve().parent
TABLE = 0.780
BIN_C, BIN_S = (0.705, 0.0), (0.220, 0.360)
SIZE = {"socket": (0.084, 0.066, 0.039), "peg": (0.072, 0.054, 0.051)}
CENTRE = {"socket": 0.0195, "peg": 0.0255}
MARGIN = 0.005                                                  # cuRobo plans 5 mm clear of the parts (its own activation distance adds more); our checker re-checks every path at 15 mm, then 5 mm
LOCK = ["right_wheel", "left_wheel", "torso_0", "torso_4", "torso_5", "head_0", "head_1",
        "gripper_finger_r1", "gripper_finger_r2", "gripper_finger_l1", "gripper_finger_l2"]


def box(name, T, dims):
    x, y, z, w = R.from_matrix(np.asarray(T)[:3, :3]).as_quat()
    return {"dims": list(dims), "pose": [*np.asarray(T)[:3, 3].tolist(), w, x, y, z]}


def tr(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


ENV = {
    "table": box("table", tr(0.57, 0.0, TABLE - 0.022), (0.61, 0.88, 0.044)),
    "bin_near": box("bin_near", tr(BIN_C[0] - BIN_S[0] / 2 + 0.003, 0.0, TABLE + 0.023), (0.006, BIN_S[1], 0.046)),
    "bin_far": box("bin_far", tr(BIN_C[0] + BIN_S[0] / 2 - 0.003, 0.0, TABLE + 0.023), (0.006, BIN_S[1], 0.046)),
    "bin_left": box("bin_left", tr(BIN_C[0], BIN_S[1] / 2 - 0.003, TABLE + 0.023), (BIN_S[0], 0.006, 0.046)),
    "bin_right": box("bin_right", tr(BIN_C[0], -BIN_S[1] / 2 + 0.003, TABLE + 0.023), (BIN_S[0], 0.006, 0.046)),
}


def scene_of(parts, ignore):
    cub = dict(ENV)
    for n, T in parts.items():
        if n in ignore:
            continue
        kind = n.rsplit("_", 1)[1]
        Tc = np.asarray(T) @ tr(0, 0, CENTRE[kind])
        cub[n] = box(n, Tc, [v + 2 * MARGIN for v in SIZE[kind]])          # parts bigger by MARGIN on every side: the arms keep clear
    return Scene.create({"cuboid": cub})


def pose(T):
    T = np.asarray(T)
    x, y, z, w = R.from_matrix(T[:3, :3]).as_quat()
    return Pose.from_list([*T[:3, 3].tolist(), w, x, y, z])


def main():
    sock = sys.argv[1]
    work = json.load(open(HERE / "curobo" / "work.json"))["WORK"]
    cfg = yaml.safe_load(open(HERE / "curobo" / "rby1.yml"))
    cfg["kinematics"]["lock_joints"] = {j: float(work.get(j, 0.0)) for j in LOCK}
    planner = MotionPlanner(MotionPlannerCfg.create(robot=cfg, scene_model={"cuboid": ENV}, collision_cache={"cuboid": 24}, use_cuda_graph=True))
    planner.warmup(enable_graph=True, num_warmup_iterations=3)
    names = list(planner.joint_names)
    if os.path.exists(sock):
        os.unlink(sock)
    lst = Listener(sock, family="AF_UNIX")
    print("ready", names, flush=True)
    last_scene, last_scene_count = None, 0
    while True:
        conn = lst.accept()
        try:
            req = json.loads(conn.recv_bytes())
            if req["fn"] == "scene":
                ignored = set(req.get('ignore',[]))
                visible = {n:T for n,T in req.get('parts',{}).items() if n not in ignored}
                cached = visible == last_scene
                if not cached:
                    sc = scene_of(visible,set())
                    planner.update_world(sc)
                    last_scene, last_scene_count = visible, len(sc.cuboid)
                res = {"ok": True, "n": last_scene_count, "cached": cached}
            elif req["fn"] == "valid":                                  # are these joint configurations collision free (scene + self)?
                X = torch.tensor([[c[n] for n in names] for c in req["qs"]], device="cuda", dtype=torch.float32)
                ok_ = planner.graph_planner.check_samples_feasibility(X)
                res = {"ok": True, "valid": [bool(v) for v in ok_.reshape(-1).tolist()]}
            elif req["fn"] == "ik":                                     # global IK (many GPU seeds), collision free with the scene and itself
                q = req["q"]
                start = JointState.from_position(torch.tensor([[q[n] for n in names]], device="cuda", dtype=torch.float32), joint_names=names)
                goal = GoalToolPose.from_poses({k: pose(v) for k, v in req["goals"].items()})
                t0 = time.time()
                r_ = planner.ik_solver.solve_pose(goal, current_state=start)
                torch.cuda.synchronize()
                ms = (time.time() - t0) * 1000
                if bool(r_.success.reshape(-1)[0]):
                    js = r_.js_solution
                    jn = list(js.joint_names or names)
                    res = {"ok": True, "names": jn, "q": js.position.reshape(-1, len(jn))[0].cpu().numpy().round(6).tolist(), "ms": ms}
                else:
                    res = {"ok": False, "ms": ms}
            elif req["fn"] == "plan_js":                                # to a joint configuration (the next leg starts exactly there)
                q, g = req["q"], req["goal"]
                start = JointState.from_position(torch.tensor([[q[n] for n in names]], device="cuda", dtype=torch.float32), joint_names=names)
                goal = JointState.from_position(torch.tensor([[g.get(n, q[n]) for n in names]], device="cuda", dtype=torch.float32), joint_names=names)
                t0 = time.time()
                out = planner.plan_cspace(goal, start, max_attempts=int(req.get("attempts", 4)))
                torch.cuda.synchronize()
                ms = (time.time() - t0) * 1000
                if out is not None and bool(out.success.any()):
                    traj = out.get_interpolated_plan()
                    jn = list(traj.joint_names or names)
                    res = {"ok": True, "names": jn, "dt": float(traj.dt.reshape(-1)[0].item()),
                           "pos": traj.position.reshape(-1, len(jn)).cpu().numpy().round(6).tolist(), "ms": ms}
                else:
                    st = getattr(out, "status", None)
                    try:
                        cs = planner.trajopt_solver.check_constraints(start) if hasattr(planner, "trajopt_solver") else None
                    except Exception:                                   # noqa: BLE001
                        cs = None
                    res = {"ok": False, "ms": ms, "status": f"{st}; start check {cs}"}
            elif req["fn"] == "plan":
                q = req["q"]
                start = JointState.from_position(torch.tensor([[q[n] for n in names]], device="cuda", dtype=torch.float32), joint_names=names)
                goal = GoalToolPose.from_poses({k: pose(v) for k, v in req["goals"].items()})
                t0 = time.time()
                out = planner.plan_pose(goal, start, max_attempts=int(req.get("attempts", 4)))
                torch.cuda.synchronize()
                ms = (time.time() - t0) * 1000
                if out is not None and bool(out.success.any()):
                    traj = out.get_interpolated_plan()
                    jn = list(traj.joint_names or names)                # the trajectory carries every joint (locked ones too)
                    res = {"ok": True, "names": jn, "dt": float(traj.dt.reshape(-1)[0].item()),
                           "pos": traj.position.reshape(-1, len(jn)).cpu().numpy().round(6).tolist(), "ms": ms}
                else:
                    res = {"ok": False, "ms": ms, "status": str(getattr(out, "status", None))}
            else:
                res = {"ok": False, "error": "unknown fn"}
        except Exception as e:                                          # noqa: BLE001
            res = {"ok": False, "error": repr(e)}
        try:
            conn.send_bytes(json.dumps(res).encode())
        except (EOFError, OSError):
            pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
