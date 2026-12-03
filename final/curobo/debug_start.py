"""Which spheres make the working posture 'in collision' for cuRobo: sphere-box penetration (table, bin, parts) and sphere-sphere overlaps between links
that are not in the ignore list."""
import json, sys
from pathlib import Path
import numpy as np, torch, yaml
sys.argv = [sys.argv[0]]
exec(open(Path(__file__).resolve().parent / "test_plan.py").read().split("t0 = time.time()\nplanner")[0])
from curobo.motion_planner import MotionPlanner, MotionPlannerCfg
planner = MotionPlanner(MotionPlannerCfg.create(robot=cfg, scene_model=scene, collision_cache={"cuboid": 24}, use_cuda_graph=False))
q0 = torch.tensor([[W[n] for n in planner.joint_names]], device="cuda", dtype=torch.float32)
ks = planner.compute_kinematics(JointState.from_position(q0, joint_names=planner.joint_names))
S = ks.robot_spheres.reshape(-1, 4).cpu().numpy()
kin = cfg["kinematics"]
owner = []
for ln in kin["collision_link_names"]:
    owner += [ln] * len(kin["collision_spheres"][ln])
owner = owner[:len(S)]
print("spheres", len(S), "owners", len(owner))
for name, b in scene["cuboid"].items():
    c, d = np.array(b["pose"][:3]), np.array(b["dims"]) / 2
    for i, (x, y, z, r) in enumerate(S):
        if r <= 0: continue
        dd = np.maximum(np.abs(np.array([x, y, z]) - c) - d, 0)
        if np.linalg.norm(dd) < r:
            print(f"  scene: {owner[i]} sphere r={r:.3f} at {np.round([x, y, z], 3)} inside {name} by {(r - np.linalg.norm(dd)) * 1000:.0f} mm")
ign = kin.get("self_collision_ignore", {}) or {}
buf = kin.get("self_collision_buffer", {}) or {}
seen = {}
for i in range(len(S)):
    for j in range(i + 1, len(S)):
        a, b = owner[i], owner[j]
        if a == b or b in ign.get(a, []) or a in ign.get(b, []) or S[i, 3] <= 0 or S[j, 3] <= 0:
            continue
        pen = S[i, 3] + S[j, 3] + buf.get(a, 0) + buf.get(b, 0) - np.linalg.norm(S[i, :3] - S[j, :3])
        if pen > 0:
            seen[(a, b)] = max(seen.get((a, b), 0), pen)
for (a, b), pen in sorted(seen.items(), key=lambda kv: -kv[1])[:15]:
    print(f"  self: {a} x {b} overlap {pen * 1000:.0f} mm")
