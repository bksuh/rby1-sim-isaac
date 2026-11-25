"""Dev policy: visit calibration poses, collect marker views from the three cameras, estimate the joint zero offsets (calib.py), report against the injected truth."""
import numpy as np

import calib
import kin
from rig import HOME

RNG = np.random.default_rng(5)
RANGES = {**{f"torso_{i}": 0.10 for i in (1, 2, 3, 4, 5)}, "torso_0": 0.05, "head_0": 0.35, "head_1": 0.20,
          **{f"{s}_arm_{i}": r for s in ("left", "right") for i, r in enumerate((0.25, 0.25, 0.30, 0.30, 0.35, 0.30, 0.40))}}
N_POSES, MOVE, SETTLE = int(__import__("os").environ.get("CAL_POSES", "30")), 24, 8
WAYPOINTS = [dict(HOME)] + [{n: HOME.get(n, 0.0) + RNG.uniform(-r, r) for n, r in RANGES.items()} for _ in range(N_POSES)]
state = {"i": 0, "t": 0, "prev": dict(HOME), "views": [], "result": None, "q0": None}


def act(obs):
    if state["result"] is not None:
        return {"__done__": True}
    i, t = state["i"], state["t"]
    target = WAYPOINTS[i]
    if state["q0"] is None:
        state["q0"] = dict(obs["q"])
    # ramp from the previous waypoint to this one, then settle, then look
    a = min(1.0, t / MOVE)
    cmd = {n: state["prev"].get(n, HOME.get(n, 0.0)) + a * (target[n] - state["prev"].get(n, HOME.get(n, 0.0))) for n in target}
    if t == MOVE + SETTLE:
        q = dict(obs["q"])
        for key in ("head", "left", "right"):
            found = calib.detect(obs["rgb"][key])
            if found:
                state["views"].append((key, obs["K"][key], q, found))
        state["prev"], state["i"], state["t"] = target, i + 1, 0
        if state["i"] >= len(WAYPOINTS):
            state["result"] = calib.estimate(state["views"])
        return cmd
    state["t"] += 1
    return cmd


def report(truth, out):
    off, before, after = state["result"]
    true = dict(zip(truth["names"], truth["bias"]))
    err = np.array([off[n] - true[n] for n in kin.ROTARY])
    t0 = np.array([true[n] for n in kin.ROTARY])
    lines = [f"views: {len(state['views'])} ({sum(len(v[3]) for v in state['views'])} markers); reprojection rms {before:.2f} px -> {after:.2f} px",
             f"true offsets rms {np.degrees(np.sqrt(np.mean(t0 ** 2))):.3f} deg -> error after estimation rms {np.degrees(np.sqrt(np.mean(err ** 2))):.3f} deg, worst {np.degrees(np.abs(err).max()):.3f} deg"]
    # what matters: where the cameras / hands really are against where the compensated kinematics put them, at the visited poses
    errs = {k: [] for k in ("head", "left", "right")}
    for w in WAYPOINTS:
        q_true = {n: w.get(n, 0.0) for n in kin.ROTARY}
        q_est = {n: q_true[n] + true[n] - off[n] for n in kin.ROTARY}                  # what the controller would use: reported minus estimated offset
        q_rep = {n: q_true[n] + true[n] for n in kin.ROTARY}                            # nothing compensated
        for k in errs:
            T = kin.CHAINS[k].pose(q_true)[:3, 3]
            errs[k].append((np.linalg.norm(kin.CHAINS[k].pose(q_rep)[:3, 3] - T), np.linalg.norm(kin.CHAINS[k].pose(q_est)[:3, 3] - T)))
    for k, v in errs.items():
        v = np.array(v) * 1000
        lines.append(f"  {k:5s} position error without / with the estimate: rms {np.sqrt(np.mean(v[:, 0] ** 2)):.1f} / {np.sqrt(np.mean(v[:, 1] ** 2)):.1f} mm, worst {v[:, 0].max():.1f} / {v[:, 1].max():.1f} mm")
    lines += [f"  {n:12s} true {np.degrees(true[n]):+6.3f}  estimated {np.degrees(off[n]):+6.3f}" for n in kin.ROTARY]
    return "\n".join(lines)
