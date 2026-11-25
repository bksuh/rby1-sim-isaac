"""Dev policy: calibrate (policy_calib's routine, 12 poses), then send each hand to table-top targets through IK with the offsets compensated, and report how far the hands really are."""
import os

import numpy as np

import calib
import ik
import kin
from rig import HOME

NOCAL = os.environ.get("NOCAL") == "1"
RNG = np.random.default_rng(5)
RANGES = {**{f"torso_{i}": 0.10 for i in (1, 2, 3, 4, 5)}, "torso_0": 0.05, "head_0": 0.35, "head_1": 0.20,
          **{f"{s}_arm_{i}": r for s in ("left", "right") for i, r in enumerate((0.15, 0.15, 0.20, 0.20, 0.25, 0.20, 0.30))}}
# the working posture: the torso squatted 85 % of the way to the SDK's squat (the shoulders at ~1.1 m: the arms cannot reach the table from the upright torso, and the full squat puts the hands
# into the table), the hands held above the table in front of the chest, tool pointing down (arms by IK from there)
R_DOWN = np.array([[0, -1, 0], [1, 0, 0], [0, 0, 1]], float)   # tool (-z of the ee frame) pointing down, the fingers close along the base y axis
R_SIDE = {"right": R_DOWN, "left": R_DOWN @ np.diag([-1.0, -1.0, 1.0])}       # the mirrored left arm reaches the same grasp turned 180 degrees about the tool axis
SQ = 0.85
WORK = {**HOME, "torso_1": SQ, "torso_2": -2 * SQ, "torso_3": SQ}
for _side, _sy in (("right", -1), ("left", 1)):
    _T = np.eye(4)
    _T[:3, :3], _T[:3, 3] = R_SIDE[_side], (0.40, _sy * 0.22, 1.05)
    WORK.update(ik.solve(_side, _T, WORK))
CAL = [dict(WORK)] + [{n: WORK.get(n, 0.0) + RNG.uniform(-r, r) for n, r in RANGES.items()} for _ in range(12)]
MOVE, SETTLE = 24, 8
KI = float(os.environ.get("KI", "0.12"))
# tool pointing down (tool axis = -z_ee), fingers closing along x: ee frame x = base y... a plain top-down orientation for both hands
TARGETS = [("right", (0.40, -0.20, 0.95)), ("right", (0.45, -0.28, 0.93)), ("left", (0.40, 0.20, 0.95)), ("left", (0.45, 0.28, 0.93)), ("right", (0.50, -0.10, 0.93)), ("left", (0.50, 0.10, 0.93))]
S = {"phase": "cal", "i": 0, "t": 0, "prev": dict(HOME), "wait": 90, "views": [], "off": {n: 0.0 for n in kin.ROTARY}, "goal": None, "log": [], "cmd": dict(HOME), "hold": 0}


def act(obs):
    q = dict(obs["q"])
    if S["phase"] == "cal":
        i, t = S["i"], S["t"]
        target = CAL[i]
        if i == 0 and S["wait"] > 0:                       # first the squat itself, slowly
            S["wait"] -= 1
            return {n: HOME.get(n, 0.0) + min(1.0, (90 - S["wait"]) / 85) * (WORK.get(n, 0.0) - HOME.get(n, 0.0)) for n in WORK}
        a = min(1.0, t / MOVE)
        cmd = {n: S["prev"].get(n, HOME.get(n, 0.0)) + a * (target[n] - S["prev"].get(n, HOME.get(n, 0.0))) for n in target}
        if t == MOVE + SETTLE:
            for key in ("head", "left", "right"):
                found = calib.detect(obs["rgb"][key])
                if found:
                    S["views"].append((key, obs["K"][key], q, found))
            S["prev"], S["i"], S["t"] = target, i + 1, 0
            if S["i"] >= len(CAL):
                if not NOCAL:
                    S["off"] = calib.estimate(S["views"])[0]
                S["phase"], S["i"], S["t"] = "go", 0, 0
                S["start"] = dict(q)
        else:
            S["t"] += 1
        S["cmd"] = cmd
        return cmd
    if S["phase"] == "go":
        if S["i"] >= len(TARGETS):
            return {"__done__": True}
        side, pos = TARGETS[S["i"]]
        if S["goal"] is None:
            qt = {n: v - S["off"].get(n, 0.0) for n, v in q.items()}          # best estimate of the true joints
            T = np.eye(4)
            T[:3, :3], T[:3, 3] = R_SIDE[side], pos
            sol = ik.solve(side, T, qt)
            S["goal"] = (side, pos, sol, qt)
            S["t"] = 0
            if sol is None:
                S["log"].append((side, pos, None, None))
                S["goal"], S["i"] = None, S["i"] + 1
                return {}
        side, pos, sol, qt = S["goal"]
        a = min(1.0, S["t"] / 60)
        goal_now = {n: qt[n] + a * (sol[n] - qt[n]) for n in sol}                          # where the joints should be now (physical)
        integ = S.setdefault("integ", {n: 0.0 for n in sol})
        if S["t"] == 0:
            integ.update({n: 0.0 for n in sol})
        for n in sol:                                                                      # the drive settles short of its target (gravity, damping): push by what is still missing
            integ[n] += KI * (goal_now[n] - (q[n] - S["off"].get(n, 0.0)))
        cmd = {n: goal_now[n] + integ[n] + S["off"].get(n, 0.0) for n in sol}              # physical target + estimated offset = encoder target
        S["t"] += 1
        if S["t"] == 60 + 40:
            S["log"].append((side, pos, dict(q), sol))
            S["goal"], S["i"] = None, S["i"] + 1
        S["cmd"] = cmd
        return cmd
    return {}


def report(truth, out):
    true = dict(zip(truth["names"], truth["bias"]))
    lines = [f"calibration {'OFF' if NOCAL else 'on'}: views {len(S['views'])}"]
    errs = []
    for side, pos, q, sol in S["log"]:
        if q is None:
            lines.append(f"  {side} {pos}: IK found no solution")
            continue
        q_true = {n: v - true.get(n, 0.0) for n, v in q.items()}        # the real joint values (harness knowledge)
        P = ik.ee_pose(side, q_true)
        e = np.linalg.norm(P[:3, 3] - np.array(pos)) * 1000
        ang = np.degrees(np.linalg.norm(ik.rotvec(R_SIDE[side] @ P[:3, :3].T)))
        errs.append(e)
        jerr = max(abs(q_true[n] - sol[n]) for n in sol)
        lines.append(f"  {side:5s} target {pos}: position error {e:5.1f} mm, orientation error {ang:4.1f} deg, joints still {np.degrees(jerr):.1f} deg from the IK solution")
    lines.append(f"rms position error {np.sqrt(np.mean(np.square(errs))):.1f} mm over {len(errs)} targets")
    return "\n".join(lines)
