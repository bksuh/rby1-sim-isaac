"""Bench script: one IK per (hand, its own two bin slots, yaw 0/180, closing along x/y) for a socket held centred from the top, solved once from home
(torso leans searched, the global cuRobo IK last), the solution nearest home kept; saved to canned/slot_ik.json for socketflow.place to start from.
  python3 final/dev_job.py final/slot_ik_table.py --bench"""
import json
import pathlib

import numpy as np


def run(bench, job):
    import importlib
    import curobo_client
    import grasp
    import ik
    import robot as RB
    import skills
    for m in (curobo_client, grasp, ik, skills):
        importlib.reload(m)
    curobo_client.start()
    names = list(bench.names)
    TORSO = ("torso_1", "torso_2", "torso_3")
    ARM = {s: [n for n in names if n.startswith(s + "_arm")] for s in ("left", "right")}
    home = dict(RB.WORK)
    TORSOS = [(sq, lean) for lean in (0.0, 0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    GRIP_PAD, RELEASE_UP = 0.037, 0.012
    table, out = {}, []
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        own = [skills.SLOTS[side], skills.SLOTS[side + "2"]]
        for slot in own:
            for yaw in (0.0, np.pi):
                for cl in ("x", "y"):
                    c = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if cl == "x" else np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                    pads = np.array([slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP + GRIP_PAD])
                    E = grasp._ee(c, np.array([0, 0, -1.0]), pads, 0.0)
                    best = None
                    for t in [None] + TORSOS:
                        seed = dict(home) if t is None else with_torso(dict(home), t)
                        sol = ik.solve(side, E, seed, iters=500)
                        if sol is None:
                            continue
                        qq = {**seed, **sol}
                        cost = max(abs(qq[k] - home[k]) for k in ARM[side] + list(TORSO))
                        if best is None or cost < best[0]:
                            best = (cost, qq)
                    if best is None:
                        sol = curobo_client.ik(home, {f"ee_{side}": E, f"ee_{other}": ik.ee_pose(other, home)})
                        if sol is not None:
                            qq = {**home, **{k: v for k, v in sol.items() if k in home}}
                            best = (max(abs(qq[k] - home[k]) for k in ARM[side] + list(TORSO)), qq)
                    key = f"{side}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{cl}"
                    if best is None:
                        out.append(f"{key}: NO IK")
                        continue
                    table[key] = {k: float(best[1][k]) for k in ARM[side] + list(TORSO)}
                    out.append(f"{key}: ok, {np.degrees(best[0]):.0f} deg from home")
    f = pathlib.Path(__file__).with_name("canned") / "slot_ik.json"
    f.write_text(json.dumps(table, indent=1))
    return "\n".join(out) + f"\n{len(table)} poses -> {f}"
