"""Bench script: one IK per (hand, its 3 reachable bin slots, yaw 0/180, closing along x/y) for a socket held centred from the top, solved once from home
(torso leans searched, other arm kept at home hand pose or parked, 10 cm vertical descent and collision checked, global cuRobo IK last), the solution
nearest home kept; saved to canned/slot_ik.json for socketflow.place and place_ok to start from.
  python3 final/dev_job.py final/slot_ik_table.py --bench"""
import json
import pathlib

import numpy as np


def run(bench, job):
    import importlib
    import curobo_client
    import grasp
    import ik
    import motion_client
    import robot as RB
    import skills
    for m in (curobo_client, grasp, ik, motion_client, skills):
        importlib.reload(m)
    curobo_client.start()
    motion_client.start()
    motion_client.call("set_obstacles", {}, [])
    names = list(bench.names)
    TORSO = ("torso_1", "torso_2", "torso_3")
    ARM = {s: [n for n in names if n.startswith(s + "_arm")] for s in ("left", "right")}
    home = dict(RB.WORK)
    TORSOS = [(sq, lean) for lean in (0.0, 0.2, 0.35, 0.5, 0.65) for sq in (0.85, 0.75, 0.6)]

    def with_torso(qq, t):
        return {**qq, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}

    def other_home(qq, side, park=False):
        o = "right" if side == "left" else "left"
        Eo = ik.ee_pose(o, {**qq, **{k: RB.WORK[k] for k in ARM[o] + list(TORSO)}})
        if park:
            Eo = Eo.copy()
            Eo[1, 3] += 0.18 if o == "left" else -0.18
            Eo[2, 3] += 0.05
        so = ik.solve(o, Eo, {**qq, **{k: RB.WORK[k] for k in ARM[o]}}, iters=300)
        return {**qq, **so} if so else None

    GRIP_PAD, RELEASE_UP = 0.037, 0.012
    table, out = {}, []
    for side in ("left", "right"):
        other = "right" if side == "left" else "left"
        slots = [skills.SLOTS[side + "2"], skills.SLOTS[side], skills.SLOTS[other]]   # own outer, own inner, and opposite inner (reachable cleanly)
        for slot in slots:
            for yaw in (0.0, np.pi):
                for cl in ("x", "y"):
                    c = np.array([np.cos(yaw), np.sin(yaw), 0.0]) if cl == "x" else np.array([-np.sin(yaw), np.cos(yaw), 0.0])
                    pads = np.array([slot[0], slot[1], skills.BIN_FLOOR + RELEASE_UP + GRIP_PAD])
                    E = grasp._ee(c, np.array([0, 0, -1.0]), pads, 0.0)
                    E_up = E.copy()
                    E_up[2, 3] += 0.10
                    best = None
                    for t in [None] + TORSOS:
                        seed = dict(home) if t is None else with_torso(dict(home), t)
                        sol = ik.solve(side, E, seed, iters=500)
                        if sol is None:
                            continue
                        qq = other_home({**seed, **sol}, side) or other_home({**seed, **sol}, side, park=True)
                        if qq is None or motion_client.call("hits", qq):
                            continue
                        up = motion_client.call("straight", side, qq, E, E_up, 0.01)
                        if up is None or motion_client.call("hits", up[-1]):
                            continue
                        cost = max(abs(qq[k] - home[k]) for k in ARM[side] + list(TORSO))
                        if best is None or cost < best[0]:
                            best = (cost, qq)
                    if best is None:
                        sol = curobo_client.ik(home, {f"ee_{side}": E, f"ee_{other}": ik.ee_pose(other, home)})
                        if sol is not None:
                            qq = {**home, **{k: v for k, v in sol.items() if k in home}}
                            up = motion_client.call("straight", side, qq, E, E_up, 0.01)
                            if up is not None and not motion_client.call("hits", qq) and not motion_client.call("hits", up[-1]):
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
