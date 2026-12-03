"""Offline: plan the round peg from its spot (face-down) to over its socket in the bin, step by step, and play it in RViz (plan_view); where IK gives up, the
animation stops there and the pose it could not reach is drawn as a green ghost. No simulator.
  PYTHONPATH=$RT758/sim:final <venv python> final/pegshow.py [peg yaw deg] [shape]"""
import sys

import numpy as np
from scipy.spatial.transform import Rotation as R
from scipy.spatial.transform import Slerp

import grasp
import ik
import robot as RB
import skills
from plan_view import play

inv = np.linalg.inv
TORSOS = [(sq, lean) for lean in (0.5, 0.65, 0.35) for sq in (0.6, 0.75, 0.85)]


def line(A, B, step=0.015, turn=np.radians(5)):
    n = max(1, int(np.ceil(max(np.linalg.norm(B[:3, 3] - A[:3, 3]) / step, R.from_matrix(A[:3, :3].T @ B[:3, :3]).magnitude() / turn))))
    sl = Slerp([0, 1], R.from_matrix([A[:3, :3], B[:3, :3]]))
    out = []
    for u in np.linspace(0, 1, n + 1)[1:]:
        E = np.eye(4)
        E[:3, :3] = sl(u).as_matrix()
        E[:3, 3] = A[:3, 3] + u * (B[:3, 3] - A[:3, 3])
        out.append(E)
    return out


def tq(q, t):
    return {**q, "torso_1": t[0], "torso_2": -2 * t[0], "torso_3": t[0] + t[1]}


def leg(q, A, B, frames, free=False, tor=None):
    """Follow the line A -> B; frames get every solved q. Returns (q, None) or (q at the failure, the pose not reached)."""
    seg = line(A, B)
    t0 = {k: q[k] for k in ("torso_1", "torso_2", "torso_3")}
    t1 = None if tor is None else tq({}, tor)
    for i, E in enumerate(seg):
        if t1:
            u = (i + 1) / len(seg)
            q = {**q, **{k: t0[k] + u * (t1[k] - t0[k]) for k in t0}}
        s = ik.solve("right", E, q, free_yaw=free)
        if s is None or max(abs(s[k] - q[k]) for k in s) > 0.35:
            return q, E
        q = {**q, **s}
        frames.append(dict(q))
    return q, None


def main():
    yaw = np.radians(float(sys.argv[1]) if len(sys.argv) > 1 else 60)
    shape = sys.argv[2] if len(sys.argv) > 2 else "round"
    Tp0 = np.eye(4)
    Tp0[:3, :3] = (R.from_euler("z", yaw) * R.from_euler("x", 180, degrees=True)).as_matrix()
    Tp0[:3, 3] = [0.40, -0.14, 0.801]
    sx, sy = skills.SLOTS[shape]
    Ts = np.eye(4)
    Ts[:3, 3] = [sx, sy, skills.BIN_FLOOR]
    M = np.eye(4)
    M[:3, :3] = np.diag([1.0, -1.0, -1.0])
    M[2, 3] = skills.SOCKET_DEPTH + skills.PLATE + 0.045
    cands = grasp.grasps("peg", Tp0, deep=True)[0]
    pres = grasp.grasps("peg", Tp0, standoff=0.08, deep=True)[0]
    best = None                                       # the attempt that got furthest
    for t in TORSOS:
        for c in range(2):
            held = inv(cands[c]) @ Tp0
            s = ik.solve("right", pres[c], tq(RB.WORK, t))
            if s is None:
                continue
            frames = [{**tq(RB.WORK, t), **s}]
            q, bad = leg(frames[0], pres[c], cands[c], frames)
            if bad is not None:
                continue
            E_lift = cands[c].copy()
            E_lift[2, 3] += 0.15
            q, bad = leg(q, cands[c], E_lift, frames)
            if bad is not None:
                continue
            for turn in np.radians(range(0, 360, 30)):
                Rt = np.eye(4)
                Rt[:3, :3] = R.from_euler("z", turn).as_matrix()
                E_over = Ts @ M @ Rt @ inv(held)
                E_high = E_over.copy()
                E_high[2, 3] = max(E_lift[2, 3], E_over[2, 3])
                for t2 in TORSOS:
                    if ik.solve("right", E_over, tq(q, t2)) is None:
                        continue
                    fr = list(frames)
                    q2, bad = leg(q, E_lift, E_high, fr, free=True, tor=t2)
                    if bad is None:
                        q3, bad = leg(q2, ik.ee_pose("right", q2), E_high, fr)
                    if bad is None:
                        q4, bad = leg(q3, E_high, E_over, fr)
                    score = len(fr)
                    if best is None or score > best[0]:
                        best = (score, fr, held, bad, t, t2, turn)
                    if bad is None:
                        break
                if best and best[3] is None:
                    break
            if best and best[3] is None:
                break
        if best and best[3] is None:
            break
    if best is None:
        print("the peg itself is out of reach")
        return
    score, fr, held, bad, t, t2, turn = best
    pick_len = None
    targets = {} if bad is None else {f"{shape}_peg:not reached": bad @ held}
    msg = "plan OK" if bad is None else f"IK gave up at the green ghost (step {score})"
    print(f"{msg}; pick torso {t}, socket torso {t2}, turn {np.degrees(turn):.0f}; {score} frames")
    if bad is not None:
        print("not reached: hand at", np.round(bad[:3, 3], 3))
    play(fr, fixed={f"{shape}_socket": Ts}, carried=("right", f"{shape}_peg", held, 0), targets=targets, note=f"{shape} peg plan: {msg}")


if __name__ == "__main__":
    main()
