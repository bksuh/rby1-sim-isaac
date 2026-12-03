"""Offline: where can the hands pass a socket? Arm A holds it from above on one pair of side faces (as picked: face-down or on a side), turns it about its
closing axis (180 deg for face-down, 90 deg for a side) so the opening points up, at a handover spot in front of the robot; arm B then takes it from above on
the other pair of side faces. Checked: IK for A at the spot after the turn (and halfway), IK for B's top grasp and its pre-grasp 8 cm higher, the two hands
and the trunk free of each other (collide.py). Prints which spots / heights / A-arm work for both rests.
  PYTHONPATH=$RT758/sim:final /isaac-sim/python.sh final/handover_check.py"""
import itertools

import numpy as np
from scipy.spatial.transform import Rotation as R

import collide
import grasp
import ik
import motion
import robot as RB

inv = np.linalg.inv
MID = grasp.MID["socket"]                                              # pads across the body's mid-height when held on a side


def socket_frame(R_, centre):
    """Socket pose whose body centre sits at `centre`."""
    T = np.eye(4)
    T[:3, :3] = R_
    T[:3, 3] = centre - R_ @ np.array([0, 0, MID])
    return T


def hand_on_pair(T_s, pair, sign, standoff=0.0, from_above=True):
    """ee pose holding socket T_s on its x pair (84 apart) or y pair (66 apart), tool along -z world (from above) or +z (from below)."""
    c = T_s[:3, :3] @ (np.array([1.0, 0, 0]) if pair == "x" else np.array([0, 1.0, 0])) * sign
    tool = np.array([0, 0, -1.0]) if from_above else np.array([0, 0, 1.0])
    pads = T_s[:3, :3] @ np.array([0, 0, MID]) + T_s[:3, 3]
    return grasp._ee(c, tool, pads, standoff)


q0 = dict(RB.WORK)
rows = []
for x, y, z, a_arm in itertools.product((0.40, 0.45, 0.50), (-0.05, 0.0, 0.05), (1.00, 1.05, 1.10), ("left", "right")):
    b_arm = "right" if a_arm == "left" else "left"
    centre = np.array([x, y, z])
    ok_cases = []
    for case, turn in (("face-down", np.pi), ("side", np.pi / 2)):
        found = False
        for yaw in np.radians(range(0, 360, 30)):                       # the socket's turn about vertical at the spot
            T_s = socket_frame(R.from_euler("z", yaw).as_matrix(), centre)      # opening up, at the spot
            for a_pair, a_sign in (("x", 1), ("x", -1), ("y", 1), ("y", -1)):
                b_pair = "y" if a_pair == "x" else "x"
                E_a = hand_on_pair(T_s, a_pair, a_sign, from_above=False) if case == "face-down" else None
                if case == "side":                                       # held on a side pair with the tool horizontal after a 90 deg turn
                    c = T_s[:3, :3] @ (np.array([1.0, 0, 0]) if a_pair == "x" else np.array([0, 1.0, 0])) * a_sign
                    tool = np.cross(c, [0, 0, 1.0])
                    tool /= np.linalg.norm(tool)
                    E_a = grasp._ee(c, tool, centre, 0.0)
                for t in motion.TORSOS[:6]:
                    qt = motion._with_torso(q0, t)
                    sa = ik.solve(a_arm, E_a, qt)
                    if sa is None:
                        continue
                    qa = {**qt, **sa}
                    for b_sign in (1, -1):
                        E_b = hand_on_pair(T_s, b_pair, b_sign)
                        E_bp = hand_on_pair(T_s, b_pair, b_sign, standoff=0.08)
                        sbp = ik.solve(b_arm, E_bp, qa)
                        sb = ik.solve(b_arm, E_b, {**qa, **sbp}) if sbp else None
                        if sb is None:
                            continue
                        qb = {**qa, **sb}
                        if collide.hits(qb, first=True) or collide.hits({**qa, **sbp}, first=True):
                            continue
                        found = (round(np.degrees(yaw)), a_pair, t)
                        break
                    if found:
                        break
                if found:
                    break
            if found:
                break
        ok_cases.append(found)
    rows.append(((x, y, z, a_arm), ok_cases))
    if all(ok_cases):
        print(f"spot ({x:.2f}, {y:+.2f}, {z:.2f}) A={a_arm:5s}: face-down {ok_cases[0]}, side {ok_cases[1]}", flush=True)
print(f"{sum(all(c) for _, c in rows)} of {len(rows)} spot / arm combinations pass both")
