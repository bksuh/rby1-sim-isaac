"""Offline: can one hand pass a part to the other so that the receiver holds it by its back (the grasp the meet / insertion needs)?
The giver holds the part from above by two side faces (a top grasp: the only grasp a face-up part or a part on its side allows), then turns so that the part's back faces the
receiver; the receiver closes on the other pair of side faces near the back, its tool along the part's mating axis. Both arms solve, the hands keep apart.
Cases: the part face-up (giver's tool turned horizontal: the part's back points away from its palm) or on its side (giver's tool stays down, the back points sideways).
  /isaac-sim/python.sh final/study_handover.py"""
import itertools
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("RT758", "/home/hyoseok/rt758-assembly") + "/sim")
import grasp  # noqa: E402
import ik  # noqa: E402
import kin  # noqa: E402
import robot as RB  # noqa: E402

DIMS = {"peg": (0.072, 0.054, 0.051), "socket": (0.084, 0.066, 0.039)}     # x, y, z extent (z: back to mating face, the peg's pin included)
TOP_DEPTH = {"peg": 0.041, "socket": 0.012}      # face-up top grasp: pads this far below the mating face (the peg's plate under its 30 mm pin; the socket near its top)


def rot(axis, a):
    return kin.rodrigues(axis, a)


def frame(x, z):
    z = z / np.linalg.norm(z)
    x = x - (x @ z) * z
    x /= np.linalg.norm(x)
    return np.column_stack([x, np.cross(z, x), z])


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def handover(kind, giver, case, centre, yaw, roll):
    """Part and both ee poses for one handover. The part frame: origin at the back face centre, z to the mating face. Receiver = back grasp (grasp.back_grasp, closing on part y);
    giver closes on part x. case 'up': giver's tool points at the receiver, part z = -giver tool (mating face at its palm). case 'side': giver's tool down, part z horizontal."""
    receiver = "left" if giver == "right" else "right"
    toward = np.array([0, 1.0, 0]) if giver == "right" else np.array([0, -1.0, 0])     # from the giver to the receiver
    if case == "up":
        tool_g = rot([0, 0, 1], yaw) @ toward
        z_part = -tool_g
        x_part = rot(tool_g, roll) @ np.array([0, 0, 1.0])
        depth = TOP_DEPTH[kind]
    else:
        tool_g = np.array([0, 0, -1.0])
        z_part = -(rot([0, 0, 1], yaw) @ toward)                # the back faces the receiver: part z points back at the giver's side
        x_part = rot(z_part, roll) @ np.array([0, 0, 1.0])      # roll 0: part x up (the giver closes across x: then x must be horizontal, see below)
        x_part = np.cross(z_part, x_part) if abs(x_part[2]) > 0.5 else x_part
        depth = DIMS[kind][1] / 2                               # pads at the middle of the part's height (its y extent is vertical)
    R_part = frame(x_part, z_part)
    T_part = pose(R_part, centre - R_part @ np.array([0, 0, DIMS[kind][2] / 2]))
    # giver: closing along part x, tool tool_g, pads `depth` into the part from the face its palm is over
    if case == "up":
        pads = T_part[:3, 3] + z_part * (DIMS[kind][2] - depth)
    else:
        pads = T_part[:3, 3] + z_part * DIMS[kind][2] / 2
    z_ee = -tool_g
    T_g = pose(frame(R_part[:, 0], z_ee), pads - tool_g * RB.PAD)
    cands = grasp.back_grasp(kind, T_part)
    return T_part, T_g, cands, receiver


def search(kind, giver, case):
    q = dict(RB.WORK)
    best = None
    for (cx, cz), yaw, roll in itertools.product(((0.38, 1.02), (0.42, 1.06), (0.46, 1.10), (0.40, 1.15)), np.radians(range(-45, 46, 15)), np.radians(range(0, 360, 45))):
        centre = np.array([cx, 0.0, cz])
        T_part, T_g, cands, receiver = handover(kind, giver, case, centre, yaw, roll)
        if np.linalg.norm(T_g[:3, 3] - cands[0][:3, 3]) < 0.15:          # palms too close
            continue
        sg = ik.solve(giver, T_g, q)
        if sg is None:
            continue
        for T_r in cands:
            sr = ik.solve(receiver, T_r, {**q, **sg})
            if sr is not None:
                gap = np.linalg.norm(T_g[:3, 3] - T_r[:3, 3])
                if best is None or gap > best[0]:
                    best = (gap, centre, np.degrees(yaw), np.degrees(roll))
                break
    return best


if __name__ == "__main__":
    for kind, giver in (("peg", "right"), ("socket", "left")):
        for case in ("up", "side"):
            b = search(kind, giver, case)
            print(f"{kind:6s} given by the {giver:5s} hand, part {case:4s}: " + ("NOT reachable" if b is None else
                  f"reachable, e.g. part centre {np.round(b[1], 2)}, yaw {b[2]:.0f}, roll {b[3]:.0f}, ee gap {b[0] * 100:.0f} cm"))
