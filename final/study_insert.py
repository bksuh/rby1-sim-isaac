"""Offline: where can the two hands hold an assembled peg + socket (coaxial, along base y: pin +y, opening -y) with back grasps: the insertion spot and the release spot over the
bin (x 0.60..0.81), for torso leans. Assembled: peg z = -socket z, peg x = socket x (keys / flats / dual pins line up), peg plate face on the socket face.
  /isaac-sim/python.sh final/study_insert.py"""
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("RT758", "/home/hyoseok/rt758-assembly") + "/sim")
import grasp  # noqa: E402
import ik  # noqa: E402
import robot as RB  # noqa: E402

SOCKET_DEPTH, PLATE = 0.039, 0.021


def assembled(centre, gap=0.0, yaw=0.0):
    """(T_socket, T_peg) with the joint (socket face) at `centre`, axis along -y turned by yaw about z; the peg backed off `gap` along the axis."""
    c, s = np.cos(yaw), np.sin(yaw)
    u = np.array([s, -c, 0.0])                          # socket opening direction (towards the peg, which is on the right)
    R_s = np.column_stack([np.array([0, 0, 1.0]), np.cross(u, [0, 0, 1.0]), u])
    R_s[:, 1] = np.cross(R_s[:, 2], R_s[:, 0])
    T_s = np.eye(4)
    T_s[:3, :3], T_s[:3, 3] = R_s, centre - u * SOCKET_DEPTH
    T_p = np.eye(4)
    T_p[:3, :3] = R_s @ np.diag([1.0, -1.0, -1.0])
    T_p[:3, 3] = centre + u * (PLATE + gap)
    return T_s, T_p


def solves(T_s, T_p, q):
    for Tl in grasp.back_grasp("socket", T_s):
        sl = ik.solve("left", Tl, q)
        if sl is None:
            continue
        for Tr in grasp.back_grasp("peg", T_p):
            sr = ik.solve("right", Tr, {**q, **sl})
            if sr is not None:
                return {**sl, **sr}
    return None


if __name__ == "__main__":
    for lean in (0.2, 0.4, 0.6):
        q = RB.working_posture(lean=lean)
        ins = [(x, z) for x in (0.38, 0.44, 0.50) for z in (0.98, 1.05, 1.12) if solves(*assembled(np.array([x, 0, z]), 0.03), q) and solves(*assembled(np.array([x, 0, z])), q)]
        rel = [(x, z) for x in (0.60, 0.63, 0.66, 0.70) for z in (0.85, 0.90, 0.95) if solves(*assembled(np.array([x, 0, z])), q)]
        print(f"lean {lean}: insertion (x, z) ok {ins}; release over the bin ok {rel}")
