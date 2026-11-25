"""Grasps from the back (the face opposite the pin / opening): the fingers close on two side faces near the back, the tool axis points along the part's +z (towards the pin tip / the
opening), so the mating face stays free for the partner part (its face must come flush with the peg's base). Part frame as in parts_model.py."""
import numpy as np

import robot as RB

# per kind: the grasp width axis in the part frame (the narrower pair of side faces) and how far below the back face the pads hold
SPEC = {"peg": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.054, "depth": 0.010},       # the 72 x 54 x 21 base, pads in the middle of its thickness
        "socket": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.066, "depth": 0.015}}    # the 84 x 66 x 39 body, pads 15 mm in from the back


def back_grasp(kind, T_part, standoff=0.0):
    """Candidate ee poses (4x4, base frame) for a back grasp of the part at T_part: the two signs of the closing axis. `standoff` backs the hand off along the tool axis (pre-grasp)."""
    s = SPEC[kind]
    R, o = T_part[:3, :3], T_part[:3, 3]
    tool = R @ np.array([0, 0, 1.0])                  # from the back towards the mating face
    back = o                                          # the back face is the part's bottom face (z = 0): its centre is the origin
    pads = back + tool * s["depth"]
    out = []
    for sign in (1.0, -1.0):
        x = sign * (R @ s["axis"])
        z = -tool                                     # the ee frame's z points against the tool axis
        T = np.eye(4)
        T[:3, :3] = np.column_stack([x, np.cross(z, x), z])
        T[:3, 3] = pads - tool * (RB.PAD + standoff)
        out.append(T)
    return out
