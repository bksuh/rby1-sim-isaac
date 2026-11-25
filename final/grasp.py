"""Grasps from the back (the face opposite the pin / opening): the fingers close on two side faces near the back, the tool axis points along the part's +z (towards the pin tip / the
opening), so the mating face stays free for the partner part (its face must come flush with the peg's base). Part frame as in parts_model.py."""
import numpy as np

import robot as RB

# per kind: the grasp width axis in the part frame (the narrower pair of side faces) and how far below the back face the pads hold
SPEC = {"peg": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.054, "depth": 0.010},       # the 72 x 54 x 21 base, pads in the middle of its thickness
        "socket": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.066, "depth": 0.015}}    # the 84 x 66 x 39 body, pads 15 mm in from the back


AXES = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0])}
WIDTH = {"peg": {"x": 0.072, "y": 0.054}, "socket": {"x": 0.084, "y": 0.066}}      # across the side faces (the fingers open to ~100 mm)
TOP_PADS = {"peg": 0.0105, "socket": 0.027}       # face-up top grasp: pads at this height in the part frame (the peg's plate under its pin; the socket 12 mm below its top)
MID = {"peg": 0.0105, "socket": 0.0195}           # part on its side: pads across the middle of the plate / body


def _ee(closing, tool, pads, standoff):
    """ee pose whose x is the closing axis, tool (-z of the ee) along `tool`, finger pads at `pads`."""
    z = -tool
    T = np.eye(4)
    T[:3, :3] = np.column_stack([closing, np.cross(z, closing), z])
    T[:3, 3] = pads - tool * (RB.PAD + standoff)
    return T


def back_grasp(kind, T_part, standoff=0.0, axis="y"):
    """Candidate ee poses (4x4, base frame) for a back grasp of the part at T_part: the two signs of the closing axis (part y, or part x when a handover giver holds y).
    `standoff` backs the hand off along the tool axis (pre-grasp)."""
    s = SPEC[kind]
    R, o = T_part[:3, :3], T_part[:3, 3]
    tool = R @ np.array([0, 0, 1.0])                  # from the back towards the mating face
    pads = o + tool * s["depth"]                      # the back face is the part's bottom face (z = 0): its centre is the origin
    return [_ee(sign * (R @ AXES[axis]), tool, pads, standoff) for sign in (1.0, -1.0)]


def top_grasp(kind, T_part, standoff=0.0):
    """For a part that is NOT face-down (its back is on the table or sideways): grasp from above, tool down, closing on a horizontal pair of side faces (part x if it is
    horizontal, else part y). Returns (candidate ee poses: the two signs, the closing axis name)."""
    R, o = T_part[:3, :3], T_part[:3, 3]
    up = R[:, 2][2] > 0.8
    axis = "x" if abs(R[:, 0][2]) < 0.5 else "y"
    pads = o + R @ np.array([0, 0, TOP_PADS[kind] if up else MID[kind]])
    tool = np.array([0, 0, -1.0])
    c = R @ AXES[axis]
    c = c - c[2] * np.array([0, 0, 1.0])
    c /= np.linalg.norm(c)
    return [_ee(sign * c, tool, pads, standoff) for sign in (1.0, -1.0)], axis
