"""Grasps from the back (the face opposite the pin / opening): the fingers close on two side faces near the back, the tool axis points along the part's +z (towards the pin tip / the
opening), so the mating face stays free for the partner part (its face must come flush with the peg's base). Part frame as in parts_model.py."""
import numpy as np

import robot as RB

# per kind: the grasp width axis in the part frame (the narrower pair of side faces) and how far below the back face the pads hold
# depth: pad centre from the back face. The gripping face is 50 mm long, so the fingertip reaches depth + 25 mm: it must stop short of the mating face, or it hits the partner when
# the peg base comes flush (peg: tip 1 mm inside the 21 mm plate, the face covers the whole plate; socket: tip 2 mm short of its 39 mm face)
SPEC = {"peg": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.054, "depth": -0.005},
        "socket": {"axis": np.array([0.0, 1.0, 0.0]), "width": 0.066, "depth": 0.012}}


AXES = {"x": np.array([1.0, 0.0, 0.0]), "y": np.array([0.0, 1.0, 0.0])}
WIDTH = {"peg": {"x": 0.072, "y": 0.054}, "socket": {"x": 0.084, "y": 0.066}}      # across the side faces (the fingers open to ~100 mm)
TOP_PADS = {"peg": 0.028, "socket": 0.029}        # face-up top grasp: pad centre height above the table: the fingertip (25 mm lower) stays 3-4 mm above it
MID = {"peg": 0.0105, "socket": 0.0195}           # part on its side: pads across the middle of the plate / body


def _ee(closing, tool, pads, standoff):
    """ee pose whose x is the closing axis, tool (-z of the ee) along `tool`, finger pads at `pads`."""
    z = -tool
    T = np.eye(4)
    T[:3, :3] = np.column_stack([closing, np.cross(z, closing), z])
    T[:3, 3] = pads - tool * (RB.PAD + standoff)
    return T


DEEP = {"peg": 0.0105}          # deep back grasp: pads across the middle of the plate (it cannot turn in the fingers); the tips stand 14.5 mm proud of the plate face, so
                                # the peg is let go once the pin is in and drops home (vertical insertion only)


def back_grasp(kind, T_part, standoff=0.0, axis="y", depth=None):
    """Candidate ee poses (4x4, base frame) for a back grasp of the part at T_part: the two signs of the closing axis (part y, or part x when a handover giver holds y).
    `standoff` backs the hand off along the tool axis (pre-grasp)."""
    s = SPEC[kind]
    R, o = T_part[:3, :3], T_part[:3, 3]
    tool = R @ np.array([0, 0, 1.0])                  # from the back towards the mating face
    pads = o + tool * (s["depth"] if depth is None else depth)      # the back face is the part's bottom face (z = 0): its centre is the origin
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


BODY = {"socket": (0.084, 0.066, 0.039), "peg": (0.072, 0.054, 0.021)}       # box of the body / plate (the pin lies along z: sideways when the part is on a side)
PALM_CLEAR = 0.039              # pad centre to where the gripper body starts (sidegrip.py: a socket 84 mm tall, half 42, stopped the hand 7 mm high; 66 mm tall held square)


def grasps(kind, T_part, standoff=0.0, deep=False):
    """The fixed grasp for the part's rest pose: (candidate ee poses, closing width). Face-down: the back grasp. On a side: from above on the horizontal pair of side faces,
    pads at mid-depth (the mating face, sideways, stays free; the grasp is the same whichever way the axis points). Face-up: none (the palm would cover the mating face)."""
    z = T_part[2, 2]
    if z < -0.8:
        return back_grasp(kind, T_part, standoff, depth=DEEP.get(kind) if deep else None), SPEC[kind]["width"]
    if abs(z) < 0.5:
        half = 0.5 * np.abs(T_part[2, :3]) @ np.array(BODY[kind])         # half of its height as it lies: the pads go to mid-height
        if half > PALM_CLEAR:                                               # the top would meet the gripper body first: grasped off-centre, it spins in the fingers
            return [], None
        cands, axis = top_grasp(kind, T_part, standoff)
        return cands, WIDTH[kind][axis]
    return [], None
