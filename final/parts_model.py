"""The parts as the scan sees them: boxes in the part frame (STEP convention: origin at the centre of the bottom face, +z towards the pin tip / socket opening, metres), the six faces a part
can rest on, and the part pose for a resting face, a position on the table and a yaw. All five pegs share one base (72 x 54 x 21 + a 30 mm pin), all five sockets one body (84 x 66 x 39)."""
import numpy as np

TABLE = 0.780
PIN = (0.022, 0.022)            # a generic pin footprint for the scan (the five pins differ; their envelope is about this)
BOXES = {"peg": [((0, 0, 0.0105), (0.072, 0.054, 0.021)), ((0, 0, 0.036), (PIN[0], PIN[1], 0.030))],
         "socket": [((0, 0, 0.0195), (0.084, 0.066, 0.039))]}


def _rot(axis, deg):
    a = np.radians(deg)
    c, s = np.cos(a), np.sin(a)
    return {"x": np.array([[1, 0, 0], [0, c, -s], [0, s, c]]), "y": np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]]), "z": np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])}[axis]


# resting face -> rotation from the part frame to the "resting" frame (before yaw), as in the course's layout.py: upright, inverted, or on one of the four sides
FACES = {"up": np.eye(3), "down": _rot("x", 180), "side+x": _rot("y", 90), "side-x": _rot("y", -90), "side+y": _rot("x", -90), "side-y": _rot("x", 90)}


def corners(kind):
    """[(8, 3) corners of each box] in the part frame."""
    out = []
    for c, s in BOXES[kind]:
        h = np.array(s) / 2
        out.append(np.array([[c[0] + sx * h[0], c[1] + sy * h[1], c[2] + sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]))
    return out


def pose(kind, face, x, y, yaw):
    """4x4 T_base_part of a part resting on `face` on the table with its origin's projection at (x, y)... the origin is placed so that the part's lowest point touches the table."""
    R = _rot("z", np.degrees(yaw)) @ FACES[face]
    low = min((c @ R.T)[:, 2].min() for c in corners(kind))
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, (x, y, TABLE - low)
    return T


def top_height(kind, face):
    """Height of the part's highest point above the table when it rests on `face`."""
    R = FACES[face]
    pts = np.vstack([c @ R.T for c in corners(kind)])
    return pts[:, 2].max() - pts[:, 2].min()
