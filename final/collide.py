"""Collision checks for planning (Pinocchio + hpp-fcl): the robot's visual meshes as convex hulls (the URDF has no collision shapes; hulls err on the safe side),
the table top and the bin walls as boxes, a held part as a box in the hand. Pairs: arm against arm (with what each holds), arm against the trunk / head, arm
against the table and the bin; the fingers and wrist are left out of the table / bin pairs (they must reach the parts there).
  collide.hits(q, held={"left": (T_part_in_ee, (sx, sy, sz))}) -> ["link_a | link_b", ...] (empty: free)"""
from pathlib import Path

import numpy as np
import pinocchio as pin
import hppfcl

from layout import BIN_CENTER, BIN_SIZE, TABLE

URDF = str(Path(__file__).resolve().parent / "rviz" / "rby1_abs.urdf")
MODEL = pin.buildModelFromUrdf(URDF)
GEOM = pin.buildGeomFromUrdf(MODEL, URDF, pin.GeometryType.VISUAL, [])
for _o in GEOM.geometryObjects:
    if _o.name.startswith(("link_torso_5", "link_head")):               # trunk and head keep their real meshes: their hulls bridge the shoulders and the arms
        continue                                                        # would "hit" them in poses that are free
    _o.geometry.buildConvexRepresentation(False)
    _o.geometry = _o.geometry.convex
_QI = {n: MODEL.joints[MODEL.getJointId(n)].idx_q for n in MODEL.names[1:] if MODEL.joints[MODEL.getJointId(n)].nq == 1}


def _box(name, size, T, joint=0):
    o = pin.GeometryObject(name, joint, hppfcl.Box(*size), pin.SE3(np.asarray(T, float)))
    return GEOM.addGeometryObject(o)


def _T(x, y, z):
    T = np.eye(4)
    T[:3, 3] = (x, y, z)
    return T


ENV = [_box("table", (0.61, 0.88, 0.044), _T(0.57, 0.0, TABLE - 0.022))]
_bx, _by = BIN_CENTER
_dx, _dy = BIN_SIZE
ENV += [_box("bin_near", (0.006, _dy, 0.046), _T(_bx - _dx / 2 + 0.003, _by, TABLE + 0.023)),
        _box("bin_far", (0.006, _dy, 0.046), _T(_bx + _dx / 2 - 0.003, _by, TABLE + 0.023)),
        _box("bin_left", (_dx, 0.006, 0.046), _T(_bx, _by + _dy / 2 - 0.003, TABLE + 0.023)),
        _box("bin_right", (_dx, 0.006, 0.046), _T(_bx, _by - _dy / 2 + 0.003, TABLE + 0.023))]
EE_JOINT = {s: MODEL.getJointId(f"{s}_arm_6") for s in ("left", "right")}
EE_FRAME = {s: MODEL.frames[MODEL.getFrameId(f"ee_{s}")].placement for s in ("left", "right")}     # ee frame in the arm_6 joint frame
HELD = {s: {k: _box(f"held_{s}_{k}", sz, np.eye(4), EE_JOINT[s]) for k, sz in (("socket", (0.084, 0.066, 0.039)), ("peg", (0.072, 0.054, 0.051)))}
        for s in ("left", "right")}                                     # one box per kind per hand (fixed shapes: only placements change between calls)
PARTS_ALL = ["d_flat", "dual", "keyed", "round", "square"]
FAR = np.eye(4)
FAR[:3, 3] = (5.0, 5.0, -5.0)
MARGIN = 0.015                                                          # parts as obstacles are this much bigger on every side (the arms keep clear)
OBST = {f"{sh}_{k}": _box(f"obst_{sh}_{k}", tuple(v + 2 * MARGIN for v in sz), FAR) for sh in PARTS_ALL
        for k, sz in (("socket", (0.084, 0.066, 0.039)), ("peg", (0.072, 0.054, 0.051)))}    # every part on the table / in the bin, as a box (set_obstacles)
TIGHT_MARGIN = 0.005                                                    # the same parts barely inflated: only for the last few cm of a grasp (set_tight)
OBST_T = {n: _box(f"obst_{n}", tuple(v + 2 * TIGHT_MARGIN for v in sz), FAR) for n, sz in
          ((f"{sh}_{k}", sz) for sh in PARTS_ALL for k, sz in (("socket", (0.084, 0.066, 0.039)), ("peg", (0.072, 0.054, 0.051))))}
CENTRE = {"socket": 0.0195, "peg": 0.0255}                              # box centre above the part origin along its z


def _ids(prefixes):
    return [i for i, o in enumerate(GEOM.geometryObjects) if o.name.startswith(prefixes)]


ARM = {s: _ids((f"link_{s}_arm_3", f"link_{s}_arm_4", f"link_{s}_arm_5", f"link_{s}_arm_6", f"FT_sensor_{s[0].upper()}", f"ee_{s}", f"ee_finger_{s[0]}"))
       for s in ("left", "right")}
UPPER = {s: _ids((f"link_{s}_arm_3", f"link_{s}_arm_4", f"link_{s}_arm_5")) for s in ("left", "right")}       # kept off the table / bin
TRUNK = _ids(("link_torso_5", "link_head"))
HELD_IDS = {s: list(HELD[s].values()) for s in HELD}
PAIRS = ([(a, b) for a in ARM["left"] + HELD_IDS["left"] for b in ARM["right"] + HELD_IDS["right"]]
         + [(a, b) for s in ("left", "right") for a in ARM[s][:3] for b in TRUNK]
         + [(a, b) for s in ("left", "right") for a in UPPER[s] for b in ENV]
         + [(a, b) for s in ("left", "right") for a in ARM[s] if a not in UPPER[s] for b in ENV[:1]]   # hands / fingers / FT sensors vs the table top
         + [(a, b) for s in ("left", "right") for a in ARM[s] + HELD_IDS[s] for b in list(OBST.values()) + list(OBST_T.values())])
for a, b in PAIRS:
    GEOM.addCollisionPair(pin.CollisionPair(a, b))
DATA, GDATA = MODEL.createData(), pin.GeometryData(GEOM)
_HELD_PAIRS = {(s, k): [i for i, cp in enumerate(GEOM.collisionPairs) if HELD[s][k] in (cp.first, cp.second)] for s in HELD for k in HELD[s]}
_OBST_PAIRS = {n: [i for i, cp in enumerate(GEOM.collisionPairs) if g in (cp.first, cp.second)] for n, g in OBST.items()}
_OBST_T_PAIRS = {n: [i for i, cp in enumerate(GEOM.collisionPairs) if g in (cp.first, cp.second)] for n, g in OBST_T.items()}
_PLACED = set()
_TIGHT = [False]


def set_tight(on):
    """Parts as obstacles inflated by TIGHT_MARGIN instead of MARGIN (a grasp's final descent between close neighbours)."""
    _TIGHT[0] = bool(on)
    return _TIGHT[0]


def set_obstacles(poses):
    """Where the parts are now: {part name: 4x4 pose (origin at the back / bottom face, z along the mating axis)}; parts not given are removed."""
    _PLACED.clear()
    for n, g in OBST.items():
        if n in poses:
            kind = n.rsplit("_", 1)[1]
            pl = pin.SE3(np.asarray(poses[n], float) @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, CENTRE[kind]], [0, 0, 0, 1.0]]))
            GEOM.geometryObjects[g].placement = pl
            GEOM.geometryObjects[OBST_T[n]].placement = pl
            _PLACED.add(n)
        else:
            GEOM.geometryObjects[g].placement = pin.SE3(FAR)
            GEOM.geometryObjects[OBST_T[n]].placement = pin.SE3(FAR)
    return len(_PLACED)


def hits(q, held=None, first=False, ignore=()):
    """Colliding pairs at joint values q (dict). held {side: (T box centre in the ee frame, box size)}: a side not in held carries nothing; ignore: part names
    left out (the one being grasped, the socket being filled)."""
    held = held or {}
    qv = pin.neutral(MODEL)
    for n, i in _QI.items():
        if n in q:
            qv[i] = q[n]
    carried = set()
    for s in ("left", "right"):
        if s in held:
            T, size = held[s]
            hk = "socket" if abs(size[0] - 0.084) < 1e-3 else "peg"
            GEOM.geometryObjects[HELD[s][hk]].placement = EE_FRAME[s] * pin.SE3(np.asarray(T, float))
            carried.add(HELD[s][hk])
    every_held = {g for s in HELD for g in HELD[s].values()}
    for s in ("left", "right"):
        for k in HELD[s]:
            for i in _HELD_PAIRS[(s, k)]:                               # on only if every held box in the pair is carried now (a held-held pair needs both)
                cp = GEOM.collisionPairs[i]
                on = all(g in carried for g in (cp.first, cp.second) if g in every_held)
                GDATA.activateCollisionPair(i) if on else GDATA.deactivateCollisionPair(i)
    off_ = {i for s in HELD for k, g in HELD[s].items() if g not in carried for i in _HELD_PAIRS[(s, k)]}   # pairs with a held box nobody carries now

    def empty_hand(i):
        return i in off_
    for n in _OBST_PAIRS:
        on = n in _PLACED and n not in ignore
        for i in _OBST_PAIRS[n]:
            GDATA.activateCollisionPair(i) if on and not _TIGHT[0] and not empty_hand(i) else GDATA.deactivateCollisionPair(i)
        for i in _OBST_T_PAIRS[n]:
            GDATA.activateCollisionPair(i) if on and _TIGHT[0] and not empty_hand(i) else GDATA.deactivateCollisionPair(i)
    for r in GDATA.collisionResults:                                    # results are not reset for pairs the solver skips: clear them all first
        r.clear()
    pin.computeCollisions(MODEL, DATA, GEOM, GDATA, qv, first)
    out = []
    active = GDATA.activeCollisionPairs
    for k, cp in enumerate(GEOM.collisionPairs):
        if active[k] and GDATA.collisionResults[k].isCollision():          # a switched-off pair keeps its last result: skip it
            out.append(f"{GEOM.geometryObjects[cp.first].name} | {GEOM.geometryObjects[cp.second].name}")
            if first:
                break
    return out
