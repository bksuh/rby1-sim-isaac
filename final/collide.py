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
HELD = {s: _box(f"held_{s}", (0.01, 0.01, 0.01), np.eye(4), EE_JOINT[s]) for s in ("left", "right")}


def _ids(prefixes):
    return [i for i, o in enumerate(GEOM.geometryObjects) if o.name.startswith(prefixes)]


ARM = {s: _ids((f"link_{s}_arm_3", f"link_{s}_arm_4", f"link_{s}_arm_5", f"link_{s}_arm_6", f"FT_sensor_{s[0].upper()}", f"ee_{s}", f"ee_finger_{s[0]}"))
       for s in ("left", "right")}
UPPER = {s: _ids((f"link_{s}_arm_3", f"link_{s}_arm_4", f"link_{s}_arm_5")) for s in ("left", "right")}       # kept off the table / bin
TRUNK = _ids(("link_torso_5", "link_head"))
PAIRS = ([(a, b) for a in ARM["left"] + [HELD["left"]] for b in ARM["right"] + [HELD["right"]]]
         + [(a, b) for s in ("left", "right") for a in ARM[s][:3] for b in TRUNK]
         + [(a, b) for s in ("left", "right") for a in UPPER[s] for b in ENV])
for a, b in PAIRS:
    GEOM.addCollisionPair(pin.CollisionPair(a, b))
DATA, GDATA = MODEL.createData(), pin.GeometryData(GEOM)
_HELD_PAIRS = {s: [k for k, cp in enumerate(GEOM.collisionPairs) if HELD[s] in (cp.first, cp.second)] for s in ("left", "right")}


def hits(q, held=None, first=False):
    """Colliding pairs at joint values q (dict). held {side: (T part in the ee frame, box size)}; a side not in held carries nothing."""
    held = held or {}
    qv = pin.neutral(MODEL)
    for n, i in _QI.items():
        if n in q:
            qv[i] = q[n]
    for s in ("left", "right"):
        on = s in held
        for k in _HELD_PAIRS[s]:
            GDATA.activateCollisionPair(k) if on else GDATA.deactivateCollisionPair(k)
        if on:
            T, size = held[s]
            GEOM.geometryObjects[HELD[s]].placement = EE_FRAME[s] * pin.SE3(np.asarray(T, float))
            GEOM.geometryObjects[HELD[s]].geometry = hppfcl.Box(*size)
    GDATA_ = pin.GeometryData(GEOM) if held else GDATA                  # a changed held box needs fresh geometry data
    for s in ("left", "right"):
        for k in _HELD_PAIRS[s]:
            GDATA_.activateCollisionPair(k) if s in held else GDATA_.deactivateCollisionPair(k)
    pin.computeCollisions(MODEL, DATA, GEOM, GDATA_, qv, first)
    out = []
    for k, cp in enumerate(GEOM.collisionPairs):
        if GDATA_.collisionResults[k].isCollision():
            out.append(f"{GEOM.geometryObjects[cp.first].name} | {GEOM.geometryObjects[cp.second].name}")
            if first:
                break
    return out
