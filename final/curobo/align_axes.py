"""cuRobo takes only joints whose axis is a coordinate axis; the RB-Y1 shoulders (left/right_arm_0) turn about axes tilted 20 deg about x. Rewrite the URDF
exactly: the joint frame turned by R (about x) so its axis becomes y, and everything given in the child link's frame (visual / collision / inertial origins,
the child joints' origins) turned back by R^T. Same kinematics, verified by FK in curobo/check_align.py.
  python3 final/curobo/align_axes.py final/curobo/rby1.urdf final/curobo/rby1_aligned.urdf"""
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np


def rpy_to_R(r, p, y):
    cr, sr, cp, sp, cy, sy = math.cos(r), math.sin(r), math.cos(p), math.sin(p), math.cos(y), math.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr], [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr], [-sp, cp * sr, cp * cr]])


def R_to_rpy(R):
    p = math.asin(max(-1.0, min(1.0, -R[2, 0])))
    if abs(math.cos(p)) > 1e-9:
        return math.atan2(R[2, 1], R[2, 2]), p, math.atan2(R[1, 0], R[0, 0])
    return math.atan2(-R[1, 2], R[1, 1]), p, 0.0


def get(o):
    xyz = [float(v) for v in (o.get("xyz") or "0 0 0").split()] if o is not None else [0, 0, 0]
    rpy = [float(v) for v in (o.get("rpy") or "0 0 0").split()] if o is not None else [0, 0, 0]
    return np.array(xyz), rpy_to_R(*rpy)


def put(el, t, R):
    o = el.find("origin")
    if o is None:
        o = ET.SubElement(el, "origin")
    o.set("xyz", " ".join(f"{v:.9f}" for v in t))
    o.set("rpy", " ".join(f"{v:.9f}" for v in R_to_rpy(R)))


src, dst = sys.argv[1], sys.argv[2]
tree = ET.parse(src)
root = tree.getroot()
links = {l.get("name"): l for l in root.findall("link")}
for j in root.findall("joint"):
    a = j.find("axis")
    if a is None:
        continue
    v = np.array([float(x) for x in a.get("xyz").split()])
    if sorted(abs(v)) == [0, 0, 1]:
        continue
    assert abs(v[0]) < 1e-9, "only tilts about x handled"
    th = math.atan2(v[2], v[1])                                       # R_x(th) @ (0, 1, 0) = v
    Ra = np.array([[1, 0, 0], [0, math.cos(th), -math.sin(th)], [0, math.sin(th), math.cos(th)]])
    t, R = get(j.find("origin"))
    put(j, t, R @ Ra)
    a.set("xyz", "0 1 0")
    child = j.find("child").get("link")
    for tag in ("visual", "collision", "inertial"):                   # things in the child's frame: turned back
        for el in links[child].findall(tag):
            t2, R2 = get(el.find("origin"))
            put(el, Ra.T @ t2, Ra.T @ R2)
            inert = el.find("inertia") if tag == "inertial" else None
            if inert is not None:                                      # inertia tensor stays in the inertial frame (its origin carries the turn)
                pass
    for j2 in root.findall("joint"):                                   # the child's own joints
        if j2.find("parent").get("link") == child:
            t2, R2 = get(j2.find("origin"))
            put(j2, Ra.T @ t2, Ra.T @ R2)
    print(f"{j.get('name')}: axis {v} -> y, frame turned {math.degrees(th):+.1f} deg about x")
for m in root.findall("mobile"):                                       # a non-URDF tag
    root.remove(m)
tree.write(dst)
