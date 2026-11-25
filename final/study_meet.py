"""Offline: where should the two hands be so that EACH wrist camera looks at the part the OTHER hand holds, mating face towards it (shape check of both parts at once)?
A wrist camera sits 67 mm beside the tool axis and looks 32 degrees away from it, so with the hands coaxial neither sees the other part; the hands meet at an angle instead.
Search (search(center)): the part NOT centred is held still with its face at F; its hand's tool direction (yaw, pitch) and roll are tried, the centred part goes on that
hand's camera axis at distance L, face square to the camera; then the other hand's roll; keep poses where the other camera sees F near its image centre, both arms solve.
MEET_CENTER=socket (default: the opening is the harder one to read) or peg; MEET_F=x,y,z.
Writes meet_pose.json {"right": 4x4 ee, "left": 4x4 ee, ...}.   /isaac-sim/python.sh final/study_meet.py"""
import itertools
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.environ.get("RT758", "/home/hyoseok/rt758-assembly") + "/sim")
import grasp  # noqa: E402
import ik  # noqa: E402
import kin  # noqa: E402
import robot as RB  # noqa: E402

K = np.array([[305.3, 0, 320], [0, 305.3, 240], [0, 0, 1]])        # wrist cameras: focal 10 mm, aperture 20.96 x 15.72 mm, 640 x 480
TIP = {"peg": RB.PAD - grasp.SPEC["peg"]["depth"] + 0.051, "socket": RB.PAD - grasp.SPEC["socket"]["depth"] + 0.039}   # ee origin -> mating face along the tool
F = np.array([float(v) for v in os.environ.get("MEET_F", "0.42,-0.04,1.05").split(",")])   # the face of the part that is NOT centred (held still)


def rot(axis, a):
    return kin.rodrigues(axis, a)


def ee_frame(tool, roll):
    """ee rotation whose tool axis (-z) is `tool`, x turned by `roll` about it."""
    z = -tool / np.linalg.norm(tool)
    a = np.array([0, 0, 1.0]) if abs(z[2]) < 0.9 else np.array([1.0, 0, 0])
    x0 = np.cross(a, z)
    x0 /= np.linalg.norm(x0)
    x = rot(z, roll) @ x0
    return np.column_stack([x, np.cross(z, x), z])


def pose(R, p):
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = R, p
    return T


def view(T_ee, M, point, normal):
    """(pixel distance from the image centre, angle between the face normal and the direction to the camera) for a face at `point` seen by the camera on T_ee."""
    T_cam = T_ee @ M
    uv = kin.project(K, T_cam, point[None])[0]
    if np.isnan(uv).any():
        return 1e9, 180
    c = T_cam[:3, 3]
    ang = np.degrees(np.arccos(np.clip(normal @ (c - point) / np.linalg.norm(c - point), -1, 1)))
    return float(np.linalg.norm(uv - (320, 240))), float(ang)


KIND = {"right": "peg", "left": "socket"}
FACE = {"socket": (0.042, 0.033, 0.039), "peg": (0.036, 0.027, 0.021)}


def own_part(T_ee, kind):
    """Nominal pose of the part a back grasp holds (z along the tool, y along the closing axis)."""
    tool = -T_ee[:3, 2]
    T = np.eye(4)
    T[:3, :3] = np.column_stack([np.cross(T_ee[:3, 0], tool), T_ee[:3, 0], tool])
    T[:3, 3] = T_ee[:3, 3] + tool * (RB.PAD - grasp.SPEC[kind]["depth"])
    return T


def seen(T_ee_cam_holder, mount, own_kind, partner_T, partner_kind):
    """(fraction of the partner's mating face hidden behind the camera's own held part, downward slope of the sightline to it) for the camera on T_ee_cam_holder."""
    import cv2
    import parts_model as PM
    Kq = K / 4.0
    Kq[2, 2] = 1.0
    T_cam = T_ee_cam_holder @ mount
    own = own_part(T_ee_cam_holder, own_kind)
    m_own = np.zeros((120, 160), np.uint8)
    for c in PM.corners(own_kind):
        uv = kin.project(Kq, T_cam, c @ own[:3, :3].T + own[:3, 3])
        if not np.isnan(uv).any():
            cv2.fillConvexPoly(m_own, cv2.convexHull(uv.astype(np.int32)), 1)
    a, b, z = FACE[partner_kind]
    face = np.array([[-a, -b, z], [a, -b, z], [a, b, z], [-a, b, z]]) @ partner_T[:3, :3].T + partner_T[:3, 3]
    uv = kin.project(Kq, T_cam, face)
    if np.isnan(uv).any():
        return 1.0, 1.0
    m_face = np.zeros((120, 160), np.uint8)
    cv2.fillConvexPoly(m_face, uv.astype(np.int32), 1)
    occ = (m_face & m_own).sum() / max(1, m_face.sum())
    ray = face.mean(0) - T_cam[:3, 3]
    return float(occ), float(-ray[2] / np.linalg.norm(ray))
DIR = {"right": np.array([0, 1.0, 0]), "left": np.array([0, -1.0, 0])}        # roughly where each hand's part faces: at the other hand


def search(center, F=F):
    """`center`: the part put dead centre and square-on in the other hand's camera ("socket": its opening is the harder one to read). The other part is held still with its
    face at F; its holder's camera ("viewer") looks at the centred part; the centred part's holder ("holder") is turned so that its camera sees F."""
    holder = "left" if center == "socket" else "right"
    viewer = "right" if holder == "left" else "left"
    side = 1.0 if holder == "left" else -1.0                                                 # the socket stays to the left (+y) of the peg
    cands = []
    rolls = np.radians(np.arange(0, 360, 30))
    for yaw, pitch, roll_v, L in itertools.product(np.radians(range(-60, 61, 15)), np.radians(range(-30, 31, 15)), rolls, (0.16, 0.20, 0.24)):
        u_v = rot([0, 0, 1], yaw) @ rot([1, 0, 0], pitch) @ DIR[viewer]                     # the viewer's own part's facing direction
        T_v = pose(ee_frame(u_v, roll_v), F - u_v * TIP[KIND[viewer]])
        cam_v = T_v @ kin.MOUNTS[viewer]
        P = cam_v[:3, 3] + cam_v[:3, 2] * L                                                  # the centred part's face on the viewer camera's axis
        u_h = -cam_v[:3, 2]                                                                  # facing the viewer camera
        if np.linalg.norm(P - F) < 0.10 or side * (P[1] - F[1]) < 0.06 or P[0] < 0.36 or P[2] < 0.98:   # clear of the other part (on its side), of the body, of the table
            continue
        for roll_h in rolls:
            T_h = pose(ee_frame(u_h, roll_h), P - u_h * TIP[KIND[holder]])
            d, ang = view(T_h, kin.MOUNTS[holder], F, u_v)
            if d < 200 and ang < 45:
                # each camera: is the partner's face hidden behind its own held part, and does it look down at the table behind the partner (a cluttered background)?
                occ_v, down_v = seen(T_v, kin.MOUNTS[viewer], KIND[viewer], own_part(T_h, KIND[holder]), KIND[holder])
                occ_h, down_h = seen(T_h, kin.MOUNTS[holder], KIND[holder], own_part(T_v, KIND[viewer]), KIND[viewer])
                if max(occ_v, occ_h) > 0.05:
                    continue
                score = d + 2 * ang + 150 * (max(0.0, down_v - 0.2) + max(0.0, down_h - 0.2))
                cands.append((score, {viewer: T_v, holder: T_h}, {KIND[holder]: (P, u_h), KIND[viewer]: (F, u_v)}, L, ang))
    cands.sort(key=lambda c: c[0])
    print(f"{len(cands)} candidate pairs where both cameras see the other part; solving the arms from the best")
    q = dict(RB.WORK)
    for score, T, faces, L, ang in cands[:300]:
        sols = {s_: ik.solve(s_, T[s_], q) for s_ in ("right", "left")}
        if any(v is None for v in sols.values()):
            continue
        return {"right": T["right"].tolist(), "left": T["left"].tolist(), "peg_tip": faces["peg"][0].tolist(), "pin_dir": faces["peg"][1].tolist(),
                "socket_face": faces["socket"][0].tolist(), "opening_dir": faces["socket"][1].tolist(), "centred": center, "L": L,
                "q": {**sols["right"], **sols["left"]}, "score": score, "oblique_view_angle": ang}
    return None


def second_look(best):
    """The other part centred next: a pose pair with the roles swapped, the face that stays put where the first pose left it (both hands move, at the same time). The swapped
    search from a few faces near it; the one nearest the first pose's joints (shortest move)."""
    other = "peg" if best["centred"] == "socket" else "socket"
    face = np.array(best["socket_face"] if other == "peg" else best["peg_tip"])
    found = []
    for dz in (0.0, -0.06, -0.12):
        for dx in (0.0, 0.05):
            r = search(other, F=face + np.array([dx, 0, dz]))
            if r is not None:
                found.append((sum(abs(v - best["q"][n]) for n, v in r["q"].items()), r))
    return min(found, key=lambda f: f[0])[1] if found else None


if __name__ == "__main__":
    best = search(os.environ.get("MEET_CENTER", "socket"))
    if best is None:
        print("nothing reachable")
        sys.exit(1)
    best["second_look"] = second_look(best)
    if best["second_look"]:
        lk = best["second_look"]
        qq = {**RB.WORK, **lk["q"]}
        print("second look:", lk["centred"], "centred; peg tip at pixel", kin.project(K, kin.camera_pose("left", qq), np.array(lk["peg_tip"])[None])[0].round(0), "of the left camera,",
              f"joint move {sum(abs(v - best['q'][n]) for n, v in lk['q'].items()):.2f} rad, oblique {lk['oblique_view_angle']:.0f} deg")
    else:
        print("no second look found")
    q = {**RB.WORK, **best["q"]}
    for side, M_key, point, normal in (("left", "left", np.array(best["peg_tip"]), np.array(best["pin_dir"])), ("right", "right", np.array(best["socket_face"]), np.array(best["opening_dir"]))):
        T_cam = kin.camera_pose(M_key, q)
        print(side, "camera sees the partner face at pixel", kin.project(K, T_cam, point[None])[0].round(0), "distance", round(float(np.linalg.norm(T_cam[:3, 3] - point)), 3))
    print({k: v for k, v in best.items() if k not in ("right", "left", "q")})
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "meet_pose.json"), "w") as f:
        json.dump(best, f, indent=1)
