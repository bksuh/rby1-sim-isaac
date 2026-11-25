"""Dev picture: on the last look image of each part, the outline of its mating face where it truly is (green) and where each method puts it: the grasp-implied pose
(blue), the CAD fit (orange), hand_net (red); with each method's sideways / along-axis / axis-angle error against the truth. Saved as <out>/error_<kind>.png and error_both.png."""
import cv2
import numpy as np

COLORS = {"truth": (0, 220, 0), "grasp": (40, 120, 255), "cad": (255, 150, 0), "net": (230, 30, 30)}
FACE = {"socket": (0.042, 0.033, 0.039), "peg": (0.036, 0.027, 0.021)}


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def outline(K, T_cam, T, kind):
    a, b, z = FACE[kind]
    P = np.array([[-a, -b, z], [a, -b, z], [a, b, z], [-a, b, z], [0, 0, z], [0, 0, z + 0.03]])
    Pw = P @ T[:3, :3].T + T[:3, 3]
    Ci = np.linalg.inv(T_cam)
    pc = Pw @ Ci[:3, :3].T + Ci[:3, 3]
    uv = pc @ K.T
    return uv[:, :2] / uv[:, 2:3]


def errors(T, Tt):
    e = T[:3, 3] - Tt[:3, 3]
    z = Tt[:3, 2]
    along = e @ z
    side = np.linalg.norm(e - along * z)
    ang = np.degrees(np.arccos(np.clip(T[:3, 2] @ z, -1, 1)))
    return side * 1000, abs(along) * 1000, ang


def draw(looks, truth, out, ee_now=None):
    tiles, lines = [], []
    for kind, L in looks.items():
        name = min((n for n in truth["parts"] if n.endswith(kind)), key=lambda n: np.linalg.norm(np.array(truth["parts"][n]["pos"]) - L["grasp"][:3, 3]))
        P = truth["parts"][name]
        Tt = np.eye(4)
        Tt[:3, :3], Tt[:3, 3] = quat_matrix(P["quat"]), P["pos"]
        if ee_now is not None:                       # the truth is from the end of the run: carry the part back with its hand to where it was at this look
            Tt = L["T_ee"] @ np.linalg.inv(ee_now[L["side"]]) @ Tt
        img = L["rgb"].copy()
        y = 18
        for m, T in (("truth", Tt), ("grasp", L["grasp"]), ("cad", L["cad"]), ("net", L["net"])):
            if T is None:
                continue
            uv = outline(L["K"], L["T_cam"], T, kind)
            cv2.polylines(img, [np.round(uv[:4]).astype(np.int32)], True, COLORS[m], 1 if m != "truth" else 2, cv2.LINE_AA)
            cv2.arrowedLine(img, tuple(int(v) for v in uv[4]), tuple(int(v) for v in uv[5]), COLORS[m], 1, cv2.LINE_AA, tipLength=0.3)
            label = m if m == "truth" else f"{m}: side {errors(T, Tt)[0]:.1f} mm, along {errors(T, Tt)[1]:.1f} mm, axis {errors(T, Tt)[2]:.1f} deg"
            cv2.putText(img, label, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3, cv2.LINE_AA)
            cv2.putText(img, label, (6, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLORS[m], 1, cv2.LINE_AA)
            y += 18
            if m != "truth":
                lines.append(f"ERRVIS {kind} {label}")
        cv2.putText(img, f"{kind} ({name})", (6, 470), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
        cv2.imwrite(str(out / f"error_{kind}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        tiles.append(img)
    if tiles:
        cv2.imwrite(str(out / "error_both.png"), cv2.cvtColor(np.hstack(tiles), cv2.COLOR_RGB2BGR))
    return "\n".join(lines)
