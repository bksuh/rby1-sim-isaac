"""Offline score of scan.py on the logged scans (policy_scanlog.py): every true part matched to the nearest estimate of its kind (within 40 mm); found, mating axis right
(the estimate's +z within 37 degrees of the true one: pin / opening direction), position error. Draws <out>/scaneval_seed<N>.png (estimates green, misses red).
  PYTHONPATH=/home/hyoseok/rt758-assembly/sim /isaac-sim/python.sh final/scan_eval.py [seeds...]"""
import glob
import os
import re
import sys

import cv2
import numpy as np

import kin
import sam_client
import scan

USE_SAM = os.environ.get("SCAN_SAM", "1") == "1"

OUT = "/tmp/rt758_dev"


def rot(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def evaluate(path):
    d = np.load(path)
    found = scan.scan(d["rgb"], d["K"], d["T_cam"], instances=sam_client.parts(d["rgb"]) if USE_SAM else None)
    rows, used = [], set()
    for name, pos, quat in zip(d["names"], d["pos"], d["quat"]):
        kind = "peg" if name.endswith("peg") else "socket"
        z_true = rot(quat)[:, 2]
        cands = [(np.linalg.norm(f["T"][:2, 3] - pos[:2]), i) for i, f in enumerate(found) if f["kind"] == kind and i not in used]
        dist, i = min(cands, default=(1e9, None))
        if i is None or dist > 0.04:
            rows.append((str(name), kind, z_true, None))
            continue
        used.add(i)
        rows.append((str(name), kind, z_true, (dist, float(found[i]["T"][:3, 2] @ z_true), found[i])))
    img = d["rgb"].copy()
    for name, kind, z, r in rows:
        if r is None:
            continue
        sil = scan._full_silhouette(kind, r[2]["T"], d["K"], d["T_cam"], img.shape[:2]).astype(np.uint8)
        cnts, _ = cv2.findContours(sil, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(img, cnts, -1, (0, 255, 0) if r[1] > 0.8 else (255, 140, 0), 2)
    for name, pos, quat in zip(d["names"], d["pos"], d["quat"]):
        uv = kin.project(d["K"], d["T_cam"], pos[None])[0]
        ok = any(n == str(name) and r is not None and r[1] > 0.8 for n, _, _, r in rows)
        cv2.putText(img, str(name).replace("_peg", "P").replace("_socket", "S") + ("" if ok else " X"), (int(uv[0]) - 20, int(uv[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.4,
                    (255, 255, 255) if ok else (255, 0, 0), 1, cv2.LINE_AA)
    cv2.imwrite(os.path.join(OUT, "scaneval_" + os.path.basename(path).replace(".npz", ".png")), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    return rows, len(found)


if __name__ == "__main__":
    seeds = sys.argv[1:]
    pattern = os.environ.get("SCAN_FILES", f"{OUT}/scanlog_seed*.npz")          # also datagen scenes (same keys), e.g. SCAN_FILES='/tmp/rt758_dev/datagen/scan_110[0-1]?.npz'
    paths = sorted(glob.glob(pattern), key=lambda p: int(re.findall(r"(\d+)\.npz", p)[0]))
    paths = [p for p in paths if not seeds or re.findall(r"(\d+)\.npz", p)[0] in seeds]
    tot = {k: [0, 0, 0, []] for k in ("peg", "socket")}           # parts, found, axis right, xy errors
    for p in paths:
        rows, n = evaluate(p)
        bad = []
        for name, kind, z, r in rows:
            t = tot[kind]
            t[0] += 1
            if r is None:
                bad.append(f"{name} missed")
                continue
            t[1] += 1
            t[3].append(r[0])
            if r[1] > 0.8:
                t[2] += 1
                if "shape" in r[2]:
                    t.append(r[2]["shape"] == name.rsplit("_", 1)[0])
            else:
                bad.append(f"{name} axis off ({r[2]['face']} {r[2]['opening']}, dot {r[1]:+.2f})")
        print(f"{os.path.basename(p)}: {n} estimates; " + ("; ".join(bad) if bad else "all right"))
    for k, (n, f, a, e, *sh) in tot.items():
        print(f"{k:6s}: found {f}/{n}, axis right {a}/{n}, xy error mean {np.mean(e) * 1000:.1f} mm, max {np.max(e) * 1000:.1f} mm; shape named from the head camera for {len(sh)}, "
              f"right {sum(sh)}" if e else f"{k}: none")
