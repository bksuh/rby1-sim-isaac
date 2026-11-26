"""YOLO shape detector for the look step (ultralytics YOLO26, in the go2w_vision venv).
  data:    python yolo_shape.py data  RAW_DIR OUT_DIR      yologen.py npz -> YOLO dataset (images + boxes; class = kind x shape), 10 % validation
  preview: python yolo_shape.py preview OUT_DIR           a sheet of labelled training images (to check the boxes)
  train:   python yolo_shape.py train OUT_DIR [model]      fine-tune (default yolo26s.pt), weights -> models/yolo_shape.pt
  eval:    python yolo_shape.py eval OUT_DIR               shape accuracy of the trained model on the validation images
The box is the projected CAD box of the part the camera looks at (socket body; peg plate + pin), the class its kind and shape."""
import shutil
import sys
from pathlib import Path

import numpy as np

SHAPES = ("round", "square", "d_flat", "keyed", "dual")
CLASSES = [f"{k}_{s}" for k in ("peg", "socket") for s in SHAPES]
EXTENT = {"socket": ((0.084, 0.066), (0.0, 0.039)), "peg": ((0.072, 0.054), (0.0, 0.051))}      # (x, y) size, z range from the back face (peg: plate + pin)
HERE = Path(__file__).resolve().parent


def box_px(K, T_cam, T_part, kind, size):
    """Pixel box (x0, y0, x1, y1) of the part's CAD box in the image, or None when behind the camera / outside."""
    (sx, sy), (z0, z1) = EXTENT[kind]
    pts = np.array([[cx * sx / 2, cy * sy / 2, z, 1.0] for cx in (-1, 1) for cy in (-1, 1) for z in (z0, z1)]).T
    pc = (np.linalg.inv(T_cam) @ T_part @ pts)[:3]
    if (pc[2] <= 0.01).any():
        return None
    uv = (K @ pc)[:2] / pc[2]
    h, w = size
    x0, y0 = np.clip(uv.min(axis=1), 0, [w - 1, h - 1])
    x1, y1 = np.clip(uv.max(axis=1), 0, [w - 1, h - 1])
    if x1 - x0 < 8 or y1 - y0 < 8:
        return None
    return x0, y0, x1, y1


def make_data(raw, out):
    import cv2
    raw, out = Path(raw), Path(out)
    for sub in ("images/train", "images/val", "labels/train", "labels/val"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    files = sorted(raw.glob("y_*.npz"))
    n = 0
    for i, f in enumerate(files):
        d = np.load(f)
        rgb, K, T_cam = d["rgb"], d["K"], d["T_cam"]
        b = box_px(K, T_cam, d["T_part"], str(d["kind"]), rgb.shape[:2])
        if b is None:
            continue
        split = "val" if int(f.stem.split("_")[1]) % 10 == 0 else "train"      # by step: both cameras of a step on the same side (files alternate left / right)
        cls = CLASSES.index(f"{d['kind']}_{d['shape']}")
        h, w = rgb.shape[:2]
        x0, y0, x1, y1 = b
        cv2.imwrite(str(out / "images" / split / f"{f.stem}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        (out / "labels" / split / f"{f.stem}.txt").write_text(f"{cls} {(x0 + x1) / 2 / w:.6f} {(y0 + y1) / 2 / h:.6f} {(x1 - x0) / w:.6f} {(y1 - y0) / h:.6f}\n")
        n += 1
    (out / "data.yaml").write_text(f"path: {out}\ntrain: images/train\nval: images/val\nnames:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(CLASSES)))
    print(f"{n} labelled images from {len(files)} -> {out}")


def preview(out, k=12):
    import cv2
    out = Path(out)
    imgs = sorted((out / "images" / "train").glob("*.jpg"))[:k]
    tiles = []
    for p in imgs:
        im = cv2.imread(str(p))
        h, w = im.shape[:2]
        for line in (out / "labels" / "train" / f"{p.stem}.txt").read_text().split("\n"):
            if not line.strip():
                continue
            c, cx, cy, bw, bh = map(float, line.split())
            x0, y0, x1, y1 = int((cx - bw / 2) * w), int((cy - bh / 2) * h), int((cx + bw / 2) * w), int((cy + bh / 2) * h)
            cv2.rectangle(im, (x0, y0), (x1, y1), (0, 0, 255), 2)
            cv2.putText(im, CLASSES[int(c)], (x0, max(15, y0 - 5)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        tiles.append(cv2.resize(im, (w // 2, h // 2)))
    rows = [np.hstack(tiles[i:i + 4]) for i in range(0, len(tiles) - len(tiles) % 4, 4)]
    cv2.imwrite(str(out / "preview.jpg"), np.vstack(rows))
    print(out / "preview.jpg")


def train(out, model="yolo26s.pt", epochs=40):
    from ultralytics import YOLO
    out = Path(out)
    m = YOLO(model)
    m.train(data=str(out / "data.yaml"), epochs=epochs, imgsz=640, batch=32, project=str(out / "runs"), name="shape", exist_ok=True,
            hsv_v=0.4, degrees=5, translate=0.1, scale=0.3, fliplr=0.0, mosaic=0.5, close_mosaic=5, patience=15, plots=False)
    best = out / "runs" / "shape" / "weights" / "best.pt"
    (HERE / "models").mkdir(exist_ok=True)
    shutil.copy(best, HERE / "models" / "yolo_shape.pt")
    print("weights ->", HERE / "models" / "yolo_shape.pt")


def evaluate(out, weights=None):
    from ultralytics import YOLO
    out = Path(out)
    m = YOLO(str(weights or HERE / "models" / "yolo_shape.pt"))
    ok = tot = miss = 0
    conf = np.zeros((10, 10), int)
    for p in sorted((out / "images" / "val").glob("*.jpg")):
        truth = int((out / "labels" / "val" / f"{p.stem}.txt").read_text().split()[0])
        r = m.predict(str(p), verbose=False, conf=0.1)[0]
        kind_ok = [int(c) for c, s in zip(r.boxes.cls, r.boxes.conf) if CLASSES[int(c)].split("_")[0] == CLASSES[truth].split("_")[0]]
        tot += 1
        if not kind_ok:
            miss += 1
            continue
        pred = kind_ok[0]                                           # highest confidence first
        conf[truth, pred] += 1
        ok += pred == truth
    print(f"shape accuracy {ok}/{tot} = {ok / max(tot, 1) * 100:.1f} % (no detection of that kind: {miss})")
    print("confusion (rows truth, cols predicted):", CLASSES)
    print(conf)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "data":
        make_data(sys.argv[2], sys.argv[3])
    elif cmd == "preview":
        preview(sys.argv[2])
    elif cmd == "train":
        train(sys.argv[2], *(sys.argv[3:4] or []))
    elif cmd == "eval":
        evaluate(sys.argv[2])
