"""The head-camera part model: from a SAM 3 instance crop, which part it is (kind x shape, 10 classes) and where its mating axis points (unit vector in the camera frame: pin
tip / socket opening direction; up / down / sideways follows). Trained on simulator scenes (datagen.py) with the true poses as labels; the CAD silhouette fit (scan.py) then
gives the millimetres.
  build:  <venv python> -I final/part_net.py build /tmp/rt758_dev/datagen /tmp/rt758_dev/parts_ds.npz      (SAM 3 masks of every scene, matched to the true parts)
  train:  <venv python> -I final/part_net.py train /tmp/rt758_dev/parts_ds.npz final/models/part_net.pt
Runs in the torch venv (go2w_vision/.venv), not in Isaac's Python."""
import glob
import os
import sys

import numpy as np

SHAPES = ("round", "square", "d_flat", "keyed", "dual")
KINDS = ("peg", "socket")
CLASSES = [f"{s}_{k}" for k in KINDS for s in SHAPES]
SIZE = 128
BOX_CENTRE = {"peg": np.array([0, 0, 0.0105]), "socket": np.array([0, 0, 0.0195])}     # parts_model base boxes


def quat_matrix(q):
    w, x, y, z = q
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)], [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def crop(rgb, mask, size=SIZE, pad=0.15):
    """Square crop around the mask (padded), the background outside the mask grey, resized to size x size."""
    import cv2
    ys, xs = np.nonzero(mask)
    cx, cy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
    half = max(xs.max() - xs.min(), ys.max() - ys.min()) * (0.5 + pad) + 2
    x0, y0 = int(round(cx - half)), int(round(cy - half))
    n = int(round(2 * half))
    img = np.where(cv2.dilate(mask.astype(np.uint8), np.ones((5, 5), np.uint8))[..., None] > 0, rgb, 128).astype(np.uint8)
    big = np.full((n, n, 3), 128, np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(rgb.shape[1], x0 + n), min(rgb.shape[0], y0 + n)
    big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = img[sy0:sy1, sx0:sx1]
    return cv2.resize(big, (size, size), interpolation=cv2.INTER_AREA)


def build(folder, out):
    """Every scene: SAM 3 part masks; each matched to the true part of its kind whose projected box centre falls in the mask (nearest the mask centroid)."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import sam_client
    X, cls, axis, src = [], [], [], []
    files = sorted(glob.glob(os.path.join(folder, "scan_*.npz")))
    unmatched = 0
    for fi, f in enumerate(files):
        d = np.load(f)
        rgb, K, T_cam = d["rgb"], d["K"], d["T_cam"]
        Tc = np.linalg.inv(T_cam)
        gt = []
        for name, p, q in zip(d["names"], d["pos"], d["quat"]):
            name = str(name)
            kind = name.rsplit("_", 1)[1]
            R = quat_matrix(q)
            c = Tc[:3, :3] @ (R @ BOX_CENTRE[kind] + p) + Tc[:3, 3]
            uv = (K @ c)[:2] / c[2]
            gt.append((name, kind, uv, Tc[:3, :3] @ R[:, 2]))
        for inst in sam_client.parts(rgb):
            m = inst["mask"]
            ys, xs = np.nonzero(m)
            cen = np.array([xs.mean(), ys.mean()])
            cands = [(np.linalg.norm(uv - cen), name, z) for name, kind, uv, z in gt if kind == inst["kind"]
                     and 0 <= int(uv[1]) < m.shape[0] and 0 <= int(uv[0]) < m.shape[1] and m[int(uv[1]), int(uv[0])]]
            if not cands:
                unmatched += 1
                continue
            _, name, z = min(cands, key=lambda c: c[0])
            X.append(crop(rgb, m))
            cls.append(CLASSES.index(name))
            axis.append(z)
            src.append(fi)
        if fi % 200 == 0:
            print(f"{fi}/{len(files)} scenes, {len(X)} crops, {unmatched} SAM masks without a true part", flush=True)
    np.savez_compressed(out, X=np.array(X), cls=np.array(cls), axis=np.array(axis, np.float32), src=np.array(src), files=np.array(files))
    print(f"{len(X)} crops from {len(files)} scenes -> {out} ({unmatched} unmatched masks)")


def model():
    import torch
    import torchvision
    net = torchvision.models.resnet18()
    sd = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth")
    if os.path.exists(sd):
        net.load_state_dict(torch.load(sd, map_location="cpu"))
    net.fc = torch.nn.Linear(512, len(CLASSES) + 3)          # class logits, then the mating axis (normalised at use)
    return net


def to_tensor(X):
    import torch
    x = torch.as_tensor(X).permute(0, 3, 1, 2).float() / 255.0
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    return (x - mean) / std


def train(ds, out, epochs=30, batch=256):
    epochs, batch = int(epochs), int(batch)
    import torch
    import torch.nn.functional as F
    d = np.load(ds)
    X, cls, axis, src = d["X"], d["cls"], d["axis"], d["src"]
    val = src % 10 == 0                                       # whole scenes held out
    dev = "cuda"
    net = model().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=1e-3, weight_decay=1e-4)
    steps = epochs * int(np.ceil((~val).sum() / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-3, total_steps=steps)
    Xt, Xv = to_tensor(X[~val]), to_tensor(X[val])
    ct, cv_ = torch.as_tensor(cls[~val]), torch.as_tensor(cls[val])
    at, av = torch.as_tensor(axis[~val]), torch.as_tensor(axis[val])
    print(f"train {len(ct)} crops, val {len(cv_)} crops")
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(ct))
        for i in range(0, len(perm), batch):
            j = perm[i:i + batch]
            x = Xt[j].to(dev)
            x = x * (1 + 0.1 * (torch.rand(len(j), 1, 1, 1, device=dev) - 0.5)) + 0.1 * (torch.rand(len(j), 3, 1, 1, device=dev) - 0.5)     # brightness / colour jitter
            theta = torch.zeros(len(j), 2, 3, device=dev)                         # scale 0.9-1.1, shift +-6 %: SAM masks and crops vary (no turn: the axis label is in camera axes)
            sc = 0.9 + 0.2 * torch.rand(len(j), device=dev)
            theta[:, 0, 0], theta[:, 1, 1] = sc, sc
            theta[:, :, 2] = 0.12 * (torch.rand(len(j), 2, device=dev) - 0.5)
            x = F.grid_sample(x, F.affine_grid(theta, x.shape, align_corners=False), padding_mode="border", align_corners=False)
            o = net(x)
            loss = F.cross_entropy(o[:, :len(CLASSES)], ct[j].to(dev), label_smoothing=0.1) + (1 - F.cosine_similarity(o[:, len(CLASSES):], at[j].to(dev))).mean() * 2
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        acc, ang, face_ok = evaluate(net, Xv, cv_, av, dev)
        print(f"epoch {ep + 1}: loss {loss.item():.3f}  val class acc {acc:.3f}  axis error median {np.median(ang):.1f} deg, within 37 deg {np.mean(ang < 37):.3f}", flush=True)
    net.eval()
    with torch.no_grad():
        p = torch.cat([torch.softmax(net(Xv[i:i + 512].to(dev))[:, :len(CLASSES)].float(), 1).cpu() for i in range(0, len(Xv), 512)])
    conf, pred = p.max(1)
    for t in (0.7, 0.9, 0.95, 0.98):
        k = conf > t
        print(f"shape claims at confidence > {t}: {k.float().mean():.2f} of crops, right {((pred == cv_) & k).sum() / max(1, k.sum()):.3f}")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"state": net.state_dict(), "classes": CLASSES}, out)
    print("saved", out)


def evaluate(net, X, cls, axis, dev):
    import torch
    net.eval()
    outs = []
    with torch.no_grad():
        for i in range(0, len(X), 512):
            outs.append(net(X[i:i + 512].to(dev)).cpu())
    o = torch.cat(outs)
    acc = (o[:, :len(CLASSES)].argmax(1) == cls).float().mean().item()
    z = torch.nn.functional.normalize(o[:, len(CLASSES):], dim=1)
    ang = torch.rad2deg(torch.arccos((z * axis).sum(1).clamp(-1, 1))).numpy()
    return acc, ang, None


if __name__ == "__main__":
    {"build": build, "train": train}[sys.argv[1]](*sys.argv[2:])
