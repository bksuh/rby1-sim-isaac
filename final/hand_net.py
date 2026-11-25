"""In-hand pose network: from the observing wrist camera at a look pose, where exactly is the held part? A crop centred on where we believe the part is (its believed pose
projected) -> the correction of the part origin (camera frame, mm) and its mating axis (unit vector, camera frame). The two numbers insertion needs: where the axis is
sideways and how it is tilted; the turn about the axis comes from the shape check. Trained on lookgen.py samples (true poses as labels, offline only).
  train:     <torch venv> -I final/hand_net.py train /tmp/rt758_dev/handdata final/models/hand_net.pt [epochs]
  baseline:  PYTHONPATH=<course sim> /isaac-sim/python.sh final/hand_net.py baseline /tmp/rt758_dev/handdata     (the CAD silhouette + edge fit on the same held-out images)"""
import glob
import os
import sys

import numpy as np

SIZE, WIN = 224, 256           # network input; crop window in the 640 x 480 image (a part spans ~100-170 px at the look distance)
DEPTH_C = {"peg": 0.025, "socket": 0.020}      # crop centre: this far along the mating axis from the part origin (its middle)


def centre_px(K, T_cam, T_part, kind):
    p = T_part[:3, 3] + T_part[:3, 2] * DEPTH_C[kind]
    c = np.linalg.inv(T_cam) @ np.r_[p, 1]
    return (K @ c[:3])[:2] / c[2]


def crop(rgb, uv):
    """WIN x WIN window centred on uv (grey outside the image), resized to SIZE."""
    import cv2
    x0, y0 = int(round(uv[0] - WIN / 2)), int(round(uv[1] - WIN / 2))
    big = np.full((WIN, WIN, 3), 128, np.uint8)
    sx0, sy0, sx1, sy1 = max(0, x0), max(0, y0), min(rgb.shape[1], x0 + WIN), min(rgb.shape[0], y0 + WIN)
    if sx1 > sx0 and sy1 > sy0:
        big[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = rgb[sy0:sy1, sx0:sx1]
    return cv2.resize(big, (SIZE, SIZE), interpolation=cv2.INTER_AREA)


def labels(T_cam, T_part, T_belief):
    """(origin correction in the camera frame [mm], true mating axis in the camera frame)."""
    Ci = np.linalg.inv(T_cam)
    p, pb = Ci @ np.r_[T_part[:3, 3], 1], Ci @ np.r_[T_belief[:3, 3], 1]
    return (p[:3] - pb[:3]) * 1000, Ci[:3, :3] @ T_part[:3, 2]


def errors(dp_pred, z_pred, dp_true, z_true):
    """Per sample: sideways error of the origin (perpendicular to the true axis) [mm], along the axis [mm], axis angle [deg]."""
    e = dp_pred - dp_true
    along = np.einsum("ij,ij->i", e, z_true)
    side = np.linalg.norm(e - along[:, None] * z_true, axis=1)
    zp = z_pred / np.linalg.norm(z_pred, axis=1, keepdims=True)
    ang = np.degrees(np.arccos(np.clip(np.einsum("ij,ij->i", zp, z_true), -1, 1)))
    return side, np.abs(along), ang


def load_set(folder):
    X, DP, Z, src = [], [], [], []
    for i, f in enumerate(sorted(glob.glob(os.path.join(folder, "look_*.npz")))):
        d = np.load(f)
        kind = str(d["kind"])
        X.append(crop(d["rgb"], centre_px(d["K"], d["T_cam"], d["T_nom"], kind)))
        dp, z = labels(d["T_cam"], d["T_part"], d["T_nom"])
        DP.append(dp)
        Z.append(z)
        src.append(i)
    return np.array(X), np.array(DP, np.float32), np.array(Z, np.float32), np.array(src)


def model():
    import torch
    import torchvision
    net = torchvision.models.resnet34()
    sd = os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet34-b627a593.pth")
    if os.path.exists(sd):
        net.load_state_dict(torch.load(sd, map_location="cpu"))
    else:
        net = torchvision.models.resnet18()
        net.load_state_dict(torch.load(os.path.expanduser("~/.cache/torch/hub/checkpoints/resnet18-f37072fd.pth"), map_location="cpu"))
    net.fc = torch.nn.Linear(net.fc.in_features, 6)        # origin correction / 10 mm, then the mating axis
    return net


def predict(net, X, dev="cuda", batch=128):
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import part_net
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(net(part_net.to_tensor(X[i:i + batch]).to(dev)).float().cpu().numpy())
    o = np.concatenate(out)
    return o[:, :3] * 10, o[:, 3:]


def train(folder, out, epochs=40, batch=64):
    import torch
    import torch.nn.functional as F
    from tqdm import tqdm
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import part_net
    epochs = int(epochs)
    X, DP, Z, src = load_set(folder)
    val = src % 10 == 0
    print(f"{len(X)} samples, train {(~val).sum()}, val {val.sum()}", flush=True)
    dev = "cuda"
    net = model().to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=3e-4, weight_decay=1e-4)
    steps = epochs * int(np.ceil((~val).sum() / batch))
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=3e-4, total_steps=steps)
    Xt = part_net.to_tensor(X[~val])
    DPt, Zt = torch.as_tensor(DP[~val] / 10), torch.as_tensor(Z[~val])
    hist = []
    for ep in range(epochs):
        net.train()
        perm = torch.randperm(len(Xt))
        bar = tqdm(range(0, len(perm), batch), desc=f"epoch {ep + 1}/{epochs}", unit="batch", leave=False)
        for i in bar:
            j = perm[i:i + batch]
            x = Xt[j].to(dev)
            x = x * (1 + 0.1 * (torch.rand(len(j), 1, 1, 1, device=dev) - 0.5)) + 0.1 * (torch.rand(len(j), 3, 1, 1, device=dev) - 0.5)
            o = net(x)
            loss = F.smooth_l1_loss(o[:, :3], DPt[j].to(dev), beta=0.1) + (1 - F.cosine_similarity(o[:, 3:], Zt[j].to(dev))).mean() * 20
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            bar.set_postfix(loss=f"{loss.item():.3f}")
        dp, z = predict(net, X[val], dev)
        side, along, ang = errors(dp, z, DP[val], Z[val])
        hist.append((loss.item(), float(np.median(side)), float(np.median(along)), float(np.median(ang))))
        print(f"epoch {ep + 1}: loss {loss.item():.3f}  val sideways {np.median(side):.2f} mm (p90 {np.percentile(side, 90):.2f}), along axis {np.median(along):.2f} mm, "
              f"axis {np.median(ang):.2f} deg (p90 {np.percentile(ang, 90):.2f})", flush=True)
        part_net.curves(hist, epochs, titles=("train loss", "val sideways mm", "val along axis mm", "val axis deg"), lims=(None, None, None, None), name="hand")
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    torch.save({"state": net.state_dict()}, out)
    print("saved", out)


def baseline(folder, n=200):
    """The current method (shape.classify: box silhouette fit + CAD edges) on the held-out samples, from the nominal pose."""
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import shape
    rows = []
    files = sorted(glob.glob(os.path.join(folder, "look_*.npz")))
    for i, f in enumerate(files):
        if i % 10 or len(rows) >= int(n):
            continue
        d = np.load(f)
        r = shape.classify(d["rgb"], d["K"], d["T_cam"], str(d["kind"]), d["T_nom"])
        if r is None:
            continue
        dp_true, z_true = labels(d["T_cam"], d["T_part"], d["T_nom"])
        dp_est, _ = labels(d["T_cam"], r["T"], d["T_nom"])
        z_est = np.linalg.inv(d["T_cam"])[:3, :3] @ r["T"][:3, 2]
        rows.append((dp_est, z_est, dp_true, z_true))
    side, along, ang = errors(*(np.array(v) for v in zip(*rows)))
    print(f"baseline (CAD fit) on {len(rows)} held-out: sideways {np.median(side):.2f} mm (p90 {np.percentile(side, 90):.2f}), along {np.median(along):.2f} mm, "
          f"axis {np.median(ang):.2f} deg (p90 {np.percentile(ang, 90):.2f})")


if __name__ == "__main__":
    {"train": train, "baseline": baseline}[sys.argv[1]](*sys.argv[2:])
