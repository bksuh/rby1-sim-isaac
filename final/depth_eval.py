"""How good are local metric-depth models on the wrist-camera look images? Ground truth from lookgen.py (Isaac depth, part pose) + CAD masks. Per model, on the part's pixels:
raw depth error, error after an oracle scale (the best a marker / size calibration could do), and the tilt of the mating face from a plane fitted to the predicted points.
  /home/hyoseok/android_slam/venv/bin/python final/depth_eval.py [N]"""
import glob
import os
import sys

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ["XFORMERS_DISABLED"] = "1"
sys.modules["xformers"] = None
import torch  # noqa: E402

MODELS_DIR = "/home/hyoseok/Desktop/hyoseok/Visual_SLAM_for_Study/vo_plucker"


def load(which):
    if which == "moge2":
        from moge.model.v2 import MoGeModel
        net = MoGeModel.from_pretrained("Ruicheng/moge-2-vitl-normal").cuda().eval()

        def f(rgb, K):
            fov = np.degrees(2 * np.arctan(rgb.shape[1] / 2 / K[0, 0]))
            with torch.no_grad():
                p = net.infer(torch.from_numpy(rgb).permute(2, 0, 1).float().cuda() / 255, fov_x=fov)
            return p["depth"].cpu().numpy(), (p["normal"].cpu().numpy() if "normal" in p else None)
        return f
    if which == "unidepth":
        sys.path.insert(0, MODELS_DIR + "/Depth_Estimation_Models/UniDepth")
        from unidepth.models import UniDepthV2
        from unidepth.utils.camera import Pinhole
        net = UniDepthV2.from_pretrained("lpiccinelli/unidepth-v2-vitl14").cuda().eval()

        def f(rgb, K):
            with torch.no_grad():
                p = net.infer(torch.from_numpy(rgb).permute(2, 0, 1).cuda(), Pinhole(K=torch.tensor(K, dtype=torch.float32)[None].cuda()))
            return p["depth"][0, 0].cpu().numpy(), None
        return f
    if which == "da3metric":
        sys.path.insert(0, MODELS_DIR + "/python")
        import loop_server as ls
        nets = {}

        def f(rgb, K):
            fx = float(K[0, 0])
            if fx not in nets:
                nets[fx] = ls.Da3Depth("cuda", cache=None, model="metric", focal=fx)
            z = nets[fx].depth_map(np.ascontiguousarray(rgb[:, :, ::-1]))
            import cv2
            return cv2.resize(z.astype(np.float32), (rgb.shape[1], rgb.shape[0])), None
        return f
    raise ValueError(which)


def plane_normal(depth, K, sel):
    v, u = np.nonzero(sel)
    z = depth[v, u]
    ok = np.isfinite(z) & (z > 0)
    if ok.sum() < 30:
        return None
    P = np.stack([(u[ok] - K[0, 2]) * z[ok] / K[0, 0], (v[ok] - K[1, 2]) * z[ok] / K[1, 1], z[ok]], 1)
    P = P - P.mean(0)
    return np.linalg.svd(P, full_matrices=False)[2][-1]


def angle(a, b):
    return float(np.degrees(np.arccos(np.clip(abs(a @ b) / np.linalg.norm(a) / np.linalg.norm(b), 0, 1))))


if __name__ == "__main__":
    N = int(sys.argv[1]) if len(sys.argv) > 1 else 60
    files = sorted(glob.glob("/tmp/rt758_dev/lookgen/*.npz"))[:N]
    for which in ("moge2", "unidepth", "da3metric"):
        f = load(which)
        rows = []
        for fn in files:
            d, g = np.load(fn), np.load(fn.replace("lookgen/", "lookgen_gt/"))
            gt, m, face, zc = d["depth"], g["mask"] & np.isfinite(d["depth"]), g["face"] & np.isfinite(d["depth"]), g["zc"]
            # keep only the mating-face level (the socket's opening face at z 39 mm, the peg's plate face at 21 mm), not the hole floor / pin ends parallel to it
            K_ = d["K"]
            v, u = np.nonzero(face)
            z = gt[v, u]
            P = np.stack([(u - K_[0, 2]) * z / K_[0, 0], (v - K_[1, 2]) * z / K_[1, 1], z, np.ones_like(z)], 1)
            zp = (np.linalg.inv(g["Tc"]) @ P.T)[2]
            level = 0.039 if str(d["kind"]) == "socket" else 0.021
            keep = np.abs(zp - level) < 0.002
            face = np.zeros_like(face)
            face[v[keep], u[keep]] = True
            pred, normal = f(d["rgb"], d["K"])
            e = np.abs(pred[m] - gt[m])
            s = np.median(gt[m] / pred[m])
            es = np.abs(s * pred[m] - gt[m])
            n_pred = plane_normal(pred, d["K"], face)
            n_gt = plane_normal(gt, d["K"], face)
            r = [np.median(e) * 1000, np.median(e / gt[m]) * 100, np.median(es) * 1000, angle(n_pred, zc) if n_pred is not None else np.nan,
                 angle(n_gt, zc) if n_gt is not None else np.nan]
            if normal is not None:
                nm = normal[face].mean(0)
                r.append(angle(nm, zc))
            rows.append(r)
        R = np.array(rows)
        names = ["abs err mm", "rel err %", "oracle-scaled err mm", "face tilt from depth deg", "(same from GT depth)"] + (["face tilt from model normals deg"] if R.shape[1] > 5 else [])
        print(f"{which:10s} " + "  ".join(f"{n} {np.nanmedian(R[:, i]):.1f} (p90 {np.nanpercentile(R[:, i], 90):.1f})" for i, n in enumerate(names)), flush=True)
        del f
        torch.cuda.empty_cache()
