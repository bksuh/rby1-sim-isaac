"""Online multi-view part identification: arbitrary-viewpoint ResNet34 + exact permutation fusion.

Adapted cleanly into rby1_fast_assembly from the fa_multiview.pt architecture:
  - Shared crop geometry (`crop_part`, `geom_features`, `LOCAL_CENTRE`) bit-for-bit identical to training.
  - Thread-safe `MultiViewIdentifier`:
      * Accumulates log-probabilities across arbitrary viewpoints (head + left + right wrists) as arms move.
      * Enforces >=15 deg viewpoint separation per track (replaces near-duplicate if vis improves >=0.15).
      * Preserves shape identity (`frozen_logp`) across moves/flips while resetting `views` and `facing`.
      * Computes exact permutation Bayesian posterior (R! when K==R, P(R,K) injective when K<R) over any
        `remaining_shapes` subset (5, 4, 3, 2, or 1 remaining parts) -> exact marginals + zero duplicates!
  - Loads in-process on CUDA (with Isaac Sim torch path fallback), or falls back to a persistent Anaconda worker.
"""
from dataclasses import dataclass, field
import base64
import itertools
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import threading
import time

import cv2
import numpy as np

from .config import EXTERNAL_PYTHON_PATH, ISAAC_TORCH_DIR, MULTIVIEW_MODEL_PATH, SHAPES
from .kinematics import project

CROP_SIZE = 112
RADIUS = {"peg": 0.052, "socket": 0.057}
LOCAL_CENTRE = {
    "socket": np.array([0.0, 0.0, 0.0195], dtype=np.float64),
    "peg": np.array([0.0, 0.0, 0.0255], dtype=np.float64),
}
ROLES = ("peg", "socket")

_PERMS_CACHE = {}


def _injective_perms(r_len, k_len):
    """Return cached (P(r,k), k) int64 array of injective mappings from k tracks into r remaining shapes."""
    key = (int(r_len), int(k_len))
    arr = _PERMS_CACHE.get(key)
    if arr is None:
        arr = np.array(list(itertools.permutations(range(r_len), k_len)), dtype=np.int64)
        _PERMS_CACHE[key] = arr
    return arr


def centre_from_pose(role, T):
    """Return exact CAD bounding-box centre in robot base frame (matches training `centre_of`)."""
    T = np.asarray(T, dtype=np.float64)
    return T[:3, :3] @ LOCAL_CENTRE[role] + T[:3, 3]


def crop_part(rgb, K, Tc, centre, role):
    """Extract world-up-aligned 112x112 part crop + camera geometry (bit-for-bit identical to training)."""
    K = np.asarray(K, dtype=np.float64)
    Tc = np.asarray(Tc, dtype=np.float64)
    centre = np.asarray(centre, dtype=np.float64)
    uv, z = project(K, Tc, centre[None])
    if float(z[0]) < 0.05:
        return None
    c = uv[0]
    half = float(K[0, 0] * RADIUS[role] / z[0])
    if not np.isfinite(half) or half < 2.0:
        return None
    uv2, _ = project(K, Tc, np.array([centre, centre + np.array([0.0, 0.0, 0.05])]))
    du = uv2[1] - uv2[0]
    ang = float(np.degrees(np.arctan2(du[0], -du[1]))) if float(np.linalg.norm(du)) > 8.0 else 0.0
    M = cv2.getRotationMatrix2D((float(c[0]), float(c[1])), ang, CROP_SIZE / (2.0 * half))
    M[:, 2] += [CROP_SIZE / 2.0 - float(c[0]), CROP_SIZE / 2.0 - float(c[1])]
    X = cv2.warpAffine(
        rgb, M, (CROP_SIZE, CROP_SIZE),
        flags=cv2.INTER_AREA, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0),
    )
    a = np.radians(ang)
    Rz = np.array([[np.cos(a), np.sin(a), 0.0], [-np.sin(a), np.cos(a), 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    ray = centre - Tc[:3, 3]
    dist = float(np.linalg.norm(ray))
    if dist < 1e-6:
        return None
    elev = float(np.degrees(np.arcsin(np.clip(-ray[2] / dist, -1.0, 1.0))))
    return {
        "X": X,
        "Rcrop": Tc[:3, :3] @ Rz.T,
        "Rz": Rz,
        "elev": elev,
        "dist": dist,
        "ang": ang,
        "uv": c,
        "half": half,
    }


def geom_features(elev_deg, dist, is_head):
    """Camera-geometry 4-D feature vector matching `fa_multiview.pt` training."""
    el = np.radians(np.asarray(elev_deg, dtype=np.float32))
    return np.stack(
        [np.sin(el), np.cos(el), np.asarray(dist, dtype=np.float32), np.asarray(is_head, dtype=np.float32)],
        axis=-1,
    )


def _build_net(torch, torchvision):
    import torch.nn as nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            m = torchvision.models.resnet34()
            m.fc = nn.Identity()
            self.body = m
            self.view = nn.Sequential(nn.Linear(4, 16), nn.ReLU())
            self.head = nn.Sequential(nn.Linear(512 + 16, 256), nn.ReLU(), nn.Dropout(0.2))
            self.shape = nn.Linear(256, 10)
            self.facing = nn.Linear(256, 3)
            self.vis = nn.Linear(256, 1)

        def forward(self, x, v):
            h = self.head(torch.cat([self.body(x), self.view(v)], 1))
            return self.shape(h), nn.functional.normalize(self.facing(h).float(), dim=1), self.vis(h).float()[:, 0]

    return Net()


def _mv_worker_main(ckpt_path):
    """Persistent stdin/stdout JSON worker for environments without in-process torchvision."""
    import torch
    import torchvision

    dev = "cuda" if torch.cuda.is_available() else "cpu"
    ck = torch.load(ckpt_path, map_location=dev, weights_only=False)
    net = _build_net(torch, torchvision).to(dev).eval()
    net.load_state_dict(ck["model"])
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    sys.stdout.write(json.dumps({"ready": True, "device": dev}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        req = json.loads(line)
        n = int(req["n"])
        if n == 0:
            sys.stdout.write(json.dumps({"L": [], "F": [], "V": []}) + "\n")
            sys.stdout.flush()
            continue
        imgs = np.frombuffer(base64.b64decode(req["X"]), dtype=np.uint8).reshape(n, CROP_SIZE, CROP_SIZE, 3).copy()
        geom = np.asarray(req["G"], dtype=np.float32).reshape(n, 4)
        with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=(dev == "cuda")):
            X = torch.from_numpy(imgs).to(dev).permute(0, 3, 1, 2).float() / 255.0
            G = torch.from_numpy(geom).to(dev)
            L, F, V = net(((X - mean) / std).contiguous(memory_format=torch.channels_last), G)
            V = torch.sigmoid(V.float())
        sys.stdout.write(json.dumps({
            "L": L.float().cpu().numpy().tolist(),
            "F": F.float().cpu().numpy().tolist(),
            "V": V.cpu().numpy().tolist(),
        }) + "\n")
        sys.stdout.flush()


@dataclass
class TrackState:
    role: str
    centre: np.ndarray
    views: list = field(default_factory=list)  # [(dir_unit_w, vis, logp5, facing_w, cam)]
    frozen_logp: np.ndarray = field(default_factory=lambda: np.zeros(5, dtype=np.float64))

    def logp(self):
        return self.frozen_logp + sum((v[2] for v in self.views), np.zeros(5, dtype=np.float64))

    def total_views(self):
        return len(self.views) + (1 if float(np.max(np.abs(self.frozen_logp))) > 1e-6 else 0)


class MultiViewIdentifier:
    """Thread-safe online multi-view shape + facing + visibility estimator with exact permutation fusion."""

    def __init__(
        self,
        ckpt=MULTIVIEW_MODEL_PATH,
        device=None,
        min_sep_deg=15.0,
        min_vis=0.15,
        evidence_weight=1.0,
        head_cams=("head", "head_r"),
        external_python=None,
    ):
        self.ckpt = str(Path(ckpt).resolve())
        self._lock = threading.RLock()
        self.cos_sep = float(np.cos(np.radians(min_sep_deg)))
        self.min_vis = float(min_vis)
        self.w = float(evidence_weight)
        self.head_cams = set(head_cams)
        self.tracks = {}
        self.obs_frames = 0
        self.obs_views_added = 0
        self.last_infer_ms = 0.0

        self._torch = None
        self.net = None
        self.device = "cpu"
        self.worker = None
        self._log = None

        loaded_inproc = False
        if external_python is None:
            try:
                try:
                    import torch
                    import torchvision
                except ImportError:
                    if os.path.isdir(ISAAC_TORCH_DIR) and ISAAC_TORCH_DIR not in sys.path:
                        sys.path.append(ISAAC_TORCH_DIR)
                    import torch
                    import torchvision
                dev = device or ("cuda" if torch.cuda.is_available() else "cpu")
                ck = torch.load(self.ckpt, map_location=dev, weights_only=False)
                if not ck.get("geom"):
                    raise ValueError("fa_multiview checkpoint must be trained with --geom")
                net = _build_net(torch, torchvision).to(dev).eval()
                net.load_state_dict(ck["model"])
                self._torch = torch
                self.net = net
                self.device = dev
                self._mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
                self._std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
                loaded_inproc = True
            except Exception:
                loaded_inproc = False

        if not loaded_inproc:
            py = external_python or EXTERNAL_PYTHON_PATH
            env = {
                k: v for k, v in os.environ.items()
                if not k.startswith(("PYTHON", "CARB", "EXP_PATH", "ISAAC", "OMNI", "LD_PRELOAD"))
            }
            env["PATH"] = os.environ.get("PATH", "")
            self._log = tempfile.TemporaryFile(mode="w+t")
            code = (
                f"import sys; sys.path.insert(0, {str(Path(__file__).resolve().parents[1])!r}); "
                f"from astra_mv.identifier import _mv_worker_main; _mv_worker_main({self.ckpt!r})"
            )
            self.worker = subprocess.Popen(
                [py, "-u", "-c", code],
                stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self._log, text=True, env=env,
            )
            line = self.worker.stdout.readline()
            if not line:
                self._log.seek(0)
                raise RuntimeError("MultiViewIdentifier worker failed: " + self._log.read()[-1500:])
            info = json.loads(line)
            self.device = str(info.get("device", "worker"))

    def close(self):
        if self.worker is not None:
            try:
                self.worker.stdin.close()
                self.worker.wait(timeout=2.0)
            except Exception:
                self.worker.kill()
            self.worker = None
        if self._log is not None:
            try:
                self._log.close()
            except Exception:
                pass
            self._log = None

    def _infer(self, imgs_list, geom_arr):
        n = len(imgs_list)
        if n == 0:
            return np.zeros((0, 10), np.float32), np.zeros((0, 3), np.float32), np.zeros((0,), np.float32)
        imgs = np.stack(imgs_list).astype(np.uint8)
        geom = np.asarray(geom_arr, dtype=np.float32).reshape(n, 4)
        if self.net is not None:
            torch = self._torch
            with torch.inference_mode(), torch.autocast(
                "cuda", dtype=torch.bfloat16, enabled=self.device.startswith("cuda")
            ):
                X = torch.from_numpy(imgs).to(self.device).permute(0, 3, 1, 2).float() / 255.0
                G = torch.from_numpy(geom).to(self.device)
                L, F, V = self.net(((X - self._mean) / self._std).contiguous(memory_format=torch.channels_last), G)
                V = torch.sigmoid(V.float())
            return L.float().cpu().numpy(), F.float().cpu().numpy(), V.cpu().numpy()
        req = {"n": n, "X": base64.b64encode(imgs.tobytes()).decode(), "G": geom.tolist()}
        self.worker.stdin.write(json.dumps(req) + "\n")
        self.worker.stdin.flush()
        line = self.worker.stdout.readline()
        if not line:
            self._log.seek(0)
            raise RuntimeError("MultiViewIdentifier worker crashed: " + self._log.read()[-1500:])
        res = json.loads(line)
        return (
            np.asarray(res["L"], dtype=np.float32),
            np.asarray(res["F"], dtype=np.float32),
            np.asarray(res["V"], dtype=np.float32),
        )

    # ---------------- Track management ----------------

    def set_track(self, tid, role, centre, moved_tol=0.02, force_moved=False):
        centre = np.asarray(centre, dtype=np.float64).copy()
        with self._lock:
            t = self.tracks.get(tid)
            if t is None:
                self.tracks[tid] = TrackState(role=role, centre=centre)
                return
            if force_moved or float(np.linalg.norm(centre - t.centre)) > float(moved_tol):
                # Pose changed: keep accumulated shape identity evidence, reset pose-specific views/facing!
                t.frozen_logp = t.logp()
                t.views = []
            t.centre = centre

    def drop_track(self, tid):
        with self._lock:
            self.tracks.pop(tid, None)

    def boost_shape(self, tid, shape, amount=4.0):
        """Inject external high-certainty evidence (e.g. after known placement or N-1 -> N deduction)."""
        if shape not in SHAPES:
            return
        with self._lock:
            t = self.tracks.get(tid)
            if t is not None:
                t.frozen_logp[SHAPES.index(shape)] += float(amount)

    # ---------------- Multi-view observation ----------------

    def observe(self, rgb, K, Tcam, tids=None, evidence=None):
        """Evaluate synchronized camera frames for tracked parts and fuse novel viewpoints (>=15 deg apart).

        Args:
            rgb: dict {cam_name: HxWx3 uint8 RGB}
            K: dict {cam_name: 3x3 intrinsics}
            Tcam: dict {cam_name: 4x4 OpenCV camera-to-world}
            tids: optional iterable of track IDs to evaluate (defaults to all tracks)
        Returns:
            list of (tid, cam, vis, used)
        """
        with self._lock:
            items = []
            tid_set = set(tids) if tids is not None else None
            for cam, img in rgb.items():
                if img is None or cam not in K or cam not in Tcam:
                    continue
                Tc = np.asarray(Tcam[cam], dtype=np.float64)
                Kc = np.asarray(K[cam], dtype=np.float64)
                h, w = img.shape[:2]
                cpos = Tc[:3, 3]
                for tid, t in self.tracks.items():
                    if tid_set is not None and tid not in tid_set:
                        continue
                    d = cpos - t.centre
                    dn = float(np.linalg.norm(d))
                    if dn < 1e-4:
                        continue
                    d = d / dn
                    cp = crop_part(img, Kc, Tc, t.centre, t.role)
                    if cp is None:
                        continue
                    u, v = cp["uv"]
                    if not (-cp["half"] < u < w + cp["half"] and -cp["half"] < v < h + cp["half"]):
                        continue
                    items.append((tid, cam, d, cp))
            if not items:
                return []

            X_list = [it[3]["X"] for it in items]
            G = geom_features(
                [it[3]["elev"] for it in items],
                [it[3]["dist"] for it in items],
                [it[1] in self.head_cams for it in items],
            )
            t_inf0 = time.perf_counter()
            L, F, V = self._infer(X_list, G)
            self.last_infer_ms = (time.perf_counter() - t_inf0) * 1e3
            self.obs_frames += 1

            out = []
            for (tid, cam, d, cp), l, f, vis in zip(items, L, F, V):
                t = self.tracks.get(tid)
                if t is None:
                    continue
                r = ROLES.index(t.role)
                z = np.asarray(l[5 * r : 5 * r + 5], dtype=np.float64)
                logp = z - float(np.logaddexp.reduce(z))
                vis_f = float(vis)
                used = False
                if vis_f >= self.min_vis:
                    near = [i for i, vw in enumerate(t.views) if float(vw[0] @ d) > self.cos_sep]
                    entry = (d, vis_f, self.w * logp, cp["Rcrop"] @ np.asarray(f, dtype=np.float64), cam)
                    if not near:
                        t.views.append(entry)
                        used = True
                    elif all(vis_f > t.views[i][1] + 0.15 for i in near):
                        for i in sorted(near, reverse=True):
                            t.views.pop(i)
                        t.views.append(entry)
                        used = True
                if used:
                    self.obs_views_added += 1
                if evidence is not None:
                    # Diagnostic tap of this inference, before visibility/novelty
                    # fusion. Do not infer again or change the stored views.
                    evidence.append({'tid':tid, 'camera':cam,
                        'axis_crop':np.asarray(f, dtype=float).tolist(),
                        'axis_world':(cp['Rcrop'] @ np.asarray(f, dtype=float)).tolist(),
                        'visibility':vis_f, 'used_in_fusion':used})
                out.append((tid, cam, vis_f, used))
            return out

    def predict_once(self, role, centre, rgb, K, Tcam):
        """Stateless single-part multi-view inference (~3 ms GPU) for staging-pad verification!

        Fuses all provided cameras (e.g. HEAD + WRIST) without mutating tracked table states.
        Returns dict {'state': 'up'|'down'|'side', 'facing': np.ndarray(3), 'probs': np.ndarray(5), 'vis': float}
        or None if no camera has a visible crop (vis >= min_vis).
        """
        centre = np.asarray(centre, dtype=np.float64).reshape(3)
        items = []
        for cam, img in rgb.items():
            if img is None or cam not in K or cam not in Tcam:
                continue
            Tc = np.asarray(Tcam[cam], dtype=np.float64)
            Kc = np.asarray(K[cam], dtype=np.float64)
            h, w = img.shape[:2]
            cp = crop_part(img, Kc, Tc, centre, role)
            if cp is None:
                continue
            u, v = cp["uv"]
            if not (-cp["half"] < u < w + cp["half"] and -cp["half"] < v < h + cp["half"]):
                continue
            items.append((cam, cp))
        if not items:
            return None
        X_list = [it[1]["X"] for it in items]
        G = geom_features(
            [it[1]["elev"] for it in items],
            [it[1]["dist"] for it in items],
            [it[0] in self.head_cams for it in items],
        )
        with self._lock:
            L, F, V = self._infer(X_list, G)
        r = ROLES.index(role)
        logp_sum = np.zeros(5, dtype=np.float64)
        f_sum = np.zeros(3, dtype=np.float64)
        max_vis = 0.0
        used_n = 0
        for (_, cp), l, f, vis in zip(items, L, F, V):
            vf = float(vis)
            max_vis = max(max_vis, vf)
            if vf < self.min_vis:
                continue
            z = np.asarray(l[5 * r : 5 * r + 5], dtype=np.float64)
            lp = z - float(np.logaddexp.reduce(z))
            logp_sum += self.w * lp
            wt = vf * float(np.exp(lp.max()))
            f_sum += wt * (cp["Rcrop"] @ np.asarray(f, dtype=np.float64))
            used_n += 1
        if used_n == 0 or float(np.linalg.norm(f_sum)) < 1e-9:
            return None
        f_u = f_sum / float(np.linalg.norm(f_sum))
        state = "up" if f_u[2] > 0.86 else ("down" if f_u[2] < -0.88 else "side")
        p = np.exp(logp_sum - float(logp_sum.max()))
        p /= max(float(p.sum()), 1e-9)
        return {"state": state, "facing": f_u, "probs": p, "vis": float(max_vis), "n_views": used_n}

    # ---------------- Posterior inference & exact permutation assignment ----------------

    def _facing_unlocked(self, t):
        if not t.views:
            return None, None
        wts = np.array([v[1] * float(np.exp(v[2].max())) for v in t.views], dtype=np.float64)
        f = sum(wi * v[3] for wi, v in zip(wts, t.views))
        fn = float(np.linalg.norm(f))
        if fn < 1e-9:
            return None, None
        f = f / fn
        state = "up" if f[2] > 0.86 else ("down" if f[2] < -0.88 else "side")
        return f, state

    def assignment(self, remaining_shapes=None):
        """Compute exact one-of-each Bayesian posterior & MAP assignment over `remaining_shapes`.

        Supports ANY remaining subset size R in {1..5} and tracked count K <= R (exact P(R, K) permutations,
        <=120 total -> <0.1 ms CPU!):
          - K == R: exact R!-permutation posterior (120, 24, 6, 2, or 1 permutations)
          - 1 <= K < R: exact P(R, K) injective-permutation posterior (guaranteed zero duplicates!)
        """
        rem = list(remaining_shapes) if remaining_shapes is not None else list(SHAPES)
        rem_idx = [SHAPES.index(s) for s in rem]
        R = len(rem_idx)
        res = {}
        with self._lock:
            if R == 0:
                return res
            for role in ROLES:
                ids = [tid for tid, t in self.tracks.items() if t.role == role]
                if not ids:
                    continue
                K = len(ids)
                Lp_full = np.array([self.tracks[tid].logp() for tid in ids], dtype=np.float64)
                Lp = Lp_full[:, rem_idx]  # (K, R)
                indep = np.exp(Lp - np.logaddexp.reduce(Lp, axis=1, keepdims=True))

                if 1 <= K <= R:
                    perms = _injective_perms(R, K)  # (P, K)
                    score = Lp[np.arange(K)[None, :], perms].sum(axis=1)
                    post = np.exp(score - float(np.logaddexp.reduce(score)))
                    marg = np.zeros((K, R), dtype=np.float64)
                    for k in range(K):
                        np.add.at(marg[k], perms[:, k], post)
                    best = perms[int(score.argmax())]
                    method = "one-of-each" if K == R else "injective-perm"
                    for k, tid in enumerate(ids):
                        t = self.tracks[tid]
                        f, st = self._facing_unlocked(t)
                        b_col = int(best[k])
                        # Full 5-shape marginal vector for uniform downstream consumption
                        m5 = np.zeros(len(SHAPES), dtype=np.float64)
                        for j, s_i in enumerate(rem_idx):
                            m5[s_i] = float(marg[k, j])
                        res[tid] = {
                            "role": role,
                            "shape": rem[b_col],
                            "p": float(marg[k, b_col]),
                            "marginals": np.round(m5, 4).tolist(),
                            "marginals_rem": {rem[j]: float(marg[k, j]) for j in range(R)},
                            "p_independent": float(indep[k, b_col]),
                            "method": method,
                            "state": st,
                            "facing": f,
                            "views": len(t.views),
                            "total_views": t.total_views(),
                        }
                else:
                    # K > R (rare transient mismatch): optimal Hungarian over R shapes
                    from scipy.optimize import linear_sum_assignment
                    rows, cols = linear_sum_assignment(-Lp)
                    assigned = {int(r): int(c) for r, c in zip(rows, cols)}
                    for k, tid in enumerate(ids):
                        t = self.tracks[tid]
                        f, st = self._facing_unlocked(t)
                        m5 = np.zeros(len(SHAPES), dtype=np.float64)
                        for j, s_i in enumerate(rem_idx):
                            m5[s_i] = float(indep[k, j])
                        if k in assigned:
                            c = assigned[k]
                            sh, p_val = rem[c], float(indep[k, c])
                        else:
                            sh, p_val = "unknown", 0.0
                        res[tid] = {
                            "role": role,
                            "shape": sh,
                            "p": p_val,
                            "marginals": np.round(m5, 4).tolist(),
                            "marginals_rem": {rem[j]: float(indep[k, j]) for j in range(R)},
                            "p_independent": p_val,
                            "method": "hungarian-overflow",
                            "state": st,
                            "facing": f,
                            "views": len(t.views),
                            "total_views": t.total_views(),
                        }
        return res
