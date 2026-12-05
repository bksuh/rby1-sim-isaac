"""FoundationPose TensorRT-FP16 pose server (runs in the `foundationpose` conda env, spawned by fa_work).

Protocol on stdin/stdout: 8-byte little-endian length + pickle. Requests (dict):
  {"cmd": "ping"}
  {"cmd": "track", "part": "keyed_peg", "colour": (r,g,b), "rgb": HxWx3 u8, "depth": HxW f32 (m),
   "K": 3x3, "T_cam_obj": 4x4 prior (object in camera, original CAD frame), "iteration": 2}
  {"cmd": "register", ... same ..., "mask": HxW bool, "iteration": 5}
Response: {"ok": bool, "T_cam_obj": 4x4, "ms": float, "err": str}
All library logging is redirected to stderr so stdout only carries the protocol.
"""
import os
import pickle
import struct
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FP_DIR = ROOT / "third_party" / "FoundationPose"
BLOCKS = Path(os.environ.get("RT758", str(ROOT / "runtime/course"))) / "sim" / "blocks"


def main():
    proto_out = os.fdopen(os.dup(1), "wb")
    os.dup2(2, 1)                                 # anything printed by FoundationPose goes to stderr
    proto_in = sys.stdin.buffer
    sys.path.insert(0, str(ROOT))
    sys.path.insert(0, str(FP_DIR))
    os.chdir(FP_DIR)
    import numpy as np
    import torch
    import trimesh
    import nvdiffrast.torch as dr
    from estimater import FoundationPose, PoseRefinePredictor, ScorePredictor, set_seed
    from stereo import fp_trt
    import logging
    logging.getLogger().setLevel(logging.WARNING)

    set_seed(0)
    precision = os.environ.get("FP_PRECISION", "fp16")
    scorer, refiner, glctx = ScorePredictor(), PoseRefinePredictor(), dr.RasterizeCudaContext()
    if precision != "torch":
        fp_trt.install(refiner, scorer, precision=precision)
    ests = {}

    def estimator(part, colour):
        if part not in ests:
            mesh = trimesh.load(str(BLOCKS / part / "body.stl"), force="mesh")
            mesh.visual.vertex_colors = np.tile(np.r_[np.asarray(colour, float), 255].astype(np.uint8), (len(mesh.vertices), 1))
            ests[part] = FoundationPose(model_pts=mesh.vertices, model_normals=mesh.vertex_normals, mesh=mesh,
                                        scorer=scorer, refiner=refiner, glctx=glctx, debug=0, debug_dir="/tmp/fp_debug")
        return ests[part]

    def send(obj):
        b = pickle.dumps(obj, protocol=4)
        proto_out.write(struct.pack("<Q", len(b)) + b)
        proto_out.flush()

    send({"ok": True, "ready": True, "precision": precision})
    while True:
        hdr = proto_in.read(8)
        if len(hdr) < 8:
            break
        req = pickle.loads(proto_in.read(struct.unpack("<Q", hdr)[0]))
        try:
            if req["cmd"] == "ping":
                send({"ok": True})
                continue
            if req["cmd"] == "quit":
                send({"ok": True})
                break
            est = estimator(req["part"], req.get("colour", (128, 128, 128)))
            rgb = np.asarray(req["rgb"], np.uint8)
            depth = np.asarray(req["depth"], np.float32)
            K = np.asarray(req["K"], np.float64)
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            if req["cmd"] == "register":
                pose = est.register(K=K, rgb=rgb, depth=depth, ob_mask=np.asarray(req["mask"], bool),
                                    iteration=int(req.get("iteration", 5)))
            else:
                C = np.eye(4)
                C[:3, 3] = est.model_center
                est.pose_last = torch.as_tensor(np.asarray(req["T_cam_obj"], float) @ C, dtype=torch.float, device="cuda")
                pose = est.track_one(rgb=rgb, depth=depth, K=K, iteration=int(req.get("iteration", 2)))
            torch.cuda.synchronize()
            send({"ok": True, "T_cam_obj": np.asarray(pose, float), "ms": (time.perf_counter() - t0) * 1e3})
        except Exception as exc:  # never kill the server; the client falls back to its own estimate
            send({"ok": False, "err": f"{exc!r}\n{traceback.format_exc()[-800:]}"})


if __name__ == "__main__":
    main()
