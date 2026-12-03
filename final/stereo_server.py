"""FoundationStereo disparity service for the policy (stereo_client.py starts it): one request per connection = a rectified left / right RGB pair -> the left eye's
disparity [px] (float32 h x w). Runs in its own venv (CUDA 12.8 torch), so the Isaac / SAM environments stay untouched.
  /home/hyoseok/foundation_stereo/.venv/bin/python final/stereo_server.py SOCK [CKPT]"""
import json
import os
import sys
import time
from multiprocessing.connection import Listener

import numpy as np
import torch

REPO = os.environ.get("RT758_FS_REPO", "/home/hyoseok/foundation_stereo/repo")
sys.path.insert(0, REPO)
os.environ.setdefault("XFORMERS_DISABLED", "1")
from omegaconf import OmegaConf                     # noqa: E402
from core.foundation_stereo import FoundationStereo  # noqa: E402
from core.utils.utils import InputPadder             # noqa: E402


def load(ckpt):
    cfg = OmegaConf.load(os.path.join(os.path.dirname(ckpt), "cfg.yaml"))
    cfg.setdefault("vit_size", "vitl")
    net = FoundationStereo(cfg)
    net.load_state_dict(torch.load(ckpt, map_location="cpu", weights_only=False)["model"])
    return net.cuda().eval()


@torch.no_grad()
def disparity(net, left, right, iters=32, hiera=False):
    a, b = (torch.as_tensor(x).cuda().float()[None].permute(0, 3, 1, 2) for x in (left, right))
    pad = InputPadder(a.shape, divis_by=32, force_square=False)
    a, b = pad.pad(a, b)
    with torch.autocast("cuda", enabled=True):
        d = net.run_hierachical(a, b, iters=iters, test_mode=True, small_ratio=0.5) if hiera else net.forward(a, b, iters=iters, test_mode=True)
    return pad.unpad(d.float()).cpu().numpy().reshape(left.shape[:2]).astype(np.float32)


def main():
    sock = sys.argv[1]
    ckpt = sys.argv[2] if len(sys.argv) > 2 else os.path.join(REPO, "pretrained_models/23-51-11/model_best_bp2.pth")
    torch.autograd.set_grad_enabled(False)
    net = load(ckpt)
    if os.path.exists(sock):
        os.unlink(sock)
    lst = Listener(sock, family="AF_UNIX")
    print("ready", ckpt, flush=True)
    while True:
        conn = lst.accept()
        try:
            req = json.loads(conn.recv_bytes())
            h, w = req["h"], req["w"]
            left = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(h, w, 3)
            right = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(h, w, 3)
            t0 = time.time()
            d = disparity(net, left, right, req.get("iters", 32), req.get("hiera", False))
            print(f"{w}x{h} in {time.time() - t0:.2f} s", flush=True)
            conn.send_bytes(d.tobytes())
        except (EOFError, OSError):
            pass
        finally:
            conn.close()


if __name__ == "__main__":
    main()
