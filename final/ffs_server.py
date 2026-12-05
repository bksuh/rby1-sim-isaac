"""FFS TensorRT adapter preserving the colleague's disparity socket protocol."""
import json
import os
import sys
from multiprocessing.connection import Listener
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from stereo.ffs_trt import FFSTrt


def restore_disparity(disparity, size):
    """Resize disparity with horizontal pixel-unit correction (not depth scaling)."""
    h, w = size
    return cv2.resize(disparity, (w, h), interpolation=cv2.INTER_LINEAR) * (w / disparity.shape[1])


def main(path):
    engine = os.environ['RT758_FFS_ENGINE']
    metadata = json.loads(Path(engine + '.meta.json').read_text())
    net = FFSTrt(engine, height=metadata['height'], width=metadata['width'])
    zeros = np.zeros((net.H, net.W, 3), np.uint8)
    for _ in range(2):
        net.disparity(zeros, zeros)
    if os.path.exists(path):
        os.unlink(path)
    with Listener(path, family='AF_UNIX') as listener:
        print(f'FFS ready: {engine}, native {net.W}x{net.H}', flush=True)
        while True:
            with listener.accept() as conn:
                try:
                    hdr = json.loads(conn.recv_bytes())
                    h, w = hdr['h'], hdr['w']
                    imgs = [np.frombuffer(conn.recv_bytes(), np.uint8).reshape(h, w, 3) for _ in range(2)]
                    inputs = [cv2.resize(im, (net.W, net.H), interpolation=cv2.INTER_AREA) for im in imgs]
                    disp = net.disparity(*inputs)
                    if (h, w) != disp.shape:
                        disp = restore_disparity(disp, (h, w))
                    conn.send_bytes(np.ascontiguousarray(disp, np.float32).tobytes())
                except EOFError:
                    pass


if __name__ == '__main__':
    main(sys.argv[1])
