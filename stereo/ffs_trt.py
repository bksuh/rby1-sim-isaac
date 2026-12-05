"""Fast-FoundationStereo TensorRT runtime (single engine from ffs_export_onnx.py + ffs_build_engine.py).

    from stereo.ffs_trt import FFSTrt
    ffs = FFSTrt("models/ffs_trt/23-36-37_480x640_it8/fast_foundationstereo.engine")
    disp = ffs.disparity(left_rgb_uint8, right_rgb_uint8)       # HxW float32 (pixels)
    depth = ffs.depth(left, right, fx=K[0, 0], baseline=0.050)  # HxW float32 (metres, 0 where invalid)

Inputs are rectified RGB uint8 HxWx3 at exactly the engine resolution. The ONNX graph has ImageNet
normalisation stripped, so it is applied here on the GPU.
"""
from pathlib import Path
import time
import json

import numpy as np
import tensorrt as trt
import torch

_MEAN = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
_STD = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
_TRT2TORCH = {trt.DataType.FLOAT: torch.float32, trt.DataType.HALF: torch.float16, trt.DataType.INT32: torch.int32}


class FFSTrt:
    def __init__(self, engine_path, device="cuda", height=480, width=640):
        self.engine_path = Path(engine_path)
        self.logger = trt.Logger(trt.Logger.ERROR)
        self.engine = trt.Runtime(self.logger).deserialize_cuda_engine(self.engine_path.read_bytes())
        if self.engine is None:
            raise RuntimeError(f"cannot deserialize {engine_path} (TensorRT {trt.__version__})")
        self.ctx = self.engine.create_execution_context()
        io = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.inputs = [n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.INPUT]
        self.output = [n for n in io if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT][0]
        shp = tuple(self.engine.get_tensor_shape(self.inputs[0]))
        if min(shp) < 0:  # dynamic-shape engine: fix to the requested size
            shp = (1, 3, int(height), int(width))
            for n in self.inputs:
                self.ctx.set_input_shape(n, shp)
        self.H, self.W = int(shp[2]), int(shp[3])
        self.input_mode = json.loads(Path(str(engine_path) + ".meta.json").read_text()).get("input_mode", "imagenet") if Path(str(engine_path) + ".meta.json").exists() else "imagenet"
        if self.input_mode not in ("imagenet", "raw255"):
            raise ValueError(f"Unknown normalization {self.input_mode}")
        self.inputs.sort(key=lambda n: 0 if "left" in n.lower() else 1)
        self.device = torch.device(device)
        self.mean, self.std = _MEAN.to(self.device), _STD.to(self.device)
        self.buf = {n: torch.empty(tuple(self.ctx.get_tensor_shape(n)), device=self.device,
                                   dtype=_TRT2TORCH[self.engine.get_tensor_dtype(n)]) for n in io}
        for n, t in self.buf.items():
            self.ctx.set_tensor_address(n, int(t.data_ptr()))
        self.stream = torch.cuda.Stream(device=self.device)
        self.last_ms = None

    def _prep(self, img, name):
        t = torch.from_numpy(np.ascontiguousarray(img[..., :3])).to(self.device, non_blocking=True)
        t = t.permute(2, 0, 1)[None].float()
        assert t.shape[-2:] == (self.H, self.W), f"expected {self.H}x{self.W}, got {tuple(t.shape[-2:])}"
        self.buf[name].copy_(((t - self.mean) / self.std if self.input_mode == "imagenet" else t).to(self.buf[name].dtype))

    @torch.no_grad()
    def disparity(self, left, right):
        """Left/right rectified RGB uint8 (HxWx3) -> disparity (HxW float32, px)."""
        with torch.cuda.stream(self.stream):
            t0 = time.perf_counter()
            self._prep(left, self.inputs[0])
            self._prep(right, self.inputs[1])
            if not self.ctx.execute_async_v3(self.stream.cuda_stream):
                raise RuntimeError("TensorRT execution failed")
            out = self.buf[self.output].squeeze().float().cpu().numpy()
        self.stream.synchronize()
        self.last_ms = (time.perf_counter() - t0) * 1e3
        return out

    def depth(self, left, right, fx, baseline, min_disp=0.5):
        d = self.disparity(left, right)
        z = np.zeros_like(d)
        ok = d > min_disp
        z[ok] = float(fx) * float(baseline) / d[ok]
        return z

    def benchmark(self, left, right, n=50, warmup=10):
        for _ in range(warmup):
            self.disparity(left, right)
        torch.cuda.synchronize()
        ts = []
        for _ in range(n):
            self.disparity(left, right)
            ts.append(self.last_ms)
        return float(np.median(ts)), float(np.percentile(ts, 90))
