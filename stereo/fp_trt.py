"""TensorRT engines for FoundationPose's refiner and scorer (drop-in for `refiner.model` / `scorer.model`).

Engines are built from the NVlabs PyTorch weights (same weights as the PyTorch path, so accuracy differences come
only from TRT precision). TensorRT 10.16 is borrowed from rby1_stereo_precision/.venv_ffs (same Python 3.11, cu12).

  refiner:  A, B (N,6,160,160) -> trans (N,3), rot (N,3)
  scorer :  A, B (N,6,160,160) -> score_logit (1,N)      (all N pairs scored jointly, L = N)
"""
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
TRT_SITE = ROOT / ".venv_ffs" / "lib" / "python3.11" / "site-packages"
ENGINE_DIR = ROOT / "models" / "fp_trt"
MAX_N = {"refiner": 64, "scorer": 256}   # refiner is per-sample -> larger batches are chunked at run time


def _trt():
    if str(TRT_SITE) not in sys.path:
        sys.path.append(str(TRT_SITE))
    import tensorrt as trt
    return trt


# The original forwards concatenate A and B on the batch axis and split with len(A), which the ONNX tracer freezes
# to the example batch size. BatchNorm runs in eval mode (per-sample), so encoding A and B separately is identical
# and keeps the batch dimension dynamic.
def _mha_self(mha, x):
    """nn.MultiheadAttention self-attention over the N rows of x (N, C), written with -1 sequence length so the
    ONNX trace keeps N dynamic (the torch module bakes the example length into its reshapes)."""
    C, h = mha.embed_dim, mha.num_heads
    q, k, v = torch.nn.functional.linear(x, mha.in_proj_weight, mha.in_proj_bias).chunk(3, dim=-1)
    q, k, v = (t.reshape(-1, h, C // h).transpose(0, 1) for t in (q, k, v))      # (h, N, d)
    att = torch.softmax(q @ k.transpose(1, 2) / (C // h) ** 0.5, dim=-1)
    o = (att @ v).transpose(0, 1).reshape(-1, C)
    return mha.out_proj(o)


class _ScorerOnnx(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, A, B):
        m = self.m
        ab = m.encoderAB(torch.cat((m.encoderA(A), m.encoderA(B)), dim=1))
        ab = m.pos_embed(ab.flatten(2).permute(0, 2, 1))
        ab, _ = m.att(ab, ab, ab)
        x = ab.mean(dim=1)                           # (N, C): all N pairs scored jointly
        x = _mha_self(m.att_cross, x)
        return m.linear(x).reshape(1, -1)


class _RefinerOnnx(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, A, B):
        m = self.m
        ab = m.encodeAB(torch.cat((m.encodeA(A), m.encodeA(B)), dim=1))
        ab = m.pos_embed(ab.flatten(2).permute(0, 2, 1))
        return m.trans_head(ab).mean(dim=1), m.rot_head(ab).mean(dim=1)


def export_onnx(model, kind, path, hw=160):
    model = model.eval().float()
    wrap = _ScorerOnnx(model) if kind == "scorer" else _RefinerOnnx(model)
    A = torch.randn(4, 6, hw, hw, device="cuda")
    B = torch.randn(4, 6, hw, hw, device="cuda")
    outs = ["score_logit"] if kind == "scorer" else ["trans", "rot"]
    dyn = {"A": {0: "n"}, "B": {0: "n"}}
    if kind == "scorer":
        dyn["score_logit"] = {1: "n"}
    else:
        dyn.update({"trans": {0: "n"}, "rot": {0: "n"}})
    torch.onnx.export(wrap, (A, B), str(path), input_names=["A", "B"], output_names=outs, dynamic_axes=dyn,
                      opset_version=17, dynamo=False)


def build_engine(onnx_path, engine_path, fp16=False, opt_n=1, hw=160, max_n=256):
    trt = _trt()
    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    net = builder.create_network(0)
    parser = trt.OnnxParser(net, logger)
    if not parser.parse(Path(onnx_path).read_bytes()):
        raise RuntimeError("\n".join(str(parser.get_error(i)) for i in range(parser.num_errors)))
    cfg = builder.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 12 << 30)
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    prof = builder.create_optimization_profile()
    for name in ("A", "B"):
        prof.set_shape(name, (1, 6, hw, hw), (min(opt_n, max_n), 6, hw, hw), (max_n, 6, hw, hw))
    cfg.add_optimization_profile(prof)
    blob = builder.build_serialized_network(net, cfg)
    if blob is None:
        raise RuntimeError("TensorRT build failed")
    Path(engine_path).write_bytes(bytes(blob))


class TRTModule:
    """Callable like the PyTorch model: returns a dict of output tensors."""

    _DT = None

    def __init__(self, engine_path, kind):
        trt = _trt()
        self.trt, self.kind = trt, kind
        self.engine = trt.Runtime(trt.Logger(trt.Logger.ERROR)).deserialize_cuda_engine(Path(engine_path).read_bytes())
        self.ctx = self.engine.create_execution_context()
        names = [self.engine.get_tensor_name(i) for i in range(self.engine.num_io_tensors)]
        self.outputs = [n for n in names if self.engine.get_tensor_mode(n) == trt.TensorIOMode.OUTPUT]

    def __call__(self, A, B, L=None):
        A = A.float().contiguous()
        B = B.float().contiguous()
        cap = MAX_N[self.kind]
        if self.kind == "refiner" and A.shape[0] > cap:     # independent samples: run in chunks
            parts = [self(A[i:i + cap], B[i:i + cap]) for i in range(0, A.shape[0], cap)]
            return {k: torch.cat([p[k] for p in parts], 0) for k in parts[0]}
        out = {}
        for n, x in (("A", A), ("B", B)):
            self.ctx.set_input_shape(n, tuple(x.shape))
            self.ctx.set_tensor_address(n, int(x.data_ptr()))
        for n in self.outputs:
            t = torch.empty(tuple(self.ctx.get_tensor_shape(n)), device="cuda", dtype=torch.float32)
            self.ctx.set_tensor_address(n, int(t.data_ptr()))
            out[n] = t
        stream = torch.cuda.current_stream()
        if not self.ctx.execute_async_v3(stream.cuda_stream):
            raise RuntimeError("TensorRT execution failed")
        stream.synchronize()          # outputs are consumed right away; keep the semantics of the eager model
        return out

    # the predictors call .eval()/.cuda() style methods on their model in some paths
    def eval(self):
        return self


def engine_paths(precision):
    return (ENGINE_DIR / f"refiner_{precision}.engine", ENGINE_DIR / f"scorer_{precision}.engine")


def install(refiner, scorer, precision="fp32"):
    """Replace refiner.model / scorer.model with TensorRT engines of the given precision."""
    r, s = engine_paths(precision)
    refiner.model = TRTModule(r, "refiner")
    scorer.model = TRTModule(s, "scorer")
