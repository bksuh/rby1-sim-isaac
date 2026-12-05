"""Build the existing dynamic C-FFS ONNX at native head resolution."""
import hashlib
import json
import time
from pathlib import Path

import tensorrt as trt

ROOT = Path(__file__).resolve().parents[1]
folder = ROOT/'models/fast_foundationstereo'
onnx = folder/'c_fast_foundationstereo.onnx'
output = folder/'c_fast_foundationstereo_960x1280.engine'
log = trt.Logger(trt.Logger.WARNING)
builder = trt.Builder(log)
network = builder.create_network()
parser = trt.OnnxParser(network, log)
if not parser.parse_from_file(str(onnx)):
    raise RuntimeError('\n'.join(str(parser.get_error(i)) for i in range(parser.num_errors)))
config = builder.create_builder_config()
config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 8 << 30)
if hasattr(trt.BuilderFlag,'FP16'):
    config.set_flag(trt.BuilderFlag.FP16)
    precision = 'fp16 permitted'
else:
    precision = 'TensorRT 11 strongly typed ONNX; graph dtypes preserved'
profile = builder.create_optimization_profile()
for i in range(network.num_inputs):
    tensor = network.get_input(i)
    print('input',tensor.name,tensor.shape,tensor.dtype,flush=True)
    if any(d<0 for d in tensor.shape):
        profile.set_shape(tensor.name,(1,3,960,1280),(1,3,960,1280),(1,3,960,1280))
    elif tuple(tensor.shape)!=(1,3,960,1280):
        raise RuntimeError('ONNX has fixed low-resolution input; re-export is required')
config.add_optimization_profile(profile)
print('Building native 1280x960 C-FFS:', precision, flush=True)
start=time.perf_counter()
serialized=builder.build_serialized_network(network,config)
if serialized is None:
    raise RuntimeError('TensorRT high-resolution build failed')
tmp=output.with_suffix('.tmp');tmp.write_bytes(serialized);tmp.replace(output)
meta={'input_mode':'imagenet','height':960,'width':1280,'trt_version':trt.__version__,
      'precision':precision,'build_seconds':time.perf_counter()-start,
      'onnx_sha256':hashlib.sha256(onnx.read_bytes()).hexdigest(),
      'engine_sha256':hashlib.sha256(output.read_bytes()).hexdigest()}
Path(str(output)+'.meta.json').write_text(json.dumps(meta,indent=2))
print(json.dumps(meta,indent=2),flush=True)
