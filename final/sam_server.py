"""SAM 3 instance masks as a service: runs in a Python that has torch + transformers (Isaac's has not), answers requests on a local socket. Raw bytes both ways (no pickled
numpy objects: the two Pythons have different numpy versions).
  request:  JSON header {"h", "w", "prompts": [...], "threshold"} then the RGB bytes
  reply:    JSON [{"prompt", "score", "box"}] then one packed-bit mask (h*w bits) per instance
Started by sam_client.py when nobody answers (or by hand):  /home/hyoseok/go2w_vision/.venv/bin/python -I final/sam_server.py /tmp/rt758_sam.sock"""
import json
import os
import sys
from multiprocessing.connection import Listener

import numpy as np
import torch
from PIL import Image



sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import hand_net  # noqa: E402
import part_net  # noqa: E402

MODELS = {w: os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", f) for w, f in (("part", "part_net.pt"), ("held", "part_net_held.pt"), ("bin", "part_net_bin.pt"))}
_nets = {w: {"mtime": None, "net": None} for w in MODELS}


def classify(crops, which="part"):
    """[{"probs": 10 class probabilities (part_net.CLASSES), "axis": unit mating axis in the camera frame}] per crop; "part": the table scan's model, "held":
    the held-peg view's; a model file is reloaded when it changes."""
    path, slot = MODELS[which], _nets[which]
    mtime = os.path.getmtime(path)
    if slot["mtime"] != mtime:
        net = part_net.model()
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("classes") != part_net.CLASSES:
            raise ValueError(f"Classifier class order mismatch: {path}")
        net.load_state_dict(checkpoint["state"])
        slot["net"], slot["mtime"] = net.cuda().eval(), mtime
    with torch.no_grad():
        o = slot["net"](part_net.to_tensor(crops).cuda()).float().cpu()
    p = torch.softmax(o[:, :len(part_net.CLASSES)], 1)
    a = torch.nn.functional.normalize(o[:, len(part_net.CLASSES):], dim=1)
    return [{"probs": pi.tolist(), "axis": ai.tolist()} for pi, ai in zip(p, a)]


HAND = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "hand_net.pt")
_hand = {"mtime": None, "net": None}


def hand(crops):
    """hand_net on look crops (N x 224 x 224 x 3): [{"dp": origin correction in the camera frame [m], "z": mating axis in the camera frame}]; reloaded when the file changes."""
    mtime = os.path.getmtime(HAND)
    if _hand["mtime"] != mtime:
        net = hand_net.model()
        net.load_state_dict(torch.load(HAND, map_location="cpu")["state"])
        _hand["net"], _hand["mtime"] = net.cuda().eval(), mtime
    dp, z = hand_net.predict(_hand["net"], crops)
    z = z / np.linalg.norm(z, axis=1, keepdims=True)
    return [{"dp": (a / 1000).tolist(), "z": b.tolist()} for a, b in zip(dp, z)]


YOLO_W = os.path.join(os.path.dirname(os.path.abspath(__file__)), "models", "yolo_shape.pt")
_yolo = {"mtime": None, "net": None}


def shape(rgb):
    """YOLO26 shape detector (yolo_shape.py) on a wrist image: [{"cls": "peg_keyed", "conf", "box": [x0, y0, x1, y1]}], best first; reloaded when the file changes."""
    from ultralytics import YOLO
    mtime = os.path.getmtime(YOLO_W)
    if _yolo["mtime"] != mtime:
        _yolo["net"], _yolo["mtime"] = YOLO(YOLO_W), mtime
    r = _yolo["net"].predict(rgb[:, :, ::-1], verbose=False, conf=0.1)[0]         # ultralytics takes BGR arrays
    out = [{"cls": r.names[int(c)], "conf": float(cf), "box": [float(v) for v in b]} for c, cf, b in zip(r.boxes.cls, r.boxes.conf, r.boxes.xyxy)]
    return sorted(out, key=lambda d: -d["conf"])


def main(path):
    dev = "cuda"
    backend = os.environ.get("RT758_SEGMENTER", "color")
    from mask_backends import Segmenter
    segmenter = Segmenter(backend)
    extra_segmenters = {}
    from mv_service import Service
    multiview = Service()
    print(f"segmenter={backend}; classifier=fa_multiview; exact inventory fusion loaded", flush=True)
    text = {}
    if os.path.exists(path):
        os.unlink(path)
    with Listener(path, family="AF_UNIX") as listener:
        print("sam server ready", flush=True)
        while True:
            with listener.accept() as conn:
                try:
                    while True:
                        head = json.loads(conn.recv_bytes())
                        if head.get('op') == 'segmenter':
                            import gc
                            segmenter = None
                            extra_segmenters.clear()
                            gc.collect(); torch.cuda.empty_cache()
                            try:
                                segmenter = Segmenter(head['name'])
                                os.environ['RT758_MASK_LOG'] = head.get('log','')
                                conn.send_bytes(json.dumps({'ok':True,'backend':segmenter.name}).encode())
                            except Exception as exc:
                                conn.send_bytes(json.dumps({'error':repr(exc)}).encode())
                            continue
                        if head.get("op") == "mv_reset":
                            multiview.reset()
                            conn.send_bytes(json.dumps({"ok":True}).encode())
                            continue
                        if head.get("op") in ("mv_observe", "mv_predict"):
                            rgb = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["h"],head["w"],3)
                            try:
                                result=(multiview.predict if head['op']=='mv_predict' else multiview.observe)(head,rgb)
                            except Exception as exc:
                                import traceback
                                result={"error":repr(exc),"trace":traceback.format_exc()}
                            conn.send_bytes(json.dumps(result).encode())
                            continue
                        if head.get("op") == "hand":                  # hand_net on look crops
                            crops = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["n"], hand_net.SIZE, hand_net.SIZE, 3)
                            conn.send_bytes(json.dumps(hand(crops)).encode())
                            continue
                        if head.get("op") == "shape":                 # YOLO shape detector on a wrist image
                            img = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["h"], head["w"], 3)
                            conn.send_bytes(json.dumps(shape(img)).encode())
                            continue
                        if head.get("op") == "classify":              # part_net on crops (N x 128 x 128 x 3)
                            conn.recv_bytes()
                            conn.send_bytes(json.dumps({"error":"part_net classification disabled; use mv_observe with calibrated camera geometry"}).encode())
                            continue
                        rgb = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["h"], head["w"], 3)
                        import time
                        t0 = time.perf_counter()
                        try:
                            requested = head.get('backend',segmenter.name)
                            selected = segmenter
                            if requested != segmenter.name:
                                if requested not in extra_segmenters:
                                    extra_segmenters[requested] = Segmenter(requested)
                                selected = extra_segmenters[requested]
                            items = selected(rgb, head['prompts'], head.get('threshold', .4))
                        except Exception as exc:
                            import traceback
                            conn.send_bytes(json.dumps({'error':repr(exc), 'trace':traceback.format_exc()}).encode())
                            continue
                        elapsed = (time.perf_counter()-t0)*1000
                        conn.send_bytes(json.dumps([{k:v for k,v in d.items() if k != 'mask'} for d in items]).encode())
                        for d in items:
                            conn.send_bytes(np.packbits(d['mask']).tobytes())
                        if os.environ.get('RT758_MASK_LOG'):
                            with open(os.environ['RT758_MASK_LOG'], 'a') as log:
                                log.write(json.dumps({'backend':segmenter.name, 'h':head['h'], 'w':head['w'], 'ms':elapsed,
                                    'count':len(items), 'sources':[d.get('source',segmenter.name) for d in items]})+'\n')
                except EOFError:
                    pass


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_sam.sock")
