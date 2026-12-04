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
from transformers import Sam3Model, Sam3Processor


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
        net.load_state_dict(torch.load(path, map_location="cpu")["state"])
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
    sam = Sam3Model.from_pretrained("facebook/sam3").to(dev).eval()
    proc = Sam3Processor.from_pretrained("facebook/sam3")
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
                        if head.get("op") == "hand":                  # hand_net on look crops
                            crops = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["n"], hand_net.SIZE, hand_net.SIZE, 3)
                            conn.send_bytes(json.dumps(hand(crops)).encode())
                            continue
                        if head.get("op") == "shape":                 # YOLO shape detector on a wrist image
                            img = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["h"], head["w"], 3)
                            conn.send_bytes(json.dumps(shape(img)).encode())
                            continue
                        if head.get("op") == "classify":              # part_net on crops (N x 128 x 128 x 3)
                            crops = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["n"], part_net.SIZE, part_net.SIZE, 3)
                            conn.send_bytes(json.dumps(classify(crops, head.get("model", "part"))).encode())
                            continue
                        rgb = np.frombuffer(conn.recv_bytes(), np.uint8).reshape(head["h"], head["w"], 3)
                        img = Image.fromarray(rgb)
                        out, masks = [], []
                        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                            px = proc(images=img, return_tensors="pt").to(dev)
                            vis = sam.get_vision_features(pixel_values=px.pixel_values)
                            for w in head["prompts"]:
                                if w not in text:
                                    t = proc(text=w, return_tensors="pt").to(dev)
                                    text[w] = (sam.get_text_features(input_ids=t.input_ids, attention_mask=t.attention_mask, return_dict=True), t.attention_mask)
                                te, am = text[w]
                                o = sam(vision_embeds=vis, text_embeds=te, attention_mask=am)
                                r = proc.post_process_instance_segmentation(o, threshold=head.get("threshold", 0.4), mask_threshold=0.5, target_sizes=[(head["h"], head["w"])])[0]
                                for m, s, b in zip(r["masks"], r["scores"], r["boxes"]):
                                    out.append({"prompt": w, "score": float(s), "box": [float(v) for v in b]})
                                    masks.append(np.packbits(m.bool().cpu().numpy()).tobytes())
                        conn.send_bytes(json.dumps(out).encode())
                        for m in masks:
                            conn.send_bytes(m)
                except EOFError:
                    pass


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "/tmp/rt758_sam.sock")
