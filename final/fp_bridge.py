"""FoundationPose refinement in the current course camera/CAD frame, no GT input."""
import atexit
import json
import os
import pickle
import select
import struct
import subprocess
import threading
import time

import cv2
import numpy as np

import astra_config as config

_client = globals().get('_client')  # keep the warm service on per-job module reload
_lock = threading.Lock()


def pose_gate(prior, candidate, max_translation=0.015, max_angle=20.0):
    """Full CAD-frame gate; grasp-body rectangles are not axially symmetric."""
    T = np.asarray(candidate, float)
    if T.shape != (4, 4) or not np.isfinite(T).all() or not np.allclose(T[3], [0, 0, 0, 1]):
        return False
    R = T[:3, :3]
    if not np.allclose(R.T @ R, np.eye(3), atol=1e-3) or abs(np.linalg.det(R)-1) > 1e-3:
        return False
    angle = np.degrees(np.arccos(np.clip((np.trace(prior[:3, :3].T @ R)-1)/2, -1, 1)))
    return bool(np.linalg.norm(T[:3, 3] - prior[:3, 3]) <= max_translation and angle <= max_angle)


class Client:
    def __init__(self):
        env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON', 'CARB', 'EXP_PATH', 'ISAAC', 'OMNI', 'LD_PRELOAD', 'LD_LIBRARY_PATH'))}
        self.log = open(config.OUT / 'foundationpose.log', 'ab')
        self.p = subprocess.Popen([os.environ['RT758_FP_PYTHON'], '-u', str(config.ROOT / 'stereo/fp_server.py')], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.log, env=env)
        if not self.recv(90).get('ready'):
            raise RuntimeError('FoundationPose did not become ready')
        atexit.register(self.close)

    def read(self, n, deadline):
        data = bytearray()
        while len(data) < n:
            remain = deadline - time.monotonic()
            if remain <= 0 or not select.select([self.p.stdout], [], [], remain)[0]:
                self.close()
                raise TimeoutError('FoundationPose response timeout')
            block = os.read(self.p.stdout.fileno(), n-len(data))
            if not block:
                raise RuntimeError('FoundationPose server exited; see foundationpose.log')
            data.extend(block)
        return data

    def recv(self, timeout=20):
        deadline = time.monotonic() + timeout
        n = struct.unpack('<Q', self.read(8, deadline))[0]
        return pickle.loads(self.read(n, deadline))

    def call(self, request):
        data = pickle.dumps(request, protocol=4)
        self.p.stdin.write(struct.pack('<Q', len(data)) + data)
        self.p.stdin.flush()
        return self.recv()

    def close(self):
        if self.p.poll() is None:
            self.p.terminate()
            try:
                self.p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.p.kill()
        self.log.close()


def refine(rgb, depth, K, T_camera, mask, part, prior, diagnostics=None):
    global _client
    if diagnostics is not None:
        diagnostics.update(status='disabled', accepted=False, candidate=None)
    if os.environ.get('RT758_POSE') != 'fp':
        return prior
    mask = np.asarray(mask, bool)
    record = {'part':part, 'accepted':False}
    try:
        if mask.shape != depth.shape:
            mask = cv2.resize(mask.astype(np.uint8), (depth.shape[1], depth.shape[0]), interpolation=cv2.INTER_NEAREST).astype(bool)
        valid = mask & np.isfinite(depth) & (depth > 0.02) & (depth < 3)
        if valid.sum() < 100:
            if diagnostics is not None:
                diagnostics.update(status='insufficient_depth', valid_points=int(valid.sum()))
            return prior
        # Keep a little neighbourhood depth for rendered-vs-observed alignment.
        roi = cv2.dilate(mask.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
        clean_depth = np.where(roi & np.isfinite(depth) & (depth > 0), depth, 0).astype(np.float32)
        with _lock:
            if _client is None:
                _client = Client()
            response = _client.call({'cmd':'track', 'part':part, 'colour':(30,90,220) if part.endswith('_peg') else (230,180,25),
                'rgb':rgb, 'depth':clean_depth, 'K':K, 'T_cam_obj':np.linalg.inv(T_camera) @ prior, 'iteration':2})
        if not response.get('ok'):
            raise RuntimeError(response.get('err'))
        candidate = T_camera @ np.asarray(response['T_cam_obj'])
        record.update(ms=response['ms'], accepted=pose_gate(prior, candidate), shift_mm=float(np.linalg.norm(candidate[:3,3]-prior[:3,3])*1000))
        if diagnostics is not None:
            diagnostics.update(status='accepted' if record['accepted'] else 'rejected_gate',
                               candidate=candidate.copy(), **record)
        return candidate if record['accepted'] else prior
    except Exception as exc:
        record['error'] = repr(exc)
        if diagnostics is not None:
            diagnostics.update(status='error', error=repr(exc))
        return prior
    finally:
        with (config.OUT / 'fp_refinements.jsonl').open('a') as f:
            f.write(json.dumps(record) + '\n')
