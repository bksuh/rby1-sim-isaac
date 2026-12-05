"""Display-only head RGB from existing render events: no motion or extra render."""
import json
import os
import time

import cv2
import numpy as np
import astra_config

CALLBACK = 'astra_head_rgb_preview'


class HeadPreview:
    def __init__(self, bench, directory, hz=4.):
        self.bench = bench
        self.path = directory/'head_preview.npz'
        self.interval = 1./hz
        self.next_capture = 0.
        self.last_frame = None
        self.frames = 0
        self.max_ms = 0.
        self.error = None

    def capture(self, event=None):
        now = time.monotonic()
        if now < self.next_capture:
            return
        self.next_capture = now+self.interval
        started = time.perf_counter()
        try:
            cam = self.bench.cameras['head']
            frame = cam.get_current_frame()
            key = (frame.get('rendering_frame'),frame.get('rendering_time'))
            if key == self.last_frame or key == (None,None):
                return
            raw = frame.get('rgb')
            if raw is None:
                raw = cam.get_rgba()
            rgb = np.asarray(raw)
            if rgb.ndim != 3 or rgb.shape[2] < 3 or not rgb.size:
                return
            rgb = cv2.resize(rgb[:,:,:3],(640,480),interpolation=cv2.INTER_AREA)
            temp = str(self.path)+'.tmp'
            with open(temp,'wb') as f:
                np.savez(f,rgb=np.ascontiguousarray(rgb,np.uint8),captured_wall=time.time(),
                         rendering_time=frame.get('rendering_time',float('nan')))
            os.replace(temp,self.path)
            self.last_frame = key
            self.frames += 1
            self.max_ms = max(self.max_ms,(time.perf_counter()-started)*1000)
            self.error = None
        except Exception as exc:
            # Display failures do not interrupt control or perception.
            self.error = str(exc)


def install(bench, enabled=False):
    if bench.world.render_callback_exists(CALLBACK):
        bench.world.remove_render_callback(CALLBACK)
    from job_control import atomic_json
    atomic_json(astra_config.OUT/'camera_preview.json',{'enabled':bool(enabled)})
    if not enabled:
        bench._astra_head_preview = None
        return None
    preview = HeadPreview(bench,astra_config.OUT)
    bench.world.add_render_callback(CALLBACK,preview.capture)
    bench._astra_head_preview = preview
    preview.capture()
    return preview


def run(bench, job):
    preview = install(bench,enabled=str(job.get('cam','0'))=='1')
    if preview is None:
        return json.dumps({'camera_preview':False,'robot_commands':0,'scene_reset':False})
    return json.dumps({'head_preview':str(preview.path),'frames':preview.frames,'error':preview.error,
                       'robot_commands':0,'scene_reset':False,'max_capture_ms':preview.max_ms})
