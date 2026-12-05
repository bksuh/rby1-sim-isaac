"""Output-only per-physics-tick jaw telemetry during existing grip movements."""
from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np


class FingerTrace:
    def __init__(self, kit, path):
        self.kit = kit
        self.bench = kit.bench
        self.path = Path(path)
        self.names = [n for pair in kit.RB.FINGERS.values() for n in pair]
        self.indices = [kit.names.index(n) for n in self.names]
        self.target = {}
        self.active = False
        self.rows = 0
        self.capture_seconds = 0.
        self.max_capture_seconds = 0.
        self.window_id = 0
        self.error = None

    def __enter__(self):
        self.path.parent.mkdir(parents=True,exist_ok=True)
        self.file = self.path.open('a',encoding='utf-8',buffering=1)
        self.original = self.bench.advance
        self.owned = 'advance' in self.bench.__dict__
        self.bench.advance = self.advance
        self.file.write(json.dumps({'event':'schema','names':self.names,'units':'m, m/s',
            'hz':120,'joint_abs_limit_m':.05,'positions':'raw encoder and calibrated',
            'targets':'raw encoder commands; diagnostic only'})+'\n')
        return self

    def __exit__(self, *error):
        if self.owned:
            self.bench.advance = self.original
        else:
            del self.bench.advance
        self.file.close()
        self.kit.out.append(f'FINGER TRACE {self.path}: {self.rows} samples, '
                            f'capture {self.capture_seconds*1000:.1f} ms total, '
                            f'{self.max_capture_seconds*1000:.2f} ms max; no extra physics steps; error={self.error}')

    def command(self, positions):
        self.target = {n:float(positions[i]) for n,i in zip(self.names,self.indices)}

    @contextmanager
    def window(self, targets):
        old = self.active
        self.active = True
        self.window_id += 1
        self.previous = None
        self.last_velocity = None
        self.requested = {n:float(targets[n]) for n in self.names if n in targets}
        try:
            self.capture('begin')
            yield
        finally:
            self.capture('end')
            self.active = old

    def advance(self, frames):
        if not self.active:
            return self.original(frames)
        # Bench.advance is already a for-loop over simulate(1/120)/fetch_results.
        # Preserve exactly its step count and sample after each completed tick.
        for _ in range(frames):
            self.original(1)
            self.capture('tick')

    def capture(self, event):
        if self.error is not None:
            return
        try:
            self._capture(event)
        except Exception as exc:
            # Telemetry failure must not change grip commands or hide a cancel.
            self.error = str(exc)
            self.active = False

    def _capture(self, event):
        start = time.perf_counter()
        raw = np.asarray(self.bench.arm.get_joint_positions()[0],float)[self.indices]
        tick = self.bench.ticks
        bias = self.kit._bias()
        corrected = raw-np.array([bias.get(n,0.) for n in self.names])
        velocity = self.last_velocity
        if self.previous is not None and tick > self.previous[0]:
            velocity = dict(zip(self.names,((raw-self.previous[1])*120/(tick-self.previous[0])).tolist()))
        self.last_velocity = velocity
        self.previous = tick,raw.copy()
        row = {'event':event,'window':self.window_id,'tick':tick,'wall':time.time(),
               'phase':self.kit.note,'raw':dict(zip(self.names,raw.tolist())),
               'corrected':dict(zip(self.names,corrected.tolist())),
               'velocity':velocity,'target':self.target,'requested':self.requested}
        self.file.write(json.dumps(row,separators=(',',':'))+'\n')
        self.rows += 1
        elapsed = time.perf_counter()-start
        self.capture_seconds += elapsed
        self.max_capture_seconds = max(self.max_capture_seconds,elapsed)
