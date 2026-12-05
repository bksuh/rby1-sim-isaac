"""Display-only elapsed wall time from existing durable job records.

Start at the simulator's JOB event, excluding queue time. Terminal status freezes
the display; no simulator tick, camera capture or inference is needed to update it.
"""
from datetime import datetime
import json
from pathlib import Path
import time


class JobClock:
    def __init__(self, jobs):
        self.jobs = Path(jobs)
        self.folder = None
        self.start = None
        self.status = None

    def snapshot(self, now=None):
        now = time.time() if now is None else now
        # IDs are sortable submission timestamps. Queued jobs have no status
        # directory yet and must not reset the currently executing job's clock.
        paths = sorted(self.jobs.glob('*/status.json'), reverse=True)
        if paths:
            path = paths[0]
            try:
                status = json.loads(path.read_text())
                if path.parent != self.folder:
                    with (path.parent/'events.jsonl').open() as events:
                        start = float(json.loads(events.readline())['time'])
                    self.folder, self.start = path.parent, start
                self.status = status
            except (OSError, ValueError, KeyError, TypeError):
                # Job publication is atomic but may be between status and first
                # event. Keep the last readable state until the next HUD tick.
                pass
        if self.status is None or self.start is None:
            return None
        state = self.status.get('state', 'running')
        end = now
        if state in ('completed', 'failed', 'cancelled', 'interrupted'):
            try:
                end = datetime.fromisoformat(self.status['updated_at']).timestamp()
            except (ValueError, KeyError, TypeError):
                return None
        return {'job_id':self.folder.name, 'seed':self.status.get('seed'),
                'state':state, 'seconds':max(0., end-self.start)}


def label(timer):
    if not timer:
        return 'Wall time  --:--:--    IDLE'
    elapsed = int(timer['seconds'])
    h, remainder = divmod(elapsed, 3600)
    m, s = divmod(remainder, 60)
    return f"Wall time  {h:02d}:{m:02d}:{s:02d}    seed {timer['seed']}  {timer['state'].upper()}"
