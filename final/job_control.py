"""Job-scoped cancellation and append-only progress; no simulator imports."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import time

ACTIVE = None


class JobCancelled(BaseException):
    # Like KeyboardInterrupt: perception's broad fallbacks must not swallow it.
    pass


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp = path.with_name(path.name+f'.{os.getpid()}.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)


def append(path, text):
    # Close/flush on every event. No Python buffer is left waiting until mission
    # completion, so killing either process preserves prior writes.
    with open(path,'a',encoding='utf-8') as f:
        f.write(str(text).rstrip('\n')+'\n')
        f.flush()


def directory(jobs, job_id):
    return Path(jobs)/job_id


def request_cancel(jobs, job_id, reason='Ctrl+C'):
    folder = directory(jobs,job_id)
    if (Path(jobs)/f'{job_id}.txt').exists():
        return False
    atomic_json(folder/'cancel.json',{'job_id':job_id,'reason':reason,'time':time.time()})
    return True


class RunContext:
    def __init__(self, job):
        self.job = job
        self.job_id = job['_job_id']
        self.folder = directory(job['_jobs_dir'],self.job_id)
        self.folder.mkdir(parents=True,exist_ok=True)
        self.logs = [self.folder/'progress.log']
        self.state = {'job_id':self.job_id,'seed':job.get('seed'),'module':job.get('_target_module',job.get('module'))}
        self.last_note = None
        self.live_messages = False

    def set_state(self, state, **extra):
        self.state.update(state=state,updated_at=datetime.now(timezone.utc).isoformat(),**extra)
        atomic_json(self.folder/'status.json',self.state)

    def record(self, text, **extra):
        for path in self.logs:
            append(path,text)
        append(self.folder/'events.jsonl',json.dumps({'time':time.time(),'message':str(text),**extra},ensure_ascii=False))

    def add_log(self, path):
        path = Path(path)
        if path in self.logs:
            return
        path.parent.mkdir(parents=True,exist_ok=True)
        # Include the job identity/start message in the trial's readable log.
        if self.logs[0].exists():
            append(path,self.logs[0].read_text())
        self.logs.append(path)
        self.state['trial'] = str(path.parent)
        atomic_json(self.folder/'status.json',self.state)

    def check(self, note=None, ticks=None):
        if note and note != self.last_note:
            self.last_note = note
            self.record('PHASE '+note,ticks=ticks)
        if (self.folder/'cancel.json').exists():
            raise JobCancelled(f'Cancelled job {self.job_id}')


@contextmanager
def activate(context):
    global ACTIVE
    old,ACTIVE = ACTIVE,context
    try:
        yield context
    finally:
        ACTIVE = old


def check(note=None, ticks=None):
    if ACTIVE is not None:
        ACTIVE.check(note,ticks)


def record(text):
    if ACTIVE is not None:
        ACTIVE.record(text)


class ProgressLog(list):
    def __init__(self, path=None):
        super().__init__()
        self.context = ACTIVE
        self.path = Path(path) if path else None
        if self.context is not None and self.path is not None:
            self.context.add_log(self.path)

    def append(self, value):
        if self.context is not None:
            self.context.live_messages = True
            self.context.record(value)
        elif self.path is not None:
            append(self.path,value)
        super().append(value)

    def extend(self, values):
        for value in values:
            self.append(value)


def recover_interrupted(jobs):
    """Called only on server startup: preserve evidence from a killed server."""
    jobs = Path(jobs)
    for running in jobs.glob('*.running'):
        job_id = running.stem
        result = jobs/f'{job_id}.txt'
        folder = directory(jobs,job_id)
        folder.mkdir(parents=True,exist_ok=True)
        if not result.exists():
            message = f'INTERRUPTED {job_id}: simulator stopped before completion; partial logs: {folder}'
            try:
                state = json.loads((folder/'status.json').read_text())
            except (OSError,ValueError):
                state = {'job_id':job_id}
            state.update(state='interrupted',reason='simulator restarted',updated_at=datetime.now(timezone.utc).isoformat())
            atomic_json(folder/'status.json',state)
            append(folder/'progress.log',message)
            if state.get('trial'):
                append(Path(state['trial'])/'job.log',message)
            result.write_text(message+'\n')
        running.unlink(missing_ok=True)
