"""Submit to the persistent simulator; Ctrl+C cancels only this submission."""
import argparse
import json
from pathlib import Path
import signal
import time

import job_control


def cancel_and_wait(jobs, name, reason, code):
    # A second interrupt can detach, but cannot interrupt the first request.
    previous = signal.signal(signal.SIGINT, signal.SIG_IGN)
    try:
        requested = job_control.request_cancel(jobs,name,reason)
    finally:
        signal.signal(signal.SIGINT,previous)
    result = jobs/f'{name}.txt'
    if not requested:
        print(result.read_text(),flush=True)
        return code
    print(f'\nCancellation requested: {name}. Waiting for simulator cleanup...',flush=True)
    try:
        deadline = time.monotonic()+30
        while not result.exists() and time.monotonic()<deadline:
            time.sleep(.2)
        if result.exists():
            print(result.read_text(),flush=True)
        else:
            print('Cancellation remains pending; simulator will stop at its next cancellation check.',flush=True)
    except KeyboardInterrupt:
        print('\nClient detached; the cancellation request remains active.',flush=True)
    return code


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('module')
    ap.add_argument('--seed',type=int,default=1)
    ap.add_argument('--steps',type=int,default=1800)
    ap.add_argument('--calibrate',action='store_true')
    ap.add_argument('--test',action='store_true',help='Zero hidden offsets, no calibration')
    ap.add_argument('--only',default='')
    ap.add_argument('--out',default='/tmp/rt758_dev')
    ap.add_argument('--bench',action='store_true',help='MODULE provides run(bench, job)')
    ap.add_argument('--timeout',type=float,default=600,help='Wait limit in seconds; 0 disables it')
    ap.add_argument('--arg',action='append',default=[],help='key=value for a bench script')
    args = ap.parse_args(argv)
    jobs = Path(args.out).resolve()/'jobs'
    jobs.mkdir(parents=True,exist_ok=True)
    name = time.strftime('%Y%m%d-%H%M%S')+f'-{time.time_ns()%1000000000:09d}'
    folder = job_control.directory(jobs,name)
    job = {'seed':args.seed,'steps':args.steps,'calibrate':args.calibrate,
           'only':args.only,'test':args.test,**dict(a.split('=',1) for a in args.arg),
           'module':str(Path(__file__).with_name('job_entry.py').resolve()),'type':'bench',
           '_target_module':str(Path(args.module).resolve()),
           '_target_type':'bench' if args.bench else 'policy',
           '_job_id':name,'_jobs_dir':str(jobs),'_out':str(jobs.parent)}
    # Defer interrupts during publication, then cancel the fully identified job.
    interrupted = False
    def defer_interrupt(signum, frame):
        nonlocal interrupted
        interrupted = True
    previous = signal.signal(signal.SIGINT,defer_interrupt)
    try:
        job_control.atomic_json(folder/'request.json',job)
        job_control.atomic_json(folder/'status.json',{'job_id':name,'state':'queued','seed':args.seed})
        tmp = jobs/f'.{name}.tmp'  # Path.glob('*.json') includes dot files!
        tmp.write_text(json.dumps(job))
        tmp.replace(jobs/f'{name}.json')
    finally:
        signal.signal(signal.SIGINT,previous)
    result = jobs/f'{name}.txt'
    try:
        if interrupted:
            raise KeyboardInterrupt
        print(f'submitted {name}; waiting for the simulator...',flush=True)
        print(f'Live log: {folder / "progress.log"}',flush=True)
        deadline = time.monotonic()+args.timeout if args.timeout>0 else float('inf')
        while not result.exists():
            if time.monotonic()>=deadline:
                return cancel_and_wait(jobs,name,'timeout',124)
            time.sleep(.2)
    except KeyboardInterrupt:
        return cancel_and_wait(jobs,name,'Ctrl+C',130)
    report = result.read_text()
    print(report,flush=True)
    if report.startswith(('CANCELLED','INTERRUPTED')):
        return 130
    return 1 if report.startswith('Traceback') else 0


if __name__ == '__main__':
    raise SystemExit(main())
