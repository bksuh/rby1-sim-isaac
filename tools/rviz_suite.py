"""Serial socket benchmark with ROS recordings; never captures the screen live.

Each seed keeps its original job logs, final GT (evaluation only), and a compressed
MCAP bag of the exact RViz display messages. Render bags after stopping Isaac.
"""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import time
import zipfile
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'final'))
import astra_config
LIVE = astra_config.OUT
TOPICS = ['/joint_states','/tf','/tf_static','/robot_description','/live_markers',
          '/cam_markers','/cam_custom','/stereo_cloud','/perception_hud/image']
STOP = False


def atomic_json(path, value):
    path=Path(path); tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False));tmp.replace(path)


def ros_command(args):
    return ['bash','-c','source /opt/ros/jazzy/setup.bash; exec "$@"', 'astra_ros', *args]


def env():
    return {**os.environ, 'ROS_DOMAIN_ID':os.environ.get('ROS_DOMAIN_ID','78')}


def stop_process(process, timeout=15):
    if process is None or process.poll() is not None:return
    process.send_signal(signal.SIGINT)
    try:process.wait(timeout=timeout)
    except subprocess.TimeoutExpired:
        process.terminate()
        try:process.wait(timeout=5)
        except subprocess.TimeoutExpired:process.kill();process.wait()


def code_hashes():
    paths=list((ROOT/'final').rglob('*.py'))+list((ROOT/'final/canned').glob('*.json'))
    return {str(p.relative_to(ROOT)):hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(paths) if '__pycache__' not in p.parts}


def evaluate_parts(data):
    """One-to-one slot matching, using GT only after the run."""
    import bin_slots
    slots=bin_slots.SLOTS
    candidates={}
    details={}
    for name,T in data.get('parts',{}).items():
        if not name.endswith('_socket'):continue
        p=[T[i][3] for i in range(3)]
        rows=[]
        for slot,xy in slots.items():
            d=math.hypot(p[0]-xy[0],p[1]-xy[1])
            aligned=abs(T[1 if slot.startswith('Top-') else 0][0])>.97
            if d<.015 and abs(p[2]-bin_slots.FLOOR)<.015 and T[2][2]>.95 and aligned:
                rows.append((d,slot))
        candidates[name]=[slot for _,slot in sorted(rows)]
        details[name]={'xyz':p,'up':T[2][2], 'valid_slots':candidates[name]}
    names=list(candidates);best={}
    def search(i,chosen):
        nonlocal best
        if i==len(names):
            if len(chosen)>len(best):best=chosen.copy()
            return
        search(i+1,chosen)
        for slot in candidates[names[i]]:
            if slot not in chosen.values():
                chosen[names[i]]=slot;search(i+1,chosen);del chosen[names[i]]
    search(0,{})
    return {'count':len(best),'placements':best,'parts':details}


def result_for(job_id, final_state):
    folder=LIVE/'jobs'/job_id
    status=json.loads((folder/'status.json').read_text())
    events=[json.loads(x) for x in (folder/'events.jsonl').read_text().splitlines()]
    log=(folder/'progress.log').read_text()
    start=events[0]['time'];end=datetime.fromisoformat(status['updated_at']).timestamp()
    policy=re.findall(r'SOCKETS IN BIN (\d+)/(\d+):',log)
    waits=re.findall(r'waiting for computations ([\d.]+) s: (.*)',log)
    trial=Path(status['trial'])
    audit=trial/'loaded_code_audit.json'
    return {'job_id':job_id,'seed':status['seed'],'state':status['state'],
            'job_start':start,'job_end':end,'wall_s':end-start,
            'policy_count':int(policy[-1][0]) if policy else None,
            'gt':evaluate_parts(final_state),
            'wait_s':float(waits[-1][0]) if waits else None,
            'wait_breakdown':waits[-1][1] if waits else None,
            'trial':str(trial),'loaded_code':json.loads(audit.read_text()) if audit.exists() else None,
            'pegs':peg_result(log),
            'clock_offset_s':next((e['time']-start for e in events if e['message'].startswith('PHASE calibration')),0.0)}


def peg_result(log):
    """Pegs the final truth check found seated, each with the wall time (from the run's clock) its insertion finished."""
    truth=[l for l in log.splitlines() if 'PEG TRUTH' in l]
    if not truth and 'SOCKETS IN BIN' not in log:return None
    seated=set(re.findall(r'(\w+) SEATED',truth[-1])) if truth else set()   # no peg phase (the socket phase stopped): none
    times={}
    for name,wall in re.findall(r'PEG IN (\w+)_peg at [\d.]+ s robot, ([\d.]+) s wall',log):
        times.setdefault(name,float(wall))
    sockets=re.findall(r'SOCKETS IN BIN (\d+)/(\d+): .*robot time [\d.]+ s, wall (\d+) s',log)
    seated_t=sorted((t,n) for n,t in times.items() if n in seated)
    return {'seated':sorted(seated),'times':{n:t for t,n in seated_t},
            'within_120':sum(1 for t,_ in seated_t if t<=120),
            'limit_s':float(os.environ.get('RT758_PEG_LIMIT','300')),
            'within_limit':sum(1 for t,_ in seated_t if t<=float(os.environ.get('RT758_PEG_LIMIT','300'))),
            'sockets':int(sockets[-1][0]) if sockets else None,'socket_goal':int(sockets[-1][1]) if sockets else None,
            'socket_wall':float(sockets[-1][2]) if sockets else None}


def capture(seed, out, run_args=('--box','0','--side','0','--no-pegs')):
    out.mkdir()
    recorder=None;client=None;job_id=None
    start=time.time()
    settings={'seed':seed,'started':start,'command':[sys.executable,'tools/session.py','run',
               '--seed',str(seed),*run_args]}
    atomic_json(out/'capture.json',settings)
    try:
        with (out/'rosbag.log').open('w') as baglog, (out/'command.log').open('w') as runlog:
            command=ros_command(['ros2','bag','record','-s','mcap','--storage-preset-profile','zstd_fast',
                                 '--max-cache-size','33554432','--disable-keyboard-controls',
                                 '-o',str(out/'bag'),'--topics',*TOPICS])
            recorder=subprocess.Popen(command,cwd=ROOT,env=env(),stdout=baglog,stderr=subprocess.STDOUT)
            deadline=time.monotonic()+20
            while True:
                text=(out/'rosbag.log').read_text()
                if all(f"Subscribed to topic '{t}'" in text for t in
                       ('/joint_states','/live_markers','/perception_hud/image','/tf_static')):break
                if STOP:raise KeyboardInterrupt
                if recorder.poll() is not None or time.monotonic()>deadline:
                    raise RuntimeError('ROS recorder failed to subscribe; see rosbag.log')
                time.sleep(.1)
            client=subprocess.Popen(settings['command'],cwd=ROOT,stdout=runlog,stderr=subprocess.STDOUT,
                                    start_new_session=True)
            while client.poll() is None:
                if not job_id:
                    match=re.search(r'submitted ([\w-]+);',(out/'command.log').read_text())
                    if match:
                        job_id=match.group(1);settings['job_id']=job_id
                        atomic_json(out/'capture.json',settings)
                if STOP:raise KeyboardInterrupt
                if recorder.poll() is not None:raise RuntimeError('ROS recorder stopped during job')
                time.sleep(.2)
            if not job_id:
                match=re.search(r'submitted ([\w-]+);',(out/'command.log').read_text())
                if match:job_id=match.group(1)
            # Allow the 2 Hz HUD to publish the final elapsed time/result.
            time.sleep(.7)
            final_state=json.loads((LIVE/'live.json').read_text())
            atomic_json(out/'final_state.json',final_state)
            if job_id:
                result=result_for(job_id,final_state)
                atomic_json(out/'result.json',result)
                print(f"SEED {seed}: GT {result['gt']['count']}/5, policy {result['policy_count']}/5, "
                      f"wall {result['wall_s']:.1f}s, compute wait {result['wait_s']}s",flush=True)
            else:raise RuntimeError('Job was not submitted; see command.log')
    finally:
        stop_process(client,30)
        stop_process(recorder)
        settings.update(finished=time.time(),job_id=job_id,interrupted=STOP)
        atomic_json(out/'capture.json',settings)
    return result


def capture_suite(args):
    out=Path(args.out).resolve();out.mkdir(parents=True,exist_ok=True)
    manifest=out/'source_hashes.json'
    current=code_hashes()
    if manifest.exists() and json.loads(manifest.read_text())!=current:
        raise RuntimeError('Source changed; use a new round directory')
    if not manifest.exists():
        atomic_json(manifest,current)
        with zipfile.ZipFile(out/'source.zip','w',zipfile.ZIP_DEFLATED) as z:
            for rel in current:z.write(ROOT/rel,rel)
    subprocess.run([sys.executable,'tools/session.py','start'],cwd=ROOT,check=True)
    deadline=time.monotonic()+120
    while not (LIVE/'ready.json').exists():
        if STOP:raise KeyboardInterrupt
        if time.monotonic()>deadline:raise RuntimeError('Simulator not ready')
        time.sleep(.5)
    if args.warmup and not (out/'warmup_complete.json').exists():
        if list((LIVE/'jobs').glob('*.json')) or list((LIVE/'jobs').glob('*.running')):
            raise RuntimeError('Another job is active; refusing warmup')
        print('WARMUP: calibration/perception only, excluded from benchmark time',flush=True)
        command=[sys.executable,'tools/session.py','run','--seed','0','--box','0','--side','0','--no-pegs','--scan-only']
        with (out/'warmup.log').open('w') as log:
            client=subprocess.Popen(command,cwd=ROOT,stdout=log,stderr=subprocess.STDOUT)
            try:
                while client.poll() is None:
                    if STOP:raise KeyboardInterrupt
                    time.sleep(.2)
                if client.returncode:raise RuntimeError('Warmup failed; see warmup.log')
            finally:stop_process(client,30)
        atomic_json(out/'warmup_complete.json',{'completed':time.time(),'command':command})
    for seed in args.seeds:
        if STOP:break
        seed_dir=out/f'seed_{seed:02d}'
        if (seed_dir/'result.json').exists():
            print(f'SEED {seed}: result already saved; skipped',flush=True);continue
        if seed_dir.exists():raise RuntimeError(f'Partial capture exists: {seed_dir}; inspect before retrying')
        if code_hashes()!=current:raise RuntimeError('Source changed during fixed-version comparison')
        if list((LIVE/'jobs').glob('*.json')) or list((LIVE/'jobs').glob('*.running')):
            raise RuntimeError('Another job is pending/running; refusing concurrent benchmark')
        print(f'SEED {seed}: starting ROS-only recording',flush=True)
        capture(seed,seed_dir,tuple(args.run_args.split()) if args.run_args else ('--box','0','--side','0','--no-pegs'))
        results=[json.loads(p.read_text()) for p in sorted(out.glob('seed_*/result.json'))]
        atomic_json(out/'results.json',results)
        # Let the desktop and publishers settle between runs; not counted in job time.
        for _ in range(int(args.gap*2)):
            if STOP:break
            time.sleep(.5)
    print('CAPTURE SUITE FINISHED '+str(out),flush=True)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    cap=sub.add_parser('capture')
    cap.add_argument('--seeds',nargs='+',type=int,default=list(range(12)))
    cap.add_argument('--out',required=True)
    cap.add_argument('--warmup',action='store_true',help='Warm restarted models with a scan-only job before timed runs')
    cap.add_argument('--gap',type=float,default=5.,help='seconds to wait between seeds (default 5)')
    cap.add_argument('--run-args',default='',help="session.py run arguments after --seed (default: '--box 0 --side 0 --no-pegs')")
    args=parser.parse_args()
    def request_stop(signum,frame):
        global STOP
        STOP=True
    signal.signal(signal.SIGINT,request_stop);signal.signal(signal.SIGTERM,request_stop)
    try:capture_suite(args)
    except KeyboardInterrupt:print('Cancelled; partial bag/logs retained.',flush=True)


if __name__=='__main__':main()
