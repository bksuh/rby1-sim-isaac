"""Owned headless Isaac + visible RViz session, jobs, and bounded shutdown."""
import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'final'))
import astra_config as config

STATE = config.OUT / 'session.json'


def alive(entry):
    try:
        return Path(f'/proc/{entry["pid"]}/stat').read_text().split()[21] == entry['start']
    except (OSError, IndexError, KeyError):
        return False


def spawn(argv, env, name):
    with open(config.OUT / f'{name}.log', 'ab') as log:
        p = subprocess.Popen(argv, env=env, cwd=ROOT, stdout=log, stderr=log, start_new_session=True)
    return {'pid':p.pid, 'start':Path(f'/proc/{p.pid}/stat').read_text().split()[21], 'argv':argv}


def start(sim_only=False):
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if alive(state.get('sim',{})):
        if not sim_only:
            start_rviz()
        print('Simulator already running; preserved current jobs.')
        return
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON', 'LD_LIBRARY', 'CARB', 'EXP_PATH', 'OMNI'))}
    env['DISPLAY'] = os.environ.get('DISPLAY', ':1')
    for needed in ('runtime/course/sim/rig.py', 'models/fa_multiview.pt'):
        if not (ROOT / needed).exists():
            raise SystemExit(f'Missing {needed}; run tools/prepare_local.py')
    (config.OUT / 'ready.json').unlink(missing_ok=True)
    if not alive(state.get('rviz',{})):
        state['rviz'] = spawn(['bash', str(ROOT / 'final/rviz/launch.sh'), 'live'], env, 'rviz')
    STATE.write_text(json.dumps(state, indent=2))
    state['sim'] = spawn([str(Path(env['ISAAC_ROOT']) / 'python.sh'), '-u', str(ROOT / 'final/dev_server.py'), '--headless', '--out', str(config.OUT)], env, 'sim')
    STATE.write_text(json.dumps(state, indent=2))
    print(json.dumps(state, indent=2))


def start_rviz():
    """Start only the display, with checkout paths, preserving simulator/jobs."""
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    if alive(state.get('rviz', {})):
        print('RViz already running.')
        return
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON', 'LD_LIBRARY', 'CARB', 'EXP_PATH', 'OMNI'))}
    env['DISPLAY'] = os.environ.get('DISPLAY', ':1')
    state['rviz'] = spawn(['bash', str(ROOT / 'final/rviz/launch.sh'), 'live'], env, 'rviz')
    STATE.write_text(json.dumps(state, indent=2))
    print('Started RViz only; simulator and jobs preserved.')


def stop():
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    for v in state.values():
        if alive(v):
            os.killpg(v['pid'], signal.SIGTERM)
    deadline = time.monotonic() + 10
    while time.monotonic() < deadline and any(alive(v) for v in state.values()):
        time.sleep(0.1)
    for v in state.values():
        if alive(v):
            os.killpg(v['pid'], signal.SIGKILL)
    STATE.unlink(missing_ok=True)
    (config.OUT / 'ready.json').unlink(missing_ok=True)
    print('Stopped this checkout session only.')


def stop_sim():
    """Stop only the owned simulator/services, preserving the RViz window."""
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    entry = state.get('sim', {})
    if alive(entry):
        os.killpg(entry['pid'], signal.SIGTERM)
        deadline = time.monotonic()+10
        while alive(entry) and time.monotonic()<deadline:
            time.sleep(.1)
        if alive(entry):
            os.killpg(entry['pid'], signal.SIGKILL)
    state.pop('sim', None)
    STATE.write_text(json.dumps(state, indent=2))
    (config.OUT/'ready.json').unlink(missing_ok=True)
    print('Stopped simulator/services; RViz preserved.')


def refresh_rviz():
    """Refresh the marker publisher while preserving RViz's window and camera."""
    state = json.loads(STATE.read_text())
    if not alive(state['rviz']):
        raise SystemExit('RViz session is not running')
    scripts = {'rviz_live':str(ROOT / 'final/rviz/live.py'),
               'rviz_cameras':str(ROOT / 'final/rviz/show_cams.py')}
    for proc in Path('/proc').glob('[0-9]*'):
        try:
            argv = (proc/'cmdline').read_bytes().split(b'\0')
            pid = int(proc.name)
            if any(script.encode() in argv for script in scripts.values()) and os.getpgid(pid) == state['rviz']['pid']:
                os.kill(pid,signal.SIGTERM)
        except (OSError, ValueError):
            pass
    env = {k:v for k,v in os.environ.items() if not k.startswith(('PYTHON','LD_LIBRARY'))}
    for name,script in scripts.items():
        if name in state and alive(state[name]):
            os.killpg(state[name]['pid'],signal.SIGTERM)
        camera = name == 'rviz_cameras'
        args = ['stereo.json'] if camera else []
        state[name] = spawn(['bash','-c','source /opt/ros/jazzy/setup.bash; exec /usr/bin/python3 "$@"',
                             name,script,*args],{**env,**({'RT758_LIVE_Q':'1'} if camera else {})},name)
    STATE.write_text(json.dumps(state,indent=2))
    print('Refreshed live and camera markers; RViz window and viewpoint preserved.')


def restart_rviz():
    """Reload panel configuration without interrupting the simulator or jobs."""
    state = json.loads(STATE.read_text()) if STATE.exists() else {}
    entries = [state.pop(key) for key in ('rviz','rviz_live','rviz_cameras') if key in state]
    for entry in entries:
        if alive(entry):
            os.killpg(entry['pid'],signal.SIGTERM)
    deadline = time.monotonic()+5
    while time.monotonic()<deadline and any(alive(e) for e in entries):
        time.sleep(.1)
    for entry in entries:
        if alive(entry):
            os.killpg(entry['pid'],signal.SIGKILL)
    STATE.write_text(json.dumps(state,indent=2))
    start_rviz()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('action', choices=('start', 'start-sim', 'start-rviz', 'restart-rviz', 'stop', 'stop-sim', 'status', 'run', 'smoke', 'refresh-rviz'))
    ap.add_argument('--seed', type=int, default=8)
    ap.add_argument('--segmenter', choices=('color', 'efficientvit', 'efficientvit_amg', 'sam3', 'hsv_sam3', 'hsv_sam3_boxes', 'hsv_efficientvit', 'hsv_efficientvit_points', 'hsv_efficientvit_box_points'))
    ap.add_argument('--timeout', type=float, default=0, help='Job wall time limit; 0 means unlimited')
    ap.add_argument('--noise', choices=('on','off'), default='on', help='run: course encoder offsets (default: on)')
    ap.add_argument('--calibration', choices=('on','off'), help='run: ArUco calibration + reuse RGB for CNN (default: on with noise, off without noise)')
    ap.add_argument('--scan-only', action='store_true', help='run: calibration and perception only; no assembly')
    ap.add_argument('--pegs', action=argparse.BooleanOptionalAction, default=True, help='Run peg insertion after sockets (default: on)')
    ap.add_argument('--box', type=int, choices=range(6), default=0, help='Switch to pegs after this many sockets are in the bin; 0 targets all 5 (default: 0)')
    ap.add_argument('--side', type=int, choices=range(6), default=0, help='Skip remaining sockets if all are side-lying and their count is <= N; 0 disables skipping (default: 0)')
    ap.add_argument('--cam', action='store_true', help='run: enable RViz head/wrist camera previews (default: off; perception capture remains enabled)')
    ap.add_argument('--socket-axis', choices=('cnn','depth'), default='cnn', help='Socket opening direction: CNN evidence (default), or legacy depth/darkness rules for comparison')
    ap.add_argument('--peg-budget', type=float, default=0., help='run: peg-phase wall seconds; tasks that would not fit are not started (default: 0 = no limit)')
    ap.add_argument('--total-budget', type=float, default=300., help='run: wall seconds for sockets + pegs; peg tasks that would end past it are not started (default: 300 = the 5-minute limit; 0 = no limit)')
    ap.add_argument('--head-fs-iters', type=int, choices=(8,16,32), default=8, help='Socket head FoundationStereo iterations; wrist and peg phases keep 32 (default: 8)')
    ap.add_argument('--head-gaze', action=argparse.BooleanOptionalAction, default=True, help='Track remaining table sockets with the head during the socket phase (default: on)')
    args = ap.parse_args()
    if args.segmenter:
        os.environ['RT758_SEGMENTER'] = args.segmenter
    if args.action in ('start','start-sim'):
        start(sim_only=args.action=='start-sim')
    elif args.action == 'start-rviz':
        start_rviz()
    elif args.action == 'stop':
        stop()
    elif args.action == 'stop-sim':
        stop_sim()
    elif args.action == 'refresh-rviz':
        refresh_rviz()
    elif args.action == 'restart-rviz':
        restart_rviz()
    elif args.action == 'status':
        state = json.loads(STATE.read_text()) if STATE.exists() else {}
        print(json.dumps({'processes':{k:alive(v) for k,v in state.items()}, 'ready':(config.OUT/'ready.json').exists(), 'out':str(config.OUT)}, indent=2))
    else:
        if not (config.OUT / 'ready.json').exists():
            raise SystemExit('Simulator not ready; see runs/live/sim.log')
        if args.action == 'run':
            calibration = args.calibration or args.noise
            print(f'Assembly: seed={args.seed}, encoder noise={args.noise}, calibration={calibration}, scan_only={args.scan_only}, pegs={args.pegs}, box={args.box} (target {args.box or 5}), side={args.side}, cam={args.cam}, socket_axis={args.socket_axis}, head_fs_iters={args.head_fs_iters}',flush=True)
        raise SystemExit(run_job(job_command(args)))


def run_job(cmd):
    # Forward Ctrl+C only to the submitting client, not the persistent server.
    process = subprocess.Popen(cmd,start_new_session=True)
    while True:
        try:
            return process.wait()
        except KeyboardInterrupt:
            try:
                process.send_signal(signal.SIGINT)
            except ProcessLookupError:
                pass


def job_command(args):
    module = 'perception_smoke.py' if args.action == 'smoke' else 'encoder_job.py'
    cmd = [sys.executable,str(ROOT/'final/dev_job.py'),str(ROOT/'final'/module),
           '--bench','--seed',str(args.seed),'--out',str(config.OUT),'--timeout',str(args.timeout)]
    if args.action == 'run':
        calibration = args.calibration or args.noise
        for key,value in (('noise',int(args.noise=='on')),('calibration',int(calibration=='on')),('scan_only',int(args.scan_only)),('pegs',int(getattr(args,'pegs',True)))):
            cmd.extend(['--arg',f'{key}={value}'])
        for key,default in (('box',0),('side',0)):
            cmd.extend(['--arg',f'{key}={getattr(args,key,default)}'])
        cmd.extend(['--arg',f'cam={int(getattr(args,"cam",False))}'])
        cmd.extend(['--arg',f'socket_axis={getattr(args,"socket_axis","cnn")}'])
        cmd.extend(['--arg',f'head_fs_iters={getattr(args,"head_fs_iters",8)}'])
        cmd.extend(['--arg',f'peg_budget={getattr(args,"peg_budget",0.)}'])
        cmd.extend(['--arg',f'total_budget={getattr(args,"total_budget",300.)}'])
        cmd.extend(['--arg',f'head_gaze={int(getattr(args,"head_gaze",True))}'])
    return cmd


if __name__ == '__main__':
    main()
