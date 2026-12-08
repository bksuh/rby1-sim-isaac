"""Replay RViz ROS recordings after Isaac stops, then encode a 4 x 3 grid."""
import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import signal
import statistics
import subprocess
import sys
import time

import psutil
import yaml

from rviz_suite import ROOT,LIVE,atomic_json,env,ros_command,stop_process

REPLAY_DOMAIN = '179'


def replay_env():
    return {**env(),'ROS_DOMAIN_ID':REPLAY_DOMAIN}


def run_ros(*args,**kwargs):
    return subprocess.run(ros_command(['ros2',*args]),env=replay_env(),check=True,
                          capture_output=True,text=True,**kwargs)


def monitor_geometry(name):
    text=subprocess.check_output(['xrandr','--listmonitors'],text=True)
    for line in text.splitlines():
        if line.split() and line.split()[-1]==name:
            match=re.search(r'(\d+)/\d+x(\d+)/\d+([+-]\d+)([+-]\d+)',line)
            if match:return tuple(map(int,match.groups()))
    raise RuntimeError(f'Monitor {name!r} not found')


def viewer_window(pid):
    """Read only our replay viewer's X11 window; do not rearrange user windows."""
    deadline=time.monotonic()+5
    while time.monotonic()<deadline:
        ids=re.findall(r'0x[0-9a-f]+',subprocess.check_output(['xprop','-root','_NET_CLIENT_LIST'],text=True))
        for window in ids:
            prop=subprocess.run(['xprop','-id',window,'_NET_WM_PID'],text=True,capture_output=True).stdout
            owner=re.search(r'= (\d+)',prop)
            if owner and int(owner[1])==pid:return int(window,16)
        time.sleep(.1)
    raise RuntimeError('Replay RViz window not found; refusing to capture another application')


@contextmanager
def replay_context(out):
    if list((LIVE/'jobs').glob('*.json')) or list((LIVE/'jobs').glob('*.running')):
        raise RuntimeError('A simulator job is active; replay must wait until all experiments finish')
    subprocess.run([sys.executable,str(ROOT/'tools/session.py'),'stop-sim'],cwd=ROOT,check=True)
    existing=run_ros('node','list','--no-daemon','--spin-time','.5',timeout=10).stdout.strip()
    if existing:raise RuntimeError('Replay ROS domain is already in use: '+existing)
    config=yaml.safe_load((ROOT/'final/rviz/stereo.rviz').read_text())
    config['Visualization Manager']['Displays']=[d for d in config['Visualization Manager']['Displays']
        if d.get('Name') not in ('Cameras (head / wrist mosaic)','Head camera (live)')]
    config['Visualization Manager']['Views']['Current'].update({
        'Distance':1.12,'Pitch':.70,'Focal Point':{'X':.50,'Y':.0,'Z':.90}})
    config['Window Geometry']['Height']=1380
    config_path=out/'replay.rviz';config_path.write_text(yaml.safe_dump(config,sort_keys=False))
    with (out/'replay_rviz.log').open('w') as log:
        viewer=subprocess.Popen(ros_command(['rviz2','-d',str(config_path),'--ros-args',
                                '-r','__node:=astra_video_replay','-p','use_sim_time:=true']),
                                env=replay_env(),stdout=log,stderr=subprocess.STDOUT)
        try:
            deadline=time.monotonic()+30
            while True:
                if viewer.poll() is not None:raise RuntimeError('Replay RViz exited; see replay_rviz.log')
                try:
                    ready=run_ros('param','get','/astra_video_replay','use_sim_time',timeout=3)
                    if ready.stdout.strip().endswith('True'):break
                except (subprocess.CalledProcessError,subprocess.TimeoutExpired):pass
                if time.monotonic()>deadline:raise RuntimeError('Replay RViz did not become ready')
            yield viewer_window(viewer.pid)
        finally:stop_process(viewer)


def render_seed(folder, geometry, rate=2., fps=15, duration=None, window_id=None):
    result=json.loads((folder/'result.json').read_text())
    output=folder/'video.mp4'
    previous=json.loads((folder/'render.json').read_text()) if (folder/'render.json').exists() else {}
    if output.exists() and previous and not previous.get('partial'):
        print(f"SEED {result['seed']}: video exists; skipped",flush=True);return
    width,height,x,y=geometry
    raw=folder/'replay_raw.mkv'
    recorder=player=clock=None
    start=time.time()
    try:
        with (folder/'clock.log').open('w') as clocklog, (folder/'video_capture.log').open('w') as reclog, (folder/'replay.log').open('w') as playlog:
            clock=subprocess.Popen(ros_command(['/usr/bin/python3',str(ROOT/'tools/rviz_clock_trace.py'),str(folder/'clock.jsonl')]),
                                   env=replay_env(),stdout=clocklog,stderr=subprocess.STDOUT)
            command=['ffmpeg','-hide_banner','-nostdin','-thread_queue_size','8','-f','x11grab',
                     '-framerate',str(round(fps*rate)),'-video_size',f'{width}x{height}',
                     '-draw_mouse','0','-i',f'{os.environ.get("DISPLAY",":1")}.0+{x},{y}',
                     '-an','-c:v','h264_nvenc','-preset','p1','-tune','ll','-rc','constqp','-qp','23',
                     '-rc-lookahead','0','-bf','0','-surfaces','2','-pix_fmt','bgr0','-y',str(raw)]
            # DISPLAY may already include the screen suffix.
            display=os.environ.get('DISPLAY',':1')
            if '.' not in display:display+='.0'
            command[command.index('-i')+1]=f'{display}+{x},{y}'
            if window_id is not None:
                i=command.index('-video_size');del command[i:i+2]
                command[command.index('-i')+1]=display
                command[command.index('-i'):command.index('-i')]=['-window_id',str(window_id)]
            recorder=subprocess.Popen(command,cwd=ROOT,stdout=subprocess.DEVNULL,stderr=reclog)
            time.sleep(.8)
            if recorder.poll() is not None:raise RuntimeError('Video capture failed; see video_capture.log')
            args=['ros2','bag','play',str(folder/'bag'),'--clock','60','--rate',str(rate),
                  '--delay','1','--disable-keyboard-controls','--read-ahead-queue-size','300']
            if duration is not None:args+=['--playback-duration',str(duration)]
            player=subprocess.Popen(ros_command(args),env=replay_env(),stdout=playlog,stderr=subprocess.STDOUT)
            rc=player.wait()
            if rc:raise RuntimeError(f'ROS playback failed ({rc}); see replay.log')
            time.sleep(1.5)
    finally:
        stop_process(player);stop_process(recorder);stop_process(clock)
    frames=[json.loads(line) for line in (folder/'clock.jsonl').read_text().splitlines()]
    # Use samples with a progressing clock, excluding a paused terminal clock.
    progressing=[b for a,b in zip(frames,frames[1:]) if b['clock']>a['clock']+.001]
    if not progressing:raise RuntimeError('No progressing replay clock was recorded')
    anchor=statistics.median(r['wall']-r['clock']/rate for r in progressing)
    match=re.search(r'start: ([\d.]+),',(folder/'video_capture.log').read_text())
    if not match:raise RuntimeError('Missing capture start timestamp')
    capture_start=float(match.group(1))
    trim=max(0.,anchor+result['job_start']/rate-capture_start)
    length=result['wall_s']
    if duration is not None:length=min(length,duration)
    command=['ffmpeg','-hide_banner','-loglevel','warning','-nostdin','-threads','1',
             '-ss',str(trim),'-i',str(raw),'-filter_threads','1',
             '-vf',f'setpts={rate}*(PTS-STARTPTS),scale=960:540:flags=lanczos:force_original_aspect_ratio=decrease,pad=960:540:(ow-iw)/2:(oh-ih)/2,fps={fps},tpad=stop_mode=clone:stop_duration=5',
             '-t',str(length+5),'-an','-c:v','h264_nvenc','-preset','p4','-rc','constqp','-qp','22',
             '-pix_fmt','yuv420p','-movflags','+faststart','-y',str(output)]
    subprocess.run(command,check=True)
    atomic_json(folder/'render.json',{'started':start,'finished':time.time(),'rate':rate,'fps':fps,
                                    'trim_raw_s':trim,'job_wall_s':result['wall_s'],'video':str(output),
                                    'clock_samples':len(progressing),'partial':duration is not None,'window_id':window_id})
    print(f"SEED {result['seed']}: video ready, original wall {result['wall_s']:.1f}s",flush=True)


def peg_card(i, r, fps, duration, font, limit=None):
    """One tile: the run as recorded, then (at 120 s of the run's clock, or the end if sooner) a card with the pegs seated within 120 s."""
    pegs=r['pegs'];seed=r['seed'];off=r.get('clock_offset_s',0.0)
    limit=limit or pegs.get('limit_s',300.0)
    t=min(r['wall_s'],off+limit)
    n=pegs.get('within_limit',pegs['within_120']);goal=pegs.get('socket_goal') or 3
    mins=f"{limit/60:g} minute{'s' if limit!=60 else ''}"
    colour='0x39dc83' if n>=goal else '0xffbd59' if n>=1 else '0xff7777'
    times=[f"{k.replace('_',' ')} {v:.0f}s" for k,v in sorted(pegs['times'].items(),key=lambda kv:kv[1])]
    line1=('pegs at '+', '.join(times)) if times else 'no peg seated'
    line2=f"sockets {pegs.get('sockets')}/{goal} at {pegs.get('socket_wall') or 0:.0f}s"
    clock=f"drawtext=fontfile={font}:text='%{{eif\\:max(0\\,t-{off:.2f})\\:d}} s':fontsize=30:fontcolor=white:x=w-tw-12:y=10:enable='lt(t,{t})'"
    return (f'[{i}:v]fps={fps},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={duration},'
            f'drawbox=x=0:y=0:w=220:h=48:color=black@0.7:t=fill,'
            f"drawtext=fontfile={font}:text='SEED {seed}':fontsize=32:fontcolor=white:x=12:y=7,"
            f'drawbox=x=iw-130:y=0:w=130:h=48:color=black@0.7:t=fill:enable=\'lt(t,{t})\','+clock+','
            f'drawbox=x=0:y=0:w=iw:h=ih:color=0x111923:t=fill:enable=\'gte(t,{t})\','
            f"drawtext=fontfile={font}:text='SEED {seed}':fontsize=46:fontcolor=white:x=(w-tw)/2:y=70:enable='gte(t,{t})',"
            f"drawtext=fontfile={font}:text='{n} / {goal}':fontsize=120:fontcolor={colour}:x=(w-tw)/2:y=150:enable='gte(t,{t})',"
            f"drawtext=fontfile={font}:text='pegs in {mins}':fontsize=40:fontcolor=white:x=(w-tw)/2:y=300:enable='gte(t,{t})',"
            f"drawtext=fontfile={font}:text='{line1}':fontsize=28:fontcolor=white:x=(w-tw)/2:y=380:enable='gte(t,{t})',"
            f"drawtext=fontfile={font}:text='{line2}':fontsize=28:fontcolor=0xbbbbbb:x=(w-tw)/2:y=430:enable='gte(t,{t})'[s{i}]")


def grid(out, fps=15):
    folders=sorted(p.parent for p in out.glob('seed_*/result.json'))
    if len(folders)!=12:raise RuntimeError('The grid requires exactly twelve completed recordings')
    results=[json.loads((p/'result.json').read_text()) for p in folders]
    duration=max(min(r['wall_s'],r.get('clock_offset_s',0.0)+r['pegs'].get('limit_s',300.0)) if r.get('pegs') else r['wall_s'] for r in results)+6
    font='/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf'
    command=['ffmpeg','-hide_banner','-loglevel','warning','-nostdin']
    for folder in folders:
        info=json.loads((folder/'render.json').read_text())
        if info.get('partial'):raise RuntimeError(f'Partial video cannot enter the grid: {folder}')
        command+=['-threads','1','-i',str(folder/'video.mp4')]
    filters=[]
    for i,r in enumerate(results):
        if r.get('pegs'):                                              # sockets + pegs: the count that matters is pegs seated within 120 s of the run's clock
            filters.append(peg_card(i,r,fps,duration,font));continue
        t=r['wall_s'];count=r['gt']['count'];seed=r['seed']
        first_three=r.get('milestones',{}).get('first_three_s')
        first_three_text=(f'First 3 in {first_three:.1f} seconds' if first_three is not None else
                          'First 3 - not reached' if r.get('milestones',{}).get('state')=='verified' else '')
        text=f'SEED {seed}'
        status_text='ERROR - partial result' if r.get('state')=='failed' else ''
        colour='0x39dc83' if count==5 else '0xffbd59'
        filters.append(f'[{i}:v]fps={fps},setpts=PTS-STARTPTS,tpad=stop_mode=clone:stop_duration={duration},'
                       f'drawbox=x=0:y=0:w=220:h=48:color=black@0.7:t=fill,'
                       f'drawtext=fontfile={font}:text=\'{text}\':fontsize=32:fontcolor=white:x=12:y=7,'
                       f'drawbox=x=0:y=0:w=iw:h=ih:color=0x111923:t=fill:enable=\'gte(t,{t})\','
                       f'drawtext=fontfile={font}:text=\'{text}\':fontsize=50:fontcolor=white:x=(w-tw)/2:y=105:enable=\'gte(t,{t})\','
                       f'drawtext=fontfile={font}:text=\'{count} / 5\':fontsize=110:fontcolor={colour}:x=(w-tw)/2:y=210:enable=\'gte(t,{t})\','
                       f'drawtext=fontfile={font}:text=\'{t:.1f} seconds\':fontsize=48:fontcolor=white:x=(w-tw)/2:y=365:enable=\'gte(t,{t})\','
                       f'drawtext=fontfile={font}:text=\'{first_three_text}\':fontsize=32:fontcolor=white:x=(w-tw)/2:y=435:enable=\'gte(t,{t})\','
                       f'drawtext=fontfile={font}:text=\'{status_text}\':fontsize=24:fontcolor=0xff7777:x=(w-tw)/2:y=495:enable=\'gte(t,{t})\'[s{i}]')
    layout='|'.join(f'{i%4*960}_{i//4*540}' for i in range(12))
    filters.append(''.join(f'[s{i}]' for i in range(12))+f'xstack=inputs=12:layout={layout}[v]')
    filter_file=out/'grid.ffmpeg';filter_file.write_text(';\n'.join(filters))
    command+=['-filter_complex_threads','1','-filter_complex_script',str(filter_file),'-map','[v]',
              '-t',str(duration),'-an','-c:v','h264_nvenc','-preset','p4','-rc','constqp','-qp','23',
              '-pix_fmt','yuv420p','-movflags','+faststart','-y',str(out/'grid_4x3.mp4')]
    subprocess.run(command,check=True)


def main():
    def stop_requested(signum,frame):
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM,stop_requested)
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('out',type=Path)
    ap.add_argument('--seeds',nargs='+',type=int)
    ap.add_argument('--monitor',default='DP-2')
    ap.add_argument('--rate',type=float,default=2.)
    ap.add_argument('--fps',type=int,default=15)
    ap.add_argument('--duration',type=float,help='Short validation preview; not accepted in full grid')
    ap.add_argument('--grid-only',action='store_true')
    args=ap.parse_args();out=args.out.resolve()
    if args.grid_only:grid(out,args.fps);return
    folders=sorted(p.parent for p in out.glob('seed_*/result.json'))
    geometry=monitor_geometry(args.monitor)
    with replay_context(out) as window_id:
        for folder in folders:
            seed=json.loads((folder/'result.json').read_text())['seed']
            if args.seeds is None or seed in args.seeds:
                render_seed(folder,geometry,args.rate,args.fps,args.duration,window_id)
        if args.seeds is None and args.duration is None:grid(out,args.fps)


if __name__=='__main__':main()
