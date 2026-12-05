"""Serial, unlimited-duration mask ablations with RViz video and fresh simulator."""
import argparse
import json
import os
import shutil
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'runs/live'
BACKENDS=['color','sam3','efficientvit_amg','hsv_sam3_boxes','hsv_efficientvit']


def session(action):
    subprocess.run([sys.executable,str(ROOT/'tools/session.py'),action],cwd=ROOT,check=True)


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seeds',default='8,21,42')
    ap.add_argument('--backends',default=','.join(BACKENDS))
    ap.add_argument('--root',type=Path,default=ROOT/'runs/mask_comparison')
    ap.add_argument('--window',default='0x6400106')
    ap.add_argument('--force',action='store_true',help='Archive completed selected trials and rerun them')
    args=ap.parse_args();args.root.mkdir(parents=True,exist_ok=True)
    base=args.root/'baseline_routes.json'
    if not base.exists():shutil.copy2(ROOT/'final/canned/place_routes.json',base)
    for seed in map(int,args.seeds.split(',')):
        for backend in args.backends.split(','):
            folder=args.root/'trials'/f'{backend}_seed{seed}'
            if args.force and (folder/'result.json').exists():
                archive=args.root/'repeats';archive.mkdir(exist_ok=True)
                shutil.move(str(folder),str(archive/(folder.name+'_'+time.strftime('%H%M%S'))))
            folder.mkdir(parents=True,exist_ok=True)
            if (folder/'result.json').exists():
                print('skip completed',folder.name,flush=True);continue
            # No benchmark record may inherit a previous trial's learned route.
            shutil.copy2(base,folder/'place_routes.json')
            # Do not interrupt an independently submitted manual job.
            while list((OUT/'jobs').glob('*.running')) or list((OUT/'jobs').glob('*.json')):
                time.sleep(1)
            session('stop-sim');session('start-sim')
            deadline=time.monotonic()+180
            while not (OUT/'ready.json').exists():
                if time.monotonic()>deadline:raise RuntimeError('Simulator startup failed; see runs/live/sim.log')
                time.sleep(1)
            video=folder/'rviz.mp4'
            with open(folder/'recording.log','w') as vf:
                recorder=subprocess.Popen(['ffmpeg','-hide_banner','-loglevel','warning','-y',
                    '-f','x11grab','-framerate','10','-draw_mouse','0','-window_id',args.window,'-i',':1',
                    '-vf',f"scale=1536:-2,drawtext=text='{backend} | seed {seed} | FS + fa_multiview + FP':fontcolor=white:fontsize=21:box=1:boxcolor=black@0.7:x=10:y=h-36",
                    '-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p',
                    '-movflags','+frag_keyframe+empty_moov',str(video)],stdout=vf,stderr=vf)
                try:
                    time.sleep(.5)
                    if recorder.poll() is not None:raise RuntimeError('RViz recording failed')
                    (args.root/'progress.json').write_text(json.dumps({'backend':backend,'seed':seed,'phase':'running','folder':str(folder)}))
                    with open(folder/'job.log','w') as log:
                        proc=subprocess.Popen([sys.executable,str(ROOT/'final/dev_job.py'),str(ROOT/'final/mask_trial.py'),
                            '--bench','--timeout','0','--out',str(OUT),'--arg',f'seed={seed}',
                            '--arg',f'backend={backend}','--arg',f'trial={folder}'],stdout=log,stderr=subprocess.STDOUT,cwd=ROOT)
                        # Intentionally no mission wall-clock deadline.
                        proc.wait()
                    if not (folder/'result.json').exists():
                        raise RuntimeError(f'Trial did not produce a result: {folder}/job.log')
                finally:
                    recorder.send_signal(signal.SIGINT)
                    try:recorder.wait(timeout=20)
                    except subprocess.TimeoutExpired:recorder.kill();recorder.wait()
            for file in ('segmentation.log','stereo.log','foundationpose.log','fp_refinements.jsonl','live.json'):
                if (OUT/file).exists():shutil.copy2(OUT/file,folder/file)
            result=json.loads((folder/'result.json').read_text())
            print(backend,seed,'seated',result['seated'],'wall',round(result['wall_s'],1),'error',bool(result['error']),flush=True)
    (args.root/'progress.json').write_text(json.dumps({'phase':'complete'}))


if __name__=='__main__':main()
