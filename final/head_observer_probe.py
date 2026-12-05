"""Read-only live camera integration check. Does not reset or command the robot."""
import importlib
importlib.invalidate_caches()
import json
import time
import numpy as np
import astra_config


def run(bench, job):
    importlib.invalidate_caches()
    import sam_client, stereo_client, mv_client, stereo_pose, head_observer, rviz_live, axis_audit
    sam_client.close()
    for module in (sam_client,stereo_client,mv_client,stereo_pose,head_observer,axis_audit):
        importlib.reload(module)
    live=json.loads((astra_config.OUT/'live.json').read_text())
    estimates={n.split(':')[0]:np.asarray(T,float) for n,T in live.get('est',{}).items()}
    held={n for n,label in live.get('labels',{}).items() if 'held prediction' in label}
    placed={n for n,T in estimates.items() if T[0,3]>.6}
    out=[];path=astra_config.OUT/f'head_probe_{time.strftime("%Y%m%d-%H%M%S")}.jsonl'
    cameras=tuple(c.strip() for c in job.get('recheck_cameras','head,left,right').split(',') if c.strip())
    def physical_joints():
        return dict(zip(bench.names,map(float,type(bench.arm).get_joint_positions(bench.arm)[0])))
    audit_path=astra_config.OUT/'diagnostics'/('observer_'+job['_job_id'])/'axis_audit.jsonl'
    audit_path.parent.mkdir(parents=True,exist_ok=True)
    audit=axis_audit.AxisAudit(audit_path,out,job.get('seed'),job['_job_id'],rviz_live.truth,physical_joints)
    watch=head_observer.HeadObserver(estimates,held,placed,out,path,cameras=cameras,axis_audit=audit,config=head_observer.LIVE_CONFIG)
    started=time.monotonic()
    injection=None
    consume_times=[]
    try:
        while time.monotonic()-started < float(job.get('seconds',25)):
            bench.advance(4)
            bench.world.render()
            watch.on_frame(bench)
            if float(job.get('inject_mm',0)) and injection is None and watch.last_detections:
                candidates=[d for d in watch.last_detections if d['kind']=='socket' and
                    not d['quality']['border'] and d['quality']['fit_rms']<.004 and
                    d['quality']['visibility']>.55 and .25<d['T'][0,3]<.55]
                if candidates:
                    baseline=candidates[0]['T'].copy()
                    estimates.clear();held.clear();placed.clear()
                    estimates['probe_socket']=baseline.copy()
                    estimates['probe_socket'][0,3]+=float(job['inject_mm'])/1000
                    watch.gate=head_observer.MultiViewGate(watch.config,watch.cameras)
                    injection={'name':'probe_socket','offset_mm':float(job['inject_mm']),
                               'reference':baseline.tolist(),'frame':watch.status['frames']}
            t_consume=time.monotonic()
            watch.consume()  # Only this probe's private estimates are changed; never waits.
            consume_times.append(time.monotonic()-t_consume)
            rviz_live.write(head_observer=dict(watch.status))
            if (all(v['frames']>=int(job.get('frames_per_camera',2)) for v in watch.status['cameras'].values())
                and (not float(job.get('inject_mm',0)) or watch.status['updates']>0)):
                break
            time.sleep(.01)
        watch.poll()
        result={**watch.status,'wall_s':time.monotonic()-started,'log':str(path),
                'module':head_observer.__file__,'monotonic':time.monotonic(),'next_capture':watch.next_capture,
                'robot_commands':0,'scene_reset':False,'estimate_scope':'probe-private','messages':out,
                'frames_log':str(audit_path.parent/'perception_frames'/'frames.jsonl')}
        result['consumer_max_ms']=max(consume_times,default=0)*1000
        if injection is not None:
            result['injection']={**injection,'remaining_mm':float(np.linalg.norm(
                estimates['probe_socket'][:3,3]-np.asarray(injection['reference'])[:3,3])*1000)}
    finally:
        watch.close()
        audit.close()
        sam_client.close()
    # close() drains any already-running inference; report that final state,
    # rather than mixing pre-close counters with mutable camera dictionaries.
    result.update(json.loads(json.dumps(watch.status)))
    result['wall_s']=time.monotonic()-started
    (astra_config.OUT/'head_observer_probe.json').write_text(json.dumps(result,indent=2))
    return json.dumps(result,indent=2)
