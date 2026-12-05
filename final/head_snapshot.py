"""Record the idle scene's head stereo and all GT without moving/resetting it.

Diagnostic only: physical joints are used to project GT onto the saved image,
never to produce a policy estimate or a robot command.
"""
import importlib
import json
from pathlib import Path

import numpy as np


def run(bench, job):
    import axis_audit
    import rviz_live
    importlib.reload(axis_audit)
    folder=Path(job['_out'])/'diagnostics'/('head_'+job['_job_id'])
    folder.mkdir(parents=True,exist_ok=True)
    live=json.loads(Path(rviz_live.PATH).read_text())
    estimates={name.split(':')[0]:T for name,T in live.get('est',{}).items()}
    def physical_joints():
        return dict(zip(bench.names,map(float,type(bench.arm).get_joint_positions(bench.arm)[0])))
    out=[]
    audit=axis_audit.AxisAudit(folder/'axis_audit.jsonl',out,job.get('seed'),job['_job_id'],rviz_live.truth,physical_joints)
    try:
        # Refresh the cameras at the existing physical state; no physics steps.
        for _ in range(4):
            bench.world.render()
        cameras=[bench.cameras[key] for key in ('head','head_r')]
        metadata=[c.get_current_frame() for c in cameras]
        left,right=[np.array((m['rgb'] if 'rgb' in m else c.get_rgba())[:,:,:3],np.uint8,copy=True)
                    for c,m in zip(cameras,metadata)]
        K=np.array(cameras[0].get_intrinsics_matrix(),float,copy=True)
        capture=audit.capture('head','foreground','idle_snapshot',metadata[0].get('rendering_time'),
                              float(bench.world.current_time),metadata[0].get('rendering_frame'))
        capture['context']['gt_time_policy']='idle_scene_without_physics_steps'
        capture['context']['estimated_camera_available']=False
        # This standalone inspection has no active calibrated perception pose.
        audit.frame(capture,left,right,K,None,estimates,gaze=live.get('head_gaze'))
    finally:
        audit.close()
    result={'folder':str(folder),'frames':str(folder/'perception_frames'/'frames.jsonl'),
            'robot_commands':0,'physics_steps':0,'scene_reset':False,'messages':out}
    if out:
        raise RuntimeError(str(result))
    return json.dumps(result,indent=2)
