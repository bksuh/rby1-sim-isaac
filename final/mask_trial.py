"""Controlled mask-only assembly trial; truth exported solely for evaluation."""
import importlib.util
import json
import os
import time
from pathlib import Path
import numpy as np


def run(bench, job):
    import importlib
    importlib.invalidate_caches()
    import sam_client
    sam_client.close()
    importlib.reload(sam_client)
    folder=Path(job['trial']);folder.mkdir(parents=True,exist_ok=True)
    t=time.perf_counter()
    sam_client.configure_backend(job['backend'],folder/'mask_calls.jsonl')
    load_seconds=time.perf_counter()-t
    sam_client.close()
    os.environ['RT758_POSE_AUDIT']=str(folder/'poses.jsonl')
    module=Path(__file__).with_name('socketflow.py')
    spec=importlib.util.spec_from_file_location('mask_trial_policy',module)
    policy=importlib.util.module_from_spec(spec);spec.loader.exec_module(policy)
    t=time.perf_counter()
    error=None
    try:
        report=policy.run(bench,{**job,'routes':str(folder/'place_routes.json')})
    except Exception:
        import traceback
        error=traceback.format_exc();report=error
    finally:
        os.environ.pop('RT758_POSE_AUDIT',None)
        sam_client.close()
    import rviz_live
    truth={k:np.array(v) for k,v in rviz_live.truth().items()}
    import skills
    seat=skills.SOCKET_DEPTH+skills.PLATE
    pairs=[]
    for name,S in truth.items():
        if not name.endswith('_socket'):
            continue
        sh=name[:-7];P=truth[sh+'_peg'];rel=np.linalg.inv(S)@P
        xy=float(np.linalg.norm(rel[:2,3]));dz=float(abs(rel[2,3]-seat));axis=float(rel[2,2])
        yaw=float(np.degrees(np.arctan2(rel[1,0],rel[0,0])))
        period=90 if sh=='square' else 360
        yaw_error=0. if sh=='round' else abs((yaw+period/2)%period-period/2)
        in_bin=bool(S[0,3]>.6 and S[2,2]>.95)
        pairs.append(dict(shape=sh,in_bin=in_bin,seated=bool(in_bin and xy<.006 and dz<.003 and axis<-.99 and yaw_error<5),
            lateral_mm=xy*1000,depth_error_mm=dz*1000,axis_dot=axis,yaw_error_deg=yaw_error))
    result={'backend':job['backend'],'seed':int(job['seed']),'wall_s':time.perf_counter()-t,
        'backend_load_s':load_seconds,'error':error,'pairs':pairs,'seated':sum(p['seated'] for p in pairs),
        'sockets_in_bin':sum(p['in_bin'] for p in pairs),'depth_backend':'fs',
        'classifier':'fa_multiview+exact_elimination','pose_backend':'fp','mission_timeout':None}
    (folder/'report.txt').write_text(report)
    (folder/'result.json').write_text(json.dumps(result,indent=2))
    (folder/'final_truth.json').write_text(json.dumps({k:v.tolist() for k,v in truth.items()}))
    rviz_live.snapshot(bench,note=f"{job['backend']} seed {job['seed']} finished: {result['seated']} seated")
    return json.dumps(result,indent=2)+'\n'+report
