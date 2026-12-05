"""Replay saved head RGB through the live worker; GT is used only afterwards."""
import importlib
import json
from pathlib import Path
import time

import cv2
import numpy as np


def run(bench, job):
    import sam_client,head_observer,fp_bridge,axis_audit,stereo_pose
    from rig import STEREO
    sam_client.close()
    for module in (sam_client,stereo_pose,head_observer,fp_bridge):importlib.reload(module)
    folder=Path(job['trial'])
    index=int(job.get('capture_id',21))
    row=next(r for r in map(json.loads,(folder/'perception_frames/frames.jsonl').read_text().splitlines()) if r['capture_id']==index)
    def rgb(path):return cv2.cvtColor(cv2.imread(path),cv2.COLOR_BGR2RGB)
    sam_client.instances(np.zeros((8,8,3),np.uint8),prompts=(),backend='sam3')
    t=time.monotonic()
    try:
        detections=head_observer.infer({'left':rgb(row['head_images'][0]),'right':rgb(row['head_images'][1]),
            'K':np.asarray(row['K']),'T_camera':np.asarray(row['T_camera_estimated']),
            'baseline':STEREO['head'],'camera':'head','socket_axis':'cnn','reference_estimates':row['estimates']})
    finally:
        sam_client.close()
    result={'capture_id':index,'seconds':time.monotonic()-t,'robot_commands':0,
            'detections':detections,'audit':axis_audit.records(detections,row['gt_parts'])}
    path=folder/f'sam3_fp_replay_{index}.json'
    path.write_text(json.dumps(axis_audit._jsonable(result),indent=2))
    return json.dumps({'path':str(path),'seconds':result['seconds'],
        'objects':[{'gt':r['gt_part'],'predicted':r['predicted_part'],'mm':r['gt_centre_mm'],
                    'axis_deg':r['stages']['fp_final']['angle_deg'],'fp':r['fp']['status']} for r in result['audit']]},indent=2)
