"""Offline route observability and review artifacts; no simulation or actuation."""
import json
import sys
from pathlib import Path
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'tools'))
import plan_calibration_route as p


def capture_schedule(path):
    """Bounded supplemental RGB proposals, preserving all ArUco anchors."""
    _, frames, times = p.route(path, check=False)
    seen = [[] for _ in p.TARGETS]
    threshold = np.cos(np.deg2rad(15))
    def gain(obs, commit=False):
        count = 0
        for i in np.flatnonzero(obs['visible']):
            direction = obs['direction'][i]
            if not seen[i] or max(v @ direction for v in seen[i]) <= threshold:
                count += 1
                if commit:
                    seen[i].append(direction)
        return count
    for q in path:
        for obs in p.observations(q):
            gain(obs, True)
    base = sum(map(len, seen))
    pool = [(i, obs) for i in range(3, len(frames), 4)
            for obs in p.observations(frames[i], ('left', 'right'))]
    selected = []
    for _ in range(4):
        best = max(range(len(pool)), key=lambda j: gain(pool[j][1]))
        index, obs = pool.pop(best)
        extra = gain(obs, True)
        if not extra:
            break
        selected.append(dict(time_s=times[index], sample_index=index,
                             camera=obs['cam'], additional_grid_views=extra))
    return dict(reference='60 Hz planned movement clock, excludes capture/settle/fit wall time',
        aruco_anchor_batches=len(path), anchor_images=len(path)*len(p.CAMS), extra_cnn_frames=selected,
        novel_grid_views_anchors=base, novel_grid_views_with_extra=sum(map(len, seen)),
        policy='Anchors first, extras second. Runtime must discard stale, blurred and low-visibility frames. Proposals only.')


def information(states):
    blocks=[];valid=[]
    for q in states:
        for o in p.observations(q):
            if len(o['markers'])<2:continue
            xyz=np.vstack([p.kin.corners(i) for i in o['markers']])
            K=p.INTR[o['cam']]
            base=p.kin.project(K,o['T'],xyz)
            J=[]
            for joint in p.kin.ROTARY:
                other={**q,joint:q[joint]+1e-5}
                uv=p.kin.project(K,p.kin.camera_pose(o['cam'],other),xyz)
                J.append(((uv-base)/1e-5).ravel())
            blocks.append(np.array(J).T)
            valid.append({'cam':o['cam'],'markers':o['markers']})
    J=np.vstack(blocks)
    scale=np.linalg.norm(J,axis=0);normalized=J/np.maximum(scale,1e-10)
    sv=np.linalg.svd(normalized,compute_uv=False)
    return {'normalized_singular_values':sv.tolist(),'rank_at_relative_1e_4':int((sv>sv[0]*1e-4).sum()),
            'smallest_singular':float(sv[-1]),'corners':len(J)//2,'valid_marker_frames':len(valid),
            'interpretation':'Ideal marker geometry, normalized finite-difference joint Jacobian; not measured calibration accuracy.'}


def main():
    root=p.OUT;report=json.loads((root/'report.json').read_text());path=report['candidate']['waypoints']
    home=path[0];offsets=json.loads((ROOT/'final/astra_mv/calib_offsets.json').read_text())
    old=[home]
    for i in range(4):
        q=dict(home)
        for side in ('left','right'):q.update({n:home[n]+v for n,v in offsets[side][i].items()})
        old.append(q)
    old.append(home)
    report['information_baseline']=information(old[:-1])
    report['information_candidate']=information(path[:-1])
    observations=[]
    for i,q in enumerate(path):
        row={'waypoint':i,'cameras':{}}
        for o in p.observations(q):
            row['cameras'][o['cam']]={'xyz_m':o['T'][:3,3].round(5).tolist(),
                'markers':o['markers'],'full_crop_grid_targets':int(o['visible'].sum())}
        observations.append(row)
    report['waypoint_observations']=observations
    report['candidate_anchors']=p.diversity(path)
    schedule=capture_schedule(path)
    report['capture_schedule_summary']={k:v for k,v in schedule.items() if k!='extra_cnn_frames'}
    (root/'capture_schedule.json').write_text(json.dumps(schedule,indent=2))
    _,frames,_=p.route(path,check=False)
    names=list(home)
    joints=np.array([[q[n] for n in names] for q in [home]+frames])
    report['max_sampled_joint_velocity_rad_s']=float(np.max(np.abs(np.diff(joints,axis=0)))*60)
    # Check actual recorded part displacement during previous calibration only.
    displacement=[]
    for folder in ('color_seed8','sam3_seed8','efficientvit_amg_seed8'):
        data=[json.loads(line) for line in (ROOT/'runs/mask_comparison/trials'/folder/'poses.jsonl').read_text().splitlines()]
        data=[d for d in data if d.get('note','').startswith('calibration:')]
        a,b=data[0]['parts'],data[-1]['parts']
        displacement.append(max(np.linalg.norm(np.array(a[k])[:3,3]-np.array(b[k])[:3,3])*1000 for k in a))
    report['previous_calibration_logged_displacement_mm']=displacement
    (root/'report.json').write_text(json.dumps(report,indent=2))
    print('information old/new',report['information_baseline'],report['information_candidate'])
    print('waypoint primary marker counts',[[len(o['cameras'][c]['markers']) for c in ('head','left','right')] for o in observations])


if __name__=='__main__':main()
