"""Offline-only calibration/CNN route search. Never starts Isaac or sends commands.

Scores known fixture visibility and angle diversity over a uniform pickup grid,
not seed-specific part GT. Uses current robot convex collision geometry plus
two conservative occupied volumes covering both entire part pickup regions.
"""
import itertools
import json
import sys
from pathlib import Path
import numpy as np
from scipy.spatial.transform import Rotation

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import astra_config
import collide
import hppfcl
import ik
import kin
import motion
import robot
from layout import PICKUP, TABLE

OUT=ROOT/'runs/calibration_route_study'
SOURCE=ROOT/'runs/live/calibration/seed8_20261204-154645'
CAMS=('head','head_r','left','left_r','right','right_r')
INTR={c:np.load(SOURCE/f'view00_{c}.npz')['K'] for c in CAMS}
TARGETS=np.array([[x,y,TABLE+.04] for _,(xa,xb,ya,yb) in PICKUP.items()
    for x in np.linspace(xa+.04,xb-.04,3) for y in np.linspace(ya+.04,yb-.04,3)])
BOXES=[]
for _,(xa,xb,ya,yb) in PICKUP.items():
    # 120 mm tall conservatively contains all initial resting orientations.
    BOXES.append((hppfcl.Box(xb-xa, yb-ya, .120),
        hppfcl.Transform3f(np.eye(3),np.array([(xa+xb)/2,(ya+yb)/2,TABLE+.06]))))
ROB_GEOM=[i for i,o in enumerate(collide.GEOM.geometryObjects)
    if o.name.startswith(('link_left_arm','link_right_arm','FT_sensor','ee_'))]
DISTREQ=hppfcl.DistanceRequest()


def clearance(q):
    if any(not lo-.0001 <= q.get(n,0) <= hi+.0001 for n,(lo,hi) in ik.LIMITS.items()):
        return -1.,'joint_limit'
    hit=collide.hits(q,first=True)
    if hit:return -1.,hit[0]
    value=10.
    for i in ROB_GEOM:
        o=collide.GEOM.geometryObjects[i];T=collide.GDATA.oMg[i]
        trans=hppfcl.Transform3f(T.rotation,T.translation)
        for box,bt in BOXES:
            d=hppfcl.distance(o.geometry,trans,box,bt,DISTREQ,hppfcl.DistanceResult())
            value=min(value,float(d))
    return value,None


def observations(q,cams=CAMS):
    links=kin.rig.forward(q);out=[]
    for cam in cams:
        T=links[kin.FRAMES[cam.removesuffix('_r')]]@kin.MOUNTS[cam]
        K=INTR[cam];w,h=kin.rig.RESOLUTION[cam]
        pc=(TARGETS-T[:3,3])@T[:3,:3]
        uv=pc[:,:2]/pc[:,2,None]*K[[0,1],[0,1]]+K[:2,2]
        half=K[0,0]*.065/np.maximum(pc[:,2],.01)
        visible=(pc[:,2]>.15)&(uv[:,0]>half+8)&(uv[:,0]<w-half-8)&(uv[:,1]>half+8)&(uv[:,1]<h-half-8)
        direction=T[:3,3]-TARGETS;direction/=np.linalg.norm(direction,axis=1)[:,None]
        marks=[]
        for mark in kin.rig.MARKS:
            p=kin.project(K,T,kin.corners(mark))
            if np.isfinite(p).all() and (p[:,0]>12).all() and (p[:,0]<w-12).all() and (p[:,1]>12).all() and (p[:,1]<h-12).all():
                # Ignore tiny marker candidates; at least 8 px along an edge.
                if min(np.linalg.norm(np.roll(p,-1,axis=0)-p,axis=1))>=8:marks.append(int(mark))
        out.append(dict(cam=cam,T=T,visible=visible,direction=direction,markers=marks))
    return out


def diversity(states):
    seen=[[] for _ in TARGETS];mark_views={c:0 for c in CAMS}
    for q in states:
        for obs in observations(q):
            if len(obs['markers'])>=2:mark_views[obs['cam']]+=1
            for i in np.flatnonzero(obs['visible']):
                d=obs['direction'][i]
                if not seen[i] or max(v@d for v in seen[i])<=np.cos(np.deg2rad(15)):
                    seen[i].append(d)
    counts=[len(s) for s in seen]
    return dict(novel_total=sum(counts),novel_min=min(counts),novel_mean=float(np.mean(counts)),
                per_grid=counts,marker_views=mark_views)


def samples(a,b,head=True):
    # Match the existing controller's single-segment time law, adding the head
    # explicitly for the proposed path (the current trajectory omits it).
    keys=ik.ARM['left']+ik.ARM['right']+motion.TORSO+(['head_0','head_1'] if head else [])
    duration=max(.3,max(abs(b[k]-a[k]) for k in keys)*1.5/2.)
    n=int(np.ceil(duration*60))
    out=[]
    for u in np.arange(1,n+1)/n:
        s=3*u*u-2*u*u*u
        out.append({**a,**{k:float(a[k]+s*(b[k]-a[k])) for k in keys}})
    return out


def route(path,check=True,head=True):
    frames=[];ticks=[];time=0.;min_d=10.;bad=None
    for a,b in zip(path,path[1:]):
        smp=samples(a,b,head)
        for q in smp:
            if check:
                d,h=clearance(q);min_d=min(min_d,d)
                if h or d<.025:bad=h or 'pickup clearance <25mm';break
            time+=1/60;ticks.append(time);frames.append(q)
        if bad:break
    return dict(duration_s=time,min_pickup_clearance_m=min_d,bad=bad),frames,ticks


def look_at(eye,target,reference):
    z=np.asarray(target)-eye;z/=np.linalg.norm(z)
    x=np.cross(z,[0.,0.,1.]);x/=np.linalg.norm(x)
    # Pick the optical roll closest to the original wrist-camera orientation.
    if x@reference[:3,0]<0:x=-x
    T=np.eye(4);T[:3,:3]=np.column_stack((x,np.cross(z,x),z));T[:3,3]=eye
    return T


def main():
    OUT.mkdir(parents=True,exist_ok=True)
    home=dict(robot.SCAN)
    for side in ('left','right'):
        fa,fb=robot.FINGERS[side];home[fa]=-.05;home[fb]=.05
    offsets=json.loads((ROOT/'final/astra_mv/calib_offsets.json').read_text())
    old=[home]
    for i in range(4):
        q=dict(home)
        for side in ('left','right'):q.update({n:home[n]+v for n,v in offsets[side][i].items()})
        old.append(q)
    old.append(home)
    baseline,bf,bt=route(old,head=False)
    raw,braw,brt=route(old,check=False,head=False)
    budget=raw['duration_s']
    base_stops=diversity(old);base_stream=diversity([home]+braw[::4]+[home])
    print('baseline',baseline,'full duration',budget,'novel stops/stream',base_stops['novel_total'],base_stream['novel_total'],flush=True)
    pool=[]
    rng=np.random.default_rng(20261204)
    # Original candidates, scaled offsets, and additional camera-position goals.
    for scale in (.65,.85,1.,1.15):
        for i in range(6):
            q=dict(home)
            for side in ('left','right'):q.update({n:home[n]+scale*v for n,v in offsets[side][i].items()})
            pool.append(q)
    arms={}
    for side,sy in (('left',1),('right',-1)):
        candidates=[];ref=kin.camera_pose(side,home)
        for x,y,z in itertools.product((-.02,.10,.20),(.36,.48,.58),(1.04,1.14,1.24)):
            eye=np.array([x,sy*y,z]);target=np.array([.43,sy*.205,.815])
            T=look_at(eye,target,ref)@np.linalg.inv(kin.MOUNTS[side])
            sol=ik.solve(side,T,home,iters=160)
            if sol is None:continue
            q={**home,**sol};clear,hit=clearance(q)
            if not hit and clear>=.025 and len(observations(q,(side,))[0]['markers'])>=2:
                candidates.append(sol)
        arms[side]=candidates
        print(side,'IK camera candidates',len(candidates),flush=True)
    for l,r in itertools.product(arms['left'],arms['right']):pool.append({**home,**l,**r})
    good=[]
    for q in pool:
        d,h=clearance(q)
        if h or d<.025:continue
        o=observations(q)
        if any(len(next(v for v in o if v['cam']==c)['markers'])<2 for c in ('left','right')):continue
        metric=diversity([home,q])
        cost=sum(max(abs(q[n]-home[n]) for n in ik.ARM[s]) for s in ('left','right'))
        good.append((metric['novel_total']-2*cost,q))
    good=sorted(good,key=lambda a:-a[0])[:26]
    print('valid pool',len(good),flush=True)
    best=None
    # Greedy angular coverage per time with bounded random restarts.
    for attempt in range(55):
        path=[home];unused=list(range(len(good)))
        for stage in range(4):
            choices=[]
            for i in unused:
                q=dict(good[i][1])
                # Small torso excitation changes the formerly fixed pitch chain.
                sq=(0.,.06,.12,.06)[stage] if attempt%2 else 0.
                q.update(torso_1=sq,torso_2=-2*sq,torso_3=sq)
                trial=path+[q,home]
                rr,ff,_=route(trial,check=False)
                if rr['duration_s']>budget:continue
                dd=diversity([home]+ff[::6]+[home])
                score=dd['novel_total']+3*dd['novel_min']-.4*rr['duration_s']
                choices.append((score,i,q))
            if not choices:break
            choices.sort(key=lambda x:-x[0])
            choice=choices[0 if attempt==0 else int(rng.integers(min(3,len(choices))))]
            path.append(choice[2]);unused.remove(choice[1])
        if len(path)<5:continue
        path.append(home)
        rr,ff,tt=route(path,check=False)
        dd=diversity([home]+ff[::4]+[home])
        score=dd['novel_total']+3*dd['novel_min']
        if best and score<=best[0]:continue
        checked,ff,tt=route(path)
        if checked['bad']:continue
        best=(score,path,checked,ff,tt,dd)
        print('candidate',attempt,'duration',round(checked['duration_s'],3),'views',dd['novel_total'],'min',dd['novel_min'],'clearance',round(checked['min_pickup_clearance_m']*1000),flush=True)
    report={'baseline':baseline,'baseline_full_duration_s':budget,'baseline_stops':base_stops,'baseline_stream':base_stream,
        'camera_candidates':{s:len(v) for s,v in arms.items()},'valid_pool':len(good),
        'constraints':{'pickup_keepout_height_m':.120,'minimum_clearance_m':.025,'novel_view_angle_deg':15,
        'sampling_hz':15,'full_frame_capture_resolution':'unchanged','joint_speed_rad_s':2},
        'limitations':['Geometric FOV/angle counts only: no renderer occlusion, CNN confidence or image blur tested.',
        'Only current collision proxy pairs plus full pickup-zone clearance checked; discrete 60 Hz, not continuous collision certification.',
        'Wall-clock time and zero part motion require a later explicitly requested simulator validation. Simulation stays stopped.']}
    if best:
        _,path,rr,ff,tt,dd=best
        report['candidate']={**rr,**dd,'waypoints':path}
        (OUT/'candidate_path.json').write_text(json.dumps({'status':'offline_candidate_not_executed','waypoints':path,'sample_hz':60,'capture_hz':15,'duration_s':rr['duration_s']},indent=2))
        np.savez_compressed(OUT/'route_samples.npz',times=tt,joint_names=np.array(list(home)),
            q=np.array([[q[n] for n in home] for q in ff]),
            camera_xyz=np.array([[kin.camera_pose(c,q)[:3,3] for c in ('head','left','right')] for q in ff]),
            baseline_camera_xyz=np.array([[kin.camera_pose(c,q)[:3,3] for c in ('head','left','right')] for q in braw]),targets=TARGETS)
    (OUT/'report.json').write_text(json.dumps(report,indent=2))
    print('saved',OUT,flush=True)


if __name__=='__main__':main()
