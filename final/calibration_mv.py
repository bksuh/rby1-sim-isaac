"""ArUco multi-pose calibration with reusable CNN images, adapted to the course rig.

RGB, K and measured joints are captured together before parts move. No object GT
is read. The bench API already supplies physical joints, so fitted offsets are a
camera-model correction, never an extra offset on physical arm commands.
"""
import json
import time
from pathlib import Path
import cv2
import numpy as np
from scipy.optimize import least_squares
from scipy.spatial.transform import Rotation
import astra_config
import calib
import kin

CAMS = ('head', 'head_r', 'left', 'left_r', 'right', 'right_r')
import os
BOUND_DEG = float(os.environ.get('ASTRA_CALIB_BOUND_DEG', '1.0'))   # course encoder offsets: uniform +-1 deg
PX_SIGMA = 1.0
# (squat, lean) per sweep pose: torso_1=s, torso_2=-2s, torso_3=s+lean. Moving the torso is what
# separates torso_1/2/3 from head_1 (parallel pitch axes); 'off' keeps the upright-only sweep.
_TS = os.environ.get('ASTRA_CALIB_TORSO', '0,0;0,0.3;0.25,0.15;0.35,0')   # ordered so torso_2 (-2*squat) moves one way only
SWEEP_TORSO = [(0., 0.)]*4 if _TS == 'off' else [tuple(map(float, p.split(','))) for p in _TS.split(';')]
BIAS = {}
PENDING = []
REPORT = {}


def reset():
    BIAS.clear(); PENDING.clear(); REPORT.clear()


def camera_frames(cam, q, bias):
    T = np.eye(4); frames = []
    for name, typ, fixed, axis in kin.CHAINS[cam.removesuffix('_r')].steps:
        T = T @ fixed
        if typ == 'revolute':
            frames.append((name, T[:3, 3].copy(), T[:3, :3] @ axis))
            M = np.eye(4); M[:3, :3] = kin.rodrigues(axis, q.get(name, 0)-bias.get(name, 0))
            T = T @ M
        elif typ == 'prismatic':
            T[:3, 3] += T[:3, :3] @ (np.asarray(axis)*q.get(name, 0))
    return T @ kin.MOUNTS[cam], frames


def solve(samples):
    """Original fast analytic joint-bias fit, using THIS checkout's camera mounts."""
    samples = [s for s in samples if len(s['xyz']) >= 8]
    coverage = {c: sum(s['cam'] == c for s in samples) for c in CAMS}
    if any(coverage[c] < 2 for c in ('head', 'left', 'right')):
        raise ValueError(f'insufficient independent camera coverage: {coverage}')
    names = sorted({n for s in samples for n, _, _ in camera_frames(s['cam'], s['q'], {})[1]})
    ix = {n:i for i,n in enumerate(names)}
    def evaluate(x, prior=True):
        bias = dict(zip(names,x)); rr=[]; jj=[]
        for s in samples:
            T, frames = camera_frames(s['cam'], s['q'], bias)
            pc = (s['xyz']-T[:3,3]) @ T[:3,:3]; z=np.maximum(pc[:,2],.01)
            fx,fy=s['K'][0,0],s['K'][1,1]
            uv=pc[:,:2]/z[:,None]*[fx,fy]+s['K'][:2,2]
            rr.append((uv-s['uv']).ravel())
            du=np.column_stack((fx/z,np.zeros_like(z),-fx*pc[:,0]/z**2))
            dv=np.column_stack((np.zeros_like(z),fy/z,-fy*pc[:,1]/z**2))
            J=np.zeros((len(z),2,len(names)))
            for n,origin,axis in frames:
                dp=np.cross(axis,s['xyz']-origin) @ T[:3,:3]
                J[:,0,ix[n]]=(du*dp).sum(1); J[:,1,ix[n]]=(dv*dp).sum(1)
            jj.append(J.reshape(-1,len(names)))
        if prior:
            # Encoder offsets are uniform in +-BOUND_DEG (std BOUND/sqrt3); one prior residual
            # weighs like one corner coordinate with PX_SIGMA pixel noise.
            scale=PX_SIGMA/np.deg2rad(BOUND_DEG/np.sqrt(3))
            rr.append(x*scale);jj.append(np.eye(len(names))*scale)
        return np.concatenate(rr),np.vstack(jj)
    x0=np.zeros(len(names))
    result=least_squares(lambda x:evaluate(x)[0],x0,jac=lambda x:evaluate(x)[1],
        bounds=(-np.deg2rad(BOUND_DEG),np.deg2rad(BOUND_DEG)),loss='soft_l1',f_scale=1,max_nfev=80)
    before=np.linalg.norm(evaluate(x0,False)[0].reshape(-1,2),axis=1)
    after=np.linalg.norm(evaluate(result.x,False)[0].reshape(-1,2),axis=1)
    rep={'views':coverage,'corners':len(after),'before_px':float(before.mean()),
         'after_px':float(after.mean()),'p90_px':float(np.percentile(after,90))}
    if not result.success or rep['after_px']>2.5 or rep['after_px']>rep['before_px']+.05:
        raise ValueError(f'calibration quality gate failed: {rep}')
    return dict(zip(names,map(float,result.x))),rep


def observed_camera(cam, rgb, K, q):
    """Calibrated FK, refined by fixture PnP only when geometric gates pass."""
    nominal,_=camera_frames(cam,q,BIAS)
    found=calib.detect(rgb)
    if len(found)<2:
        return nominal,'calibrated_fk' if BIAS else 'fk'
    xyz=np.vstack([kin.corners(i) for i in found]).astype(np.float64)
    uv=np.vstack(list(found.values())).astype(np.float64)
    Ti=np.linalg.inv(nominal)
    ok,r,t=cv2.solvePnP(xyz,uv,K,None,cv2.Rodrigues(Ti[:3,:3])[0],Ti[:3,3].copy(),True,cv2.SOLVEPNP_ITERATIVE)
    if not ok:return nominal,'fk'
    r,t=cv2.solvePnPRefineLM(xyz,uv,K,None,r,t)
    Ti[:3,:3]=cv2.Rodrigues(r)[0];Ti[:3,3]=t.ravel();T=np.linalg.inv(Ti)
    pc=(xyz-T[:3,3])@T[:3,:3]
    error=np.sqrt(np.mean(np.sum((kin.project(K,T,xyz)-uv)**2,axis=1)))
    angle=Rotation.from_matrix(T[:3,:3]@nominal[:3,:3].T).magnitude()
    if not np.isfinite(error) or error>2.5 or np.any(pc[:,2]<=0) or angle>.2 or np.linalg.norm(T[:3,3]-nominal[:3,3])>.05:
        return nominal,'fk'
    return T,'pnp'


SETTLE_TICKS = int(os.environ.get('ASTRA_CALIB_SETTLE', '6'))      # trajectories end at rest; this only lets the PD drives settle
RENDERS = int(os.environ.get('ASTRA_CALIB_RENDERS', '5'))   # the sensor output lags rendering: 3 gave stale frames (25-35 px), 4 is marginal
_SAVER = None


def _save_view(path, **arrays):
    """Debug copy of a calibration view, written off the simulator thread (CNN reuse reads PENDING, not these files)."""
    global _SAVER
    if _SAVER is None:
        from concurrent.futures import ThreadPoolExecutor
        _SAVER = ThreadPoolExecutor(max_workers=1, thread_name_prefix='calib_save')
    _SAVER.submit(np.savez_compressed, path, **arrays)


def capture(kit, directory, index):
    bench=kit.bench
    bench.advance(SETTLE_TICKS)
    for _ in range(RENDERS):bench.world.render()
    # Raw encoder joints, the coordinates BIAS is defined in (kit.q_now may already be corrected).
    q=dict(zip(kit.names,[float(v) for v in bench.arm.get_joint_positions()[0]]));samples=[]
    for cam in CAMS:
        c=bench.cameras.get(cam)
        if c is None:continue
        rgb=np.array(c.get_rgba()[:,:,:3],dtype=np.uint8,copy=True);K=np.asarray(c.get_intrinsics_matrix(),float)
        found=calib.detect(rgb)
        xyz=np.vstack([kin.corners(i) for i in found]) if found else np.empty((0,3))
        uv=np.vstack(list(found.values())) if found else np.empty((0,2))
        record={'cam':cam,'q':q.copy(),'K':K,'rgb':rgb,'xyz':xyz,'uv':uv,'index':index}
        samples.append(record)
        _save_view(directory/f'view{index:02d}_{cam}.npz',rgb=rgb,K=K,
            joint_names=np.array(list(q)),joint_values=np.array(list(q.values())),marker_xyz=xyz,marker_uv=uv)
    return samples


def _reprojection(views, bias):
    errors=[];initial=[]
    for s in views:
        if len(s['xyz'])<8:continue
        T,_=camera_frames(s['cam'],s['q'],bias)
        T0,_=camera_frames(s['cam'],s['q'],{})
        errors.extend(np.linalg.norm(kin.project(s['K'],T,s['xyz'])-s['uv'],axis=1))
        initial.extend(np.linalg.norm(kin.project(s['K'],T0,s['xyz'])-s['uv'],axis=1))
    return errors,initial


def _fit_and_validate(samples):
    """Hold out the scan-posture views (index 0) to test the fit where the mission starts, then fit on all.
    Replaces the extra restored-posture capture: same posture, no extra robot time."""
    held=[s for s in samples if s['index']==0]
    try:
        bias_v,_=solve([s for s in samples if s['index']!=0]);how='held-out scan posture'
    except ValueError:
        bias_v=None;how='in-sample scan posture (too few views to hold one out)'
    bias,report=solve(samples)
    errors,initial=_reprojection(held,bias if bias_v is None else bias_v)
    return bias,report,errors,initial,how


def run(kit,q,seed):
    """Collision-checked dual-arm sweep; keep original arm commands in physical joints."""
    reset();t0=time.perf_counter();home=dict(q)
    directory=astra_config.OUT/'calibration'/f'seed{seed}_{time.strftime("%Y%m%d-%H%M%S")}'
    directory.mkdir(parents=True,exist_ok=True)
    offsets=json.loads((Path(__file__).parent/'astra_mv/calib_offsets.json').read_text())
    ticks0=kit.bench.ticks
    opened={**kit.opened('left'),**kit.opened('right')}
    samples=capture(kit,directory,0)
    torso_used=[]
    for i,(pan,tilt) in enumerate(((-.30,.25),(.30,.25),(0,.55),(-.30,.55))):
        kit.note=f'calibration: sweep {i+1}/4 + CNN RGB capture'
        squat,lean=SWEEP_TORSO[i%len(SWEEP_TORSO)]
        goal={'head_0':home['head_0']+pan,'head_1':home['head_1']-.36+tilt-lean}   # the head keeps its view of the table when the torso leans
        for side in ('left','right'):
            goal.update({j:home[j]+v for j,v in offsets[side][i].items()})
        torso={'torso_1':home['torso_1']+squat,'torso_2':home['torso_2']-2*squat,'torso_3':home['torso_3']+squat+lean}
        # The original angles are proposals; current robot collision checking decides.
        q,ok=kit.go(q,{**goal,**torso},opened)
        if not ok and (squat or lean):      # torso move blocked: the old upright pose still gives the CNN its view
            q,ok=kit.go(q,{**goal,'head_1':goal['head_1']+lean,**{k:home[k] for k in torso}},opened)
            squat=lean=0.
        if ok:
            samples.extend(capture(kit,directory,i+1));torso_used.append((squat,lean))
    # Too few wrist views with markers makes the solve refuse everything: spare arm poses, only then.
    spare={'left':iter(range(4,len(offsets['left']))),'right':iter(range(4,len(offsets['right'])))}
    for side in ('left','right'):
        while sum(s['cam']==side and len(s['xyz'])>=8 for s in samples)<2:
            j=next(spare[side],None)
            if j is None:break
            kit.note=f'calibration: extra {side} wrist view'
            goal={**{k:home[k] for k in ('torso_1','torso_2','torso_3','head_0','head_1')},
                  **{a:home[a]+v for a,v in offsets[side][j].items()}}
            q,ok=kit.go(q,goal,opened)
            if ok:samples.extend(capture(kit,directory,10+j))
    # The fit runs while the robot walks back to the scan posture.
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=1,thread_name_prefix='calib_fit') as pool:
        fit=pool.submit(_fit_and_validate,samples)
        kit.note='calibration: restore scan posture'
        q,ok=kit.go(q,home,opened)
        if not ok:raise RuntimeError('Calibration could not return to the scan posture')
        try:
            bias,report,errors,initial,how=kit.wait(fit.result)
            BIAS.update(bias);REPORT.update(report);REPORT['accepted']=True
        except ValueError as exc:
            errors=initial=[];how=None
            REPORT.update(accepted=False,error=str(exc));kit.out.append(f'CALIB FALLBACK: {exc}')
    if REPORT.get('accepted'):
        REPORT['validation']=how
        if errors:
            REPORT['validation_before_px']=float(np.mean(initial));REPORT['validation_after_px']=float(np.mean(errors))
            if not np.all(np.isfinite(errors)) or np.mean(errors)>2.5 or np.mean(errors)>np.mean(initial)+.1:
                BIAS.clear();REPORT['accepted']=False;REPORT['error']='held-out reprojection gate failed'
        else:
            BIAS.clear();REPORT['accepted']=False;REPORT['error']='no held-out fixture corners'
    PENDING.extend(samples)
    REPORT.update(seconds=time.perf_counter()-t0,robot_s=(kit.bench.ticks-ticks0)/120,sweep_torso=torso_used,rgb_frames=len(PENDING),bias=BIAS,source='ArUco RGB; no part GT',directory=str(directory))
    (directory/'report.json').write_text(json.dumps(REPORT,indent=2))
    kit.out.append('CALIB '+json.dumps(REPORT))
    # q was commanded before BIAS existed (encoder coordinates); kit works in corrected ones from now on.
    return {k:v-BIAS.get(k,0.) for k,v in q.items()}


def replay(out):
    """Reuse pre-manipulation RGB after the first measured-depth object association."""
    import mv_client
    before=mv_client.LATEST.get('views',0)
    items=[{'tid':tid,'role':d['role'],'centre':d['centre']} for tid,d in mv_client.LATEST.get('tracks',{}).items()]
    for s in PENDING:
        T,method=observed_camera(s['cam'],s['rgb'],s['K'],s['q'])
        mv_client.observe(s['rgb'],s['K'],T,items,s['cam'])
    out.append(f'CALIB CNN reused {len(PENDING)} RGB frames: novel views {before} -> {mv_client.LATEST.get("views",0)}')
    PENDING.clear()
