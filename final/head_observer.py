"""Head and wrist RGB -> FoundationStereo -> StereoPose, with guarded commits.

Only the simulator thread captures cameras and commits EST. The worker receives
owned RGB arrays and calibrated matrices, never a bench or GT. Previous poses
are used only to check depth occlusion, never to initialise the estimators.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from collections import deque
from dataclasses import dataclass
import json
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


@dataclass(frozen=True)
class Config:
    interval: float = 1.0
    max_age: float = 5.0
    position: float = .005
    angle: float = 15.0
    agreement_position: float = .004
    agreement_angle: float = 8.0
    confirmations: int = 2
    association: float = .060
    relocation: float = .20
    ambiguity: float = .012
    # Evidence can span a full three-camera cycle; the newest pose must still
    # pass max_age at consumption. This does not extend result freshness.
    confirmation_age: float = 15.0
    # A peg's rest (pin up / down / on its side) is read by the wrist straight down; the head's slanted view
    # turned a pin-up d_flat onto its side (20 mm / 89 deg) and the pick closed on nothing: never from the head.
    peg_rest_angle: float = 45.0


LIVE_CONFIG = Config(interval=0., confirmations=1, position=0., angle=0.)


def centre(T, role):
    return T[:3, 3] + T[:3, 2] * (.0195 if role == 'socket' else .0255)


def distance(A, B, role):
    xyz = float(np.linalg.norm(centre(A, role)-centre(B, role)))
    angle = float(np.degrees(np.arccos(np.clip((np.trace(A[:3,:3].T @ B[:3,:3])-1)/2, -1, 1))))
    return xyz, angle


def grasp_pose_changed(planned, current):
    """Replan meaningful motion; do not chase sub-millimetre fit noise."""
    mm,deg=distance(np.asarray(planned),np.asarray(current),'socket')
    return mm>.003 or deg>5.


def supports_pose_change(previous, candidate, quality):
    """One clear result suffices; an occluded ambiguous fit cannot erase it."""
    trace=quality.get('axis_trace')
    if not trace:
        return True  # non-CNN producers retain the generic gate contract
    delta,angle=distance(previous,candidate,'socket')
    if delta<=.006 and angle<=10.:
        return True
    fp=trace.get('fp',{})
    if fp.get('status')=='accepted':
        return True
    raw=trace.get('cnn_raw') or {}
    axis=np.asarray(raw.get('axis_world',[0.,0.,0.]),float)
    norm=np.linalg.norm(axis)
    aligned=bool(norm>.5 and (axis/norm)@candidate[:3,2]>=np.cos(np.deg2rad(25.)))
    return (float(fp.get('shape_confidence',0.))>=.5 and quality['visibility']>=.85 and
            quality.get('fit_rms') is not None and quality['fit_rms']<=.002 and aligned)


def valid_pose(T):
    return (T.shape == (4,4) and np.isfinite(T).all() and
            np.allclose(T[3], [0,0,0,1]) and np.linalg.det(T[:3,:3]) > .99 and
            np.allclose(T[:3,:3].T @ T[:3,:3], np.eye(3), atol=1e-3))


class Gate:
    """Freshness, association, repeated-evidence and changed-state checks."""
    def __init__(self, config=Config()):
        self.config = config
        self.pending = {}
        self.ready = {}
        self.confirmed = {}
        self.last_frame = -1
        self.decisions = {}

    def invalidate(self, names):
        for name in names:
            self.pending.pop(name, None)
            self.ready.pop(name, None)
            self.confirmed.pop(name, None)

    def observe(self, packet, detections, estimates, protected, revisions, now):
        c = self.config
        if packet['frame'] <= self.last_frame:
            return
        self.last_frame = packet['frame']
        self.decisions={n:{'state':'not_associated'} for n in packet['estimates']}
        if now-packet['time'] > c.max_age:
            self.decisions={n:{'state':'stale','age_s':now-packet['time']} for n in packet['estimates']}
            self.pending.clear(); self.ready.clear(); self.confirmed.clear()
            return
        seen = set()
        before = packet['estimates']
        for role in ('socket','peg'):
            # Protected parts also take part in association: their detections
            # must not be accidentally assigned to a neighbouring free part.
            names = [n for n in before if n.endswith('_'+role)]
            ds = [d for d in detections if d['kind']==role and valid_pose(d['T']) and
                  .20 < centre(d['T'],role)[0] < .60 and .785 < centre(d['T'],role)[2] < .84]
            if not names or not ds:
                continue
            costs = np.array([[np.linalg.norm(centre(before[n],role)-centre(d['T'],role))
                               for d in ds] for n in names])
            pairs=[]
            # Clear appearance identifies a moved part before geometric
            # matching can give its new pose to the closest old neighbour.
            for i,name in enumerate(names):
                if role!='socket' or name in protected or name in packet['protected']:
                    continue
                candidates=[]
                for j,d in enumerate(ds):
                    trace=d['quality'].get('axis_trace',{});fp=trace.get('fp',{})
                    if (trace.get('predicted_part')==name and fp.get('status')=='accepted' and
                        fp.get('shape_confidence',0.)>=.85 and costs[i,j]<=c.relocation and
                        all(costs[k,j]>c.association for k,n in enumerate(names) if n in protected or n in packet['protected'])):
                        candidates.append(j)
                if len(candidates)==1:
                    pairs.append((i,candidates[0]))
            locked_i={i for i,j in pairs};locked_j={j for i,j in pairs}
            geometric=costs.copy()
            for i in locked_i:geometric[i,:]=1e3
            for j in locked_j:geometric[:,j]=1e3
            bounded = np.column_stack((np.where(geometric <= c.association,geometric,1e3),
                                       np.full((len(names),len(names)),c.association+1e-6)))
            for i,j in zip(*linear_sum_assignment(bounded)):
                if i in locked_i or j >= len(ds) or j in locked_j:continue
                alternatives = np.r_[[costs[i,k] for k in range(len(ds)) if k!=j and k not in locked_j],
                                     [costs[k,j] for k in range(len(names)) if k!=i and k not in locked_i]]
                if len(alternatives) and float(alternatives.min())-costs[i,j] < c.ambiguity:
                    continue
                pairs.append((i,j))
            # One moved part can be recovered beyond the local matching gate
            # when all other visible inventory members have unique matches.
            remaining_i=[i for i,n in enumerate(names) if i not in {a for a,b in pairs} and
                         n not in protected and n not in packet['protected']]
            remaining_j=[j for j in range(len(ds)) if j not in {b for a,b in pairs}]
            if len(remaining_i)==len(remaining_j)==1:
                i,j=remaining_i[0],remaining_j[0]
                if c.association < costs[i,j] <= c.relocation and all(costs[k,j]>c.association for k in range(len(names)) if k!=i):
                    pairs.append((i,j))
            for i,j in pairs:
                name = names[i]; d = ds[j]; T = d['T']; quality = d['quality']
                detail={'detection_index':d.get('quality',{}).get('axis_trace',{}).get('detection_index'),
                        'association_mm':float(costs[i,j]*1000),
                        'quality':{k:v for k,v in quality.items() if k!='axis_trace'}}
                self.decisions[name]=detail
                if (name in protected or name in packet['protected'] or name not in estimates or
                    revisions.get(name,0) != packet['revisions'].get(name,0) or
                    not np.allclose(before[name], estimates[name], atol=1e-8, rtol=0)):
                    detail['state']='protected' if name in protected or name in packet['protected'] else 'revision_or_estimate_changed'
                    continue
                if (quality['border'] or quality['visibility'] < .55 or quality['mask_score'] < .5 or
                    quality['points'] < 150 or
                    (quality['fit_rms'] is not None and quality['fit_rms'] > .004)):
                    detail['state']='quality_rejected'
                    continue
                occlusion=quality.get('reference_occlusion',{}).get(name,0.)
                if role=='socket' and occlusion>.15:
                    detail.update(state='occluded_reference',occluded_fraction=occlusion)
                    continue
                silhouette=quality.get('silhouette')
                if role=='socket' and silhouette is not None and silhouette['iou']<.85:
                    detail.update(state='incomplete_silhouette',silhouette_iou=silhouette['iou'])
                    continue
                # The geometry fitter assumes the table plane; bin and airborne
                # parts are explicitly outside this observer's authority.
                if not (.20 < centre(T,role)[0] < .60 and .785 < centre(T,role)[2] < .84):
                    detail['state']='outside_table'
                    continue
                if not quality.get('yaw_resolved',False):
                    equivalent = T @ np.diag([-1.,-1.,1.,1.])
                    if distance(estimates[name],equivalent,role)[1] < distance(estimates[name],T,role)[1]:
                        T = equivalent
                delta, angle = distance(estimates[name], T, role)
                if role=='peg' and angle >= c.peg_rest_angle:
                    detail.update(state='peg_rest_change_rejected',delta_mm=delta*1000,angle_deg=angle)
                    continue
                if role=='socket' and not supports_pose_change(estimates[name],T,quality):
                    detail.update(state='uncertain_pose_change',delta_mm=delta*1000,angle_deg=angle,
                                  shape_confidence=quality.get('axis_trace',{}).get('fp',{}).get('shape_confidence'))
                    continue
                previous = self.pending.get(name)
                count = 1
                if previous and 0 < packet['time']-previous['time'] <= c.confirmation_age:
                    dp, da = distance(previous['T'],T,role)
                    if dp <= c.agreement_position and da <= c.agreement_angle:
                        count = previous['count']+1
                value = {'T':T.copy(),'before':before[name].copy(),'time':packet['time'],
                         'count':count,'revision':revisions.get(name,0),'delta_mm':delta*1000,
                         'angle_deg':angle,'frame':packet['frame'],'camera':packet.get('camera','head')}
                self.pending[name] = value
                detail.update(state='confirmed' if count>=c.confirmations else 'waiting_confirmation',count=count,
                              delta_mm=delta*1000,angle_deg=angle)
                seen.add(name)
                if count >= c.confirmations:
                    self.confirmed[name] = value
                    if delta >= c.position or angle >= c.angle:
                        self.ready[name] = value
                    else:
                        self.ready.pop(name,None)
                else:
                    self.ready.pop(name,None)
                    self.confirmed.pop(name,None)
        # Missing, occluded, contradictory or rejected evidence breaks a streak.
        self.invalidate((set(self.pending)|set(self.confirmed))-seen)

    def commit(self, estimates, protected, revisions, now):
        updates = []
        for name, candidate in list(self.ready.items()):
            if (name not in protected and name in estimates and
                now-candidate['time'] <= self.config.max_age and
                revisions.get(name,0) == candidate['revision'] and
                np.allclose(estimates[name],candidate['before'],atol=1e-8,rtol=0)):
                estimates[name] = candidate['T'].copy()
                updates.append({'name':name, **candidate})
            self.invalidate([name])
            if updates and updates[-1]['name']==name:
                self.confirmed[name] = {**candidate,'before':estimates[name].copy()}
        return updates

    def is_confirmed(self, name, estimates, now):
        candidate = self.confirmed.get(name)
        return bool(candidate and name in estimates and now-candidate['time']<=self.config.max_age and
                    np.allclose(estimates[name],candidate['before'],atol=1e-8,rtol=0))


class MultiViewGate(Gate):
    """Keep visibility/evidence independent; fuse only agreeing fresh views."""
    def __init__(self, config=Config(), cameras=('head','left','right')):
        super().__init__(config)
        self.views = {cam:Gate(config) for cam in cameras}
        self.conflicts = []

    def invalidate(self, names):
        names = tuple(names)
        super().invalidate(names)
        for gate in self.views.values():
            gate.invalidate(names)

    def clear_view(self, cam):
        gate = self.views[cam]
        gate.invalidate(set(gate.pending)|set(gate.confirmed))

    def observe(self, packet, detections, estimates, protected, revisions, now):
        self.views[packet.get('camera','head')].observe(packet,detections,estimates,protected,revisions,now)
        self._merge(estimates,protected,revisions,now)

    def _merge(self, estimates, protected, revisions, now):
        self.pending.clear(); self.ready.clear(); self.confirmed.clear()
        self.conflicts = []
        by_name = {}
        for cam, gate in self.views.items():
            for name, value in list(gate.pending.items()):
                if (name not in estimates or name in protected or
                    now-value['time'] > self.config.confirmation_age or
                    revisions.get(name,0) != value['revision'] or
                    not np.allclose(estimates[name],value['before'],atol=1e-8,rtol=0)):
                    gate.invalidate([name])
                    continue
                by_name.setdefault(name,[]).append(value)
        for name, values in by_name.items():
            latest = max(values,key=lambda v:v['time'])
            self.pending[name] = latest
            if now-latest['time'] > self.config.max_age:
                continue
            role = name.rsplit('_',1)[1]
            support = []
            conflict = False
            for value in values:
                dp, da = distance(value['T'],latest['T'],role)
                if dp <= self.config.agreement_position and da <= self.config.agreement_angle:
                    support.append(value)
                elif now-value['time'] <= self.config.max_age:
                    conflict = True
            # A fresh disagreement must not be resolved by arrival order. Keep
            # the last EST and continue control; never wait for consensus.
            if conflict:
                self.conflicts.append(name)
                continue
            count = max(latest['count'],len(support))
            if count < self.config.confirmations:
                continue
            candidate = {**latest,'count':count,'sources':sorted(v['camera'] for v in support)}
            self.confirmed[name] = candidate
            if candidate['delta_mm'] >= self.config.position*1000 or candidate['angle_deg'] >= self.config.angle:
                self.ready[name] = candidate

    def commit(self, estimates, protected, revisions, now):
        self._merge(estimates,protected,revisions,now)
        return super().commit(estimates,protected,revisions,now)


def infer(frame):
    """Prior poses are used for occlusion checks, never by FS/SAM/CNN/FP."""
    import cv2
    import sam_client
    import stereo_client
    import mv_client
    import fp_bridge
    from stereo_pose import fit_instances
    left,right,K,T = (frame[k] for k in ('left','right','K','T_camera'))
    cam = frame.get('camera','head')
    small = cv2.resize(left,(640,480),interpolation=cv2.INTER_AREA) if left.shape[1]==1280 else left
    started=time.monotonic()
    instances = sam_client.parts(small,backend=frame.get('segmenter','sam3'))
    mask_done=time.monotonic()
    if not instances:
        return []  # A wrist looking away need not spend GPU time on depth.
    # FS weights are reused when foreground already uses FS; otherwise a
    # separate full-FS endpoint is started without changing foreground FFS.
    depth = stereo_client.depth(left,right,K,frame['baseline'],backend='fs',wait=30.,iters=frame.get('fs_iters',32))
    depth_done=time.monotonic()
    from observation_quality import socket_occlusion
    socket_pixels=np.zeros(depth.shape,bool)
    for instance in instances:
        if instance['kind']=='socket':
            socket_pixels|=cv2.resize(instance['mask'].astype(np.uint8),(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_NEAREST)>0
    occlusion={name:socket_occlusion(depth,K,T,np.asarray(pose),socket_pixels)
               for name,pose in frame.get('reference_estimates',{}).items() if name.endswith('_socket')}
    # predict_masks already validates each crop and returns None for missing
    # depth. Reuse that result instead of projecting every mask twice.
    rows = mv_client.predict_masks(left,depth,K,T,instances,cam=cam)
    pairs = [(instance,prediction) for instance,prediction in zip(instances,rows)
             if prediction is not None]
    if not pairs:
        return []
    usable,predictions = map(list,zip(*pairs))
    dets,quality = fit_instances(left,depth,K,T,usable,predictions,cam=cam,include_pegs=True,
                                socket_axis=frame.get('socket_axis','cnn'),refine=fp_bridge.refine)
    for q in quality:
        q['reference_occlusion']=occlusion
        q['pipeline']={'segmenter':frame.get('segmenter','sam3'),'mask_s':mask_done-started,
                       'depth_s':depth_done-mask_done,'total_s':time.monotonic()-started}
    return [{'kind':kind,'T':pose,'rest':rest,'probs':probs,'quality':qual}
            for (kind,pose,rest,probs),qual in zip(dets,quality)]


class HeadObserver:
    """Historical name retained for jobs; supplies all three stereo views.

    Each view owns its frame cursor, cadence, errors and evidence. One shared
    inference slot selects the next available view fairly and copies its latest
    RGB only when it can start. No FIFO of obsolete camera frames is created.
    read_joints, if supplied, must return RAW encoder readings: observed_camera
    removes calibration_mv.BIAS itself. kit.q_now() is already corrected.
    """
    def __init__(self, estimates, held, placed, out, log_path, config=Config(), worker=infer, read_joints=None,
                 cameras=('head','left','right'), axis_audit=None, socket_axis='cnn', head_fs_iters=32):
        self.estimates,self.held,self.placed,self.out = estimates,held,placed,out
        self.config,self.worker = config,worker
        self.read_joints = read_joints
        self.axis_audit = axis_audit
        self.socket_axis = socket_axis
        self.head_fs_iters = int(head_fs_iters)
        self.axis_capture = None
        self.cameras = tuple(dict.fromkeys(cameras))
        if not self.cameras or any(c not in ('head','left','right') for c in self.cameras):
            raise ValueError('recheck cameras must be a nonempty selection of head,left,right')
        self.gate = MultiViewGate(config,self.cameras)
        self.executor = ThreadPoolExecutor(1,thread_name_prefix='camera-recheck')
        self.future = None
        self.foreground_depth = 0
        self.packet = None
        self.revisions = {}
        self.active = set()
        self.applied = []  # notifications of estimates already committed by poll()
        self.next_capture = {cam:0. for cam in self.cameras}
        self.last_camera_frame = {cam:None for cam in self.cameras}
        self.cursor = 0
        self.serial = 0
        self.joint_history = deque(maxlen=128)
        self.last_detections = []
        self.log_path = log_path
        self.status = {'enabled':True,'mode':'async_latest','source':','.join(self.cameras)+' FS + SAM3 + CNN + FoundationPose',
                       'frames':0,'updates':0,'errors':0,'queued_frames':0,
                       'cameras':{cam:{'frames':0,'errors':0} for cam in self.cameras}}

    @contextmanager
    def foreground(self):
        """Yield GPU requests to an explicit scan, while consuming pending results.

        No drain/wait and no camera/render pause. The normal arm-moving portion
        stays continuously observed; only duplicate inference during a scan is
        deferred. The next supply takes the newest frame after this scope.
        """
        self.foreground_depth += 1
        self.status['foreground_scan'] = True
        try:
            yield
        finally:
            self.foreground_depth -= 1
            self.status['foreground_scan'] = bool(self.foreground_depth)

    def protected(self):
        return set(self.held) | set(self.placed) | self.active

    def touch(self, *names):
        self.active.update(names)
        for n in names:
            self.revisions[n] = self.revisions.get(n,0)+1
        self.gate.invalidate(names)

    def _log(self, event):
        with open(self.log_path,'a') as f:
            f.write(json.dumps(event,default=lambda x:np.asarray(x).tolist())+'\n')

    def poll(self):
        if self.future is None or not self.future.done():
            return
        future,self.future = self.future,None
        cam = self.packet['camera']
        state = self.status['cameras'][cam]
        self.status['inference_camera'] = None
        try:
            detections = future.result()
            if self.axis_audit is not None and self.axis_capture is not None:
                self.axis_audit.write(self.axis_capture,detections)
            self.last_detections = detections
            self.gate.observe(self.packet,detections,self.estimates,self.protected(),self.revisions,time.monotonic())
            self.status.update(frames=self.status['frames']+1, detections=len(detections),
                               pending=list(self.gate.pending),ready=list(self.gate.ready),
                               latency_s=time.monotonic()-self.packet['time'])
            self.status['conflicts'] = self.gate.conflicts
            self.status['last_result_wall']=time.time()
            self.status['pipeline']=next((d['quality']['pipeline'] for d in detections if 'pipeline' in d['quality']),{})
            state.update(frames=state['frames']+1,detections=len(detections),
                         latency_s=self.status['latency_s'],capture_time=self.packet['time'])
            state.pop('error',None)
            self._log({'event':'observation','wall':time.time(),'frame':self.packet['frame'],'camera':cam,
                       'capture_id':None if self.axis_capture is None else self.axis_capture['context']['capture_id'],
                       'decisions':self.gate.views[cam].decisions,'protected_at_capture':sorted(self.packet['protected']),
                       'held_now':sorted(self.held),'active_now':sorted(self.active),
                       'camera_pose':state.get('camera_pose'),'conflicts':self.gate.conflicts,
                       'detections':detections,'ready':list(self.gate.ready),'latency_s':self.status['latency_s']})
            self._commit_ready()  # consume valid ready results now, not after a long arm path
        except Exception as exc:
            self._error(cam,exc)

    def _error(self, cam, exc):
        self.gate.clear_view(cam)
        self.status['errors'] += 1
        self.status['error'] = str(exc)
        state = self.status['cameras'][cam]
        state.update(errors=state['errors']+1,error=str(exc))
        self.out.append(f'HEAD RECHECK {cam} error: {exc}')
        self._log({'event':'error','wall':time.time(),'camera':cam,'error':str(exc)})
        self.next_capture[cam] = time.monotonic()+5

    def on_frame(self, bench):
        """Called after existing renders on the simulator thread; no step/render here."""
        try:
            self._on_frame(bench)
        except Exception as exc:
            self.status['errors'] += 1
            self.status['error'] = str(exc)
            self.out.append(f'HEAD RECHECK capture error: {exc}')

    def _on_frame(self, bench):
        self.poll()
        now = time.monotonic()
        rendered = float(bench.world.current_time)
        if self.axis_audit is not None:
            self.axis_audit.sample(rendered)
        joints = (dict(self.read_joints()) if self.read_joints is not None else
                  dict(zip(bench.names,map(float,bench.arm.get_joint_positions()[0]))))
        if not self.joint_history or rendered != self.joint_history[-1][0]:
            self.joint_history.append((rendered,joints,now))
        self.status['capture_calls'] = self.status.get('capture_calls',0)+1
        if self.future is not None or self.foreground_depth:
            return
        for offset in range(len(self.cameras)):
            index = (self.cursor+offset)%len(self.cameras)
            cam = self.cameras[index]
            if now < self.next_capture[cam]:
                continue
            try:
                if self._capture(bench,cam,rendered,now):
                    self.cursor = (index+1)%len(self.cameras)
                    return
            except Exception as exc:
                self._error(cam,exc)  # A bad/missing wrist cannot stop the head.

    def _capture(self, bench, cam, rendered, now):
        import calibration_mv
        from rig import STEREO
        state = self.status['cameras'][cam]
        if cam not in bench.cameras or cam+'_r' not in bench.cameras:
            state['capture_skip'] = 'camera pair unavailable'
            return False
        cams = [bench.cameras[k] for k in (cam,cam+'_r')]
        metadata = [c.get_current_frame() for c in cams]
        frame = metadata[0].get('rendering_frame')
        times = [m.get('rendering_time') for m in metadata]
        state['camera_times'] = times
        state['world_time'] = rendered
        if (frame is None or frame==self.last_camera_frame[cam] or times[0] is None or
            times[1] is None or abs(times[0]-times[1]) > 1e-6):
            state['capture_skip'] = 'duplicate or unsynchronised stereo frame'
            return False
        # Isaac's sensor output lags rendering by two frames. Pair its recorded
        # RGB timestamp with the joint sample at THAT frame, never today's FK.
        sampled,joints,captured_wall = min(self.joint_history,key=lambda item:abs(item[0]-times[0]))
        if abs(sampled-float(times[0])) > 1/60+.001 or now-captured_wall > self.config.max_age:
            state['capture_skip'] = 'waiting for timestamp-matched joint history'
            return False
        left,right = (np.array((m['rgb'] if 'rgb' in m else c.get_rgba())[:,:,:3],dtype=np.uint8,copy=True)
                      for c,m in zip(cams,metadata))
        if left.shape != right.shape or left.size == 0:
            state['capture_skip'] = 'empty or mismatched stereo images'
            return False
        K = np.array(cams[0].get_intrinsics_matrix(),float,copy=True)
        T,source = calibration_mv.observed_camera(cam,left,K,joints)
        self.last_camera_frame[cam] = frame
        self.next_capture[cam] = now+self.config.interval
        self.serial += 1
        self.packet = {'frame':self.serial,'camera':cam,'time':captured_wall,'estimates':{n:T.copy() for n,T in self.estimates.items()},
                       'protected':self.protected(),'revisions':self.revisions.copy()}
        if self.axis_audit is not None:
            self.axis_capture = self.axis_audit.capture(cam,'background','async_recheck',float(times[0]),rendered,frame)
            self.axis_audit.frame(self.axis_capture,left,right,K,T,self.estimates,self.held,self.placed)
        self.future = self.executor.submit(self.worker,{'camera':cam,'left':left,'right':right,'K':K,'T_camera':T.copy(),
                                                        'baseline':STEREO[cam], 'socket_axis':self.socket_axis,
                                                        'fs_iters':self.head_fs_iters if cam=='head' else 32,
                                                        'reference_estimates':self.packet['estimates']})
        self.status['inference_camera'] = cam
        state['camera_pose'] = source
        state['camera_lag_s'] = rendered-float(times[0])
        state.pop('capture_skip',None)
        return True

    def _commit_ready(self):
        """Immediately apply validated neighbours; held/active parts stay protected."""
        updates = self.gate.commit(self.estimates,self.protected(),self.revisions,time.monotonic())
        if self.axis_audit is not None:
            self.axis_audit.updates(updates)
        for update in updates:
            self.out.append(f"HEAD RECHECK updated {update['name']}: {update['delta_mm']:.1f} mm / {update['angle_deg']:.1f} deg, {update['count']} observations from {','.join(update['sources'])}")
            self._log({'event':'update','wall':time.time(),**update})
        self.status['updates'] += len(updates)
        self.status['ready'] = list(self.gate.ready)
        self.status['confirmed'] = list(self.gate.confirmed)
        self.status['conflicts'] = self.gate.conflicts
        self.applied.extend(updates)
        return updates

    def checkpoint(self):
        """No waiting or second acceptance decision: return already applied updates."""
        self.active.clear()
        self.poll()
        self._commit_ready()
        updates,self.applied = self.applied,[]
        return updates

    def consume(self, names=()):
        """Supply/consume contract: a cache miss does not block or forbid a pick."""
        updates = self.checkpoint()
        self.status['consumer'] = {'names':list(names),'updated':[u['name'] for u in updates],
                                   'waiting':False,'inference_running':self.future is not None}
        return updates

    def close(self):
        # Drain before a later job reloads the clients or resets perception.
        self.executor.shutdown(wait=True,cancel_futures=True)
        self.poll()
