"""Output-only signed mating-axis diagnostics. Never supplies a pose to control."""
from collections import deque
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import threading
import time

import numpy as np
from scipy.optimize import linear_sum_assignment


def centre(T, role):
    T = np.asarray(T, float)
    return T[:3, 3] + T[:3, 2] * (.0195 if role == 'socket' else .0255)


def comparison(axis, truth_axis):
    if axis is None:
        return {'z_world':None, 'angle_deg':None, 'dot':None, 'opposite':None}
    z = np.asarray(axis, float)
    valid = z.shape == (3,) and np.isfinite(z).all() and np.linalg.norm(z) > 1e-8
    if not valid:
        return {'z_world':None, 'angle_deg':None, 'dot':None, 'opposite':None}
    z = z / np.linalg.norm(z)
    result = {'z_world':z.tolist(), 'angle_deg':None, 'dot':None, 'opposite':None}
    if truth_axis is not None:
        gt = np.asarray(truth_axis, float)
        dot = float(np.clip(z @ (gt / np.linalg.norm(gt)), -1., 1.))
        result.update(dot=dot, angle_deg=float(np.degrees(np.arccos(dot))), opposite=dot < 0)
    return result


def records(detections, truth):
    """Match physical centres, never predicted names; reject ambiguous matches."""
    matches = {}
    for role in ('socket','peg'):
        ids = [i for i,d in enumerate(detections) if d['kind'] == role and 'axis_trace' in d['quality']]
        names = [n for n in truth if n.endswith('_'+role)]
        if not ids or not names:
            continue
        costs = np.array([[np.linalg.norm(centre(detections[i]['quality']['axis_trace']['depth_pose'],role)-centre(truth[n],role))
                           for n in names] for i in ids])
        bounded = np.column_stack((np.where(costs <= .06,costs,1e3),np.full((len(ids),len(ids)),.060001)))
        for r,c in zip(*linear_sum_assignment(bounded)):
            if c >= len(names):
                continue
            alternatives = np.r_[np.delete(costs[r],c),np.delete(costs[:,c],r)]
            if len(alternatives) and alternatives.min()-costs[r,c] < .01:
                continue
            matches[ids[r]] = (names[c],float(costs[r,c]*1000))
    rows = []
    for i,d in enumerate(detections):
        trace = d['quality'].get('axis_trace')
        if trace is None:
            continue
        name,mm = matches.get(i,(None,None))
        gt = None if name is None else np.asarray(truth[name],float)
        gz = None if gt is None else gt[:3,2]
        raw = trace.get('cnn_raw') or {}
        fp = trace['fp']
        candidate = fp.get('candidate')
        stages = {
            'cnn_raw':comparison(raw.get('axis_world'),gz),
            'cnn_input':comparison(trace['cnn_input_z'],gz),
            'depth':comparison(np.asarray(trace['depth_pose'])[:3,2],gz),
            'fp_candidate':comparison(None if candidate is None else np.asarray(candidate)[:3,2],gz),
            'fp_final':comparison(np.asarray(trace['final_pose'])[:3,2],gz),
        }
        chain = ('cnn_raw','cnn_input','depth','fp_final')
        transitions = []
        for a,b in zip(chain,chain[1:]):
            za,zb = stages[a]['z_world'],stages[b]['z_world']
            transitions.append({'from':a,'to':b, **comparison(zb,za),
                'introduced_gt_opposite':stages[a]['opposite'] is False and stages[b]['opposite'] is True})
        rows.append({'kind':d['kind'], 'detection_index':trace['detection_index'],
            'predicted_part':trace['predicted_part'], 'track_id':trace.get('track_id'),
            'gt_part':name, 'gt_match':'matched' if name else 'unmatched_or_ambiguous',
            'gt_centre_mm':mm, 'gt_pose':gt, 'gt_z':gz,
            'cnn_source':trace['cnn_source'], 'cnn_evidence':raw,
            'depth_rule':trace['depth_rule'], 'depth_pose':trace['depth_pose'],
            'fp':fp, 'final_pose':trace['final_pose'], 'stages':stages, 'transitions':transitions})
    return rows


def _jsonable(value):
    if isinstance(value, dict):
        return {k:_jsonable(v) for k,v in value.items()}
    if isinstance(value, (list,tuple,np.ndarray)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.generic):
        return _jsonable(value.item())
    if isinstance(value,float) and not np.isfinite(value):
        return None
    return value


class AxisAudit:
    def __init__(self, path, out, seed, job_id, read_truth, read_physical_joints=None):
        self.path = Path(path)
        self.out,self.seed,self.job_id,self.read_truth = out,seed,job_id,read_truth
        self.history = deque(maxlen=128)
        self.serial = 0
        self.read_physical_joints=read_physical_joints
        self.writer=ThreadPoolExecutor(1,thread_name_prefix='head-recording')
        self.image_slots=threading.BoundedSemaphore(2)

    def close(self):
        self.writer.shutdown(wait=True)

    def _snapshot(self):
        try:
            return self.read_truth(),None if self.read_physical_joints is None else self.read_physical_joints()
        except Exception as exc:
            self.out.append(f'GT SNAPSHOT error (diagnostics only): {exc!r}')
            return {},None

    def frame(self, capture, left, right, K, T_camera, estimates=None, held=(), placed=(), gaze=None):
        """Save full GT independently of detections, plus existing head RGB only.

        File output is not returned to inference/control. PNG encoding is bounded
        background work; an overloaded writer skips images, never waits on arms.
        """
        try:
            context=capture['context'];cam=context['camera'];h,w=left.shape[:2]
            folder=self.path.parent/'perception_frames';folder.mkdir(parents=True,exist_ok=True)
            stem=f"{context['capture_id']:05d}_{cam}"
            gt_camera=None
            if capture.get('truth_joints'):
                import kin
                gt_camera=kin.camera_pose(cam,capture['truth_joints'])
            projections={}
            projection_camera=np.asarray(T_camera if gt_camera is None else gt_camera,float)
            for name,value in capture['truth'].items():
                T=np.asarray(value,float);role=name.rsplit('_',1)[1]
                p=projection_camera[:3,:3].T@(centre(T,role)-projection_camera[:3,3])
                uv=(np.asarray(K)@p)[:2]/p[2] if p[2]>0 else None
                projections[name]={'centre_uv':uv,'in_frame':bool(uv is not None and 0<=uv[0]<w and 0<=uv[1]<h),
                                   'camera_depth_m':float(p[2])}
            images=[]
            if cam=='head' and self.image_slots.acquire(blocking=False):
                images=[str(folder/(stem+'_left.png')),str(folder/(stem+'_right.png'))]
                def save():
                    try:
                        import cv2
                        for path,rgb in zip(images,(left,right)):
                            ok,data=cv2.imencode('.png',cv2.cvtColor(rgb,cv2.COLOR_RGB2BGR),[cv2.IMWRITE_PNG_COMPRESSION,1])
                            if not ok:raise RuntimeError('PNG encoding failed')
                            path=Path(path);temp=path.with_suffix('.tmp');temp.write_bytes(data.tobytes());temp.replace(path)
                    except Exception as exc:
                        with (folder/'image_errors.jsonl').open('a') as f:f.write(json.dumps({'capture_id':context['capture_id'],'error':repr(exc)})+'\n')
                    finally:self.image_slots.release()
                try:
                    self.writer.submit(save)
                except Exception:
                    self.image_slots.release()
                    raise
            record={'job_id':self.job_id,'seed':self.seed,**context,'width':w,'height':h,'K':K,
                'T_camera_estimated':T_camera,'T_camera_gt':gt_camera,'gt_joints':capture.get('truth_joints'),
                'gt_parts':capture['truth'],'estimates':estimates or {},'held':sorted(held),'placed':sorted(placed),
                'gaze':gaze,'gt_projection':projections,
                'projection_camera_source':'physical_joint_fk' if gt_camera is not None else 'estimated_camera',
                'projection_note':'image bounds only; does not measure occlusion',
                'head_images':images,'image_status':'queued' if images else 'writer_busy' if cam=='head' else 'head_only'}
            with (folder/'frames.jsonl').open('a') as f:f.write(json.dumps(_jsonable(record),allow_nan=False)+'\n')
        except Exception as exc:
            self.out.append(f'FRAME AUDIT error (diagnostics only): {exc!r}')

    def updates(self, updates):
        """Compare committed old/new estimates with current GT, only after commit."""
        if not updates:
            return
        try:
            truth=self.read_truth()
            with self.path.with_name('axis_updates.jsonl').open('a') as f:
                for u in updates:
                    role=u['name'].rsplit('_',1)[1]
                    candidates=sorted((float(np.linalg.norm(centre(T,role)-centre(u['T'],role))),n)
                                      for n,T in truth.items() if n.endswith('_'+role))
                    if not candidates:
                        continue
                    dist,name=candidates[0]
                    valid=dist<=.06 and (len(candidates)==1 or candidates[1][0]-dist>=.01)
                    gt=np.asarray(truth[name],float) if valid else None
                    def error(T):
                        return {**comparison(np.asarray(T)[:3,2],None if gt is None else gt[:3,2]),
                            'centre_mm':None if gt is None else float(np.linalg.norm(centre(T,role)-centre(gt,role))*1000)}
                    event={'job_id':self.job_id,'seed':self.seed,'wall':time.time(),'name':u['name'],
                        'gt_part':name if valid else None,'sources':u.get('sources',[u['camera']]),
                        'observation_time':u['time'],'before':error(u['before']),'after':error(u['T']),
                        'before_pose':u['before'],'after_pose':u['T'],'gt_pose':gt}
                    f.write(json.dumps(_jsonable(event),allow_nan=False)+'\n')
                f.flush()
        except Exception as exc:
            self.out.append(f'AXIS UPDATE AUDIT error (diagnostics only): {exc!r}')

    def sample(self, sim_time):
        """Simulator-thread snapshot paired with the existing render history."""
        if not self.history or self.history[-1][0] != sim_time:
            self.history.append((sim_time,*self._snapshot()))

    def capture(self, camera, source, reason, camera_time, sim_time, frame=None):
        self.serial += 1
        if source == 'foreground':
            # Foreground capture finishes a stationary render flush. Capture
            # now, before wrist retreat/inference can move any physical part.
            sampled=sim_time
            truth,joints=self._snapshot()
        elif self.history and camera_time is not None:
            sampled,truth,joints = min(self.history,key=lambda x:abs(x[0]-camera_time))
            if abs(sampled-camera_time) > .001:
                truth = {}  # never silently compare against today's moving part
                joints=None
        else:
            sampled,truth,joints = None,{},None
        return {'truth':truth, 'truth_joints':joints, 'context':{'capture_id':self.serial, 'source':source,
            'camera':camera, 'reason':reason, 'sensor_frame':frame,
            'capture_wall':time.time(), 'camera_sim_time':camera_time, 'gt_sim_time':sampled,
            'gt_time_policy':'stationary_capture' if source=='foreground' else 'render_timestamp_matched'}}

    def write(self, capture, detections):
        try:
            rows = records(detections,capture['truth'])
            self.path.parent.mkdir(parents=True,exist_ok=True)
            with self.path.open('a') as f:
                for row in rows:
                    event = {'schema':1,'job_id':self.job_id,'seed':self.seed,'logged_wall':time.time(),
                             **capture['context'],**row}
                    f.write(json.dumps(_jsonable(event),allow_nan=False)+'\n')
                f.flush()  # preserve completed frames on cancellation/process kill
            if capture['context']['source'] == 'foreground':
                for row in rows:
                    def label(key):
                        s=row['stages'][key]
                        return '?' if s['angle_deg'] is None else f"{s['angle_deg']:.1f}deg"+(' FLIP' if s['opposite'] else '')
                    self.out.append(f"AXIS GT [{capture['context']['camera']} #{capture['context']['capture_id']}] "
                        f"{row['predicted_part']} -> {row['gt_part'] or 'GT unmatched'}: "
                        f"CNN raw {label('cnn_raw')} / fused-input {label('cnn_input')} / depth {label('depth')} / "
                        f"FP candidate {label('fp_candidate')} / final {label('fp_final')}; "
                        f"FP={row['fp']['status']}; rule={row['depth_rule']['decision']}")
        except Exception as exc:
            self.out.append(f'AXIS AUDIT error (diagnostics only): {exc!r}')
