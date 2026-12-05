"""Bounded, nonblocking socket gaze using calibrated joints and estimated poses.

No simulator truth, rendering, stepping, inference or arm commands live here.
"""
from contextlib import contextmanager
import json
from pathlib import Path
import time

import numpy as np

HEAD = ('head_0','head_1')
# Inside the course URDF limits (-.523,.523), (-.35,1.57).
# Keep the existing scan pitch range and a margin for calibration residuals.
LOW = np.array([-.49,-.30])
HIGH = np.array([.49,1.30])


def socket_region(estimates, held, placed):
    names,points=[],[]
    for name,value in estimates.items():
        if not name.endswith('_socket') or name in held or name in placed:
            continue
        T=np.asarray(value,float)
        if T.shape!=(4,4) or not np.isfinite(T).all():
            continue
        p=T[:3,3]+T[:3,2]*.0195
        if .20<p[0]<.60 and abs(p[1])<.50 and .76<p[2]<.88:
            names.append(name);points.append(p)
    if not points:
        return [],None
    points=np.asarray(points)
    return names,(points.min(axis=0)+points.max(axis=0))/2


def bearing(camera, point):
    p=camera[:3,:3].T @ (point-camera[:3,3])
    return np.array([np.arctan2(p[0],p[2]),np.arctan2(p[1],np.hypot(p[0],p[2]))])


def solve_head(q, target, camera_pose, initial=None):
    """Small 2-DOF bounded solve, including the moving camera mount offset."""
    x=np.clip([q[n] for n in HEAD] if initial is None else initial,LOW,HIGH)
    for _ in range(5):
        def error(y):
            return bearing(camera_pose('head',{**q,**dict(zip(HEAD,y))}),target)
        e=error(x)
        if np.linalg.norm(e)<.002:
            break
        eps=.001
        J=np.column_stack([(error(x+np.eye(2)[j]*eps)-e)/eps for j in range(2)])
        step=-np.linalg.solve(J.T@J+np.eye(2)*1e-4,J.T@e)
        updated=np.clip(x+np.clip(step,-.35,.35),LOW,HIGH)
        if np.linalg.norm(updated-x)<1e-6:
            break
        x=updated
    e=bearing(camera_pose('head',{**q,**dict(zip(HEAD,x))}),target)
    return x,float(np.degrees(np.linalg.norm(e)))


class SocketGaze:
    def __init__(self, estimates, held, placed, camera_pose, period=.10, velocity=1.5, acceleration=5., log_path=None):
        self.estimates,self.held,self.placed=estimates,held,placed
        self.camera_pose=camera_pose
        self.log_path=None if log_path is None else Path(log_path)
        self.period,self.vmax,self.amax=period,velocity,acceleration
        self.enabled=True;self.suspended=0
        self.position=None;self.velocity=np.zeros(2);self.goal=None
        self.last_time=None;self.next_solve=0.
        self.status={'enabled':True,'source':'estimated table sockets','solves':0,'solve_ms':0.,'max_solve_ms':0.}

    def command(self, read_joints, sim_time):
        if not self.enabled or self.suspended:
            return {}
        now=float(sim_time)
        dt=0. if self.last_time is None else now-self.last_time
        reset=self.position is None or dt<0 or dt>.25
        q=None
        if reset:
            q=read_joints()
            self.position=np.array([q[n] for n in HEAD],float)
            self.velocity[:]=0.;self.goal=self.position.copy();self.next_solve=now
            dt=0.
        if now>=self.next_solve:
            started=time.perf_counter()
            names,target=socket_region(self.estimates,self.held,self.placed)
            self.status.update(targets=names,target=None if target is None else target.tolist(),tracking=bool(names))
            if target is not None:
                if q is None:q=read_joints()
                self.goal,error=solve_head(q,target,self.camera_pose,initial=self.goal)
                measured_error=float(np.degrees(np.linalg.norm(bearing(self.camera_pose('head',q),target))))
                self.status.update(aim_error_deg=error,measured_error_deg=measured_error,
                    limited=bool(error>3.),desired=dict(zip(HEAD,self.goal.tolist())))
            self.next_solve=now+self.period
            ms=(time.perf_counter()-started)*1000
            self.status['solves']+=1;self.status['solve_ms']+=ms
            self.status['max_solve_ms']=max(self.status['max_solve_ms'],ms)
            if self.log_path is not None:
                try:
                    with self.log_path.open('a') as f:
                        f.write(json.dumps({'wall':time.time(),'sim_time':now,**self.status,
                            'measured_joints':None if q is None else {n:q[n] for n in q if n.startswith(('head_','torso_'))}})+'\n')
                except OSError as exc:
                    self.status['log_error']=str(exc)
        if dt>0:
            delta=self.goal-self.position
            speed=np.minimum(self.vmax,np.maximum(0.,np.sqrt(2*self.amax*np.abs(delta))-self.amax*dt))
            desired=np.sign(delta)*speed
            self.velocity+=np.clip(desired-self.velocity,-self.amax*dt,self.amax*dt)
            self.position=np.clip(self.position+self.velocity*dt,LOW-.01,HIGH+.01)
        self.last_time=now
        result=dict(zip(HEAD,self.position.tolist()))
        self.status['command']=result
        return result

    @contextmanager
    def pause(self):
        self.suspended+=1
        try:
            yield
        finally:
            self.suspended-=1
            self.position=None  # resume smoothly from measured head joints

    def close(self):
        self.enabled=False
        self.status.update(enabled=False,tracking=False)
