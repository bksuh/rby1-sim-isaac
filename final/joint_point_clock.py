"""Shortest scalar trapezoid on an existing single straight joint segment.

Every moving joint shares s(t), preserving the geometric path. This applies
only to socket point-to-point segments with no intermediate IK waypoints.
Velocity/acceleration limits include the real motor caps; no physics changes.
"""
import numpy as np
import motion_profile as profile

def sample(q, goals, names, dt, vmax, amax):
    names=sorted(set(names))
    goal=dict(q)
    for values in goals:goal.update({n:values.get(n,q[n]) for n in names if n in values})
    start=np.array([q[n] for n in names],float)
    end=np.array([goal[n] for n in names],float)
    delta=end-start;moving=abs(delta)>1e-10
    if not moving.any():return [dict(zip(names,end))]
    vv,aa=profile.limits(names,vmax,amax)
    speed=float(np.min(vv[moving]/abs(delta[moving])))
    accel=float(np.min(aa[moving]/abs(delta[moving])))
    peak=min(speed,np.sqrt(accel))
    ramp=peak/accel
    cruise=max(0.,(1.-peak*ramp)/peak)
    duration=2*ramp+cruise
    count=max(2,int(np.ceil(duration/dt)))
    # Stretch by less than one controller tick so all samples land on dt.
    t=np.arange(1,count+1)*duration/count
    s=np.where(t<ramp,.5*accel*t*t,
       np.where(t<ramp+cruise,.5*peak*ramp+peak*(t-ramp),1.-.5*accel*(duration-t)**2))
    values=start+np.clip(s,0.,1.)[:,None]*delta
    values[-1]=end
    scale=profile.sampled_scale(np.vstack((start,values)),names,dt,vmax,amax)
    if not np.isfinite(scale) or scale>1.001:
        return None
    return [dict(zip(names,row)) for row in values]
