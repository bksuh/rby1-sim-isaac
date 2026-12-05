"""Static torso load estimate from nominal robot geometry, never part truth.

Reserve 5% of the URDF effort capacity for motion/model mismatch. Two socket
payloads are conservatively included at the tools even for a one-hand move.
This rejects an endpoint; it never changes gains, torque limits or speed caps.
"""
import numpy as np
import ik

FRACTION = .95
SOCKET_MASS = .23

def report(q):
    pin=ik._pin
    if pin is None:
        raise RuntimeError('Load evaluation belongs to the native motion process')
    model,data=ik._MODEL,ik._DATA
    v=pin.neutral(model)
    for n,i in ik._QI.items():v[i]=q.get(n,0.)
    gravity=pin.computeGeneralizedGravity(model,data,v).copy()
    # Positive motor effort balances downward gravity at each tool. The tool
    # origin is a conservative lever arm for these small blocks.
    for side in ('left','right'):
        J=pin.computeFrameJacobian(model,data,v,ik._FID[side],pin.ReferenceFrame.LOCAL_WORLD_ALIGNED)
        gravity += J[:3].T @ np.array([0.,0.,9.81*SOCKET_MASS])
    loads={}
    for n in ('torso_1','torso_2','torso_3'):
        i=model.joints[model.getJointId(n)].idx_v
        loads[n]={'Nm':float(gravity[i]),'limit_Nm':float(model.effortLimit[i])}
    ratio=max(abs(x['Nm'])/x['limit_Nm'] for x in loads.values())
    return {'ok':bool(np.isfinite(ratio) and ratio <= FRACTION),'ratio':float(ratio),'joints':loads}
