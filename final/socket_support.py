"""Table support targets derived only from the current held socket pose."""
import numpy as np


def setdown_spots(original, obstacles, giver):
    """Shared workspace for every failed handover placement, including direct ones.

    The receiver need not be able to return to the giver's original pickup.
    Only geometrically free candidates are offered to checked IK/transport.
    """
    sign = 1. if giver == 'left' else -1.
    candidates = [(x,sign*y) for y in (0.,.05,.10) for x in (.45,.40,.50)]
    candidates.append(tuple(np.asarray(original,float)))
    result = []
    for xy in candidates:
        point = np.asarray(xy,float)
        if any(np.linalg.norm(point-p) < 1e-8 for p in result):
            continue
        if all(np.linalg.norm(point-np.asarray(o,float)) > .11 for o in obstacles):
            result.append(point)
    return result

def face_up_pose(current, xy, floor):
    """Place the back on the table, with the opening up and nearby planar yaw.

    A handover returns a *pending* turn trajectory. The current held rotation
    can therefore still be sideways and cannot be copied onto a floor origin.
    """
    current=np.asarray(current,float)
    x=current[:3,0].copy();x[2]=0.
    if np.linalg.norm(x)<1e-6:
        y=current[:3,1].copy();y[2]=0.
        x=np.cross(y,np.array([0.,0.,1.]))
    x/=np.linalg.norm(x)
    z=np.array([0.,0.,1.]);result=np.eye(4)
    result[:3,:3]=np.column_stack([x,np.cross(z,x),z])
    result[:3,3]=[*xy,float(floor)]
    return result
