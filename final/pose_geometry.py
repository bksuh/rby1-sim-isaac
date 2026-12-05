"""Measured-depth peg pose shared by head and wrist scans; no simulator truth."""
import cv2
import numpy as np


def fit_peg(points, table_z, facing=None):
    pts=np.asarray(points,float)
    if len(pts)<50:raise ValueError('Insufficient peg surface points')
    ztop=float(np.percentile(pts[:,2],97));height=ztop-table_z
    top=pts[pts[:,2]>ztop-.006]
    (cx,cy),(w,l),angle=cv2.minAreaRect((top[:,:2]*1000).astype(np.float32))
    # A broad 72x54 plate on top is inverted; a small pin end is upright.
    if height>.040 and min(w,l)>40:
        rest='down'
    elif height>.040 and max(w,l)>45:
        rest='side'
    elif height>.040:
        rest='up'
    else:
        rest='side'
    axis=None if facing is None else np.asarray(facing,float)
    if axis is not None and np.linalg.norm(axis)>.5:
        axis=axis/np.linalg.norm(axis)
        # Multi-view mating-axis evidence resolves silhouette ambiguity.
        if abs(axis[2])>.86 and height>.040:
            rest='up' if axis[2]>0 else 'down'
    if rest=='up':
        plate=pts[(pts[:,2]>table_z+.012)&(pts[:,2]<table_z+.026)]
        if len(plate)>30:
            (cx,cy),(w,l),angle=cv2.minAreaRect((plate[:,:2]*1000).astype(np.float32))
    a=np.radians(angle)
    ex=np.array([np.cos(a),np.sin(a),0]) if w>=l else np.array([-np.sin(a),np.cos(a),0])
    z=np.array([0.,0.,-1. if rest=='down' else 1.])
    origin=np.array([cx/1000,cy/1000,table_z+(.051 if rest=='down' else 0)])
    if rest=='side':
        ey=np.cross([0,0,1.],ex)
        rel=(pts[:,:2]-np.array([cx,cy])/1000)@ey[:2]
        sign=1. if (rel>.018).sum()>=(rel<-.018).sum() else -1.
        if axis is not None and abs(axis@ey)>.65:sign=np.sign(axis@ey)
        z=ey*sign
        origin=np.array([cx/1000,cy/1000,table_z+height/2])-z*.0105
    T=np.eye(4);T[:3,:3]=np.column_stack((ex,np.cross(z,ex),z));T[:3,3]=origin
    return T,rest,(max(w,l)/1000,height)
