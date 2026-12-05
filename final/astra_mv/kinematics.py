"""Camera projection only. No dependency on the old robot rig."""
import numpy as np


def project(K,T_camera,points):
    points = np.asarray(points)
    pc = (points-T_camera[:3,3]) @ T_camera[:3,:3]
    uvh = pc @ np.asarray(K).T
    with np.errstate(divide='ignore',invalid='ignore'):
        uv = uvh[:,:2]/uvh[:,2:3]
    return uv,pc[:,2]
