"""Depth occlusion of a previously observed socket box; no simulator truth."""
import numpy as np


def socket_occlusion(depth, K, T_camera, reference, socket_pixels, step=8):
    """Fraction of old-box rays blocked by nearer, non-socket surfaces.

    Moving yellow parts are excluded so a genuine displacement does not look
    like an arm occluder. An empty old location (farther table) is not occlusion.
    """
    v,u=np.mgrid[0:depth.shape[0]:step,0:depth.shape[1]:step]
    rays=np.stack(((u-K[0,2])/K[0,0],(v-K[1,2])/K[1,1],np.ones_like(u)),axis=-1)
    camera_in_box=np.linalg.inv(reference)@T_camera
    directions=rays@camera_in_box[:3,:3].T
    origin=camera_in_box[:3,3]
    lo=np.array([-.042,-.033,0.]);hi=np.array([.042,.033,.039])
    with np.errstate(divide='ignore',invalid='ignore'):
        a=(lo-origin)/directions;b=(hi-origin)/directions
    parallel=np.abs(directions)<1e-12
    outside=np.any(parallel&((origin<lo)|(origin>hi)),axis=-1)
    near=np.max(np.where(parallel,-np.inf,np.minimum(a,b)),axis=-1)
    far=np.min(np.where(parallel,np.inf,np.maximum(a,b)),axis=-1)
    hits=(far>=np.maximum(near,.02))&~outside
    count=int(hits.sum())
    if count<8:return 0.
    observed=depth[::step,::step]
    blocked=hits&np.isfinite(observed)&(observed>.02)&(observed<near-.012)&~socket_pixels[::step,::step]
    return float(blocked.sum()/count)
