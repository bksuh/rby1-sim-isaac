"""The policy's classifier: original fa_multiview crop geometry + Bayesian inventory.

The socket transports actual camera matrices and image-derived centres; GT never
enters the classifier. Companion part_net weights are not used by this path.
"""
import json
import time
import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment
import sam_client

ALIASES={}
LATEST={}
HELD=[]
POSE_DIRTY={}  # track -> manipulation generation, sent with the next observation
CENTRE={'peg':np.array([0,0,.0255]),'socket':np.array([0,0,.0195])}


class InsufficientDepthError(ValueError):
    """Expected per-instance observation failure, not a broken CNN service."""
    def __init__(self, details):
        super().__init__('Insufficient measured depth for fa_multiview crop centre')
        self.details=details


def connect():
    if sam_client._conn is None:
        sam_client.instances(np.zeros((8,8,3),np.uint8),prompts=())
    return sam_client._conn


@sam_client.serialized
def reset():
    ALIASES.clear(); LATEST.clear(); HELD.clear(); POSE_DIRTY.clear()
    c=connect(); c.send_bytes(json.dumps({'op':'mv_reset'}).encode())
    result=json.loads(c.recv_bytes())
    if not result.get('ok'):
        raise RuntimeError(result)


def invalidate_pose(names):
    """Keep shape evidence, invalidate pre-manipulation facing without an RPC."""
    for name in names:
        tid=ALIASES.get(name)
        if tid is not None:
            POSE_DIRTY[tid]=POSE_DIRTY.get(tid,0)+1


@sam_client.serialized
def observe(rgb,K,T_camera,items,cam):
    c=connect()
    dirty=dict(POSE_DIRTY)
    header={'op':'mv_observe','h':rgb.shape[0],'w':rgb.shape[1], 'K':np.asarray(K).tolist(),
            'T_camera':np.asarray(T_camera).tolist(),'items':items,'cam':cam,'held':HELD,
            'pose_invalidated':list(dirty)}
    c.send_bytes(json.dumps(header).encode());c.send_bytes(np.ascontiguousarray(rgb,np.uint8).tobytes())
    result=json.loads(c.recv_bytes())
    if 'error' in result:
        raise RuntimeError(result['error'])
    for tid,generation in dirty.items():
        if POSE_DIRTY.get(tid)==generation:
            POSE_DIRTY.pop(tid,None)
    LATEST.update(result);LATEST['time']=time.time()
    return result['rows']


def mask_items(depth,K,T_camera,instances):
    items=[]
    for d in instances:
        m=cv2.resize(d['mask'].astype(np.uint8),(depth.shape[1],depth.shape[0]),interpolation=cv2.INTER_NEAREST)>0
        y,x=np.nonzero(m & np.isfinite(depth) & (depth>.05) & (depth<2))
        z=depth[y,x]
        pts=np.column_stack(((x-K[0,2])*z/K[0,0],(y-K[1,2])*z/K[1,1],z)) @ T_camera[:3,:3].T+T_camera[:3,3]
        pts=pts[(pts[:,2]>.783)&(pts[:,2]<.95)]
        if len(pts)<30:
            raise InsufficientDepthError({'reason':'insufficient_depth','kind':d['kind'],
                'mask_pixels':int(m.sum()),'valid_depth_pixels':len(z),
                'table_points':len(pts),'required_points':30})
        lo,hi=np.percentile(pts,[3,97],axis=0)
        centre=(lo+hi)/2
        # Course table height is known; inferred top height supplies body centre.
        centre[2]=.780+(hi[2]-.780)/2
        items.append({'role':d['kind'],'centre':centre.tolist()})
    return items


def _valid_mask_items(depth,K,T_camera,instances,rejected=None):
    items,indices=[],[]
    for index,instance in enumerate(instances):
        try:
            item=mask_items(depth,K,T_camera,[instance])[0]
        except InsufficientDepthError as error:
            if rejected is not None:
                rejected.append({'mask_index':index,**error.details})
            continue
        items.append(item);indices.append(index)
    return items,indices


def _align_rows(rows,indices,count):
    if len(rows)!=len(indices):
        raise RuntimeError('CNN result count differs from valid mask count')
    aligned=[None]*count
    for index,row in zip(indices,rows):
        aligned[index]=row
    return aligned


def from_masks(rgb,depth,K,T_camera,instances,cam,rejected=None):
    """Skip invalid crops without mutating inventory or shifting mask/result pairs."""
    items,indices=_valid_mask_items(depth,K,T_camera,instances,rejected)
    # A split mask is not another inventory item. Keep the other role usable,
    # but reject this role's whole scene instead of choosing five arbitrarily.
    # No rescan, retry RPC, invented pose, or identity update for rejected masks.
    overfull={role for role in ('peg','socket') if sum(i['role']==role for i in items)>5}
    if overfull:
        kept=[]
        for index,item in zip(indices,items):
            if item['role'] in overfull:
                if rejected is not None:
                    rejected.append({'mask_index':index,'kind':item['role'],
                        'reason':'more_than_five_detections','role_count':sum(i['role']==item['role'] for i in items)})
            else:
                kept.append((index,item))
        indices=[i for i,_ in kept];items=[item for _,item in kept]
    rows=observe(rgb,K,T_camera,items,cam) if items else []
    return _align_rows(rows,indices,len(instances))


@sam_client.serialized
def predict_masks(rgb,depth,K,T_camera,instances,cam='head'):
    """Fresh CNN evidence; neither inventory, aliases nor HUD tracks are updated."""
    items,indices = _valid_mask_items(depth,K,T_camera,instances)
    if not items:
        return [None]*len(instances)
    c = connect()
    c.send_bytes(json.dumps({'op':'mv_predict','h':rgb.shape[0],'w':rgb.shape[1],
        'K':np.asarray(K).tolist(),'T_camera':np.asarray(T_camera).tolist(),
        'items':items,'cam':cam}).encode())
    c.send_bytes(np.ascontiguousarray(rgb,np.uint8).tobytes())
    if not c.poll(30):
        sam_client.close()
        raise TimeoutError('Independent CNN response timed out')
    result = json.loads(c.recv_bytes())
    if 'error' in result:
        raise RuntimeError(result['error'])
    return _align_rows(result['rows'],indices,len(instances))


def from_poses(rgb,K,T_camera,named_poses,cam):
    items=[]
    for name,T in named_poses:
        role=name.rsplit('_',1)[1]
        centre=T[:3,:3] @ CENTRE[role]+T[:3,3]
        items.append({'role':role,'centre':centre.tolist(),'tid':ALIASES.get(name)})
    return observe(rgb,K,T_camera,items,cam)


def bind_estimates(estimates,excluded=()):
    tracks=LATEST.get('tracks',{})
    for role in ('peg','socket'):
        names=[n for n in estimates if n.endswith('_'+role) and n not in excluded]
        ids=[tid for tid,d in tracks.items() if d['role']==role and tid not in HELD]
        if not names or not ids:
            continue
        centres=[estimates[n][:3,:3] @ CENTRE[role]+estimates[n][:3,3] for n in names]
        cost=np.array([[np.linalg.norm(c-tracks[tid]['centre']) for tid in ids] for c in centres])
        for i,j in zip(*linear_sum_assignment(cost)):
            if cost[i,j]<.08:
                ALIASES[names[i]]=ids[j]


def rename(mapping):
    prev=dict(ALIASES)
    for old in mapping:
        ALIASES.pop(old,None)
    for old,new in mapping.items():
        if old in prev:
            ALIASES[new]=prev[old]


def hud(held):
    HELD[:]=[ALIASES[n] for n in held if n in ALIASES]
    return {**LATEST,'held':list(HELD)}


def predict_poses(rgb,K,T_camera,named_poses,cam):
    """Single-frame CNN probabilities for parts at known poses (no track fusion, nothing fed back)."""
    items=[]
    for name,T in named_poses:
        role=name.rsplit('_',1)[1]
        items.append({'role':role,'centre':(T[:3,:3] @ CENTRE[role]+T[:3,3]).tolist()})
    c=connect()
    c.send_bytes(json.dumps({'op':'mv_predict','h':rgb.shape[0],'w':rgb.shape[1],
        'K':np.asarray(K).tolist(),'T_camera':np.asarray(T_camera).tolist(),
        'items':items,'cam':cam}).encode())
    c.send_bytes(np.ascontiguousarray(rgb,np.uint8).tobytes())
    result=json.loads(c.recv_bytes())
    if 'error' in result:
        raise RuntimeError(result['error'])
    return result['rows']
