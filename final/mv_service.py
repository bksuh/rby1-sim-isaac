"""Stateful fa_multiview inference and exact one-of-each fusion in the GPU service."""
import numpy as np
from scipy.optimize import linear_sum_assignment
from astra_mv.identifier import MultiViewIdentifier


class Service:
    def __init__(self):
        self.net=MultiViewIdentifier(device='cuda')
        self.serial={'peg':0,'socket':0}

    def reset(self):
        self.net.tracks.clear()
        self.net.obs_frames=self.net.obs_views_added=0
        self.serial={'peg':0,'socket':0}

    def predict(self, header, rgb):
        """Single-frame observations without feeding previous inventory beliefs back."""
        cam = header['cam']; K = np.asarray(header['K']); Tc = np.asarray(header['T_camera'])
        rows = []
        for item in header['items']:
            d = self.net.predict_once(item['role'], item['centre'], {cam:rgb}, {cam:K}, {cam:Tc})
            p = np.zeros(10); offset = 0 if item['role']=='peg' else 5
            p[offset:offset+5] = .2 if d is None else d['probs']
            rows.append({'probs':p.tolist(), 'vis':0. if d is None else d['vis'],
                'axis_source':'single_frame',
                'raw_axis':None if d is None else {'axis_world':np.asarray(d['facing']).tolist(),
                    'visibility':float(d['vis']), 'used_in_fusion':False},
                'axis':[0.,0.,0.] if d is None else (Tc[:3,:3].T @ d['facing']).tolist()})
        return {'rows':rows}

    def observe(self, header, rgb):
        items=header['items']; tids=[None]*len(items); used=set()
        if any(sum(v['role']==role for v in items)>5 for role in ('peg','socket')):
            raise ValueError('More than five detections for a role; reject split/duplicate masks')
        for tid in header.get('pose_invalidated',[]):
            track=self.net.tracks.get(tid)
            if track is not None:
                self.net.set_track(tid,track.role,track.centre,force_moved=True)
        for i,item in enumerate(items):
            tid=item.get('tid')
            if tid in self.net.tracks and self.net.tracks[tid].role==item['role'] and tid not in used:
                tids[i]=tid; used.add(tid)
        for role in ('peg','socket'):
            ids=[k for k,t in self.net.tracks.items() if t.role==role and k not in used and k not in header.get('held',[])]
            rows=[i for i,v in enumerate(items) if v['role']==role and tids[i] is None]
            if rows and ids:
                cost=np.array([[np.linalg.norm(np.asarray(items[i]['centre'])-self.net.tracks[t].centre) for t in ids] for i in rows])
                for r,c in zip(*linear_sum_assignment(cost)):
                    if cost[r,c]<.10:
                        tids[rows[r]]=ids[c]; used.add(ids[c])
            for i in rows:
                if tids[i] is not None:
                    continue
                existing=[k for k,t in self.net.tracks.items() if t.role==role]
                if len(existing)>=5:
                    free=[k for k in existing if k not in used and k not in header.get('held',[])]
                    if not free:
                        continue
                    # A moved object keeps shape evidence; no frame-specific pose evidence.
                    tid=min(free,key=lambda k:np.linalg.norm(self.net.tracks[k].centre-items[i]['centre']))
                else:
                    self.serial[role]+=1
                    tid=('P' if role=='peg' else 'S')+str(self.serial[role])
                tids[i]=tid; used.add(tid)
                self.net.set_track(tid,role,items[i]['centre'])
        for tid,item in zip(tids,items):
            if tid is not None:
                self.net.set_track(tid,item['role'],item['centre'])
        cam=header['cam']; K=np.asarray(header['K']); Tc=np.asarray(header['T_camera'])
        evidence=[]
        self.net.observe({cam:rgb},{cam:K},{cam:Tc},tids=[t for t in tids if t is not None],evidence=evidence)
        raw={e['tid']:e for e in evidence}
        assignment=self.net.assignment()
        def encode(tid):
            result=dict(assignment[tid]); result['tid']=tid
            result['facing']=None if result['facing'] is None else result['facing'].tolist()
            result['centre']=self.net.tracks[tid].centre.tolist()
            logp=self.net.tracks[tid].logp()
            result['independent_probs']=np.exp(logp-np.logaddexp.reduce(logp)).tolist()
            return result
        all_rows={tid:encode(tid) for tid in assignment}
        outputs=[]
        for tid,item in zip(tids,items):
            if tid is None:
                raise ValueError('More than five distinct visible instances for one role; reject merged/duplicate detections')
            d=all_rows[tid]; p=[0.0]*10; offset=0 if item['role']=='peg' else 5
            p[offset:offset+5]=d['marginals']
            axis=(Tc[:3,:3].T @ np.asarray(d['facing'])).tolist() if d['facing'] is not None else [0.,0.,0.]
            outputs.append({**d,'probs':p,'axis':axis,'axis_source':'multiview_fused',
                            'raw_axis':raw.get(tid)})
        return {'rows':outputs,'tracks':all_rows,'frames':self.net.obs_frames,'views':self.net.obs_views_added,
                'ms':self.net.last_infer_ms,'device':self.net.device,'model':'fa_multiview'}
