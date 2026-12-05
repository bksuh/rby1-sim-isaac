"""Image/geometry-only completeness gate for the initial five-socket head view."""
import numpy as np

def complete(detections, qualities):
 rows=[(np.asarray(T),q) for (kind,T,_,_),q in zip(detections,qualities)
       if kind=='socket' and .2<np.asarray(T)[0,3]<.60]
 reasons=[];details=[]
 if len(rows)!=5:reasons.append('expected five table sockets')
 centres=[]
 for T,q in rows:
  centre=T[:3,3]+.0195*T[:3,2];centres.append(centre)
  rms=q.get('fit_rms');vis=q.get('visibility',0.);silhouette=q.get('silhouette',{});trace=q.get('axis_trace',{})
  axis=np.asarray(trace.get('cnn_input_z',[0,0,0]),float)
  # axis_trace stores the calibrated world axis under cnn_input_z.
  if axis.shape!=(3,):axis=np.zeros(3)
  norm=np.linalg.norm(axis);agreement=float(T[:3,2]@axis/max(norm,1e-12))
  row=dict(points=q.get('points',0),fit_rms_mm=None if rms is None else rms*1000,visibility=vis,
           iou=silhouette.get('iou',0.),coverage=silhouette.get('coverage',0.),axis_agreement=agreement)
  good=(np.isfinite(T).all() and row['points']>=100 and rms is not None and np.isfinite(rms) and rms<.004
        and vis>=.85 and not q.get('border',True) and row['iou']>=.8 and row['coverage']>=.85
        and norm>.5 and agreement>np.cos(np.radians(35)))
  row['good']=bool(good);details.append(row)
  if not good:reasons.append('incomplete or uncertain socket evidence')
 if any(np.linalg.norm(a-b)<.05 for i,a in enumerate(centres) for b in centres[i+1:]):
  reasons.append('overlapping or duplicate detections')
 return not reasons,dict(ready=not reasons,reasons=sorted(set(reasons)),sockets=details)
