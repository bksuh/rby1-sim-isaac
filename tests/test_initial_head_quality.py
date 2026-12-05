import sys,os,unittest,copy
from pathlib import Path
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path.insert(0,os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
import initial_head_quality as quality
class InitialHeadQualityTests(unittest.TestCase):
 def setUp(self):
  self.d=[];self.q=[]
  for x,y in ((.32,.1),(.32,.2),(.32,.3),(.48,.1),(.48,.3)):
   T=np.eye(4);T[:3,3]=[x,y,.78];self.d.append(('socket',T,'up',[]))
   self.q.append(dict(points=1000,fit_rms=.001,visibility=.95,border=False,silhouette=dict(iou=.94,coverage=.96),axis_trace={'cnn_input_z':[0,0,1]}))
 def test_complete_geometry_does_not_require_class_probability_or_gt(self):
  self.assertTrue(quality.complete(self.d,self.q)[0])
 def test_missing_or_duplicate_mask_needs_existing_wrist_fallback(self):
  self.assertFalse(quality.complete(self.d[:-1],self.q[:-1])[0]);self.d[-1]=self.d[0];self.assertFalse(quality.complete(self.d,self.q)[0])
 def test_occlusion_or_uncertain_axis_needs_fallback(self):
  self.q[2]['silhouette']['iou']=.6;self.assertFalse(quality.complete(self.d,self.q)[0]);self.q[2]['silhouette']['iou']=.94
  self.q[2]['axis_trace']['cnn_input_z']=[1,0,0];self.assertFalse(quality.complete(self.d,self.q)[0])
 def test_unmeasured_depth_border_and_bad_fit_do_not_skip_wrist(self):
  for change in ({'points':20},{'border':True},{'fit_rms':None},{'fit_rms':.01},{'visibility':.2}):
   qs=copy.deepcopy(self.q);qs[0].update(change);self.assertFalse(quality.complete(self.d,qs)[0])
if __name__=='__main__':unittest.main()
