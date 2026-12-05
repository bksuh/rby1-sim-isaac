"""Regression: a placed socket can obstruct the back row if wrist yaw lags."""
import sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path(__file__).resolve().parents[1]/'final';sys.path.insert(0,str(ROOT))
import placement_release

def pose(deg):
    a=np.radians(deg);T=np.eye(4);T[:2,:2]=[[np.cos(a),-np.sin(a)],[np.sin(a),np.cos(a)]];return T

class RotationRelease(unittest.TestCase):
    def scenario(self,angle,settles=False,repair=None):
        self.angle=angle;self.ticks=0;self.log=[]
        def drive(a,b,ticks,**kw):
            self.assertEqual(a,b);self.assertEqual(kw['learn'],0.)
            self.ticks+=ticks
            if settles:self.angle=0.
        kit=SimpleNamespace(q_now=lambda:{'yaw':self.angle},ik=SimpleNamespace(ee_pose=lambda s,q:pose(q['yaw'])),drive=drive,out=self.log)
        return placement_release.confirm(kit,{'yaw':0.},{'left':('socket',.084,np.eye(4))},{'left':np.eye(4)},lambda *a:True,repair)[1]
    def test_position_arrived_but_observed_8_degree_wrist_lag_settles_before_release(self):
        ready=self.scenario(8.63,True)
        self.assertEqual(set(ready),{'left'});self.assertGreater(self.ticks,0);self.assertLessEqual(self.ticks,24)
        np.testing.assert_allclose(ready['left'],np.eye(4),atol=1e-8)
    def test_persistent_small_rotation_requests_one_checked_correction(self):
        calls=[]
        def correct(q,sides):
            calls.append((q,sides));self.angle=0.;return {'yaw':0.}
        ready=self.scenario(8.63,repair=correct)
        self.assertEqual(len(calls),1);self.assertAlmostEqual(calls[0][0]['yaw'],8.63)
        self.assertEqual(calls[0][1],['left']);self.assertEqual(set(ready),{'left'})
    def test_large_rotation_is_not_released_or_blindly_corrected(self):
        ready=self.scenario(90.,repair=lambda *a:self.fail('large rotation correction'))
        self.assertFalse(ready);self.assertLessEqual(self.ticks,24)
    def test_normal_rotation_has_zero_added_wait(self):
        self.assertTrue(self.scenario(1.));self.assertEqual(self.ticks,0)
if __name__=='__main__':unittest.main()
