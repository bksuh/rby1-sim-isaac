import sys, unittest,json
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
import joint_point_clock as clock
import motion,motion_profile as profile
ROOT=Path(__file__).resolve().parent

class JointPointClockTests(unittest.TestCase):
    def setUp(self):
        self.old=profile.set_joint_velocity_caps({f'{s}_arm_{i}':np.pi if i<4 else 2*np.pi if i<6 else 2*np.pi/3 for s in ('left','right') for i in range(7)})
    def tearDown(self):profile.set_joint_velocity_caps(self.old)
    def test_varied_distances_preserve_line_endpoint_and_all_sampled_caps(self):
        rng=np.random.default_rng(7001);names=['left_arm_0','left_arm_6','right_arm_6','torso_3']
        for _ in range(250):
            start=rng.uniform(-2,2,4);delta=rng.uniform(-3,3,4)*10**rng.uniform(-3,0)
            q=dict(zip(names,start));goal=dict(zip(names,start+delta))
            rows=clock.sample(q,[goal],names,1/60,4.5,14)
            self.assertIsNotNone(rows)
            p=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in rows])
            self.assertLessEqual(profile.sampled_scale(p,names,1/60),1.001)
            np.testing.assert_allclose(p[-1],start+delta,atol=1e-12)
            u=(p-start)@delta/(delta@delta)
            np.testing.assert_allclose(p,start+u[:,None]*delta,atol=1e-12)
            self.assertTrue(np.all(np.diff(u)>=-1e-10))
    def test_recorded_165_degree_carry_obeys_real_speed_and_retains_collision_check(self):
        fixture=json.loads((ROOT/'fixtures/carry_165deg.json').read_text())
        q=fixture['q'];goal=fixture['goal'];segs={'left':[goal],'right':[goal]}
        with patch.object(motion.collide,'hits',return_value=[]) as check:
            rows=motion.trajectory(q,segs,socket_clock=True)
        self.assertLessEqual(len(rows)/60,1.55);self.assertGreater(len(rows)/60,1.5)
        self.assertEqual(check.call_count,len(rows))
        names=sorted(rows[0]);p=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in rows])
        self.assertLessEqual(profile.sampled_scale(p,names,1/60),1.001)
        with patch.object(motion.collide,'hits',return_value=['collision']):
            self.assertIsNone(motion.trajectory(q,segs,socket_clock=True))
    def test_peg_path_does_not_use_socket_clock(self):
        import robot as RB
        q=dict(RB.WORK);goal={**q,'left_arm_6':q['left_arm_6']+.4}
        with patch.object(clock,'sample',side_effect=AssertionError('socket clock used for pegs')):
            self.assertIsNotNone(motion.trajectory(q,{'left':[goal]},check=False,socket_clock=False))

if __name__=='__main__':unittest.main()
