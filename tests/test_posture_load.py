import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1];HERE=ROOT/'final'
sys.path[:0]=[str(HERE),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import ik,motion,posture_load,placement_targets
class LoadTests(unittest.TestCase):
    def setUp(self):
        self.q=json.loads((ROOT/'tests/fixtures/torso_load.json').read_text())['q'];motion.set_obstacles({})
    def test_near_limit_endpoint_is_rejected_with_payload_reserve(self):
        r=posture_load.report(self.q)
        self.assertFalse(r['ok']);self.assertGreater(abs(r['joints']['torso_3']['Nm']),120.)
    def test_repaired_endpoint_keeps_requested_pose_with_torque_headroom(self):
        target=ik.ee_pose('right',self.q)
        rows=placement_targets.prepare(motion,'right',self.q,[(0,self.q,target)],{})
        self.assertTrue(rows)
        self.assertLess(rows[0]['q']['torso_3'],self.q['torso_3'])
        for r in rows:
            self.assertTrue(posture_load.report(r['q'])['ok'])
            self.assertTrue(posture_load.report(r['up'][-1])['ok'])
            np.testing.assert_allclose(ik.ee_pose('right',r['q']),target,atol=.002)
    def test_other_loaded_hand_keeps_world_pose_when_lean_changes(self):
        target=ik.ee_pose('right',self.q)
        rows=placement_targets.prepare(motion,'right',self.q,[(0,self.q,target)],{},other_fixed=True)
        self.assertTrue(rows)
        for r in rows:np.testing.assert_allclose(ik.ee_pose('left',r['q']),ik.ee_pose('left',self.q),atol=.002)
if __name__=='__main__':unittest.main()
