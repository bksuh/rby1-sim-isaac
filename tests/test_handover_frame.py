"""Replay seed 8's actual receiver/held-box mismatch, without a simulator."""
import json
from pathlib import Path
import sys
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import grasp
import ik
import motion


class HandoverFrame(unittest.TestCase):
    def test_measured_start_removes_recorded_collision_without_disabling_checks(self):
        r=json.loads((Path(__file__).parent/'fixtures/handover_frame_mismatch.json').read_text())
        A,B=r['giver'],r['receiver']
        held=np.array(r['held']);boxes={A:(held@np.array(r['box']),r['dims'])}
        motion.set_obstacles({})
        q=r['q_command'];target=np.array(r['target'])
        path=motion.straight(B,q,ik.ee_pose(B,q),target,.01)
        self.assertIsNotNone(path)
        self.assertIsNone(motion.trajectory(q,{B:path},boxes,4.5,1/60,.45,True,14.))
        self.assertEqual(motion.last_hit(),'sample 25/38: held_left_socket | ee_finger_r2_0')
        q,T,target=grasp.handover_approach(r['q_measured'],held,A,B,r['axis'],r['mid'],ik.ee_pose)
        np.testing.assert_allclose(T,ik.ee_pose(A,q)@held)
        path=motion.straight(B,q,ik.ee_pose(B,q),target,.01)
        self.assertIsNotNone(path)
        samples=motion.trajectory(q,{B:path},boxes,4.5,1/60,.45,True,14.)
        self.assertIsNotNone(samples)
        self.assertGreater(len(samples),1)
        for s in samples:
            for n in ik.ARM[A]:
                self.assertAlmostEqual(s.get(n,q[n]),q[n])
        # Mutating the returned start must not corrupt the captured measurement.
        q[ik.ARM[A][0]]=123.
        self.assertNotEqual(r['q_measured'][ik.ARM[A][0]],123.)


if __name__=='__main__':unittest.main()
