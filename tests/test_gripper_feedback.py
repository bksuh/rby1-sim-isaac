import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import grasp
from finger_trace import FingerTrace
from benchkit import Kit


class GripperFeedback(unittest.TestCase):
    def test_reported_asymmetric_contacts_pass_both_grasp_and_handover_widths(self):
        for pair,width in [([-.050,.034],.084),([-.0486,.0345],.084),
                           ([-.049,.018],.066),([-.034,.050],.084)]:
            with self.subTest(pair=pair):self.assertTrue(grasp.gap_holds(pair,width))

    def test_empty_closed_open_and_invalid_jaws_fail(self):
        for pair,width in [([-.027,.027],.084),([-.018,.018],.066),
                           ([-.049,.049],.084),([float('nan'),.034],.084),
                           ([-.050,.034],float('nan'))]:
            with self.subTest(pair=pair):self.assertFalse(grasp.gap_holds(pair,width))

    def test_asymmetric_center_sign_and_idempotence(self):
        T = np.eye(4);T[:3,3] = [.001,.013,-.100]
        shifted = grasp.recenter_held(T,[-.050,.034],.0195)
        self.assertAlmostEqual(shifted[0,3],.008)
        np.testing.assert_allclose(shifted[1:],T[1:])
        np.testing.assert_allclose(grasp.recenter_held(shifted,[-.050,.034],.0195),shifted)
        self.assertAlmostEqual(grasp.finger_center([-.034,.050]),-.008)
        self.assertAlmostEqual(T[0,3],.001)  # pure helper

    def test_tilted_part_center_not_back_face_origin_matches_jaws(self):
        T = np.eye(4);T[:3,:3] = Rotation.from_euler('y',25,degrees=True).as_matrix()
        T[:3,3] = [.003,.015,-.108]
        shifted = grasp.recenter_held(T,[-.05,.034],.0195)
        self.assertAlmostEqual((shifted @ [0,0,.0195,1])[0],.008)
        np.testing.assert_allclose(shifted[:3,:3],T[:3,:3])
        np.testing.assert_allclose(shifted[1:3,3],T[1:3,3])

    def test_receiver_path_follows_translated_tilted_part_and_unused_axis(self):
        T = np.eye(4);T[:3,:3] = Rotation.from_euler('xyz',[80,6,3],degrees=True).as_matrix()
        T[:3,3] = [.429,-.008,1.04]
        for side in ('left','right'):
            for axis,i in (('x',0),('y',1)):
                E = grasp.handover_receiver(T,axis,side,.0195)
                wait = grasp.handover_receiver(T,axis,side,.0195,.22)
                np.testing.assert_allclose(E[:3,3]-E[:3,2]*grasp.RB.PAD,(T@[0,0,.0195,1])[:3],atol=1e-12)
                np.testing.assert_allclose(wait[:3,3]-E[:3,3],.22*E[:3,2],atol=1e-12)
                self.assertAlmostEqual(abs(E[:3,0] @ T[:3,i]),1.)
                self.assertAlmostEqual(abs(E[:3,2] @ T[:3,2]),1.)
                self.assertAlmostEqual(np.linalg.det(E[:3,:3]),1.)
                goal = T @ np.linalg.inv(grasp.recenter_held(np.eye(4),[-.05,.034],.0195))
                np.testing.assert_allclose(goal @ grasp.recenter_held(np.eye(4),[-.05,.034],.0195),T,atol=1e-12)

    def fake_kit(self):
        names=['gripper_finger_l1','gripper_finger_l2','gripper_finger_r1','gripper_finger_r2']
        actual=np.array([-.049,.049,-.049,.049]);target=actual.copy();commands=[]
        bench=SimpleNamespace(ticks=0,home=np.zeros(4),world=SimpleNamespace(render=lambda:None))
        def command(values):
            target[:]=values[0];commands.append(target.copy())
        def advance(count):
            for _ in range(count):
                actual[:]+=np.clip(target-actual,-.05/120,.05/120)
                bench.ticks+=1
        bench.advance=advance
        bench.arm=SimpleNamespace(get_joint_positions=lambda:actual[None].copy(),set_joint_position_targets=command)
        kit=Kit.__new__(Kit);kit.names=names;kit.bench=bench;kit.comp={};kit.LOOP=[];kit.out=[]
        kit.note='socket close';kit.precision_sides=set();kit.loaded_sides=lambda:set()
        kit.RB=SimpleNamespace(FINGERS={'left':tuple(names[:2]),'right':tuple(names[2:])})
        kit.rviz=SimpleNamespace(snapshot=lambda *a,**k:None);kit.check=lambda:None;kit._bias=lambda:{}
        return kit,actual,commands

    def test_tick_trace_preserves_identical_targets_steps_and_all_four_jaws(self):
        baseline,actual0,commands0=self.fake_kit()
        q=dict(zip(baseline.names,actual0))
        goal={**q,**baseline.closed('left',.084)}
        baseline.drive(q,goal,10)
        traced,actual,commands=self.fake_kit()
        original=traced.bench.advance
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fingers.jsonl'
            with FingerTrace(traced,path) as trace:
                traced.finger_trace=trace
                traced.drive(q,goal,10)
                rows=[json.loads(line) for line in path.read_text().splitlines()]
                ticks=[r for r in rows if r['event']=='tick']
                self.assertEqual([r['tick'] for r in ticks],list(range(1,traced.bench.ticks+1)))
                self.assertEqual(set(ticks[-1]['raw']),set(traced.names))
                self.assertEqual(set(ticks[-1]['target']),set(traced.names))
                self.assertIsNotNone(ticks[-1]['velocity'])
            self.assertIs(traced.bench.advance,original)
        self.assertEqual(traced.bench.ticks,baseline.bench.ticks)
        np.testing.assert_array_equal(commands,commands0)
        np.testing.assert_array_equal(actual,actual0)

    def test_trace_restores_advance_after_cancellation(self):
        from job_control import JobCancelled
        kit,actual,commands=self.fake_kit();original=kit.bench.advance
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'fingers.jsonl'
            with self.assertRaises(JobCancelled):
                with FingerTrace(kit,path) as trace:
                    with trace.window({}):
                        kit.bench.advance(3)
                        raise JobCancelled()
            self.assertIs(kit.bench.advance,original)
            self.assertEqual(len([r for r in path.read_text().splitlines() if json.loads(r)['event']=='tick']),3)


if __name__=='__main__':unittest.main()
