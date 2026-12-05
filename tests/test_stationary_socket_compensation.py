"""Reproduce persistent roll offsets learned while a grasp is still settling."""
import os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
from benchkit import Kit


class StationarySocketCompensation(unittest.TestCase):
    def run_hold(self, moving=False, socket=True):
        k=Kit.__new__(Kit);k.socket_phase=socket;k.names=['left_arm_0','left_arm_6','torso_1'];k.LOOP=k.names
        k.comp={};k.out=[];k.note='test grasp';k.check=lambda:None;k.snapshot=lambda:None
        k._target=lambda q:None;self.ticks=0
        def advance(t):self.ticks+=t
        def measured():
            return {'left_arm_0':-.02+self.ticks*.0005 if moving else -.01,'left_arm_6':-.3,'torso_1':-.006}
        k.q_now=measured
        k.bench=SimpleNamespace(advance=advance,world=SimpleNamespace(render=lambda:None))
        goal=dict.fromkeys(k.names,0.)
        k._drive(goal,goal,15,learn=.5)
        return k

    def test_position_arrival_does_not_learn_large_unobserved_wrist_roll(self):
        k=self.run_hold()
        self.assertEqual(k.comp.get('left_arm_6',0.),0.)
        self.assertAlmostEqual(k.comp['left_arm_0'],.005)
        self.assertAlmostEqual(k.comp['torso_1'],.003)
        self.assertEqual(self.ticks,15)

    def test_joint_still_moving_at_hold_is_not_learned_as_sag(self):
        k=self.run_hold(moving=True)
        self.assertEqual(k.comp.get('left_arm_0',0.),0.)
        self.assertAlmostEqual(k.comp['torso_1'],.003)
        self.assertEqual(self.ticks,15)

    def test_peg_phase_retains_existing_compensation_behavior(self):
        k=self.run_hold(socket=False)
        self.assertAlmostEqual(k.comp['left_arm_6'],.15)

if __name__=='__main__':unittest.main()
