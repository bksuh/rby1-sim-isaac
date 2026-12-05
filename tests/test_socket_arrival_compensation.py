"""Transient arrival lag must not become a persistent socket command offset."""
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
from benchkit import Kit


class SocketArrivalCompensation(unittest.TestCase):
    def kit(self,socket=True):
        k=Kit.__new__(Kit)
        k.names=['left_arm_0','torso_1']; k.LOOP=list(k.names)
        k.socket_phase=socket; k.comp={}; k.precision_sides=set();k.loaded_sides=lambda:set()
        k.check=lambda:None;k.snapshot=lambda:None;k._bias=lambda:{'left_arm_0':.01,'torso_1':-.02}
        k.q_now=lambda:dict.fromkeys(k.names,0.)
        k.ik=SimpleNamespace(ee_pose=lambda s,q:self.pose(q['left_arm_0']))
        self.commands=[]
        k.bench=SimpleNamespace(home=np.zeros(2),world=SimpleNamespace(render=lambda:None),
            advance=lambda n:None,arm=SimpleNamespace(set_joint_position_targets=lambda q:self.commands.append(q.copy())))
        return k

    @staticmethod
    def pose(x):
        T=np.eye(4);T[2,3]=x;return T

    def test_placement_arrive_does_not_learn_lag_as_static_joint_error(self):
        k=self.kit();q={'left_arm_0':.1,'torso_1':.2}
        k.arrive(q,['left'],rounds=3,learn=0.)
        self.assertTrue(all(abs(v)<1e-12 for v in k.comp.values()))
        for cmd in self.commands:np.testing.assert_allclose(cmd,[[.11,.18]],atol=1e-7)

    def test_existing_grasp_comp_and_calibration_are_preserved(self):
        k=self.kit();k.comp={'left_arm_0':.15,'torso_1':.15}
        k._target({'left_arm_0':.1,'torso_1':.2})
        np.testing.assert_allclose(self.commands[-1],[[.26,.33]],atol=1e-7)

    def test_actual_single_and_pair_placement_do_not_learn_transit_lag(self):
        import ast
        tree=ast.parse((ROOT/'final/socketflow.py').read_text())
        for name in ('place','place_both'):
            fn=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name)
            arrival=next(n for n in ast.walk(fn) if isinstance(n,ast.Call)
                         and ast.unparse(n.func)=='kit.arrive')
            self.assertEqual(next(k.value.value for k in arrival.keywords if k.arg=='learn'),0.)

    def test_peg_compensation_is_unchanged(self):
        k=self.kit(False);k.comp={'left_arm_0':.03,'torso_1':.04}
        k._target({'left_arm_0':.1,'torso_1':.2})
        np.testing.assert_allclose(self.commands[-1],[[.14,.22]],atol=1e-7)


if __name__=='__main__':unittest.main()
