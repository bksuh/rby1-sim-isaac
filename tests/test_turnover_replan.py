"""Abort stale turnover targets, but do not abandon an otherwise valid socket."""
import ast,copy,os,sys,unittest
from pathlib import Path
from types import SimpleNamespace
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
FINAL=Path(os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
sys.path[:0]=[str(FINAL),str(ROOT/'final')]

class TurnoverReplan(unittest.TestCase):
    def setUp(self):
        tree=ast.parse((FINAL/'socketflow.py').read_text())
        cls=copy.deepcopy(next(n for n in tree.body if isinstance(n,ast.ClassDef) and n.name=='ChangedTurnoverPose'))
        self.pose=np.eye(4);self.pose[0,3]=.4;self.calls=[]
        kit=SimpleNamespace(q_now=lambda:{'observed':1.},obstacles=lambda *a:None,true_T=lambda n:self.pose.copy())
        self.ns={'np':np,'q':{},'kit':kit,'HOLD':{},'retries':SimpleNamespace(blocked=set()),
                 'head_consume':lambda *a:[], 'out':[], 'est_T':lambda n:self.pose.copy(),
                 'rest_of':lambda T:'side'}
        exec(compile(ast.Module(body=[cls],type_ignores=[]),'<actual exception>','exec'),self.ns)
        for name in ('pick','flip_drop'):
            fn=copy.deepcopy(next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name==name))
            class Globalize(ast.NodeTransformer):
                def visit_Nonlocal(self,node):return ast.copy_location(ast.Global(names=node.names),node)
            fn=Globalize().visit(fn);ast.fix_missing_locations(fn)
            exec(compile(ast.Module(body=[fn],type_ignores=[]),'<actual '+name+'>','exec'),self.ns)

    def test_real_pick_invalidation_rebuilds_from_latest_pose_without_rescan(self):
        old=self.pose.copy();self.pose[0,3]+=.03
        def once(name):
            self.calls.append(self.pose.copy())
            if len(self.calls)==1:
                return self.ns['pick']('left',name,other_goal={'idle':1.},expected_pose=old)
            return True
        self.ns['flip_drop_once']=once
        self.assertTrue(self.ns['flip_drop']('round_socket'))
        self.assertEqual(len(self.calls),2)
        self.assertEqual(self.ns['q'],{'observed':1.})
        self.assertTrue(any('rebuild pick and tilt' in line for line in self.ns['out']))

    def test_physical_grasp_failure_is_not_immediately_retried(self):
        def failed(name):self.calls.append(name);return False
        self.ns['flip_drop_once']=failed
        self.assertFalse(self.ns['flip_drop']('round_socket'))
        self.assertEqual(len(self.calls),1)

    def test_repeated_updates_are_bounded_to_two_plans(self):
        def changed(name):
            self.calls.append(name);raise self.ns['ChangedTurnoverPose'](name)
        self.ns['flip_drop_once']=changed
        self.assertFalse(self.ns['flip_drop']('round_socket'))
        self.assertEqual(len(self.calls),2)

    def test_new_flat_pose_returns_to_ordinary_flow(self):
        def changed(name):
            self.calls.append(name);raise self.ns['ChangedTurnoverPose'](name)
        self.ns['flip_drop_once']=changed;self.ns['rest_of']=lambda T:'up'
        self.assertFalse(self.ns['flip_drop']('round_socket'))
        self.assertEqual(len(self.calls),1)

if __name__=='__main__':unittest.main()
