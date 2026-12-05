"""Replay the seed-8 Top goal: repair the idle arm before expensive route search."""
import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import ik,motion,bin_slots
import placement_targets

class PlacementTargets(unittest.TestCase):
    def setUp(self):
        self.r=json.loads((Path(__file__).parent/'fixtures/top_bin_failure.json').read_text())
        motion.set_obstacles(self.r['scene'])
        self.q=self.r['q'];self.goal=self.r['goal'];self.side=self.r['side']
        self.E=ik.ee_pose(self.side,self.goal);self.E[2,3]-=.1
        sol=ik.solve(self.side,self.E,self.goal)
        self.assertIsNotNone(sol)
        self.goal={**self.goal,**sol}
        self.held=np.array(self.r['held']);T=np.eye(4);T[2,3]=.0195
        self.box={self.side:(self.held@T,(.084,.066,.039))}

    def tearDown(self):
        motion.set_obstacles({})

    def test_repair_keeps_idle_hand_in_world_and_active_socket_goal(self):
        rows=placement_targets.prepare(motion,self.side,self.q,[(0,self.goal,self.E)],self.box)
        self.assertTrue(rows)
        corrected=[r for r in rows if r['parking']=='current world pose']
        self.assertTrue(corrected)
        for row in corrected:
            np.testing.assert_allclose(ik.ee_pose('left',row['q'])[:3,3],ik.ee_pose('left',self.q)[:3,3],atol=.0006)
            np.testing.assert_allclose(ik.ee_pose(self.side,row['q']),self.E,atol=.001)
            self.assertEqual(row['q']['torso_1'],self.goal['torso_1'])
            self.assertEqual(row['up'][-1]['left_arm_0'],row['q']['left_arm_0'])
            motion.set_tight(True)
            try:
                self.assertFalse(motion.hits(row['q'],self.box))
                self.assertFalse(motion.hits(row['up'][-1],self.box))
            finally:
                motion.set_tight(False)

    def test_held_other_arm_is_never_reparked(self):
        rows=placement_targets.prepare(motion,self.side,self.q,[(0,self.goal,self.E)],self.box,other_fixed=True)
        for row in rows:
            self.assertEqual(row['parking'],'unchanged')
            for n in ik.ARM['left']:self.assertEqual(row['q'][n],self.goal[n])

    def test_batched_endpoint_mask_filters_before_route_and_retains_fast_alternative(self):
        rows=[{'index':0,'q':{'x':1},'up':[{'x':2}],'seconds':.1},
              {'index':0,'q':{'x':3},'up':[{'x':4}],'seconds':.2},
              {'index':1,'q':{'x':5},'up':[{'x':6}],'seconds':.3}]
        calls=[]
        def valid(qs):calls.append(qs);return [True,False,True,True,False,True]
        self.assertEqual(placement_targets.feasible(rows,valid),[rows[1]])
        self.assertEqual(len(calls),1)
        self.assertEqual(len(calls[0]),6)
        self.assertEqual(placement_targets.feasible(rows,lambda qs:None),[])

    def test_failed_physical_placement_retries_from_measured_retract_without_replaying_handover(self):
        import ast, copy, tempfile
        from types import SimpleNamespace
        tree=ast.parse((ROOT/'final/socketflow.py').read_text())
        place=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='place')
        loop=next(n for n in place.body if isinstance(n,ast.For) and isinstance(n.target,ast.Tuple)
                  and any(isinstance(x,ast.Name) and x.id=='parking' for x in n.target.elts))
        wrapper=ast.parse('def replay():\n    global q, q_s, lead, home_route, home_checked, execution_seconds, route_calls, held_boxes').body[0]
        wrapper.body.append(copy.deepcopy(loop));ast.fix_missing_locations(wrapper)
        row=placement_targets.prepare(motion,self.side,self.q,[(0,self.goal,self.E)],self.box)[0]
        goal,up=row['q'],row['up'];slot=tuple(self.r['slot']);T=bin_slots.pose(slot,self.r['yaw'])
        measured={**up[-1], 'right_arm_0':up[-1]['right_arm_0']+.01}
        stopped=T.copy();stopped[2,3]+=.071
        attempted=[]
        class RetryObserved(Exception):pass
        def route(q,goal,*args):
            attempted.append(dict(q))
            if len(attempted)==2:raise RetryObserved()
            return [up[-1]]
        kit=SimpleNamespace(ARM=ik.ARM,slot_route=route,note='',
            play=lambda q,samples,*a,**k:{**q,**samples[-1]},arrive=lambda *a,**k:None,
            closed=lambda *a:{},opened=lambda *a:{},
            true_T=lambda *a:stopped.copy(),
            move=lambda *a,**k:up[-1],q_now=lambda:dict(measured))
        candidate=(1.,slot,self.r['yaw'],T,self.E,'test',goal,up,'current world pose')
        with tempfile.TemporaryDirectory() as tmp:
            space=dict(np=np,json=json,ik=ik,RB=__import__('robot'),bin_slots=bin_slots,time=__import__('time'),
                prepared=[candidate,candidate],ROUTES={},ROUTES_F=Path(tmp)/'routes.json',
                kit=kit,side=self.side,other='left',name='keyed_socket',width=.084,
                q=dict(self.q),q_s=dict(self.q),lead={'left':[dict(self.q)],'right':[dict(self.q)]},
                home_route=None,home_checked=False,route_calls=0,execution_seconds=0.,selection_started=__import__('time').perf_counter(),
                TORSO_KEYS=list(motion.TORSO),out=[],held=self.held,held_boxes=self.box,HOLD={'keyed_socket':(self.side,self.held)},
                holding=lambda *a:True,confirm_placement=lambda q,*a:(q,{}),
                slot_path=lambda q,segs,*a,**k:list(segs.values())[0],slot_hud=lambda *a,**k:None)
            exec(compile(ast.Module(body=[wrapper],type_ignores=[]),'<actual placement retry>','exec'),space)
            with self.assertRaises(RetryObserved):space['replay']()
            self.assertEqual(attempted[1],measured)
            self.assertEqual(space['q'],measured)
            self.assertEqual(space['lead'],{})
            self.assertFalse(space['home_checked'])
            self.assertTrue(any('SLOT RETRY' in line for line in space['out']))

if __name__=='__main__':unittest.main()
