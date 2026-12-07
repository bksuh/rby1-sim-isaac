"""Exercise the actual socket scheduling loops with deterministic pick/place doubles."""
import ast
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import Mock
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'final'))
import socket_priority
from socket_retry import DeferredRetries


def run_flow(box, side, rests, on_place=None, fail_once=(), fail_always=(), fresh=True, background=False, audit=None,
             tip_failure=None):
    source=ast.parse((ROOT/'final/socketflow.py').read_text())
    body=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='_run').body
    start=next(i for i,n in enumerate(body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='socks' for t in n.targets))
    end=next(i for i in range(start,len(body)) if isinstance(body[i],ast.ImportFrom) and body[i].module=='scipy.optimize')
    fn=ast.parse('def flow():\n    q = {}\n').body[0]
    fn.body+=body[start:end]+ast.parse('return in_bin, side_only_finish, flips').body
    poses={}
    for i,rest in enumerate(rests):
        T=np.eye(4);T[1,3]=i*.1;T[2,2]={'up':1.,'down':-1.,'side':0.,'standing':.5}[rest]
        poses[f'{i}_socket']=T
    kit=SimpleNamespace(PARTS=list(poses),true_T=poses.__getitem__,ARM={'left':[],'right':[]},
                        go=lambda q,*a:(q,True),opened=lambda s:{})
    picks=[];placed=[];retries=DeferredRetries();observed_at={};events=[]
    def pick(arm,name,**kwargs):
        assert name not in retries.blocked, 'deferred socket was retried early'
        picks.append(name);events.append(('pick',name,poses[name][0,3]))
        if name in fail_always or (name in fail_once and picks.count(name)==1):
            retries.defer(name,1.)
            return None
        return 'x',.084,np.eye(4)
    def place(arm,name,*args):
        placed.append(name)
        if on_place is not None:on_place(name,poses)
        if background:
            for failed in retries.pending:
                observed_at[failed]=2.
                poses[failed][0,3]=.02
        return True
    def scan(*args,**kwargs):
        events.append(('scan',list(placed)))
        if fresh:
            for name in retries.pending:
                observed_at[name]=2.
                poses[name][0,3]=.02
    look=Mock(side_effect=scan)
    pair=Mock(return_value=None)
    def tip(name):
        if tip_failure is None:
            return False
        assert name not in retries.blocked
        events.append(('tip',name))
        if name==tip_failure and name not in retries.failures:
            retries.defer(name,1.)
            return False
        poses[name][2,2]=1.
        return True
    flip=Mock(side_effect=tip)
    env=dict(np=np,socket_priority=socket_priority,kit=kit,PEGTEST=False,EST=poses,HOLD={},
             GOAL=box or 5,side_limit=side,head_checkpoint=lambda:[],out=[],
             rest_of=lambda T:{1.:'up',-1.:'down',0.:'side',.5:'standing'}[T[2,2]],
             free_of=lambda *a:[(0.,0.)],pick_both=pair,can_place=lambda *a:object(),
             pick=pick,place=place,head_consume=lambda *a:None,flip_drop=flip,
             HOME_KEYS=[],RB=SimpleNamespace(WORK={}),retries=retries,observed_at=observed_at,
             SLIPPED=set(),look=look,LAST_TILT=[None],
             job={'pegs':0},SCAN_P={})                              # socket scheduling alone: the peg-aware choice is off without pegs
    exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),'socketflow scheduling','exec'),env)
    result=env['flow']()
    if audit is not None:audit.update(events=events,look=look,retries=retries)
    return result,picks,placed,pair,flip


class SocketPhaseFlow(unittest.TestCase):
    def test_newly_flat_socket_is_picked_before_retrying_impossible_tip(self):
        def knocked(name,poses):
            if name=='1_socket':poses['0_socket'][2,2]=1.
        (inside,skipped,flips),picks,placed,pair,flip=run_flow(2,0,['side','up','side','side','side'],knocked)
        self.assertEqual(inside,['1_socket','0_socket'])
        flip.assert_not_called()

    def test_first_pick_consumes_update_and_discards_cached_grasp(self):
        source=ast.parse((ROOT/'final/socketflow.py').read_text())
        run=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
        pick=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='pick')
        factory=ast.parse('def factory():\n    q = {}\n    return pick\n').body[0]
        factory.body.insert(1,pick)
        plan=Mock(return_value=None);consume=Mock(return_value=[{'name':'round_socket'}])
        env={'kit':SimpleNamespace(obstacles=Mock(),ARM={'left':[],'right':[]}),
             'RB':SimpleNamespace(WORK={}), 'head_consume':consume,'grasp_plan':plan,'out':[],
             'retries':DeferredRetries()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[factory],type_ignores=[])),'socket pick','exec'),env)
        self.assertIsNone(env['factory']()('left','round_socket',first=object()))
        consume.assert_called_once_with('round_socket');plan.assert_called_once()

    def test_observation_arriving_during_approach_replans_without_descending_or_closing(self):
        source=ast.parse((ROOT/'final/socketflow.py').read_text())
        run=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
        pick=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='pick')
        factory=ast.parse('def factory():\n    q = {}\n    return pick\n').body[0]
        factory.body.insert(1,pick)
        T=np.eye(4);choice=('x',.084,T,T,{},0.)
        plan=Mock(side_effect=[choice,None]);changed=Mock(side_effect=[False,True])
        kit=SimpleNamespace(obstacles=Mock(),ARM={'left':[],'right':[]},
            go=Mock(return_value=({},True)),comp={},arrive=Mock(),q_now=lambda:{},straight=Mock(),drive=Mock())
        touch=Mock()
        env={'kit':kit,'RB':SimpleNamespace(WORK={}), 'head_consume':lambda *a:[],
             'grasp_plan':plan,'out':[],'plan_updated':changed,'grasp_audit':Mock(),
             'arm_goal':lambda *a:{},'ajar':lambda *a:{},'PICK_GAP':.01,'head_touch':touch,
             'retries':DeferredRetries()}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[factory],type_ignores=[])),'socket pick','exec'),env)
        self.assertIsNone(env['factory']()('left','round_socket'))
        kit.go.assert_called_once();kit.straight.assert_not_called();kit.drive.assert_not_called();touch.assert_not_called()
        self.assertEqual(changed.call_args.args[2],'approach')

    def test_box_one_does_not_start_a_two_part_pick(self):
        (inside,skipped,flips),picks,placed,pair,flip=run_flow(1,0,['up']*5)
        self.assertEqual(len(inside),1);self.assertEqual(picks,placed)
        pair.assert_not_called();flip.assert_not_called()
        self.assertFalse(skipped)

    def test_exact_box_goal_and_zero_means_all_five(self):
        for box,count in ((2,2),(3,3),(4,4),(5,5),(0,5)):
            with self.subTest(box=box):
                (inside,skipped,flips),picks,placed,pair,flip=run_flow(box,0,['up']*5)
                self.assertEqual(len(inside),count);self.assertEqual(len(picks),count)
                self.assertFalse(skipped);flip.assert_not_called()

    def test_side_skips_only_when_all_remaining_fit_limit(self):
        (inside,skipped,flips),*_=run_flow(0,2,['up']*3+['side']*2)
        self.assertEqual(len(inside),3);self.assertTrue(skipped);self.assertEqual(flips,0)
        for limit in (0,1):
            (inside,skipped,flips),picks,placed,pair,flip=run_flow(0,limit,['up']*3+['side']*2)
            self.assertFalse(skipped);self.assertGreater(flip.call_count,0)

    def test_failed_pick_waits_until_other_sockets_then_uses_new_pose(self):
        audit={}
        (inside,_,_),picks,placed,*_=run_flow(0,0,['up']*5,fail_once={'0_socket'},audit=audit)
        self.assertEqual(picks,['0_socket','1_socket','2_socket','3_socket','4_socket','0_socket'])
        self.assertEqual(inside,placed)
        self.assertEqual(placed,['1_socket','2_socket','3_socket','4_socket','0_socket'])
        audit['look'].assert_called_once()
        self.assertEqual(audit['events'][-2],('scan',placed[:-1]))
        self.assertEqual(audit['events'][-1],('pick','0_socket',.02))

    def test_post_failure_background_observation_avoids_extra_scan(self):
        audit={}
        (_,_,_),picks,placed,*_=run_flow(0,0,['up']*5,fail_once={'0_socket'},background=True,audit=audit)
        self.assertEqual(placed[-1],'0_socket');self.assertEqual(len(picks),6)
        audit['look'].assert_not_called()

    def test_no_fresh_pose_means_no_stale_retry(self):
        audit={}
        (inside,_,_),picks,*_=run_flow(0,0,['up']*5,fail_once={'0_socket'},fresh=False,audit=audit)
        self.assertEqual(picks.count('0_socket'),1);self.assertEqual(len(inside),4)
        audit['look'].assert_called_once()
        self.assertIn('0_socket',audit['retries'].blocked)

    def test_second_physical_failure_exhausts_retry(self):
        audit={}
        (inside,_,_),picks,*_=run_flow(0,0,['up']*5,fail_always={'0_socket'},audit=audit)
        self.assertEqual(picks.count('0_socket'),2);self.assertEqual(len(inside),4)
        self.assertFalse(audit['retries'].pending)
        audit['look'].assert_called_once()

    def test_box_limit_stops_without_recovery_scan(self):
        audit={}
        (inside,_,_),picks,*_=run_flow(1,0,['up']*5,fail_once={'0_socket'},audit=audit)
        self.assertEqual(inside,['1_socket']);self.assertEqual(picks,['0_socket','1_socket'])
        audit['look'].assert_not_called()

    def test_failed_standing_pick_waits_for_other_standing_socket_too(self):
        audit={}
        (inside,_,_),_,placed,*_=run_flow(0,0,['standing','standing','up','up','up'],
                                          tip_failure='0_socket',audit=audit)
        self.assertEqual(placed,['2_socket','3_socket','4_socket','1_socket','0_socket'])
        self.assertEqual([e for e in audit['events'] if e[0]=='tip'],
                         [('tip','0_socket'),('tip','1_socket'),('tip','0_socket')])
        self.assertEqual(len(inside),5)

    def test_actual_pick_defers_slip_after_release_without_second_grasp(self):
        source=ast.parse((ROOT/'final/socketflow.py').read_text())
        run=next(n for n in source.body if isinstance(n,ast.FunctionDef) and n.name=='_run')
        pick=next(n for n in run.body if isinstance(n,ast.FunctionDef) and n.name=='pick')
        factory=ast.parse('def factory():\n    q = {}\n    return pick\n').body[0]
        factory.body.insert(1,pick)
        T=np.eye(4);choice=('y',.066,T,T,{},0.)
        plan=Mock(return_value=choice);defer=Mock()
        kit=SimpleNamespace(obstacles=Mock(),ARM={'left':[],'right':[]},
            go=Mock(return_value=({},True)),comp={},arrive=Mock(),
            q_now=lambda:{'l1':-.026,'l2':.025},straight=Mock(return_value=({},True)),
            drive=Mock(return_value={}),plan=Mock(return_value=[{}]),closed=lambda *a:{},opened=lambda *a:{})
        env={'kit':kit,'RB':SimpleNamespace(WORK={},FINGERS={'left':('l1','l2')}),
             'head_consume':lambda *a:[],'grasp_plan':plan,'out':[],'plan_updated':lambda *a:False,
             'grasp_audit':Mock(),'arm_goal':lambda *a:{},'ajar':lambda *a:{},'PICK_GAP':.01,
             'head_touch':Mock(),'retries':DeferredRetries(),'np':np,'inv':np.linalg.inv,
             'ik':SimpleNamespace(ee_pose=lambda *a:T.copy()),'bench':SimpleNamespace(advance=Mock()),
             'centre_socket':Mock(),'est_T':lambda *a:T.copy(),'holding':lambda *a:False,
             'grasp':SimpleNamespace(WIDTH={'socket':{'x':.084,'y':.066}}),'SLIPPED':set(),
             'defer_socket_retry':defer}
        exec(compile(ast.fix_missing_locations(ast.Module(body=[factory],type_ignores=[])),'socket pick','exec'),env)
        self.assertIsNone(env['factory']()('left','d_flat_socket'))
        plan.assert_called_once()
        defer.assert_called_once_with('d_flat_socket','grasp did not hold after lift')
        self.assertEqual(kit.drive.call_count,2)  # close, then release; no immediate second closure


if __name__=='__main__':unittest.main()
