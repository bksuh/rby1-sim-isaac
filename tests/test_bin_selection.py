import json
from pathlib import Path
import sys
import threading
import time
import unittest
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import bin_slots as slots
import placement_prefetch as prefetch
from socket_priority import remaining_are_sideways


class BinSelection(unittest.TestCase):
    def test_seven_candidates_without_top_corners_with_back_row_rotated_inside_bin(self):
        self.assertEqual(len(slots.SLOTS),7)
        self.assertEqual(len(slots.available()),7)
        self.assertFalse({'Top-left','Top-right'} & slots.SLOTS.keys())
        for name,xy in slots.SLOTS.items():
            T = slots.pose(xy)
            np.testing.assert_allclose(T[:3,:3].T@T[:3,:3],np.eye(3),atol=1e-12)
            self.assertAlmostEqual(abs(T[1,0]),1 if name.startswith('Top-') else 0)
            self.assertTrue(slots.aligned(T,xy))

    def test_midpoints_are_alternatives_not_independent_capacity(self):
        used = [slots.SLOTS['Top-middle']]
        names = {slots.name_of(xy) for xy in slots.available(used)}
        self.assertFalse({'Top-middle','Top-left-middle','Top-right-middle'} & names)
        self.assertEqual(names,{'left','left2','right','right2'})
        used = [slots.SLOTS['Top-right-middle']]
        names = {slots.name_of(xy) for xy in slots.available(used)}
        self.assertFalse({'Top-middle','Top-right-middle'} & names)
        self.assertIn('Top-left-middle',names)

    def test_actual_placed_pose_and_jaw_clearance_filter_candidates(self):
        T = slots.pose(slots.SLOTS['Top-left-middle'],release=0)
        names = {slots.name_of(xy) for xy in slots.available(occupied=[T])}
        self.assertNotIn('Top-left-middle',names)
        self.assertNotIn('Top-middle',names)
        # A body fits beside another body, but the opening jaw needs more room.
        a,b = slots.SLOTS['Top-left-middle'],slots.SLOTS['Top-right-middle']
        self.assertIn(b,slots.available([a]))
        self.assertNotIn(b,slots.available([a],width=.084))

    def test_time_cost_uses_joint_limits_and_cached_detours(self):
        q = {'left_arm_0':0.,'torso_1':0.}
        arm = {**q,'left_arm_0':1.}
        torso = {**q,'torso_1':1.}
        self.assertLess(slots.travel_seconds(q,arm),slots.travel_seconds(q,torso))
        detour = [{**q,'left_arm_0':-1.},arm]
        self.assertGreater(slots.travel_seconds(q,arm,detour),slots.travel_seconds(q,arm))
        # Rank with the socket controller's normal arm caps, not the peg's loaded caps.
        self.assertAlmostEqual(slots.travel_seconds(q,arm),np.sqrt(5.774/14.))
        self.assertAlmostEqual(slots.travel_seconds(q,torso),np.sqrt(5.774/5.))

    def test_fastest_pair_never_assigns_same_or_overlapping_space(self):
        a,b,c = (slots.SLOTS[n] for n in ('Top-middle','Top-right-middle','left2'))
        options = {'left':[{'slot':a,'seconds':.1},{'slot':c,'seconds':.8}],
                   'right':[{'slot':a,'seconds':.1},{'slot':b,'seconds':.2}]}
        ranked = slots.paired_options(options,{'left':.084,'right':.084})
        self.assertTrue(ranked)
        self.assertEqual(ranked[0][1]['left']['slot'],c)
        for _,pair in ranked:
            self.assertTrue(slots.pair_clear(pair['left']['slot'],.084,pair['right']['slot'],.084))

    def test_prefetch_never_waits_for_pending_calculation_or_queues_more(self):
        entered = threading.Event(); release = threading.Event(); snapshots = []
        def solve(ik,side,q,held,*args):
            snapshots.append((q,held))
            entered.set();release.wait(2)
            return [{'slot':slots.SLOTS['left'],'yaw':0.,'q':q,'seconds':1.}]
        worker = prefetch.PlacementPrefetch(ik=object())
        with patch.object(prefetch,'solve_seeds',side_effect=solve):
            try:
                q={'left_arm_0':1.};held=np.eye(4)
                self.assertTrue(worker.submit('part','left',q,held,[],{},{}))
                self.assertTrue(entered.wait(1))
                q['left_arm_0']=9.;held[0,3]=9.
                start=time.monotonic()
                self.assertEqual(worker.take('part','left'),[])
                self.assertLess(time.monotonic()-start,.1)
                self.assertFalse(worker.submit('other','left',q,held,[],{},{}))
                self.assertEqual(snapshots[0][0]['left_arm_0'],1.)
                self.assertEqual(snapshots[0][1][0,3],0.)
                release.set();worker.future.result(timeout=2)
                self.assertEqual(worker.take('wrong','left'),[])
                self.assertEqual(len(worker.take('part','left')),1)
                self.assertEqual(worker.take('part','left'),[])
            finally:
                release.set();worker.close()

    def test_worker_has_private_pinocchio_data(self):
        import ik
        worker_ik = prefetch.private_ik()
        if ik._pin is not None:
            self.assertIsNot(worker_ik._DATA,ik._DATA)
            self.assertIsNot(worker_ik._MODEL,ik._MODEL)

    def test_lookup_endpoints_match_their_slot_and_respect_joint_limits(self):
        import ik,grasp,robot as RB
        table=json.loads((ROOT/'final/canned/slot_ik.json').read_text())
        for key,row in table.items():
            side,xy,yaw,axis=key.split('|');xy=tuple(map(float,xy.split(',')))
            # Historical keys round pi to two decimals; recover the canonical yaw.
            yaw=min(slots.yaws(xy),key=lambda v:abs(v-float(yaw)))
            R=slots.pose(xy,yaw)[:3,:3]
            target=grasp._ee(R[:,0 if axis=='x' else 1],np.array([0,0,-1]),
                            np.array([*xy,slots.FLOOR+.012+.037]),0.)
            actual=ik.ee_pose(side,{**RB.WORK,**row})
            self.assertLess(np.linalg.norm(actual[:3,3]-target[:3,3]),.001,key)
            angle=np.arccos(np.clip((np.trace(actual[:3,:3].T@target[:3,:3])-1)/2,-1,1))
            self.assertLess(angle,np.radians(.5),key)
            for name,value in row.items():
                self.assertGreaterEqual(value,ik.LIMITS[name][0],key)
                self.assertLessEqual(value,ik.LIMITS[name][1],key)

    def test_placement_collision_failure_has_no_unchecked_fallback(self):
        # Exercise the exact helper called by place/place_both, without importing
        # Isaac or executing the surrounding mission.
        import ast
        from types import SimpleNamespace
        from unittest.mock import Mock
        tree=ast.parse((ROOT/'final/socketflow.py').read_text())
        node=next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='slot_path')
        space={};exec(compile(ast.Module(body=[node],type_ignores=[]),'<slot_path>','exec'),space)
        for hit in ('arm | torso','held_left_socket | obst_round_socket'):
            tight=[False];changes=[];log=[]
            def plan(op,*args):
                if op=='last_hit':return hit
                if op=='get_tight':return tight[0]
                if op=='set_tight':tight[0]=args[0];changes.append(args[0])
            kit=SimpleNamespace(_trajectory=Mock(return_value=None),plan=plan)
            space.update(kit=kit,out=log)
            self.assertIsNone(space['slot_path']({}, {'left':[{}]}, {'left':object()}))
            self.assertFalse(tight[0])
            self.assertEqual(kit._trajectory.call_count,2 if 'held_' in hit else 1)
            self.assertTrue(log[0].startswith('SLOT PATH REJECTED'))
            self.assertTrue(all(c.kwargs.get('check',True) for c in kit._trajectory.call_args_list))


class SocketPhaseRule(unittest.TestCase):
    def test_only_remaining_parts_count_not_just_sideways_subset(self):
        names=list('abcde')
        self.assertTrue(remaining_are_sideways(names,list('abc'),{'d':'side','e':'side'}))
        self.assertTrue(remaining_are_sideways(names,list('abcd'),{'e':'side'}))
        self.assertFalse(remaining_are_sideways(names,list('ab'),{'c':'up','d':'side','e':'side'}))

    def test_standing_unknown_held_or_no_placed_socket_do_not_trigger(self):
        names=list('abcde');placed=list('abc')
        for other in ('up','down','standing','unseen',None):
            self.assertFalse(remaining_are_sideways(names,placed,{'d':'side','e':other}))
        self.assertFalse(remaining_are_sideways(names,placed,{'d':'side','e':'side'},held={'d'}))
        self.assertFalse(remaining_are_sideways(['a','b'],[],{'a':'side','b':'side'}))

    def test_side_limit_zero_disables_and_counts_all_remaining(self):
        names=list('abcde');rest={'c':'side','d':'side','e':'side'}
        self.assertFalse(remaining_are_sideways(names,list('abcd'),rest,limit=0))
        self.assertFalse(remaining_are_sideways(names,list('abc'),rest,limit=1))
        self.assertTrue(remaining_are_sideways(names,list('abcd'),rest,limit=1))
        self.assertTrue(remaining_are_sideways(names,list('ab'),rest,limit=3))
        self.assertFalse(remaining_are_sideways(names,list('ab'),{**rest,'c':'down'},limit=3))


if __name__ == '__main__':
    unittest.main()
