"""The recorded 10 cm socket descent must not be stretched to nine seconds."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import motion
import motion_profile as profile
import robot as RB
from benchkit import Kit


class SocketClock(unittest.TestCase):
    def setUp(self):
        self.r=json.loads((Path(__file__).parent/'fixtures/socket_slow_descent.json').read_text())
        self.q={**RB.WORK,**self.r['wps'][-1]}
        self.down=[{**self.q,**w} for w in self.r['down']]

    def test_recorded_descent_is_fast_with_same_curve_endpoint_and_caps(self):
        legacy=motion.trajectory(self.q,{'left':self.down},check=False,tmin=.4)
        samples=motion.trajectory(self.q,{'left':self.down},check=False,tmin=.4,socket_clock=True)
        self.assertGreater(len(legacy)/60,8.)
        self.assertLess(len(samples)/60,2.)
        names=sorted(samples[0])
        points=np.array([[self.q[n] for n in names]]+[[s[n] for n in names] for s in samples])
        self.assertLessEqual(profile.sampled_scale(points,names,1/60),1.001)
        np.testing.assert_allclose(points[-1],[self.down[-1][n] for n in names])
        xyz=np.array([motion.ik.ee_pose('left',{**self.q,**s})[:3,3] for s in samples])
        line=xyz[-1]-xyz[0];u=(xyz-xyz[0])@line/(line@line)
        self.assertLess(np.linalg.norm(xyz-xyz[0]-u[:,None]*line,axis=1).max(),.0012)

    def test_socket_clock_is_used_for_return_and_keeps_collision_checks(self):
        q={**self.q,**self.down[-1]};up=self.down[::-1][1:]+[self.q]
        with patch.object(motion.collide,'hits',return_value=[]) as check:
            samples=motion.trajectory(q,{'left':up},socket_clock=True,tmin=.25)
        self.assertLess(len(samples)/60,2.)
        self.assertEqual(check.call_count,len(samples))
        with patch.object(motion.collide,'hits',return_value=['held_left_socket | obstacle']):
            self.assertIsNone(motion.trajectory(q,{'left':up},socket_clock=True,tmin=.25))

    def test_near_stationary_cached_corner_does_not_make_arc_clock_slower(self):
        r=json.loads((Path(__file__).parent/'fixtures/socket_clock_corner.json').read_text())
        q={**RB.WORK,**r['start']};wps=[{**q,**w} for w in r['wps']]
        segs={'left':wps,'right':wps}
        arc=motion._sample_path(q,segs,4.5,1/60,0.,14.,continuous=True,arc_length=True)
        result=motion.trajectory(q,segs,check=False,socket_clock=True)
        self.assertGreater(len(arc)/60,20.)
        self.assertLess(len(result)/60,5.)
        names=sorted(result[0]);P=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in result])
        self.assertLessEqual(profile.sampled_scale(P,names,1/60),1.001)

    def test_controller_dispatch_and_playback_do_not_restore_legacy_slowdown(self):
        kit=Kit.__new__(Kit);kit.socket_phase=True;kit.precision_sides=set();kit.loaded_sides=lambda:{'left'}
        kit.plan=lambda fn,*a:getattr(motion,fn)(*a)
        samples=kit._trajectory(self.q,{'left':self.down},tmin=.4,check=False)
        self.assertLess(len(samples)/60,2.)
        kit.note='socket descent';kit.out=[]
        kit.ik=SimpleNamespace(ee_pose=lambda *a:np.eye(4))
        kit.rviz=SimpleNamespace(write=lambda **k:None,snapshot=lambda *a,**k:None)
        ticks=[0]
        kit.bench=SimpleNamespace(world=SimpleNamespace(render=lambda:None),advance=lambda n:ticks.__setitem__(0,ticks[0]+n))
        kit._target=lambda q:None;kit.check=lambda:None
        kit.play(self.q,samples,{})
        self.assertEqual(ticks[0],2*len(samples))
        self.assertIn('arm caps 4.5/14',kit.out[-1])
        kit.socket_phase=False
        legacy=kit._trajectory(self.q,{'left':self.down},tmin=.4,check=False)
        self.assertGreater(len(legacy),len(samples))  # peg/default path clock stays independent

    def test_assembly_drops_time_floors_in_both_phases_with_finite_caps(self):
        kit=Kit.__new__(Kit);kit.socket_phase=True;kit.precision_sides=set();kit.loaded_sides=lambda:set()
        kit.plan=lambda fn,*a:getattr(motion,fn)(*a)
        q={**RB.WORK};goal={**q,'left_arm_0':q['left_arm_0']+.02}
        fast=kit._trajectory(q,{'left':[goal]},tmin=5.,check=False)
        self.assertLess(len(fast)/60,.3)
        np.testing.assert_allclose([fast[-1][n] for n in motion.ik.ARM['left']],
                                   [goal[n] for n in motion.ik.ARM['left']])
        kit.socket_phase=False
        self.assertGreaterEqual(len(kit._trajectory(q,{'left':[goal]},tmin=5.,check=False))/60,5.)
        kit.limit_based_timing=True
        kit.loaded_sides=lambda:{'left'}
        for precision in (False,True):
            with self.subTest(precision=precision):
                kit.precision_sides={'left'} if precision else set()
                samples=kit._trajectory(q,{'left':[goal]},tmin=5.,check=False)
                self.assertLess(len(samples)/60,.5)
                v,a=kit.motion_limits()
                self.assertEqual((v,a),(profile.INSERT_V,profile.INSERT_A) if precision else (profile.LOAD_V,profile.LOAD_A))
                names=sorted(samples[0])
                points=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in samples])
                self.assertLessEqual(profile.sampled_scale(points,names,1/60,v,a),1.001)
                np.testing.assert_allclose(points[-1],[goal[n] for n in names])

    def test_direct_motion_has_finite_caps_without_tick_floor_and_preserves_settling(self):
        kit=Kit.__new__(Kit);kit.socket_phase=True;kit.precision_sides=set();kit.loaded_sides=lambda:set()
        kit.LOOP=[];kit.comp={};kit.check=lambda:None;kit.snapshot=lambda:None
        commands=[];ticks=[0]
        kit._target=lambda q:commands.append(dict(q))
        kit.q_now=lambda:commands[-1]
        kit.bench=SimpleNamespace(world=SimpleNamespace(render=lambda:None),
                                  advance=lambda n:ticks.__setitem__(0,ticks[0]+n))
        q={'left_arm_0':0.,'torso_1':0.,'head_1':0.}
        goal={'left_arm_0':.02,'torso_1':.01,'head_1':.02}
        self.assertEqual(kit.drive(q,goal,600),goal)
        self.assertLess(ticks[0],36)  # the caller's five-second floor must not survive
        self.assertGreater(ticks[0],1)
        names=list(q);points=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in commands])
        self.assertLessEqual(profile.sampled_scale(points,names,1/120),1.001)
        np.testing.assert_allclose(points[-1],[goal[n] for n in names])
        before=ticks[0];kit.drive(goal,goal,30)
        self.assertEqual(ticks[0]-before,30)  # an explicit stationary settle still waits
        kit.socket_phase=False
        before=ticks[0];kit.drive(goal,q,600)
        self.assertEqual(ticks[0]-before,600)
        kit.limit_based_timing=True
        kit.loaded_sides=lambda:{'left'}
        commands.clear();before=ticks[0];kit.drive(q,goal,600)
        self.assertLess(ticks[0]-before,60)
        points=np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in commands])
        self.assertLessEqual(profile.sampled_scale(points,names,1/120,profile.LOAD_V,profile.LOAD_A),1.001)
        before=ticks[0];kit.drive(goal,goal,30)
        self.assertEqual(ticks[0]-before,30)


if __name__=='__main__':unittest.main()
