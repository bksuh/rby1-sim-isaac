"""Offline regression: synchronized retreat/turn must not slow all transport."""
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
from benchkit import Kit


class HandoverTiming(unittest.TestCase):
    def setUp(self):
        self.fixture=json.loads((Path(__file__).parent/'fixtures/handover_transfer.json').read_text())
        self.q=self.fixture['q'];self.segs=self.fixture['segs']
        self.kw=dict(vmax=profile.LOAD_V,amax=profile.LOAD_A,phase_breaks=self.fixture['phase_breaks'])

    def test_transfer_is_fast_without_relaxing_limits_or_losing_endpoints(self):
        old=motion.trajectory(self.q,self.segs,vmax=profile.LOAD_V,amax=profile.LOAD_A,check=False)
        new=motion.trajectory(self.q,self.segs,check=False,**self.kw)
        self.assertGreater(len(old)/60,30)
        self.assertLess(len(new)/60,10)
        self.assertLess(len(new),len(old)/3)
        names=sorted(new[0])
        points=np.array([[self.q[n] for n in names]]+[[s[n] for n in names] for s in new])
        self.assertLessEqual(profile.sampled_scale(points,names,1/60,profile.LOAD_V,profile.LOAD_A),1.001)
        np.testing.assert_allclose([new[-1][n] for n in names],[old[-1][n] for n in names],atol=1e-10)
        # Both arms must still reach the shared boundary together. The receiving
        # arm's deliberately delayed start remains present in the lead phase.
        boundary=self.segs['right'][20]
        boundary_indices=[i for i,s in enumerate(new) if all(abs(s[n]-boundary[n])<1e-10 for n in motion.ik.ARM['right'])]
        self.assertTrue(boundary_indices)
        left_end=self.segs['left'][20]
        self.assertTrue(any(all(abs(new[i][n]-left_end[n])<1e-10 for n in motion.ik.ARM['left']) for i in boundary_indices))
        np.testing.assert_allclose([new[0][n] for n in motion.ik.ARM['right']], [self.q[n] for n in motion.ik.ARM['right']],atol=1e-10)

    def test_collision_checks_cover_both_phases_with_the_held_box(self):
        held={'right':(np.eye(4),(.084,.066,.039))}
        with patch.object(motion.collide,'hits',return_value=[]) as check:
            samples=motion.trajectory(self.q,self.segs,held=held,**self.kw)
            self.assertEqual(check.call_count,len(samples))
            self.assertTrue(all(c.args[1] is held for c in check.call_args_list))
        with patch.object(motion.collide,'hits',return_value=['held_right_socket | obstacle']):
            self.assertIsNone(motion.trajectory(self.q,self.segs,held=held,**self.kw))
            self.assertIn('obstacle',motion.last_hit())

    def test_playback_does_not_stretch_the_fast_path_again(self):
        samples=motion.trajectory(self.q,self.segs,check=False,**self.kw)
        kit=Kit.__new__(Kit);kit.note='socket transport';kit.names=list(self.q);kit.LOOP=[];kit.comp={}
        kit.precision_sides=set();kit.loaded_sides=lambda:{'right'}
        kit.ik=SimpleNamespace(ee_pose=lambda *a:np.eye(4))
        kit.rviz=SimpleNamespace(write=lambda **k:None,snapshot=lambda *a,**k:None)
        ticks=[0];commands=[]
        kit.bench=SimpleNamespace(world=SimpleNamespace(render=lambda:None),advance=lambda n:ticks.__setitem__(0,ticks[0]+n))
        kit._target=lambda q:commands.append(q)
        kit.check=lambda:None
        final=kit.play(self.q,samples,{})
        self.assertEqual(ticks[0],2*len(samples))
        self.assertEqual(len(commands),len(samples))
        for name in samples[-1]:self.assertAlmostEqual(final[name],samples[-1][name])

    def test_invalid_phase_pairing_is_rejected(self):
        bad={**self.segs,'right':self.segs['right'][:-1]}
        with self.assertRaisesRegex(ValueError,'equal paired'):
            motion.trajectory(self.q,bad,check=False,**self.kw)

    def test_socket_transfer_and_playback_use_the_same_normal_caps(self):
        kit=Kit.__new__(Kit);kit.note='socket transport';kit.socket_phase=True
        kit.precision_sides=set();kit.loaded_sides=lambda:{'right'}
        kit.plan=lambda fn,*args:getattr(motion,fn)(*args)
        samples=kit._trajectory(self.q,self.segs,held={'right':(np.eye(4),(.084,.066,.039))},
                                check=False,phase_breaks=self.fixture['phase_breaks'],normal_phases=(0,))
        loaded=motion.trajectory(self.q,self.segs,check=False,normal_phases=(0,),**self.kw)
        self.assertLess(len(samples),len(loaded))
        kit.ik=SimpleNamespace(ee_pose=lambda *a:np.eye(4))
        kit.rviz=SimpleNamespace(write=lambda **k:None,snapshot=lambda *a,**k:None)
        ticks=[0];commands=[]
        kit.bench=SimpleNamespace(world=SimpleNamespace(render=lambda:None),advance=lambda n:ticks.__setitem__(0,ticks[0]+n))
        kit._target=lambda q:commands.append(q);kit.check=lambda:None
        final=kit.play(self.q,samples,{})
        self.assertEqual(ticks[0],2*len(samples))  # playback must not reapply the loaded limiter
        self.assertEqual(final,{**self.q,**samples[-1]})
        names=sorted(samples[0])
        points=np.array([[self.q[n] for n in names]]+[[q[n] for n in names] for q in commands])
        self.assertLessEqual(profile.sampled_scale(points,names,1/60,profile.ARM_V,profile.ARM_A),1.001)

    def test_handover_uses_normal_finite_caps_and_transport_keeps_loaded_caps(self):
        cut=self.fixture['phase_breaks'][0]
        lead={s:path[:cut] for s,path in self.segs.items()}
        normal=motion._sample_path(self.q,lead,profile.ARM_V,1/60,0.,profile.ARM_A,continuous=True)
        self.assertGreater(len(normal)/60,.5)  # the old unrestricted path took only .35 s
        names=sorted(normal[0])
        points=np.array([[self.q[n] for n in names]]+[[s[n] for n in names] for s in normal])
        self.assertLessEqual(profile.sampled_scale(points,names,1/60,profile.ARM_V,profile.ARM_A),1.001)
        mixed=motion.trajectory(self.q,self.segs,check=False,normal_phases=(0,),**self.kw)
        self.assertEqual(mixed[:len(normal)],normal)
        travel=mixed[len(normal):]
        P=np.array([[s[n] for n in names] for s in travel])
        self.assertLessEqual(profile.sampled_scale(P,names,1/60,profile.LOAD_V,profile.LOAD_A),1.001)

    def test_scope_restores_loaded_limits_and_playback_prevents_abrupt_motion(self):
        kit=Kit.__new__(Kit)
        kit.note='handover test'
        kit.precision_sides=set();kit.loaded_sides=lambda:{'right'}
        kit.ik=SimpleNamespace(ee_pose=lambda *a:np.eye(4))
        kit.rviz=SimpleNamespace(write=lambda **k:None,snapshot=lambda *a,**k:None)
        ticks=[0];commands=[]
        kit.bench=SimpleNamespace(world=SimpleNamespace(render=lambda:None),advance=lambda n:ticks.__setitem__(0,ticks[0]+n))
        kit._target=lambda q:commands.append(q);kit.check=lambda:None
        samples=[{'left_arm_0':.5},{'left_arm_0':1.}]
        with self.assertRaisesRegex(RuntimeError,'stop'):
            with kit.normal_handover():
                self.assertEqual(kit.motion_limits(),(profile.ARM_V,profile.ARM_A))
                kit.play({'left_arm_0':0.},samples,{})
                self.assertGreater(ticks[0],4)
                P=np.array([[0.]]+[[q['left_arm_0']] for q in commands])
                self.assertLessEqual(profile.sampled_scale(P,['left_arm_0'],1/60,profile.ARM_V,profile.ARM_A),1.001)
                raise RuntimeError('stop')
        self.assertEqual(kit.motion_limits(),(profile.LOAD_V,profile.LOAD_A))

    def test_normal_speed_has_finite_arm_and_torso_caps_and_preserves_fingers(self):
        names=['left_arm_0','torso_1','gripper_finger_l1']
        v,a=profile.limits(names)
        np.testing.assert_allclose(v[:2],[4.5,1.8])
        np.testing.assert_allclose(a[:2],[14.,5.])
        self.assertEqual(v[2],profile.FINGER_V)
        path=profile.limit_samples(dict.fromkeys(names,0.),[dict(zip(names,[1.,.5,-.049]))])
        P=np.array([[0.,0.,0.]]+[[s[n] for n in names] for s in path])
        self.assertLessEqual(profile.sampled_scale(P,names,1/60),1.001)

    def test_handover_keeps_curobo_timestamps_instead_of_compressing_waypoints(self):
        kit=Kit.__new__(Kit);kit.ARM={'left':['left_arm_0'],'right':['right_arm_0']};kit.cu_ms=[]
        kit.wait=lambda fn,*args:fn(*args)
        q={'left_arm_0':0.,'right_arm_0':0.}
        P=np.linspace(0.,1.,41)[:,None]
        with kit.normal_handover(),patch('curobo_client.plan_js',return_value=(['left_arm_0'],.05,P,1.)):
            samples=kit.traj(q,{'left_arm_0':1.})
        self.assertAlmostEqual((len(samples)-2)/60,2.)
        self.assertAlmostEqual(samples[-1]['left_arm_0'],1.)


if __name__=='__main__':unittest.main()
