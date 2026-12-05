import sys
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT/'final'), str(ROOT/'runtime/course/sim')]
import motion_profile as profile
from benchkit import Kit


class TurboMotion(unittest.TestCase):
    def test_curobo_locked_head_does_not_stretch_the_arm_path(self):
        kit=Kit.__new__(Kit);kit.ARM={'left':['left_arm_0'],'right':['right_arm_0']};kit.cu_ms=[]
        kit.wait=lambda fn,*args:fn(*args)
        q={'left_arm_0':0.,'right_arm_0':0.,'head_1':.8,'torso_0':.01}
        names=['left_arm_0','head_1','torso_0','left_wheel']
        P=np.column_stack((.1*profile.smooth(np.linspace(0,1,17)),np.full(17,.36),np.zeros(17),np.zeros(17)))
        with patch('curobo_client.plan_js',return_value=(names,1/60,P,1.)):
            samples=kit.traj(q,{'left_arm_0':.1})
        self.assertTrue(all(s['head_1']==.8 and s['torso_0']==.01 for s in samples))
        self.assertTrue(all('left_wheel' not in s for s in samples))
        result=profile.limit_samples(q,samples,v=profile.LOAD_V,a=profile.LOAD_A)
        self.assertLess(len(result)/60,1.)
        self.assertAlmostEqual(result[-1]['left_arm_0'],.1)

    def test_loaded_insertion_and_torso_have_distinct_limits(self):
        kit = Kit.__new__(Kit)
        kit.precision_sides = set()
        kit.loaded_sides = lambda: set()
        self.assertEqual(kit.motion_limits(), (4.5, 14.))
        self.assertEqual(kit.motion_limits({'left': object()}), (2.55, 6.8))
        kit.loaded_sides = lambda: {'right'}
        self.assertEqual(kit.motion_limits(), (2.55, 6.8))
        kit.precision_sides.add('right')
        self.assertEqual(kit.motion_limits(), (.72, 2.4))
        self.assertGreater(profile.duration([[0], [1]], ['torso_1']),
                           profile.duration([[0], [1]], ['left_arm_0']))

    def test_irregular_waypoint_trajectory_obeys_velocity_and_acceleration(self):
        import motion
        names = motion.ik.ARM['left']+motion.TORSO
        q = dict.fromkeys(names, 0.)
        points = [{**q, 'left_arm_0': x, 'torso_1': y}
                  for x, y in ((.7, .12), (.71, .3), (-.1, .02))]
        for v, a in ((4.5, 14), (2.55, 6.8), (.72, 2.4)):
            samples = motion.trajectory(q, {'left': points}, vmax=v, amax=a, check=False)
            positions = np.array([[q[n] for n in names]]+[[s[n] for n in names] for s in samples])
            self.assertLessEqual(profile.sampled_scale(positions, names, 1/60, v, a), 1.001)
            np.testing.assert_allclose(positions[-1], [points[-1][n] for n in names])
            self.assertTrue(np.isfinite(positions).all())

    def test_socket_phase_keeps_normal_caps_for_both_loaded_arms_then_restores_pegs(self):
        kit = Kit.__new__(Kit)
        kit.precision_sides = set()
        kit.socket_phase = True
        for loaded in (set(), {'left'}, {'right'}, {'left', 'right'}):
            kit.loaded_sides = lambda: loaded
            self.assertEqual(kit.motion_limits(), (4.5, 14.))
            self.assertEqual(kit.motion_limits({'left': object()}), (4.5, 14.))
        kit.socket_phase = False
        self.assertEqual(kit.motion_limits(), (2.55, 6.8))
        kit.precision_sides.add('left')
        self.assertEqual(kit.motion_limits(), (.72, 2.4))

    def test_curobo_samples_are_limited_during_playback(self):
        samples = [{'left_arm_0': x} for x in (.0, .3, .31, .6, .6)]
        result = profile.limit_samples({'left_arm_0': 0.}, samples, v=profile.LOAD_V, a=profile.LOAD_A)
        positions = np.array([[0.]]+[[s['left_arm_0']] for s in result])
        self.assertLessEqual(profile.sampled_scale(positions, ['left_arm_0'], 1/60,
                                                 profile.LOAD_V, profile.LOAD_A), 1.001)
        self.assertAlmostEqual(result[-1]['left_arm_0'], .6)
        self.assertTrue(np.all(np.diff(positions[:, 0]) >= -1e-9))

    def test_open_waits_for_physically_speed_limited_fingers(self):
        # Simulated jaws run at the actual asset limit, not the faster command cap.
        names = ['gripper_finger_l1', 'gripper_finger_l2']
        actual = np.array([-.02, .02]); target = actual.copy(); ticks = [0]; commands = []
        def command(values):
            target[:] = values[0]
            commands.append(target.copy())
        def advance(count):
            for _ in range(count):
                actual[:] += np.clip(target-actual, -.05/120, .05/120)
                ticks[0] += 1
        kit = Kit.__new__(Kit)
        kit.names = names; kit.comp = {}; kit.LOOP = []
        kit.socket_phase = True
        kit.precision_sides = set(); kit.loaded_sides = lambda: set(); kit.note = ''
        kit.RB = SimpleNamespace(FINGERS={'left': tuple(names)})
        kit.rviz = SimpleNamespace(snapshot=lambda *a, **k: None)
        kit.bench = SimpleNamespace(home=np.zeros(2), advance=advance,
            world=SimpleNamespace(render=lambda: None), arm=SimpleNamespace(
                get_joint_positions=lambda: actual[None].copy(), set_joint_position_targets=command))
        kit.check = lambda: None
        before = dict(zip(names, actual)); after = kit.opened('left')
        result = kit.drive(before, after, 8)
        self.assertEqual(result, after)
        self.assertGreaterEqual(np.abs(actual).sum(), .098-.006)
        self.assertGreater(ticks[0], 8)
        self.assertLessEqual(np.max(np.abs(np.diff(commands, axis=0)))*120, profile.FINGER_V+1e-6)


if __name__ == '__main__':
    unittest.main()
