"""Release decisions under transient lag, blocked motion and asymmetric arrival."""
import ast
import copy
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'final'))


def pose(x=0., z=0.):
    T = np.eye(4)
    T[:3, 3] = (x, 0., z)
    return T


class Arrival:
    def __init__(self, offsets, after=None):
        self.offsets = dict(offsets)
        self.after = after
        self.steps = 0
        self.commands = []
        self.out = []
        self.ik = SimpleNamespace(ee_pose=lambda side, q: pose(q[side + '_x'], q[side + '_z']))
        self.kit = SimpleNamespace(q_now=self.measured, ik=self.ik,
                                   drive=self.drive, out=self.out)
        self.got = {side: (side + '_socket', .084, np.eye(4)) for side in offsets}
        self.aims = {side: np.eye(4) for side in offsets}
        self.target = {side + axis: 0. for side in offsets for axis in ('_x', '_z')}

    def measured(self):
        return {side + axis: xyz[i] for side, xyz in self.offsets.items()
                for i, axis in enumerate(('_x', '_z'))}

    def drive(self, a, b, ticks, **kw):
        self.commands.append((dict(a), dict(b), kw))
        self.steps += ticks
        if self.after:
            self.after(self)
        return dict(b)

    def confirm(self, repair=None, holding=None):
        import placement_release
        return placement_release.confirm(self.kit, self.target, self.got, self.aims,
                                         holding or (lambda side, width: True), repair)


class PlacementRelease(unittest.TestCase):
    def test_actual_paired_release_gate_rechecks_transient_descent_lag(self):
        # Execute the real post-descent branch, not a parallel copy of its gate.
        tree = ast.parse((ROOT / 'final/socketflow.py').read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == 'place_both')
        start = next(i for i, n in enumerate(fn.body) if isinstance(n, ast.Assign)
                     and isinstance(n.value, ast.Call) and ast.unparse(n.value.func) == 'kit.play'
                     and ast.unparse(n.value.args[1]) == 'descent')
        end = next(i for i in range(start, len(fn.body)) if isinstance(fn.body[i], ast.Assign)
                   and any(isinstance(t, ast.Name) and t.id == 'loose' for t in fn.body[i].targets))
        replay = ast.parse('def replay():\n    global q\n').body[0]
        replay.body += copy.deepcopy(fn.body[start:end]) + ast.parse('return let').body
        sim = Arrival({'left': (0., .031), 'right': (0., .027)},
                      after=lambda s: s.offsets.update(left=(.004, .004), right=(.005, .003)))
        sim.kit.play = lambda q, *args: dict(q)
        sim.kit.true_T = lambda name: pose(*sim.offsets[name.split('_')[0]])
        def confirm_placement(q, got, aims):
            return sim.confirm()
        env = dict(np=np, kit=sim.kit, q2=sim.target, descent=[], held_shut={},
                   got=sim.got, aims=sim.aims, out=sim.out,
                   confirm_placement=confirm_placement)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[replay], type_ignores=[])),
                     '<actual paired release>', 'exec'), env)
        self.assertEqual(set(env['replay']()), {'left', 'right'})
        self.assertLessEqual(sim.steps, 24)

    def test_already_arrived_has_no_wait_or_replan(self):
        sim = Arrival({'left': (.003, .002)})
        repair = lambda *args: self.fail('unnecessary correction')
        _, ready = sim.confirm(repair)
        self.assertEqual(set(ready), {'left'})
        self.assertEqual(sim.steps, 0)

    def test_settling_does_not_open_fingers_or_learn_offsets(self):
        sim = Arrival({'left': (0., .031)}, after=lambda s: s.offsets.update(left=(0., .004)))
        _, ready = sim.confirm()
        self.assertEqual(set(ready), {'left'})
        self.assertGreater(sim.steps, 0)
        for a, b, kw in sim.commands:
            self.assertEqual(a, b)
            self.assertEqual(kw.get('learn', 0.), 0.)

    def test_persistent_error_requests_only_one_local_correction(self):
        sim = Arrival({'left': (.026, .003)})
        calls = []
        def repair(q, sides):
            calls.append((q, sides))
            sim.offsets['left'] = (.003, .002)
            return dict(sim.target)
        _, ready = sim.confirm(repair)
        self.assertEqual(set(ready), {'left'})
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0][1], ['left'])
        self.assertEqual(calls[0][0], {'left_x': .026, 'left_z': .003})

    def test_blocked_correction_keeps_failed_hand_closed_and_other_ready(self):
        sim = Arrival({'left': (0., .003), 'right': (.035, .005)})
        calls = []
        def blocked(q, sides):
            calls.append(sides)
            return None
        _, ready = sim.confirm(blocked)
        self.assertEqual(set(ready), {'left'})
        self.assertEqual(calls, [['right']])
        self.assertEqual(sim.steps, 24)
        self.assertTrue(any('REJECT' in s and 'right_socket' in s and 'xyz_mm=' in s for s in sim.out))

    def test_large_displacement_does_not_trigger_blind_correction(self):
        sim = Arrival({'left': (.11, 0.)})
        _, ready = sim.confirm(lambda *a: self.fail('large displacement correction'))
        self.assertFalse(ready)

    def test_nonfinite_pose_and_large_rotation_are_not_locally_corrected(self):
        sim = Arrival({'left': (float('nan'), 0.)})
        _, ready = sim.confirm(lambda *a:self.fail('invalid pose correction'))
        self.assertFalse(ready)
        sim = Arrival({'left': (.025, 0.)})
        sim.got['left'][2][:2,:2] = [[0.,-1.],[1.,0.]]
        _, ready = sim.confirm(lambda *a:self.fail('large rotation correction'))
        self.assertFalse(ready)

    def test_actual_local_correction_uses_measured_start_and_checks_both_held_parts(self):
        import placement_release
        from unittest.mock import Mock
        tree = ast.parse((ROOT/'final/socketflow.py').read_text())
        fn = next(n for n in ast.walk(tree) if isinstance(n,ast.FunctionDef) and n.name=='confirm_placement')
        sim = Arrival({'left':(.031,0.),'right':(0.,.002)})
        sim.target.update(left_finger=-.027, right_finger=-.027)
        planning=[]
        def plan(*args):
            planning.append(args)
            return [dict(args[2])]
        sim.kit.plan = plan
        sim.kit.closed = lambda s,w:{s+'_finger':-.027}
        sim.kit.play = Mock(side_effect=lambda q,tr,shut:dict(sim.target))
        checked=[]
        def blocked(q,segments,boxes):
            checked.append((q,segments,boxes))
            return None
        env=dict(np=np,inv=np.linalg.inv,SAG=np.zeros(3),kit=sim.kit,ik=sim.ik,
                 HOLD={n:(s,h) for s,(n,w,h) in sim.got.items()},
                 holding=lambda *a:True,grasp_audit=Mock(),placement_release=placement_release,
                 slot_path=blocked)
        exec(compile(ast.fix_missing_locations(ast.Module(body=[fn],type_ignores=[])),
                     '<actual correction>','exec'),env)
        _,ready=env['confirm_placement'](sim.target,sim.got,sim.aims)
        self.assertEqual(set(ready),{'right'})
        self.assertEqual(checked[0][0],sim.measured())
        self.assertEqual(set(checked[0][1]),{'left'})
        self.assertEqual(set(checked[0][2]),{'left','right'})
        sim.kit.play.assert_not_called()
        self.assertEqual(planning[0][0:2],('straight','left'))

    def test_failed_correction_remains_bounded(self):
        sim = Arrival({'left': (.035, .005)})
        calls = []
        def no_progress(q, sides):
            calls.append(sides)
            return dict(sim.target)
        _, ready = sim.confirm(no_progress)
        self.assertFalse(ready)
        self.assertEqual(len(calls), 1)
        self.assertLessEqual(sim.steps, 48)

    def test_lost_grasp_is_never_released_or_corrected_as_placed(self):
        sim = Arrival({'left': (.003, .003)})
        _, ready = sim.confirm(lambda *a: self.fail('empty hand correction'), lambda *a: False)
        self.assertFalse(ready)
        self.assertEqual(sim.steps, 0)


if __name__ == '__main__':
    unittest.main()
