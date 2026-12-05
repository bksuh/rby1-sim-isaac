from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import kin
from head_gaze import SocketGaze, solve_head, socket_region, bearing, LOW, HIGH
from benchkit import Kit
from head_observer import Gate


def pose(x=.42,y=.20):
    T=np.eye(4);T[:3,3]=[x,y,.780];return T


class HeadGaze(unittest.TestCase):
    def test_target_uses_remaining_table_sockets_only(self):
        est={'round_socket':pose(), 'square_socket':pose(.5,.3), 'keyed_socket':pose(.45,.4),
             'dual_socket':pose(.675,.2),'d_flat_peg':pose(.4,-.2)}
        names,p=socket_region(est,{'square_socket'}, {'keyed_socket'})
        self.assertEqual(names,['round_socket'])
        np.testing.assert_allclose(p,[.42,.2,.7995])

    def test_real_course_fk_compensates_torso_lean_with_only_head_joints(self):
        for squat,lean in [(0,0),(.6,.2),(.85,.35),(.6,.65),(.85,.65)]:
            q={n:0. for n in kin.ROTARY}
            q.update(head_1=.45,torso_1=squat,torso_2=-2*squat,torso_3=squat+lean)
            old=q.copy();p=np.array([.42,.20,.81])
            goal,error=solve_head(q,p,kin.camera_pose)
            self.assertLess(error,.2)
            self.assertTrue((goal>=LOW).all() and (goal<=HIGH).all())
            self.assertEqual(q,old)

    def test_unreachable_gaze_is_bounded_without_requesting_a_torso_move(self):
        q={n:0. for n in kin.ROTARY}
        goal,error=solve_head(q,np.array([-.5,1.0,2.]),kin.camera_pose)
        self.assertTrue((goal>=LOW).all() and (goal<=HIGH).all())
        self.assertGreater(error,3.)

    def test_velocity_acceleration_and_resuming_from_measured_pose(self):
        q={n:0. for n in kin.ROTARY};q['head_1']=.45
        gaze=SocketGaze({'round_socket':pose()},set(),set(),kin.camera_pose)
        samples=[]
        for i in range(361):
            command=gaze.command(lambda:q,i/120)
            self.assertEqual(set(command),{'head_0','head_1'})
            q.update(command);samples.append([command['head_0'],command['head_1']])
        v=np.diff(samples,axis=0)*120
        a=np.diff(v,axis=0)*120
        self.assertLessEqual(np.abs(v).max(),gaze.vmax+1e-8)
        self.assertLessEqual(np.abs(a).max(),gaze.amax+1e-8)
        self.assertLess(np.degrees(np.linalg.norm(bearing(kin.camera_pose('head',q),np.array([.42,.2,.7995])))),1.)
        with gaze.pause():
            self.assertEqual(gaze.command(lambda:q,3.1),{})
            q['head_0']=-.2
        self.assertAlmostEqual(gaze.command(lambda:q,3.2)['head_0'],-.2)
        gaze.close();self.assertEqual(gaze.command(lambda:q,3.3),{})

    def test_goal_reacts_to_displacement_and_excludes_newly_held_parts(self):
        est={'round_socket':pose(),'square_socket':pose(.5,.3)};held=set()
        q={n:0. for n in kin.ROTARY}
        gaze=SocketGaze(est,held,set(),kin.camera_pose)
        gaze.command(lambda:q,0.)
        old=gaze.status['target']
        est['round_socket']=pose(.32,.1)
        gaze.command(lambda:q,.11)
        self.assertNotEqual(gaze.status['target'],old)
        held.add('round_socket');gaze.command(lambda:q,.22)
        self.assertEqual(gaze.status['targets'],['square_socket'])

    def test_command_hook_preserves_arms_fingers_and_single_bias_application(self):
        kit=Kit.__new__(Kit)
        kit.names=['left_arm_0','gripper_finger_l1','head_0','head_1']
        sent=[]
        kit.bench=SimpleNamespace(home=np.zeros(4),world=SimpleNamespace(current_time=1.),
            arm=SimpleNamespace(set_joint_position_targets=lambda x:sent.append(x.copy())))
        kit.comp={'left_arm_0':.01}
        kit.q_now=lambda:{'head_0':0.,'head_1':.4}
        kit.head_gaze=SimpleNamespace(command=lambda read,t:{'head_0':.2,'head_1':.5})
        original={'left_arm_0':.8,'gripper_finger_l1':-.04,'head_0':0.,'head_1':.4}
        with patch.object(Kit,'_bias',return_value={'head_0':.005,'head_1':-.006}):
            kit._target(original)
        np.testing.assert_allclose(sent[0][0],[.81,-.04,.205,.494],atol=1e-7)
        self.assertEqual(original['head_0'],0.)

    def test_repeated_head_observations_correct_displaced_and_flipped_socket(self):
        before=pose();actual=pose(.445,.21)
        actual[:3,:3]=np.diag([1.,-1.,-1.]);actual[2,3]+=.039
        estimates={'round_socket':before.copy()};gate=Gate()
        detection={'kind':'socket','T':actual,'quality':{'border':False,'visibility':.9,
            'mask_score':.9,'points':500,'fit_rms':.001,'yaw_resolved':False}}
        for i in (1,2):
            packet={'frame':i,'time':float(i),'camera':'head','estimates':{'round_socket':before.copy()},
                    'protected':set(),'revisions':{}}
            gate.observe(packet,[detection],estimates,set(),{},float(i))
        update=gate.commit(estimates,set(),{},2.)
        self.assertEqual(len(update),1)
        np.testing.assert_allclose(estimates['round_socket'],actual,atol=1e-12)


if __name__=='__main__':unittest.main()
