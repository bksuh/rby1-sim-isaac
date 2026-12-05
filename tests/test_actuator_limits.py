import sys,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
import motion_profile as p
from actuator_limits import SocketVelocityLimits
class ActuatorLimitsTests(unittest.TestCase):
    def setUp(self):
        self.old=p.set_joint_velocity_caps({})
        self.names=[f'{side}_arm_{i}' for side in ('left','right') for i in range(7)]+['gripper_finger_l1']
        self.values=[np.pi if i<4 else 2*np.pi if i<6 else 2*np.pi/3 for s in range(2) for i in range(7)]+[.05]
        self.bench=SimpleNamespace(names=self.names,arm=SimpleNamespace(get_joint_max_velocities=lambda:np.array([self.values])))
    def tearDown(self):p.set_joint_velocity_caps(self.old)
    def test_real_wrist_command_obeys_motor_cap_without_changing_acceleration_or_fingers(self):
        planner=Mock(return_value={})
        with SocketVelocityLimits(self.bench,planner,[]):
            names=['left_arm_6','left_arm_0','left_arm_5','gripper_finger_l1'];v,a=p.limits(names)
            np.testing.assert_allclose(v,[2*np.pi/3,np.pi,4.5,.26]);np.testing.assert_allclose(a[:3],[14]*3)
            path=[[0.],[1.2]];T=p.duration(path,['left_arm_6']);N=int(np.ceil(T*60));P=1.2*p.smooth(np.linspace(0,1,N+1))[:,None]
            self.assertLessEqual(float(np.max(abs(np.diff(P[:,0])*60))),2*np.pi/3+.001)
        self.assertEqual(p.limits(['left_arm_6'])[0][0],4.5)
    def test_exception_and_explicit_peg_transition_restore_both_processes_once(self):
        planner=Mock(side_effect=[{'right_arm_6':1.8},{}]);logs=[]
        with self.assertRaisesRegex(RuntimeError,'cancel'):
            with SocketVelocityLimits(self.bench,planner,logs) as scope:
                scope.close()
                self.assertEqual(p.limits(['left_arm_6'])[0][0],4.5)
                raise RuntimeError('cancel')
        self.assertEqual(planner.call_count,2);planner.assert_called_with('set_joint_velocity_caps',{'right_arm_6':1.8})
    def test_failed_planner_configuration_rolls_back_local_timing(self):
        planner=Mock(side_effect=RuntimeError('server down'))
        with self.assertRaises(RuntimeError):
            with SocketVelocityLimits(self.bench,planner,[]):pass
        self.assertEqual(p.limits(['left_arm_6'])[0][0],4.5)
    def test_invalid_device_limits_do_not_mutate_active_configuration(self):
        p.set_joint_velocity_caps({'left_arm_6':1.5})
        with self.assertRaises(ValueError):p.set_joint_velocity_caps({'left_arm_6':float('nan')})
        self.assertEqual(p.limits(['left_arm_6'])[0][0],1.5)
    def test_slower_requested_profiles_remain_slower(self):
        with SocketVelocityLimits(self.bench,Mock(return_value={}),[]):
            v,a=p.limits(['left_arm_0','left_arm_6'],.72,2.4)
            np.testing.assert_allclose(v,[.72,.72]);np.testing.assert_allclose(a,[2.4,2.4])
if __name__=='__main__':unittest.main()
