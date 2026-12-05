import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
from encoder_job import encoder_offsets
from benchkit import Kit
import calibration_mv
import rviz_live


class Arm:
    def __init__(self):
        self.q=np.array([[.3,.5]],np.float32)
        self.target=self.q.copy()

    def get_joint_positions(self, indices=None, joint_indices=None, clone=True):
        return self.q.copy() if joint_indices is None else self.q[:,joint_indices].copy()

    def set_joint_positions(self, positions, indices=None, joint_indices=None):
        if joint_indices is None:self.q[:]=positions
        else:self.q[:,joint_indices]=positions

    def set_joint_position_targets(self, positions, indices=None, joint_indices=None):
        if joint_indices is None:self.target[:]=positions
        else:self.target[:,joint_indices]=positions


class EncoderBoundary(unittest.TestCase):
    def test_offsets_and_estimated_calibration_cancel_once(self):
        arm=Arm();bias=np.array([.01,-.02]);names=['left_arm_0','right_arm_0']
        kit=Kit.__new__(Kit);kit.names=names;kit.comp={}
        kit.bench=SimpleNamespace(arm=arm,home=np.zeros(2))
        with patch.object(calibration_mv,'BIAS',dict(zip(names,bias))),encoder_offsets(arm,bias):
            np.testing.assert_allclose(arm.get_joint_positions(),[[.31,.48]],atol=1e-7)
            np.testing.assert_allclose(list(kit.q_now().values()),[.3,.5],atol=1e-7)
            kit._target(dict(zip(names,[.4,.6])))
            np.testing.assert_allclose(arm.target,[[.4,.6]],atol=1e-7)
            arm.set_joint_positions([[.62]],None,[1])
            np.testing.assert_allclose(arm.get_joint_positions(None,[1]),[[.62]],atol=1e-7)
        self.assertNotIn('get_joint_positions',arm.__dict__)

    def test_failure_restores_existing_instance_overrides(self):
        arm=Arm();original=lambda **kw:np.array([[1.,2.]])
        arm.get_joint_positions=original
        with self.assertRaises(RuntimeError):
            with encoder_offsets(arm,[.1,.2]):raise RuntimeError('test')
        self.assertIs(arm.get_joint_positions,original)

    def test_rviz_robot_uses_physical_joints_without_changing_policy_readings(self):
        arm=Arm();bench=SimpleNamespace(arm=arm,names=['left_arm_0','right_arm_0'])
        with encoder_offsets(arm,[.01,-.02]),patch.object(rviz_live,'truth',return_value={}), \
             patch.object(rviz_live,'MV_STATUS',None),patch.object(rviz_live,'EST_STATUS',None), \
             patch.object(rviz_live,'write') as write:
            rviz_live.snapshot(bench)
            np.testing.assert_allclose(list(write.call_args.kwargs['q'].values()),[.3,.5],atol=1e-7)
            np.testing.assert_allclose(arm.get_joint_positions(),[[.31,.48]],atol=1e-7)

    def test_background_camera_receives_raw_encoder_not_double_corrected_kit_joints(self):
        from head_observer import HeadObserver
        arm=Arm();bench=SimpleNamespace(arm=arm,names=['left_arm_0','right_arm_0'],
            cameras={},world=SimpleNamespace(current_time=1.))
        camera=SimpleNamespace(get_current_frame=lambda:{'rendering_frame':1,'rendering_time':1.,
            'rgb':np.zeros((12,16,4),np.uint8)},get_intrinsics_matrix=lambda:np.eye(3))
        bench.cameras={'head':camera,'head_r':camera}
        seen=[]
        def observed(cam,rgb,K,raw):
            seen.append(raw);return np.eye(4),'test'
        with tempfile.TemporaryDirectory() as tmp,encoder_offsets(arm,[.01,-.02]), \
             patch.object(calibration_mv,'observed_camera',side_effect=observed):
            watch=HeadObserver({},set(),set(),[],Path(tmp)/'log',worker=lambda f:[],cameras=('head',))
            try:watch.on_frame(bench)
            finally:watch.close()
        np.testing.assert_allclose(list(seen[0].values()),[.31,.48],atol=1e-7)


if __name__=='__main__':unittest.main()
