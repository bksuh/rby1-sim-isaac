import sys
from pathlib import Path
import unittest
import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
from observation_quality import socket_occlusion


class OcclusionChecks(unittest.TestCase):
    def test_nearer_arm_blocks_old_box_but_empty_location_and_own_motion_do_not(self):
        K=np.array([[1000.,0,100],[0,1000.,100],[0,0,1.]])
        T=np.eye(4);T[2,3]=1.
        mask=np.zeros((200,200),bool)
        self.assertEqual(socket_occlusion(np.full(mask.shape,2.),K,np.eye(4),T,mask),0.)
        self.assertEqual(socket_occlusion(np.full(mask.shape,.5),K,np.eye(4),T,mask),1.)
        self.assertEqual(socket_occlusion(np.full(mask.shape,.5),K,np.eye(4),T,~mask),0.)
        self.assertEqual(socket_occlusion(np.full(mask.shape,np.nan),K,np.eye(4),T,mask),0.)
