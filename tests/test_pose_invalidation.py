import importlib.util,json,sys,threading,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'final'))
import mv_client
from mv_service import Service
from astra_mv.identifier import MultiViewIdentifier,TrackState

class PoseInvalidationTests(unittest.TestCase):
    def setUp(self):mv_client.POSE_DIRTY.clear();mv_client.ALIASES.clear()
    def test_turning_in_place_clears_axis_without_erasing_shape_evidence(self):
        net=MultiViewIdentifier.__new__(MultiViewIdentifier);net._lock=threading.RLock()
        view=(np.array([0.,0.,1.]),.95,np.log(np.array([.96,.01,.01,.01,.01])),np.array([0.,0.,-1.]),'head')
        t=TrackState('socket',np.array([.4,.2,.8]),views=[view]);before=t.logp().copy()
        net.tracks={'S1':t};net.obs_frames=0;net.obs_views_added=0;net.last_infer_ms=0;net.device='test'
        net.observe=lambda *a,**k:None
        service=Service.__new__(Service);service.net=net;service.serial={'peg':0,'socket':1}
        service.observe({'items':[],'cam':'head','K':np.eye(3),'T_camera':np.eye(4),
                         'pose_invalidated':['S1']},np.zeros((8,8,3),np.uint8))
        np.testing.assert_allclose(t.logp(),before)
        np.testing.assert_array_equal(t.centre,[.4,.2,.8])
        self.assertEqual(t.views,[]);self.assertEqual(net._facing_unlocked(t),(None,None))
    def test_invalidation_is_piggybacked_and_newer_manipulation_is_not_lost(self):
        mv_client.ALIASES['round_socket']='S1';mv_client.invalidate_pose(['round_socket'])
        headers=[]
        def reply():
            mv_client.invalidate_pose(['round_socket'])
            return json.dumps({'rows':[]}).encode()
        conn=SimpleNamespace(send_bytes=lambda b:headers.append(b),recv_bytes=reply)
        with patch.object(mv_client,'connect',return_value=conn):
            mv_client.observe(np.zeros((8,8,3),np.uint8),np.eye(3),np.eye(4),[],'left')
        self.assertEqual(json.loads(headers[0])['pose_invalidated'],['S1'])
        self.assertEqual(mv_client.POSE_DIRTY,{'S1':2})
        conn.recv_bytes=lambda:json.dumps({'rows':[]}).encode()
        with patch.object(mv_client,'connect',return_value=conn):
            mv_client.observe(np.zeros((8,8,3),np.uint8),np.eye(3),np.eye(4),[],'left')
        self.assertEqual(mv_client.POSE_DIRTY,{})

if __name__=='__main__':unittest.main()
