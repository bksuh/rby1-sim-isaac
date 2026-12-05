import sys,unittest
from pathlib import Path
from unittest.mock import patch,Mock
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(Path(__file__).resolve().parents[1]/'final'),str(ROOT/'final')]
import mv_client
from mv_service import Service

class MaskOverflowTests(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((8,80,3),np.uint8);self.depth=np.full((8,80),.82)
        self.K=np.array([[100.,0,40.],[0,100.,4.],[0,0,1.]])
        self.instances=[]
        for i in range(8):
            m=np.zeros(self.depth.shape,bool);m[:,i*10:i*10+8]=True
            self.instances.append({'kind':'socket' if i<6 else 'peg','mask':m})
    def test_six_socket_masks_reject_role_but_preserve_peg_order_and_single_rpc(self):
        rejections=[];preds=[{'id':1},{'id':2}]
        with patch.object(mv_client,'observe',return_value=preds) as infer:
            rows=mv_client.from_masks(self.rgb,self.depth,self.K,np.eye(4),self.instances,'head',rejections)
        self.assertEqual(rows,[None]*6+preds);infer.assert_called_once()
        self.assertEqual([x['role'] for x in infer.call_args.args[3]],['peg','peg'])
        self.assertEqual([x['mask_index'] for x in rejections],list(range(6)))
        self.assertTrue(all(x['reason']=='more_than_five_detections' for x in rejections))
    def test_only_rejected_role_does_not_touch_inventory_or_call_service(self):
        with patch.object(mv_client,'observe') as infer:
            rows=mv_client.from_masks(self.rgb,self.depth,self.K,np.eye(4),self.instances[:6],'head')
        self.assertEqual(rows,[None]*6);infer.assert_not_called()
    def test_missing_depth_is_removed_before_role_count(self):
        self.depth[self.instances[0]['mask']]=np.nan
        with patch.object(mv_client,'observe',return_value=[{'id':i} for i in range(5)]) as infer:
            rows=mv_client.from_masks(self.rgb,self.depth,self.K,np.eye(4),self.instances[:6],'head')
        self.assertIsNone(rows[0]);self.assertEqual(len(infer.call_args.args[3]),5)
        self.assertEqual([x['id'] for x in rows[1:]],list(range(5)))
    def test_server_defence_rejects_before_invalidating_pose_evidence(self):
        service=Service.__new__(Service);service.net=Mock();service.net.tracks={'S1':Mock()}
        header={'items':[{'role':'socket'}]*6,'pose_invalidated':['S1']}
        with self.assertRaisesRegex(ValueError,'More than five'):
            service.observe(header,self.rgb)
        service.net.set_track.assert_not_called();service.net.observe.assert_not_called()
    def test_unrelated_service_errors_still_surface(self):
        with patch.object(mv_client,'observe',side_effect=RuntimeError('CUDA error')):
            with self.assertRaisesRegex(RuntimeError,'CUDA error'):
                mv_client.from_masks(self.rgb,self.depth,self.K,np.eye(4),self.instances[:5],'head')

if __name__=='__main__':unittest.main()
