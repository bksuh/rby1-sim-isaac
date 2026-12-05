"""A bad depth mask must not abort a scan or shift neighbouring CNN results."""
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

import numpy as np

ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import mv_client
from stereo_pose import fit_instances


class MaskDepth(unittest.TestCase):
    def setUp(self):
        self.rgb=np.zeros((12,36,3),np.uint8)
        self.depth=np.full((12,36),.82)
        self.K=np.array([[100.,0.,18.],[0.,100.,6.],[0.,0.,1.]])
        self.T=np.eye(4)
        self.instances=[]
        for x in (1,13,25):
            mask=np.zeros(self.depth.shape,bool);mask[2:10,x:x+8]=True
            self.instances.append({'kind':'socket','mask':mask})

    def test_bad_middle_mask_does_not_abort_or_shift_predictions(self):
        self.depth[self.instances[1]['mask']]=np.nan
        first={'axis':[0,0,1],'probs':[.1]*10}
        last={'axis':[0,0,-1],'probs':[.1]*10}
        with patch.object(mv_client,'observe',return_value=[first,last]) as infer:
            result=mv_client.from_masks(self.rgb,self.depth,self.K,self.T,self.instances,'left')
        self.assertEqual(result,[first,None,last])
        items=infer.call_args.args[3]
        self.assertEqual(len(items),2)
        self.assertLess(items[0]['centre'][0],items[1]['centre'][0])

    def test_entirely_invalid_scan_does_not_update_inventory(self):
        self.depth[:]=.78  # finite depth, but every point lies on the table
        with patch.object(mv_client,'observe') as infer:
            result=mv_client.from_masks(self.rgb,self.depth,self.K,self.T,self.instances,'left')
        self.assertEqual(result,[None]*3)
        infer.assert_not_called()

    def test_rejection_diagnostics_distinguish_missing_depth_and_table_points(self):
        self.depth[self.instances[0]['mask']]=np.nan
        self.depth[self.instances[1]['mask']]=.78
        rejected=[]
        with patch.object(mv_client,'observe',return_value=[{'axis':[0,0,1]}]):
            result=mv_client.from_masks(self.rgb,self.depth,self.K,self.T,self.instances,'left',rejected)
        self.assertEqual([r['mask_index'] for r in rejected],[0,1])
        self.assertEqual([r['valid_depth_pixels'] for r in rejected],[0,64])
        self.assertEqual([r['table_points'] for r in rejected],[0,0])
        self.assertIsNone(result[0]);self.assertIsNone(result[1])

    def test_invalid_predictions_do_not_reach_pose_estimation_or_refinement(self):
        with patch('stereo6d.cloud') as cloud,patch('fp_bridge.refine') as refine:
            dets,quality=fit_instances(self.rgb,self.depth,self.K,self.T,self.instances,
                                      [None]*3,cam='left',refine=refine)
        self.assertEqual((dets,quality),([],[]))
        cloud.assert_not_called();refine.assert_not_called()

    def test_valid_crops_keep_original_centres_and_order(self):
        expected=mv_client.mask_items(self.depth,self.K,self.T,self.instances)
        rows=[{'id':i} for i in range(3)]
        with patch.object(mv_client,'observe',return_value=rows) as infer:
            result=mv_client.from_masks(self.rgb,self.depth,self.K,self.T,self.instances,'left')
        self.assertEqual(infer.call_args.args[3],expected)
        self.assertEqual(result,rows)

    def test_all_invalid_independent_predictions_do_not_connect(self):
        self.depth[:]=np.nan
        with patch.object(mv_client,'connect') as connect:
            result=mv_client.predict_masks(self.rgb,self.depth,self.K,self.T,self.instances)
        self.assertEqual(result,[None]*3);connect.assert_not_called()

    def test_unrelated_errors_are_not_silently_rejected(self):
        with patch.object(mv_client,'observe',side_effect=RuntimeError('GPU unavailable')):
            with self.assertRaisesRegex(RuntimeError,'GPU unavailable'):
                mv_client.from_masks(self.rgb,self.depth,self.K,self.T,self.instances,'left')


if __name__=='__main__':unittest.main()
