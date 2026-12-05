import json
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'final'))
from axis_audit import AxisAudit, comparison, records
from astra_mv.identifier import MultiViewIdentifier
from stereo_pose import _finish_pose, fit_instances
import fp_bridge


def pose(up=True,x=.4):
    T=np.eye(4); T[:3,3]=[x,.2,.780]
    if not up:
        T[:3,:3]=np.diag([1.,-1.,-1.]); T[2,3]+=.039
    return T


def detection(raw=(0,0,-1),fused=(0,0,-1),depth=None,final=None,fp=None):
    depth=pose() if depth is None else depth
    return {'kind':'socket','quality':{'axis_trace':{
        'cnn_raw':{'axis_world':raw},'cnn_input_z':fused,'cnn_source':'multiview_fused',
        'detection_index':0,'predicted_part':'dual_socket','track_id':'S2',
        'depth_pose':depth,'depth_rule':{'decision':'middle missing'},
        'final_pose':depth if final is None else final,
        'fp':fp or {'status':'not_configured','candidate':None,'accepted':False}}}}


class AxisDiagnostics(unittest.TestCase):
    def test_signed_axis_distinguishes_180_from_zero_and_missing(self):
        self.assertEqual(comparison([0,0,1],[0,0,-1])['angle_deg'],180.)
        self.assertEqual(comparison([0,0,-1],[0,0,-1])['angle_deg'],0.)
        self.assertIsNone(comparison([0,0,0],[0,0,-1])['opposite'])

    def test_depth_flip_identified_despite_wrong_shape_name(self):
        row=records([detection()],{'round_socket':pose(False)})[0]
        self.assertEqual(row['gt_part'],'round_socket')
        self.assertFalse(row['stages']['cnn_input']['opposite'])
        self.assertTrue(row['stages']['depth']['opposite'])
        self.assertTrue(row['transitions'][1]['introduced_gt_opposite'])
        self.assertAlmostEqual(row['gt_centre_mm'],0.)

    def test_multiview_fusion_flip_is_separate_from_geometry(self):
        row=records([detection(fused=(0,0,1))],{'round_socket':pose(False)})[0]
        self.assertTrue(row['transitions'][0]['introduced_gt_opposite'])
        self.assertFalse(row['transitions'][1]['introduced_gt_opposite'])

    def test_ambiguous_neighbours_do_not_produce_false_gt_blame(self):
        row=records([detection()],{'round_socket':pose(x=.399),'dual_socket':pose(x=.401)})[0]
        self.assertIsNone(row['gt_part'])
        self.assertIsNone(row['stages']['depth']['opposite'])

    def test_fp_rejected_correct_candidate_does_not_look_like_final_correction(self):
        fp={'status':'rejected_gate','candidate':pose(False),'accepted':False}
        row=records([detection(fp=fp)],{'round_socket':pose(False)})[0]
        self.assertFalse(row['stages']['fp_candidate']['opposite'])
        self.assertTrue(row['stages']['fp_final']['opposite'])

    def test_timestamp_matched_gt_and_flushed_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            truth={'round_socket':pose(False)}
            audit=AxisAudit(Path(tmp)/'axis.jsonl',[],40,'job40',lambda:{n:T.copy() for n,T in truth.items()})
            audit.sample(1.)
            truth['round_socket']=pose()
            audit.sample(2.)
            capture=audit.capture('left','background','async_recheck',1.,2.,7)
            audit.write(capture,[detection()])
            row=json.loads(audit.path.read_text())
            self.assertEqual(row['gt_sim_time'],1.)
            self.assertEqual(row['job_id'],'job40')
            self.assertTrue(row['stages']['depth']['opposite'])
            missing=audit.capture('left','background','async_recheck',1.5,2.,8)
            self.assertFalse(missing['truth'])

    def test_frame_records_all_gt_and_existing_stereo_with_camera_projection(self):
        import cv2
        with tempfile.TemporaryDirectory() as tmp:
            truth={'round_socket':pose(), 'unseen_socket':pose(x=10.)}
            joints={'head_0':.2}
            audit=AxisAudit(Path(tmp)/'axis.jsonl',[],0,'job0',lambda:truth,lambda:joints.copy())
            audit.sample(1.)
            joints['head_0']=.4
            audit.sample(2.)
            capture=audit.capture('head','background','async_recheck',1.,2.,7)
            self.assertEqual(capture['truth_joints']['head_0'],.2)
            rgb=np.zeros((64,96,3),np.uint8);rgb[:,:,0]=255
            right=rgb[:,:,::-1].copy()
            K=np.array([[40.,0,48],[0,40,32],[0,0,1.]])
            with patch.dict(sys.modules,{'kin':SimpleNamespace(camera_pose=lambda cam,q:np.eye(4))}):
                audit.frame(capture,rgb,right,K,np.eye(4),{'round_socket':pose()})
            audit.close()
            record=json.loads((Path(tmp)/'perception_frames'/'frames.jsonl').read_text())
            self.assertEqual(set(record['gt_parts']),set(truth))
            self.assertEqual(record['gt_sim_time'],1.)
            self.assertTrue(record['gt_projection']['round_socket']['in_frame'])
            self.assertFalse(record['gt_projection']['unseen_socket']['in_frame'])
            self.assertEqual(record['projection_camera_source'],'physical_joint_fk')
            np.testing.assert_array_equal(cv2.imread(record['head_images'][0]),rgb[:,:,::-1])
            np.testing.assert_array_equal(cv2.imread(record['head_images'][1]),right[:,:,::-1])

    def test_busy_image_writer_skips_images_but_keeps_all_gt_without_waiting(self):
        with tempfile.TemporaryDirectory() as tmp:
            audit=AxisAudit(Path(tmp)/'axis.jsonl',[],0,'job0',lambda:{'round_socket':pose()})
            audit.image_slots.acquire();audit.image_slots.acquire()
            capture=audit.capture('head','foreground','look',1.,1.)
            image=np.zeros((64,96,3),np.uint8)
            audit.frame(capture,image,image,np.eye(3),np.eye(4))
            audit.close()
            record=json.loads((Path(tmp)/'perception_frames'/'frames.jsonl').read_text())
            self.assertEqual(record['image_status'],'writer_busy')
            self.assertEqual(record['head_images'],[])
            self.assertIn('round_socket',record['gt_parts'])

    def test_diagnostic_snapshot_failure_does_not_interrupt_capture(self):
        with tempfile.TemporaryDirectory() as tmp:
            def missing_truth():
                raise RuntimeError('diagnostic prim unavailable')
            messages=[]
            audit=AxisAudit(Path(tmp)/'axis.jsonl',messages,0,'job0',missing_truth)
            audit.sample(1.)
            for source in ('foreground','background'):
                capture=audit.capture('head',source,'look',1.,1.)
                self.assertEqual(capture['truth'],{})
                self.assertIsNone(capture['truth_joints'])
            audit.close()
            self.assertTrue(messages)

    def test_raw_cnn_tap_includes_discarded_view_without_extra_inference(self):
        net=MultiViewIdentifier.__new__(MultiViewIdentifier)
        net._lock=threading.Lock()
        net.tracks={'S1':SimpleNamespace(role='socket',centre=np.array([0.,0.,1.]),views=[])}
        net.head_cams={'head'}; net.min_vis=.5;net.cos_sep=.9;net.w=1.
        net.obs_frames=net.obs_views_added=0
        calls=[]
        def infer(*args):
            calls.append(args)
            return np.zeros((1,10)),np.array([[0,0,1.]]),np.array([.1])
        net._infer=infer
        crop={'X':np.zeros((4,8,8)),'uv':(4,4),'half':4,'elev':0.,'dist':1.,
              'Rcrop':np.diag([1.,-1.,-1.])}
        evidence=[]
        with patch('astra_mv.identifier.crop_part',return_value=crop):
            net.observe({'head':np.zeros((8,8,3),np.uint8)},{'head':np.eye(3)},
                        {'head':np.eye(4)},evidence=evidence)
        self.assertEqual(len(calls),1)
        self.assertEqual(evidence[0]['axis_world'],[0.,0.,-1.])
        self.assertFalse(evidence[0]['used_in_fusion'])
        self.assertFalse(net.tracks['S1'].views)

    def test_fp_diagnostic_tap_preserves_returned_pose_and_call_count(self):
        rgb=np.zeros((12,12,3),np.uint8);depth=np.ones((12,12));mask=np.ones((12,12),bool)
        prior=pose(); candidate=pose(False)
        client=SimpleNamespace(call=lambda request:{'ok':True,'ms':1.,'T_cam_obj':candidate})
        with tempfile.TemporaryDirectory() as tmp,patch.object(fp_bridge.config,'OUT',Path(tmp)), \
             patch.dict('os.environ',{'RT758_POSE':'fp'}),patch.object(fp_bridge,'_client',client):
            diag={}
            with patch.object(client,'call',wraps=client.call) as call:
                result=fp_bridge.refine(rgb,depth,np.eye(3),np.eye(4),mask,'round_socket',prior,diag)
                self.assertEqual(call.call_count,1)
            np.testing.assert_array_equal(result,prior)
            np.testing.assert_array_equal(diag['candidate'],candidate)
            self.assertEqual(diag['status'],'rejected_gate')
            candidate[:]=prior; candidate[0,3]+=.001
            result=fp_bridge.refine(rgb,depth,np.eye(3),np.eye(4),mask,'round_socket',prior,diag)
            self.assertEqual(diag['status'],'accepted')
            np.testing.assert_array_equal(result,candidate)
            fp_bridge.refine(rgb,depth,np.eye(3),np.eye(4),mask*False,'round_socket',prior,diag)
            self.assertEqual(diag['status'],'insufficient_depth')
        with patch.dict('os.environ',{'RT758_POSE':'off'}):
            fp_bridge.refine(rgb,depth,np.eye(3),np.eye(4),mask,'round_socket',prior,diag)
            self.assertEqual(diag['status'],'disabled')

    def test_low_confidence_does_not_add_fp_inference(self):
        with patch('fp_bridge.refine') as refine:
            result,trace=_finish_pose(pose(),{},[0,0,1],{},refine,(),.84)
            refine.assert_not_called()
        self.assertEqual(trace['fp']['status'],'low_shape_confidence')
        np.testing.assert_array_equal(result,pose())

    def test_geometry_records_actual_depth_override_in_shared_fitter(self):
        x,y=np.meshgrid(np.linspace(-.041,.041,40),np.linspace(-.032,.032,32))
        # Visible rim with a missing middle triggers the existing depth rule.
        keep=(np.abs(x)>.026)|(np.abs(y)>.019)
        pts=np.column_stack((x[keep]+.4,y[keep]+.2,np.full(keep.sum(),.819)))
        pred={'axis':[0,0,-1], 'raw_axis':{'axis_world':[0,0,-1]},'probs':[0]*5+[1,0,0,0,0]}
        with patch.dict(sys.modules,{'scan':SimpleNamespace(),'shape':SimpleNamespace(SHAPES=('round','square','d_flat','keyed','dual')),
             'stereo6d':SimpleNamespace(cloud=lambda *a:pts)}):
            dets,quality=fit_instances(np.zeros((80,80,3),np.uint8),np.ones((80,80)),np.eye(3),np.eye(4),
                [{'kind':'socket','mask':np.ones((80,80),bool)}],[pred],socket_axis='depth')
            cnn_dets,cnn_quality=fit_instances(np.zeros((80,80,3),np.uint8),np.ones((80,80)),np.eye(3),np.eye(4),
                [{'kind':'socket','mask':np.ones((80,80),bool)}],[pred])
        self.assertEqual(dets[0][2],'up')
        row=records([{'kind':'socket','quality':quality[0]}],{'round_socket':pose(False)})[0]
        self.assertEqual(row['depth_rule']['decision'],'middle missing')
        self.assertTrue(row['transitions'][1]['introduced_gt_opposite'])
        self.assertEqual(cnn_dets[0][2],'down')
        self.assertEqual(cnn_quality[0]['axis_trace']['depth_rule']['decision'],'fa_multiview_only')
        np.testing.assert_allclose(dets[0][1][:3,3]+.0195*dets[0][1][:3,2],
                                   cnn_dets[0][1][:3,3]+.0195*cnn_dets[0][1][:3,2],atol=1e-12)

    def test_side_socket_cnn_sign_ignores_solid_face_and_preserves_centre(self):
        x,y=np.meshgrid(np.linspace(-.041,.041,40),np.linspace(-.018,.018,24))
        top=np.column_stack((x.ravel()+.4,y.ravel()+.2,np.full(x.size,.846)))
        x,z=np.meshgrid(np.linspace(-.04,.04,40),np.linspace(.794,.842,32))
        front=np.column_stack((x.ravel()+.4,np.full(x.size,.2195),z.ravel()))
        pts=np.vstack((top,front));camera=np.eye(4);camera[:3,3]=[.4,1.,1.]
        pred={'axis':[0,1,0],'probs':[0]*5+[1,0,0,0,0]}
        from unittest.mock import Mock
        darkness=Mock(return_value=1.)
        args=(np.zeros((80,80,3),np.uint8),np.ones((80,80)),np.eye(3),camera,
              [{'kind':'socket','mask':np.ones((80,80),bool)}],[pred])
        with patch.dict(sys.modules,{'scan':SimpleNamespace(opening_darkness=darkness),
             'shape':SimpleNamespace(SHAPES=('round','square','d_flat','keyed','dual')),
             'stereo6d':SimpleNamespace(cloud=lambda *a:pts)}):
            cnn,_=fit_instances(*args)
            darkness.assert_not_called()
            old,_=fit_instances(*args,socket_axis='depth')
        self.assertGreater(cnn[0][1][1,2],.99)
        self.assertLess(old[0][1][1,2],-.99)
        np.testing.assert_allclose(cnn[0][1][:3,3]+.0195*cnn[0][1][:3,2],
                                   old[0][1][:3,3]+.0195*old[0][1][:3,2],atol=1e-12)


if __name__=='__main__':
    unittest.main()
