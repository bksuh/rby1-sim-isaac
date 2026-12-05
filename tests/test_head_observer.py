import json
from pathlib import Path
import sys
import tempfile
import threading
from concurrent.futures import Future
import time
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'final'))
from head_observer import Config, Gate, MultiViewGate, HeadObserver, infer, LIVE_CONFIG, grasp_pose_changed, centre, supports_pose_change
import sam_client
import mv_client
from mv_service import Service


def pose(x=.4, y=.2):
    T=np.eye(4);T[:3,3]=[x,y,.780];return T


def detection(T, **quality):
    return {'kind':'socket','T':T,'quality':dict(points=500,fit_rms=.001,border=False,
        visibility=.9,mask_score=.95,**quality)}


def packet(frame, estimates, **kwargs):
    return dict(frame=frame,time=float(frame),estimates={n:T.copy() for n,T in estimates.items()},
                protected=set(),revisions={},**kwargs)


class RecheckGate(unittest.TestCase):
    def setUp(self):
        self.est={'d_flat_socket':pose()};self.gate=Gate();self.changed=pose(.420)

    def observe(self, frame, detections=None, protected=(), revisions=None, stamp=None):
        p=packet(frame,self.est) if stamp is None else stamp
        self.gate.observe(p,[detection(self.changed)] if detections is None else detections,
                          self.est,set(protected),revisions or {},float(frame))

    def test_two_independent_frames_then_commit_at_boundary(self):
        old=self.est['d_flat_socket'].copy()
        self.observe(1);self.assertFalse(self.gate.commit(self.est,set(),{},1.))
        self.observe(2);np.testing.assert_array_equal(self.est['d_flat_socket'],old)
        update=self.gate.commit(self.est,set(),{},2.)
        self.assertEqual(len(update),1);np.testing.assert_array_equal(self.est['d_flat_socket'],self.changed)

    def test_repeated_same_frame_cannot_confirm(self):
        self.observe(1);self.observe(1);self.assertFalse(self.gate.ready)

    def test_slow_fs_confirmations_compare_capture_times_not_completion_to_old_capture(self):
        first=packet(1,self.est);second=packet(2,self.est);second['time']=4.5
        self.gate.observe(first,[detection(self.changed)],self.est,set(),{},4.)
        self.gate.observe(second,[detection(self.changed)],self.est,set(),{},7.5)
        self.assertEqual(len(self.gate.commit(self.est,set(),{},7.5)),1)

    def test_missing_or_unstable_evidence_breaks_streak(self):
        self.observe(1);self.observe(2,[]);self.observe(3)
        self.assertFalse(self.gate.ready)
        self.observe(4,[detection(pose(.44))]);self.assertFalse(self.gate.ready)

    def test_held_placed_active_and_changed_revision_are_rejected(self):
        for protected,revisions in [({'d_flat_socket'},{}),(set(),{'d_flat_socket':1})]:
            self.gate=Gate()
            self.observe(1,protected=protected,revisions=revisions)
            self.observe(2,protected=protected,revisions=revisions)
            self.assertFalse(self.gate.ready)

    def test_change_after_capture_or_before_commit_cannot_be_overwritten(self):
        p=packet(1,self.est);self.est['d_flat_socket']=pose(.401)
        self.observe(1,stamp=p);self.assertFalse(self.gate.pending)
        self.observe(2);self.observe(3)
        self.est['d_flat_socket']=pose(.402)
        self.assertFalse(self.gate.commit(self.est,set(),{},3.))

    def test_stale_observation_and_commit_are_rejected(self):
        p=packet(1,self.est);self.observe(20,stamp=p);self.assertFalse(self.gate.pending)
        self.observe(21);self.observe(22)
        self.assertFalse(self.gate.commit(self.est,set(),{},30.))

    def test_quality_and_neighbour_ambiguity_are_rejected(self):
        for key,value in [('border',True),('points',20),('fit_rms',.02),('visibility',.1),('mask_score',.2)]:
            d=detection(self.changed);d['quality'][key]=value
            self.observe(1,[d]);self.observe(2,[d]);self.assertFalse(self.gate.ready);self.gate=Gate()
        self.est['keyed_socket']=pose(.440)
        self.observe(1);self.observe(2);self.assertFalse(self.gate.ready)

    def test_small_noise_and_box_yaw_ambiguity_do_not_replace(self):
        self.changed=pose(.403);self.observe(1);self.observe(2);self.assertFalse(self.gate.ready)
        self.changed=pose() @ np.diag([-1.,-1.,1.,1.])
        self.observe(3);self.observe(4);self.assertFalse(self.gate.ready)

    def test_unique_displaced_part_is_recovered_by_remaining_inventory(self):
        self.est={'d_flat_socket':pose(.30),'square_socket':pose(.52)}
        ds=[detection(pose(.42)),detection(pose(.52))]
        self.observe(1,ds);self.observe(2,ds)
        updates=self.gate.commit(self.est,set(),{},2.)
        self.assertEqual([u['name'] for u in updates],['d_flat_socket'])
        self.assertAlmostEqual(self.est['d_flat_socket'][0,3],.42)

    def test_current_unchanged_pose_is_confirmed_but_not_rewritten(self):
        ds=[detection(pose())]
        self.observe(1,ds);self.assertFalse(self.gate.is_confirmed('d_flat_socket',self.est,1.))
        self.observe(2,ds);self.assertTrue(self.gate.is_confirmed('d_flat_socket',self.est,2.))
        self.assertFalse(self.gate.commit(self.est,set(),{},2.))

    def test_contradictory_fresh_observation_revokes_pick_authorization(self):
        self.observe(1,[detection(pose())]);self.observe(2,[detection(pose())])
        self.observe(3,[detection(self.changed)])
        self.assertFalse(self.gate.is_confirmed('d_flat_socket',self.est,3.))

    def test_occlusion_after_update_revokes_pick_authorization(self):
        self.observe(1);self.observe(2);self.gate.commit(self.est,set(),{},2.)
        self.assertTrue(self.gate.is_confirmed('d_flat_socket',self.est,2.))
        self.observe(3,[])
        self.assertFalse(self.gate.is_confirmed('d_flat_socket',self.est,3.))

    def test_face_flip_compares_body_centre_not_back_face_origin(self):
        self.changed=pose();self.changed[:3,:3]=Rotation.from_euler('x',180,degrees=True).as_matrix()
        self.changed[2,3]+=.039
        self.observe(1);self.observe(2)
        updates=self.gate.commit(self.est,set(),{},2.)
        self.assertEqual(len(updates),1);self.assertLess(updates[0]['delta_mm'],1e-5)
        self.assertGreater(updates[0]['angle_deg'],179)


class MultiCameraEvidence(unittest.TestCase):
    def test_confident_identity_prevents_swapping_moved_neighbours(self):
        est={'dual_socket':pose(.40),'d_flat_socket':pose(.48)}
        ds=[]
        for name,x in [('dual_socket',.475),('d_flat_socket',.405)]:
            d=detection(pose(x));d['quality']['axis_trace']={'predicted_part':name,
                'fp':{'status':'accepted','shape_confidence':.96}}
            ds.append(d)
        gate=Gate(LIVE_CONFIG);gate.observe(packet(1,est),ds,est,set(),{},1.)
        gate.commit(est,set(),{},1.)
        self.assertAlmostEqual(est['dual_socket'][0,3],.475)
        self.assertAlmostEqual(est['d_flat_socket'][0,3],.405)

    def test_fp_acceptance_cannot_bypass_occlusion_or_incomplete_image_support(self):
        for extra,state in [({'reference_occlusion':{'d_flat_socket':.4}},'occluded_reference'),
                            ({'silhouette':{'iou':.83,'coverage':.9}},'incomplete_silhouette')]:
            est={'d_flat_socket':pose()};gate=Gate(LIVE_CONFIG);d=detection(pose(.42))
            d['quality'].update(extra)
            d['quality']['axis_trace']={'fp':{'status':'accepted','shape_confidence':.99}}
            gate.observe(packet(1,est),[d],est,set(),{},1.)
            self.assertEqual(gate.decisions['d_flat_socket']['state'],state)
            self.assertEqual(gate.commit(est,set(),{},1.),[])

    def test_recorded_occlusion_cannot_overwrite_a_good_pose(self):
        rows=json.loads((ROOT/'tests/fixtures/occluded_socket_overwrite.json').read_text())
        for r in rows:
            previous=np.array(r['previous']);candidate=np.array(r['candidate'])
            self.assertFalse(supports_pose_change(previous,candidate,r['quality']))
            est={r['name']:previous.copy()};gate=Gate(LIVE_CONFIG)
            gate.observe(packet(1,est),[{'kind':'socket','T':candidate,'quality':r['quality']}],est,set(),{},1.)
            self.assertEqual(gate.decisions[r['name']]['state'],'uncertain_pose_change')
            self.assertEqual(gate.commit(est,set(),{},1.),[])
            np.testing.assert_array_equal(est[r['name']],previous)

    def test_recorded_touching_sockets_are_updated_from_one_sam3_fp_result(self):
        data=json.loads((ROOT/'tests/fixtures/head_socket_fall.json').read_text())
        est={n:np.asarray(T) for n,T in data['estimates'].items()}
        ds=[{**d,'T':np.asarray(d['T'])} for d in data['detections']]
        protected=set(data['protected']);gate=MultiViewGate(LIVE_CONFIG,('head',))
        p=packet(1,est,camera='head');p['protected']=protected
        gate.observe(p,ds,est,protected,{},1.)
        updated={u['name'] for u in gate.commit(est,protected,{},1.)}
        for name,T in data['expected_truth'].items():
            self.assertIn(name,updated)
            truth=np.asarray(T)
            self.assertLess(np.linalg.norm(centre(est[name],'socket')-centre(truth,'socket')),.002)
            self.assertGreater(est[name][:3,2]@truth[:3,2],.999)

    def test_live_supplier_commits_one_valid_result_without_motion_threshold(self):
        est={'d_flat_socket':pose()};gate=MultiViewGate(LIVE_CONFIG,('head',))
        p=packet(1,est,camera='head')
        gate.observe(p,[detection(pose(.401))],est,set(),{},1.)
        updates=gate.commit(est,set(),{},1.)
        self.assertEqual(len(updates),1)
        self.assertAlmostEqual(est['d_flat_socket'][0,3],.401)
        self.assertEqual(LIVE_CONFIG.interval,0.)

    def test_grasp_replan_detects_translation_and_fallen_axis_but_not_fit_noise(self):
        self.assertFalse(grasp_pose_changed(pose(),pose(.401)))
        self.assertTrue(grasp_pose_changed(pose(),pose(.41)))
        tipped=pose();tipped[:3,:3]=Rotation.from_euler('x',90,degrees=True).as_matrix()
        self.assertTrue(grasp_pose_changed(pose(),tipped))

    def setUp(self):
        self.est={'d_flat_socket':pose()}
        self.gate=MultiViewGate()

    def observe(self, cam, stamp, x=.42, missing=False, frame=None):
        p=packet(stamp if frame is None else frame,self.est,camera=cam)
        p['time']=float(stamp)
        self.gate.observe(p,[] if missing else [detection(pose(x))],self.est,set(),{},float(stamp))

    def test_head_blind_spot_does_not_erase_wrist_evidence(self):
        self.observe('left',1);self.observe('head',2,missing=True)
        self.observe('right',3,missing=True);self.observe('left',8)
        result=self.gate.commit(self.est,set(),{},8.)
        self.assertEqual(len(result),1)
        self.assertEqual(result[0]['sources'],['left'])
        self.assertEqual(result[0]['camera'],'left')

    def test_two_cameras_can_confirm_without_waiting_for_a_second_cycle(self):
        self.observe('head',1,frame=1);self.observe('left',2,frame=1)
        result=self.gate.commit(self.est,set(),{},2.)
        self.assertEqual(result[0]['sources'],['head','left'])
        self.assertAlmostEqual(self.est['d_flat_socket'][0,3],.42)

    def test_fresh_conflict_defers_update_until_conflict_is_outdated(self):
        self.observe('head',1);self.observe('head',2)
        self.observe('left',3,x=.44);self.observe('right',4,x=.44)
        self.assertFalse(self.gate.commit(self.est,set(),{},4.))
        self.assertEqual(self.gate.conflicts,['d_flat_socket'])
        self.assertAlmostEqual(self.est['d_flat_socket'][0,3],.4)
        result=self.gate.commit(self.est,set(),{},8.)
        self.assertEqual(result[0]['sources'],['left','right'])
        self.assertAlmostEqual(self.est['d_flat_socket'][0,3],.44)

    def test_longer_confirmation_window_does_not_extend_latest_pose_freshness(self):
        self.observe('left',1);self.observe('left',8)
        self.assertFalse(self.gate.commit(self.est,set(),{},14.))

    def test_manipulation_invalidates_all_camera_evidence(self):
        self.observe('head',1);self.observe('left',2)
        self.gate.invalidate(['d_flat_socket'])
        self.observe('right',3)
        self.assertFalse(self.gate.ready)
        self.assertFalse(self.gate.commit(self.est,set(),{'d_flat_socket':1},3.))

    def test_changed_estimate_cannot_be_replaced_by_multi_view_cache(self):
        self.observe('head',1);self.observe('left',2)
        self.est['d_flat_socket']=pose(.43)
        self.assertFalse(self.gate.commit(self.est,set(),{},2.))


class ConcurrencyContracts(unittest.TestCase):
    def test_valid_head_result_is_applied_during_another_arm_action_before_consume(self):
        with tempfile.TemporaryDirectory() as tmp:
            est={'d_flat_socket':pose(),'keyed_socket':pose(.5)}
            actual=pose(.435);actual[:3,:3]=np.diag([1.,-1.,-1.]);actual[2,3]+=.039
            watch=HeadObserver(est,set(),set(),[],Path(tmp)/'log',worker=lambda f:[])
            try:
                watch.touch('keyed_socket')
                for i in (1,2):
                    watch.packet=packet(i,est,camera='head');watch.packet['time']=time.monotonic()-.1
                    watch.future=Future();watch.future.set_result([detection(actual)])
                    watch.poll()
                # No checkpoint/consume has run. The ready update must already
                # be in EST instead of aging out while another arm carries.
                np.testing.assert_allclose(est['d_flat_socket'],actual,atol=1e-12)
                self.assertEqual(watch.status['updates'],1)
                self.assertIn('keyed_socket',watch.protected())
                watch.packet=packet(3,est,camera='head');watch.packet['time']=time.monotonic()-.1
                watch.future=Future();watch.future.set_result([]);watch.poll()
                updates=watch.consume(['d_flat_socket'])
                self.assertEqual([u['name'] for u in updates],['d_flat_socket'])
                self.assertEqual(watch.consume(),[])
                np.testing.assert_allclose(est['d_flat_socket'],actual,atol=1e-12)
            finally:watch.close()

    def test_consumer_never_waits_for_missing_or_running_inference(self):
        with tempfile.TemporaryDirectory() as tmp:
            est={'d_flat_socket':pose(),'keyed_socket':pose(.5)}
            watch=HeadObserver(est,set(),set(),[],Path(tmp)/'log',worker=lambda f:[])
            try:
                watch.future=Future()  # never finishes: result() would hang this test
                start=time.monotonic()
                for _ in range(20):
                    self.assertEqual(watch.consume(['d_flat_socket','keyed_socket']),[])
                self.assertLess(time.monotonic()-start,.1)
                self.assertFalse(watch.status['consumer']['waiting'])
                np.testing.assert_array_equal(est['d_flat_socket'],pose())
            finally:watch.close()

    def test_ready_neighbour_update_is_consumed_across_another_part_action(self):
        with tempfile.TemporaryDirectory() as tmp:
            est={'d_flat_socket':pose(),'keyed_socket':pose(.5)}
            watch=HeadObserver(est,set(),set(),[],Path(tmp)/'log',worker=lambda f:[])
            try:
                for i in (1,2):
                    p=packet(i,est,camera='left');p['time']=time.monotonic()-.1*(2-i)
                    watch.gate.observe(p,[detection(pose(.42))],est,set(),{},time.monotonic())
                watch.touch('keyed_socket')
                updates=watch.consume(['d_flat_socket'])
                self.assertEqual([u['name'] for u in updates],['d_flat_socket'])
                self.assertAlmostEqual(est['d_flat_socket'][0,3],.42)
                self.assertEqual(watch.consume(['d_flat_socket']),[])  # not applied twice
            finally:watch.close()

    def test_lagged_rgb_uses_joints_from_its_render_timestamp(self):
        frames=[];q=[0.];stamp=[0.];rendered=[0.]
        camera=SimpleNamespace(get_current_frame=lambda:{'rendering_frame':stamp[0],
            'rendering_time':stamp[0],'rgb':np.zeros((12,16,4),np.uint8)},
            get_intrinsics_matrix=lambda:np.eye(3))
        bench=SimpleNamespace(cameras={'head':camera,'head_r':camera},names=['head_0'],
            world=SimpleNamespace(current_time=0.),arm=SimpleNamespace(get_joint_positions=lambda:[q]))
        seen=[]
        def camera_pose(cam,rgb,K,joints):
            seen.append(joints['head_0']);return np.eye(4),'test'
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,{
            'calibration_mv':SimpleNamespace(observed_camera=camera_pose),
            'rig':SimpleNamespace(STEREO={'head':.12})}):
            watcher=HeadObserver({},set(),set(),[],Path(tmp)/'log',Config(interval=0),worker=lambda f:[],
                                 read_joints=lambda:{'head_0':q[0]+.1})
            try:
                # Record earlier joint poses while the camera is still too old.
                stamp[0]=-.5
                for i in range(3):
                    q[0]=i;bench.world.current_time=i/30;watcher.on_frame(bench)
                stamp[0]=0.;bench.world.current_time=.1;q[0]=3
                watcher.on_frame(bench)
                self.assertEqual(seen,[.1])  # raw encoder provider at image time, not the current 3.1
            finally:watcher.close()

    def test_three_cameras_are_fair_fresh_and_never_queue_behind_busy_worker(self):
        stamp=[1.];images={};cameras={};frames=[];futures=[];seen=[]
        for index,cam in enumerate(('head','left','right')):
            images[cam]=np.full((12,16,4),index,np.uint8)
            camera=SimpleNamespace(get_current_frame=lambda cam=cam:{'rendering_frame':stamp[0],
                'rendering_time':stamp[0],'rgb':images[cam]},get_intrinsics_matrix=lambda:np.eye(3))
            cameras[cam]=camera;cameras[cam+'_r']=camera
        bench=SimpleNamespace(cameras=cameras,names=[],world=SimpleNamespace(current_time=1.),
                              arm=SimpleNamespace(get_joint_positions=lambda:[[]]))
        def submit(worker,frame):
            frames.append(frame);futures.append(Future());return futures[-1]
        def camera_pose(cam,rgb,K,q):
            seen.append((cam,q['joint']));T=np.eye(4);T[0,3]=len(seen);return T,'test'
        with tempfile.TemporaryDirectory() as tmp, patch('head_observer.ThreadPoolExecutor',return_value=
            SimpleNamespace(submit=submit,shutdown=lambda **kw:None)), patch.dict(sys.modules,{
            'calibration_mv':SimpleNamespace(observed_camera=camera_pose),
            'rig':SimpleNamespace(STEREO={'head':.12,'left':.05,'right':.05})}):
            watch=HeadObserver({},set(),set(),[],Path(tmp)/'log',Config(interval=0),read_joints=lambda:{'joint':stamp[0]},head_fs_iters=8)
            try:
                watch.on_frame(bench)
                stamp[0]=1.1;bench.world.current_time=stamp[0];images['left'][:]=11
                watch.on_frame(bench);watch.consume()
                self.assertEqual(len(frames),1)  # busy: no submission or old RGB queue
                for i in range(3):
                    futures[-1].set_result([])
                    stamp[0]+=0.1;bench.world.current_time=stamp[0];images['left'][:]=12
                    watch.on_frame(bench)
                self.assertEqual([f['camera'] for f in frames],['head','left','right','head'])
                self.assertEqual([f['baseline'] for f in frames],[.12,.05,.05,.12])
                self.assertEqual([f['fs_iters'] for f in frames],[8,32,32,8])

                self.assertTrue((frames[1]['left']==12).all())
                self.assertAlmostEqual(seen[1][1],1.2)
                self.assertEqual(watch.status['queued_frames'],0)
                self.assertFalse(watch.status['consumer']['waiting'])
                self.assertEqual([watch.status['cameras'][c]['frames'] for c in watch.cameras],[1,1,1])
            finally:watch.close()

    def test_background_wrist_inference_passes_camera_and_enables_pegs(self):
        mask={'kind':'peg','mask':np.ones((12,16),np.uint8)}
        frame={'camera':'right','left':np.zeros((12,16,3),np.uint8),'right':np.zeros((12,16,3),np.uint8),
               'K':np.eye(3),'T_camera':np.eye(4),'baseline':.05}
        with patch('sam_client.parts',return_value=[mask]), patch('stereo_client.depth',return_value=np.ones((12,16))), \
             patch('mv_client.mask_items',return_value=[{}]),patch('mv_client.predict_masks',return_value=[{}]) as cnn, \
             patch('stereo_pose.fit_instances',return_value=([('peg',pose(),'up',[1])],[{}])) as fit:
            self.assertEqual(infer(frame)[0]['kind'],'peg')
            self.assertEqual(cnn.call_args.kwargs['cam'],'right')
        import fp_bridge
        self.assertEqual(fit.call_args.kwargs,{'cam':'right','include_pegs':True,'socket_axis':'cnn','refine':fp_bridge.refine})
        with patch('sam_client.parts',return_value=[]),patch('stereo_client.depth') as depth:
            self.assertEqual(infer(frame),[])
            depth.assert_not_called()

    def test_wrist_peg_geometry_keeps_foreground_socket_only_behavior(self):
        from stereo_pose import fit_instances
        rgb=np.zeros((20,20,3),np.uint8);depth=np.ones((20,20));K=np.eye(3);T=np.eye(4)
        inst=[{'kind':'peg','mask':np.ones((20,20),np.uint8)}]
        pred=[{'axis':[0,0,1],'probs':[1,0,0,0,0]}]
        pts=np.column_stack((np.linspace(.38,.42,250),np.linspace(.18,.22,250),np.full(250,.8)))
        with patch.dict(sys.modules,{'scan':SimpleNamespace(),'shape':SimpleNamespace(),
            'stereo6d':SimpleNamespace(cloud=lambda *args:pts)}),patch('stereo_pose.fit_peg',return_value=(pose(),'up',None)):
            self.assertEqual(fit_instances(rgb,depth,K,T,inst,pred,cam='left')[0],[])
            self.assertEqual(fit_instances(rgb,depth,K,T,inst,pred,cam='left',include_pegs=True)[0][0][0],'peg')

    def test_stateless_service_does_not_change_inventory(self):
        service=Service.__new__(Service)
        calls=[]
        def predict(*args):
            calls.append(args)
            return {'probs':np.array([.9,.025,.025,.025,.025]),'facing':np.array([0,0,1.]),'vis':.9}
        service.net=SimpleNamespace(predict_once=predict,tracks={'untouched':object()})
        service.serial={'socket':4,'peg':5}
        result=service.predict({'cam':'head','K':np.eye(3),'T_camera':np.eye(4),
                                'items':[{'role':'socket','centre':[.4,.2,.8]}]},np.zeros((8,8,3),np.uint8))
        self.assertEqual(result['rows'][0]['probs'][5],.9)
        self.assertEqual(service.serial,{'socket':4,'peg':5});self.assertEqual(list(service.net.tracks),['untouched'])

    def test_shared_connection_transactions_cannot_interleave(self):
        active=[];bad=[]
        @sam_client.serialized
        def request(i):
            active.append(i);time.sleep(.005)
            if active!=[i]:bad.append(active.copy())
            active.remove(i)
        ts=[threading.Thread(target=request,args=(i,)) for i in range(8)]
        for t in ts:t.start()
        for t in ts:t.join()
        self.assertFalse(bad)

    def test_capture_returns_while_worker_runs_and_never_steps_or_reads_gt(self):
        event=threading.Event();entered=threading.Event();received=[]
        def worker(frame):
            received.append(frame);entered.set();event.wait(2);return []
        rgba=np.ones((12,16,4),np.uint8)
        camera=SimpleNamespace(get_current_frame=lambda:{'rendering_frame':1,'rendering_time':1.},
            get_rgba=lambda:rgba,get_intrinsics_matrix=lambda:np.eye(3))
        bench=SimpleNamespace(cameras={'head':camera,'head_r':camera},names=[],
            world=SimpleNamespace(current_time=1.),arm=SimpleNamespace(get_joint_positions=lambda:[[]]))
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules,{
            'calibration_mv':SimpleNamespace(observed_camera=lambda *a:(np.eye(4),'test')),
            'rig':SimpleNamespace(STEREO={'head':.12})}):
            watcher=HeadObserver({'d_flat_socket':pose()},{},set(),[],Path(tmp)/'log.jsonl',worker=worker)
            try:
                watcher.on_frame(bench);self.assertTrue(entered.wait(1));self.assertFalse(watcher.future.done())
                rgba[:]=2;self.assertTrue((received[0]['left']==1).all())
                watcher.on_frame(bench);self.assertEqual(len(received),1)
            finally:
                event.set();watcher.close()


if __name__=='__main__':
    unittest.main()
