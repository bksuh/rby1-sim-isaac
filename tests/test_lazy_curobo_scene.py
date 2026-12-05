import sys,unittest,threading,time
from pathlib import Path
from unittest.mock import patch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
import curobo_client as c

class LazySceneTests(unittest.TestCase):
 def setUp(self):
  self.pending=c._pending_scene;c._pending_scene=None
  self.counts=dict(c._scene_counts);c._scene_counts.update(staged=0,superseded=0,applied=0)
 def tearDown(self):
  c._pending_scene=self.pending;c._scene_counts.clear();c._scene_counts.update(self.counts)
 def test_only_latest_world_is_sent_before_query(self):
  a=np.eye(4);b=a.copy();b[0,3]=.7
  with patch.object(c,'_transport',return_value={'ok':True,'valid':[True]}) as transport:
   c.stage_scene({'part':a},['old']);c.stage_scene({'part':b},['new'])
   transport.assert_not_called()
   self.assertEqual(c.valid([{'left_arm_0':0}]),[True])
   calls=[r.args[0] for r in transport.call_args_list]
  self.assertEqual([r['fn'] for r in calls],['scene','valid'])
  self.assertEqual(calls[0]['parts']['part'][0][3],.7);self.assertEqual(calls[0]['ignore'],['new'])
  self.assertEqual(c.scene_counts(),dict(staged=2,superseded=1,applied=1))
 def test_snapshot_does_not_share_mutable_pose_or_ignore(self):
  a=np.eye(4);ignore=['held'];c.stage_scene({'part':a},ignore);a[0,3]=99;ignore.append('oops')
  with patch.object(c,'_transport',return_value={'ok':True}) as transport:c._call({'fn':'ik'})
  r=transport.call_args_list[0].args[0];self.assertEqual(r['parts']['part'][0][3],0);self.assertEqual(r['ignore'],['held'])
 def test_immediate_scene_overrides_pending_without_sending_old(self):
  c.stage_scene({'old':np.eye(4)})
  with patch.object(c,'_transport',return_value={'ok':True}) as transport:
   c.scene({'new':np.eye(4)});c._call({'fn':'plan_js'})
  calls=[r.args[0] for r in transport.call_args_list]
  self.assertEqual([r['fn'] for r in calls],['scene','plan_js']);self.assertEqual(list(calls[0]['parts']),['new'])
 def test_failed_scene_upload_never_issues_query_and_retries(self):
  c.stage_scene({'part':np.eye(4)})
  with patch.object(c,'_transport',side_effect=OSError('transport')) as transport:
   with self.assertRaises(OSError):c.valid([{}])
   self.assertEqual(transport.call_count,1)
  self.assertIsNotNone(c._pending_scene)
  with patch.object(c,'_transport',return_value={'ok':True,'valid':[True]}) as transport:c.valid([{}])
  self.assertEqual([r.args[0]['fn'] for r in transport.call_args_list],['scene','valid'])
 def test_rejected_scene_keeps_pending_and_refuses_stale_query(self):
  c.stage_scene({'part':np.eye(4)})
  with patch.object(c,'_transport',return_value={'ok':False,'error':'upload failed'}) as transport:
   with self.assertRaisesRegex(RuntimeError,'scene update failed'):c.valid([{}])
   self.assertEqual(transport.call_count,1)
  self.assertIsNotNone(c._pending_scene)
 def test_new_stage_cannot_interleave_between_upload_and_query(self):
  entered=threading.Event();release=threading.Event();done=threading.Event();events=[]
  c.stage_scene({'old':np.eye(4)})
  def transport(req,wait):
   events.append(req)
   if req['fn']=='scene' and 'old' in req['parts']:entered.set();self.assertTrue(release.wait(2))
   return {'ok':True,'valid':[True]}
  def stage():c.stage_scene({'new':np.eye(4)});done.set()
  with patch.object(c,'_transport',side_effect=transport):
   query=threading.Thread(target=lambda:c.valid([{}]));query.start();self.assertTrue(entered.wait(2))
   update=threading.Thread(target=stage);update.start();self.assertFalse(done.wait(.02));release.set()
   query.join(2);update.join(2);self.assertFalse(query.is_alive());self.assertFalse(update.is_alive());c.valid([{}])
  self.assertEqual([r['fn'] for r in events],['scene','valid','scene','valid'])
 def test_local_mesh_world_updates_immediately_for_socket(self):
  import benchkit
  kit=benchkit.Kit.__new__(benchkit.Kit);kit.socket_phase=True;kit.PARTS=['part'];kit.true_T=lambda n:np.eye(4)
  from unittest.mock import Mock
  kit.plan=Mock();kit.wait=Mock(side_effect=AssertionError('blocking scene upload'));kit.rviz=Mock()
  with patch.object(c,'stage_scene',wraps=c.stage_scene) as stage:kit.obstacles(['part'])
  self.assertEqual(kit.plan.call_args.args[0],'set_obstacles');stage.assert_called_once();kit.wait.assert_not_called()
 def test_peg_scene_remains_immediate(self):
  import benchkit
  from unittest.mock import Mock
  kit=benchkit.Kit.__new__(benchkit.Kit);kit.socket_phase=False;kit.PARTS=[];kit.plan=Mock();kit.wait=Mock(return_value={'ok':True});kit.rviz=Mock()
  with patch.object(c,'stage_scene',side_effect=AssertionError('deferred peg world')):kit.obstacles()
  self.assertIs(kit.wait.call_args.args[0],c.scene)
if __name__=='__main__':unittest.main()
