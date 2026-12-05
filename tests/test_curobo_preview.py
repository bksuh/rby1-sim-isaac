import sys,os,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')),str(ROOT/'final')]
import curobo_client as c
class PreviewSceneTests(unittest.TestCase):
 def setUp(self):self.state=(c._pending_scene,c._applied_scene);c._pending_scene=None;c._applied_scene=None
 def tearDown(self):c._pending_scene,c._applied_scene=self.state
 def test_preview_query_restores_newest_pending_world_before_ordinary_query(self):
  c.stage_scene({'actual':np.eye(4)},[])
  with patch.object(c,'_transport',return_value={'ok':True,'valid':[False,True]}) as tx:
   self.assertEqual(c.valid_in_scene({'held':np.eye(4)},['held'],[{},{}]),[False,True])
   self.assertEqual(len(tx.call_args_list),2)
   c.valid([{},{}])
  req=[x.args[0] for x in tx.call_args_list]
  self.assertEqual([r['fn'] for r in req],['scene','valid','scene','valid'])
  self.assertEqual(list(req[0]['parts']),['held']);self.assertEqual(list(req[2]['parts']),['actual'])
 def test_already_applied_world_restored_even_if_preview_query_fails(self):
  with patch.object(c,'_transport',return_value={'ok':True}):c.scene({'actual':np.eye(4)},[])
  with patch.object(c,'_transport',side_effect=[{'ok':True},OSError('disconnected')]):
   with self.assertRaises(OSError):c.valid_in_scene({'temporary':np.eye(4)},[],[{}])
  self.assertEqual(list(c._pending_scene['parts']),['actual'])
  with patch.object(c,'_transport',return_value={'ok':True,'valid':[True]}) as tx:c.valid([{}])
  self.assertEqual(list(tx.call_args_list[0].args[0]['parts']),['actual'])
 def test_no_baseline_refuses_temporary_world(self):
  with patch.object(c,'_transport') as tx:
   with self.assertRaisesRegex(RuntimeError,'No current world'):c.valid_in_scene({},[],[{}])
   tx.assert_not_called()
 def test_rejected_scene_does_not_query_and_keeps_real_world(self):
  c.stage_scene({'actual':np.eye(4)},[])
  with patch.object(c,'_transport',return_value={'ok':False}) as tx:
   with self.assertRaises(RuntimeError):c.valid_in_scene({},[],[{}])
   self.assertEqual(tx.call_count,1)
  self.assertEqual(list(c._pending_scene['parts']),['actual'])
if __name__=='__main__':unittest.main()
