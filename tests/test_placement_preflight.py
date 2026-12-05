import os,sys,json,unittest
from pathlib import Path
from unittest.mock import patch
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import motion,ik,bin_slots,placement_targets
class PlacementPreflightTests(unittest.TestCase):
 def setUp(self):
  self.old_scene=dict(motion._SCENE);self.old_ignore=set(motion.IGNORE);self.tight=motion.get_tight()
 def tearDown(self):
  motion.set_obstacles(self.old_scene,self.old_ignore);motion.set_tight(self.tight)
 def test_precheck_rejects_historical_lift_before_closure_and_restores_world(self):
  r=json.loads((Path(__file__).parent/'fixtures/unplaceable_lift.json').read_text());T=np.eye(4);T[2,3]=.0195
  prior=np.eye(4);prior[:3,3]=(.4,.2,.78);motion.set_obstacles({'round_socket':prior},['round_socket']);motion.set_tight(True)
  cs=[(i,row[6],row[4]) for i,row in enumerate(r['candidates']) if row[6] is not None]
  self.assertTrue(cs) # endpoint IK succeeded, but the actual placement cannot
  self.assertFalse(motion.placement_precheck('left',r['q'],cs,{'left':(np.array(r['held'])@T,(.084,.066,.039))},r['scene'],['square_socket']))
  self.assertEqual(set(motion._SCENE),{'round_socket'});np.testing.assert_equal(motion._SCENE['round_socket'],prior)
  self.assertEqual(motion.IGNORE,{'round_socket'});self.assertTrue(motion.get_tight())
 def test_other_hand_remains_available_on_same_estimated_scene(self):
  r=json.loads((Path(__file__).parent/'fixtures/alternative_hand_grasp.json').read_text());ch=r['choice'];sd=r['side'];scene={n:np.array(T) for n,T in r['scene'].items()}
  held=np.linalg.inv(ch[2])@scene[r['name']];held[0,3]+=.008-(held@np.array([0.,0.,.0195,1.]))[0]
  box=np.eye(4);box[2,3]=.0195;table=json.loads((ROOT/'final/canned/slot_ik.json').read_text());found=False
  occupied=[scene[n] for n in r['placed'] if n in scene];slots=bin_slots.capacity_available(r['used'],sd,ch[1],occupied)
  for slot in slots:
   for yaw in bin_slots.yaws(slot):
    E=bin_slots.pose(slot,yaw)@np.linalg.inv(held)
    for axis in ('x','y'):
     tab=table.get(f'{sd}|{slot[0]:.3f},{slot[1]:.3f}|{yaw:.2f}|{axis}')
     if not tab:continue
     q={**ch[4],**tab};sol=ik.solve(sd,E,q,iters=300)
     if sol and motion.placement_precheck(sd,ch[4],[(0,{**q,**sol},E)],{sd:(held@box,(.084,.066,.039))},scene,[r['name']]):found=True;break
    if found:break
   if found:break
  self.assertTrue(found)
 def test_exception_restores_scene_ignore_and_margin(self):
  scene={'square_socket':np.eye(4)};motion.set_obstacles(scene,['square_socket']);motion.set_tight(True)
  with patch.object(placement_targets,'prepare',side_effect=RuntimeError('solver error')):
   with self.assertRaisesRegex(RuntimeError,'solver error'):motion.placement_precheck('left',{},[],{},{},[])
  self.assertEqual(set(motion._SCENE),{'square_socket'});self.assertEqual(motion.IGNORE,{'square_socket'});self.assertTrue(motion.get_tight())
if __name__=='__main__':unittest.main()
