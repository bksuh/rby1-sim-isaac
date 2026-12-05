import os,sys,json,unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import bin_departure,ik,motion
class BinDepartureTests(unittest.TestCase):
 def setUp(self):
  self.r=json.loads((Path(__file__).parent/'fixtures/bin_exit_observed.json').read_text());self.q=self.r['q'];self.goal=self.r['goal']
  self.kit=SimpleNamespace(ARM=ik.ARM,ik=ik,bin_exit_arms={'left'},note='next pickup',out=[],plan=lambda fn,*a:getattr(motion,fn)(*a))
  motion.set_obstacles(self.r['est'],['d_flat_socket']);motion.set_tight(False)
 def tearDown(self):motion.set_obstacles({});motion.set_tight(False)
 def test_historical_departure_is_reachable_and_every_joint_sample_checked(self):
  checked=[]
  def move(q,segs,extra,held):
   rows=motion.trajectory(q,segs,held,socket_clock=True)
   self.assertIsNotNone(rows);checked.extend(rows);return {**q,**rows[-1],**extra}
  self.kit.move=move
  q=bin_departure.leave(self.kit,self.q,self.goal,{})
  self.assertTrue(checked);self.assertFalse(self.kit.bin_exit_arms)
  E=ik.ee_pose('left',q);self.assertAlmostEqual(E[0,3],.57,delta=.0006);self.assertGreater(E[2,3],1.079)
  for n in ik.ARM['right']:self.assertEqual(q[n],self.q[n])
  self.assertEqual(self.kit.note,'next pickup')
 def test_blocked_exit_is_not_played_and_not_marked_clear(self):
  self.kit.move=lambda q,*a:q
  q=bin_departure.leave(self.kit,self.q,self.goal,{})
  self.assertIs(q,self.q);self.assertEqual(self.kit.bin_exit_arms,{'left'})
 def test_holding_hand_is_never_treated_as_released(self):
  self.kit.move=Mock(side_effect=AssertionError('held arm exit'))
  q=bin_departure.leave(self.kit,self.q,self.goal,{},held={'left':(np.eye(4),(.084,.066,.039))})
  self.assertIs(q,self.q);self.kit.move.assert_not_called();self.assertFalse(self.kit.bin_exit_arms)
 def test_stationary_arm_waits_until_its_next_move(self):
  self.kit.move=Mock(side_effect=AssertionError('unrequested arm motion'))
  q=bin_departure.leave(self.kit,self.q,self.q,{})
  self.assertIs(q,self.q);self.assertEqual(self.kit.bin_exit_arms,{'left'})
 def test_loaded_side_callback_protects_hold_even_without_explicit_box(self):
  self.kit.loaded_sides=lambda:{'left'}
  self.kit.move=Mock(side_effect=AssertionError('moved a loaded arm'))
  self.assertIs(bin_departure.leave(self.kit,self.q,self.goal,{}),self.q)
  self.kit.move.assert_not_called()
 def test_torso_only_motion_also_clears_empty_hand(self):
  self.kit.move=lambda q,segs,*a:{**q,**segs['left'][-1]}
  goal={**self.q,'torso_3':self.q['torso_3']+.1}
  result=bin_departure.leave(self.kit,self.q,goal,{})
  self.assertIsNot(result,self.q);self.assertFalse(self.kit.bin_exit_arms)
if __name__=='__main__':unittest.main()
