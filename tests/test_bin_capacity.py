import sys,unittest,time
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'final'))
import bin_slots as slots
class BinCapacityTests(unittest.TestCase):
 def test_first_placement_keeps_room_for_five(self):
  result=slots.capacity_available(width=.084,target=5)
  self.assertEqual({slots.name_of(p) for p in result},{'left','left2','right','right2'})
 def test_central_front_slots_must_remain_accessible(self):
  left=slots.SLOTS['left'];middle=slots.SLOTS['Top-middle']
  self.assertNotIn(middle,slots.capacity_available([left],width=.084,target=5))
  self.assertIn(middle,slots.capacity_available([left,slots.SLOTS['right']],width=.084,target=5))
 def test_paired_back_row_cannot_block_both_front_centres(self):
  used=[slots.SLOTS[n] for n in ('left','Top-right-middle','left2','right2')]
  self.assertEqual(slots.completion_capacity(used),0)
  self.assertGreaterEqual(slots.completion_capacity([slots.SLOTS['left'],slots.SLOTS['right']]),3)
 def test_wrong_grip_cannot_seal_access_for_a_feasible_finish(self):
  used=[slots.SLOTS['left2'],slots.SLOTS['Top-right-middle']]
  self.assertGreaterEqual(slots.completion_capacity(used,wide_only=False),3)
  self.assertEqual(slots.capacity_available(used,width=.084,target=5),[])
  self.assertTrue(slots.capacity_available(used,width=.066,target=5))
 def test_partial_goal_keeps_fast_back_row_options(self):
  self.assertEqual(slots.capacity_available(width=.084,target=1),slots.available(width=.084))
 def test_back_row_is_available_after_front_four(self):
  used=[slots.SLOTS[n] for n in ('left','left2','right','right2')]
  result=slots.capacity_available(used,width=.084,target=5)
  self.assertTrue(result);self.assertTrue(all(slots.name_of(p).startswith('Top-') for p in result))
 def test_actual_jaw_clearance_remains_authoritative(self):
  used=[slots.SLOTS[n] for n in ('left','left2','right2','Top-middle')]
  # 2 mm real release offset closes the nominal 2 mm narrow-grip clearance.
  T=slots.pose(slots.SLOTS['right2']);T[1,3]+=.002
  self.assertEqual(slots.capacity_available(used,width=.084,occupied=[T]),[])
  self.assertEqual(slots.capacity_available(used,width=.066,occupied=[T]),[])
 def test_many_geometry_states_always_return_subset_of_available(self):
  names=list(slots.SLOTS)
  for mask in range(128):
   used=[slots.SLOTS[n] for i,n in enumerate(names) if mask&(1<<i)]
   for width in (None,.066,.084):
    out=slots.capacity_available(used,width=width,target=5)
    self.assertTrue(set(out)<=set(slots.available(used,width=width)))
 def test_full_nominal_sequence_retains_both_initial_front_hands(self):
  used=[]
  for name in ('left','right','left2','right2','Top-middle'):
   target=slots.SLOTS[name]
   self.assertIn(target,slots.capacity_available(used,width=.084,target=5));used.append(target)
if __name__=='__main__':unittest.main()
