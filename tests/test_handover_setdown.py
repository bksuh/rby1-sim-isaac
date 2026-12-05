"""A failed direct placement must have the same central recovery as a relay."""
import ast,os,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
FINAL=Path(os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')))
sys.path[:0]=[str(FINAL),str(ROOT/'final')]
import socket_support

class HandoverSetdown(unittest.TestCase):
    def test_receiver_has_shared_recovery_when_original_pickup_is_far_on_giver_side(self):
        points=socket_support.setdown_spots((.35,.32),[(.675,.042),(.42,-.25),(.50,.30)],'left')
        self.assertTrue(any(np.linalg.norm(p-[.45,0.])<1e-8 for p in points))
        self.assertTrue(all(np.linalg.norm(p-[.675,.042])>.11 for p in points))

    def test_occupied_centres_are_not_forced_as_last_resort(self):
        self.assertEqual(socket_support.setdown_spots((.45,.05),[(.45,.05)],'left'),[])

    def test_actual_direct_handover_can_repick_from_middle(self):
        tree=ast.parse((FINAL/'socketflow.py').read_text())
        conditions=[ast.unparse(n.test) for n in ast.walk(tree) if isinstance(n,ast.If)]
        self.assertIn('put_ and free_of(A_)',conditions)
        self.assertNotIn('put_ and relay',conditions)

if __name__=='__main__':unittest.main()
