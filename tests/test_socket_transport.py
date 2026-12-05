"""Replay a rejected dual carry with the actual meshes and held transforms."""
import json,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
sys.path[:0]=[str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import motion,ik
from benchkit import Kit

class SocketTransport(unittest.TestCase):
    def setUp(self):
        self.r=json.loads((Path(__file__).parent/'fixtures/dual_socket_transport.json').read_text())
        centre=np.eye(4);centre[2,3]=.0195
        self.boxes={s:(np.array(h['pose'])@centre,(.084,.066,.039)) for s,h in self.r['held'].items()}
        motion.set_obstacles(self.r['scene']);motion.set_tight(False)
    def tearDown(self):
        motion.set_obstacles({});motion.set_tight(False)
    def test_dual_carry_can_leave_false_sphere_collision_with_mesh_checks(self):
        path=motion.slot_transport(self.r['q'],self.r['goal'],self.boxes)
        self.assertIsNotNone(path)
        self.assertEqual(path[-1],self.r['goal'])
    def test_real_part_in_the_transport_path_still_blocks_both_hands(self):
        q={k:(v+self.r['goal'][k])/2 for k,v in self.r['q'].items()}
        obstacle=ik.ee_pose('left',q)@self.boxes['left'][0]
        motion.set_obstacles({**self.r['scene'],'round_socket':obstacle})
        self.assertIsNone(motion.slot_transport(self.r['q'],self.r['goal'],self.boxes))
    def test_held_part_crossing_bin_wall_is_rejected(self):
        # A deliberately displaced held estimate intersects the far bin wall;
        # robot meshes alone must not make this transport valid.
        q=self.r['goal'];T=np.eye(4);T[:3,3]=(.812,0,.803)
        boxes={**self.boxes,'left':(np.linalg.inv(ik.ee_pose('left',q))@T,(.084,.066,.039))}
        self.assertIsNone(motion.slot_transport(q,q,boxes))

    def test_clear_local_route_does_not_call_the_gpu_planner(self):
        kit=Kit.__new__(Kit);kit.motion_limits=lambda held:(4.5,14.);kit.out=[]
        kit.plan=lambda fn,*args:getattr(motion,fn)(*args)
        def unexpected(*args):raise AssertionError('clear carry unnecessarily called GPU planner')
        kit.route=unexpected
        path=kit.slot_route(self.r['q'],self.r['goal'],self.boxes)
        self.assertEqual(path[-1],self.r['goal'])

    def test_blocked_local_route_still_uses_the_existing_global_planner(self):
        q={k:(v+self.r['goal'][k])/2 for k,v in self.r['q'].items()}
        obstacle=ik.ee_pose('left',q)@self.boxes['left'][0]
        motion.set_obstacles({**self.r['scene'],'round_socket':obstacle})
        kit=Kit.__new__(Kit);kit.motion_limits=lambda held:(4.5,14.);kit.out=[]
        kit.plan=lambda fn,*args:getattr(motion,fn)(*args)
        calls=[]
        def global_route(start,goal):calls.append((start,goal));return None
        kit.route=global_route
        self.assertIsNone(kit.slot_route(self.r['q'],self.r['goal'],self.boxes))
        self.assertEqual(calls,[(self.r['q'],self.r['goal'])])
        self.assertFalse(motion.get_tight())

if __name__=='__main__':unittest.main()
