"""Replay estimated geometry for a tilt that the fixed torso cannot reach."""
import json,os,sys,unittest
from pathlib import Path
import numpy as np
ROOT=Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path[:0]=[os.environ.get('ASTRA_STAGED_FINAL',str(ROOT/'final')),str(ROOT/'final'),str(ROOT/'runtime/course/sim')]
import motion,posture_load
from scipy.spatial.transform import Rotation

class BodyTurnover(unittest.TestCase):
    def setUp(self):
        data=json.loads((Path(__file__).parent/'fixtures/estimated_turnover.json').read_text())
        self.scene={n:np.array(T) for n,T in data['scene'].items()}
        self.ignore=data['ignore'];self.c=data['candidate']
        for k in ('target','held'):self.c[k]=np.array(self.c[k])
        self.tight=motion.get_tight();motion.set_tight(False)
        motion.set_obstacles(self.scene,self.ignore)

    def tearDown(self):
        motion.set_tight(self.tight)
        motion.set_obstacles({},[])

    def test_fixed_torso_failure_gets_checked_load_safe_body_route(self):
        c=self.c
        self.assertIsNone(motion.ik.solve(c['side'],c['target'],c['start'],iters=150))
        result=motion.turnover_body([c])
        self.assertIsNotNone(result)
        goal=result['route'][-1];E=motion.ik.ee_pose(c['side'],goal)
        self.assertLess(np.linalg.norm(E[:3,3]-c['target'][:3,3]),.003)
        self.assertLess(Rotation.from_matrix(E[:3,:3].T@c['target'][:3,:3]).magnitude(),np.radians(1.))
        self.assertTrue(posture_load.report(goal)['ok'])
        self.assertFalse(motion.get_tight())

    def test_another_socket_at_the_destination_rejects_body_motion(self):
        obstacle=self.c['target']@self.c['held']
        self.scene['dual_socket']=obstacle
        motion.set_obstacles(self.scene,self.ignore)
        self.assertIsNone(motion.turnover_body([self.c]))
        self.assertFalse(motion.get_tight())

if __name__=='__main__':unittest.main()
