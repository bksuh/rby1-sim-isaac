import json, os, sys, unittest
from pathlib import Path
import numpy as np
ROOT = Path.cwd() if os.environ.get('ASTRA_STAGED_FINAL') else Path(__file__).resolve().parents[1]
sys.path.insert(0, os.environ.get('ASTRA_STAGED_FINAL', str(ROOT/'final')))
import scene_association as assoc


class SceneAssociationTests(unittest.TestCase):
    def setUp(self):
        self.r = json.loads((Path(__file__).parent/'fixtures/turnover_identity.json').read_text())
        self.est = {n: np.array(T) for n,T in self.r['estimates'].items()}
        self.names = [n for n in self.r['classes'] if n.endswith('_socket') and n not in self.r['placed']]

    def test_recorded_post_turnover_keeps_unseen_neighbour_and_dropped_identity(self):
        updates = assoc.associate(self.r['detections'],self.est,self.names,self.r['classes'],self.r['drop_anchor'])
        self.assertEqual(set(updates), {'keyed_socket','square_socket'})
        np.testing.assert_allclose(updates['keyed_socket'][:2,3],[.464,.237],atol=.002)
        self.est.update(updates)
        # The actual later bad drop at (.49,.09) is now excluded by the
        # unchanged 120 mm free-spot rule, using only retained estimates.
        self.assertLess(np.linalg.norm(np.array([.49,.09])-self.est['dual_socket'][:2,3]),.12)

    def test_socket_origin_flip_does_not_change_physical_centre_identity(self):
        T = np.eye(4);T[:3,3] = [.4,.2,.822];T[:3,:3] = [[1,0,0],[0,0,1],[0,-1,0]]
        U = T @ np.diag([1,-1,-1,1]);U[:3,3] += .039*T[:3,2]
        pr = np.zeros(10);pr[-1] = 1
        rows = [('socket',U,'standing',pr)]
        out = assoc.associate(rows, {'square_socket':T}, ['square_socket','dual_socket'], self.r['classes'])
        self.assertEqual(set(out),{'square_socket'})

    def test_no_detection_never_invents_a_pose_from_release_anchor(self):
        self.assertEqual(assoc.associate([],self.est,self.names,self.r['classes'],self.r['drop_anchor']),{})

    def test_initial_inventory_still_uses_class_assignment(self):
        rows = [d for d in self.r['detections'] if np.asarray(d[1])[0,3]<.60]
        names = [n for n in self.r['classes'] if n.endswith('_socket')]
        out = assoc.associate(rows,{},names,self.r['classes'])
        self.assertEqual(set(out),{'square_socket','round_socket'})

if __name__ == '__main__': unittest.main()
