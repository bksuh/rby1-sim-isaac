import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'final'))
from fast_masks import proposals
from identity import choose
from fp_bridge import pose_gate


class Contracts(unittest.TestCase):
    def test_consumed_shape_rejected_not_renormalized_to_false_certainty(self):
        name, _, _ = choose([.98,.005,.005,.005,.005], {'round'})
        self.assertIsNone(name)

    def test_inventory_removes_ambiguity_with_remaining_evidence(self):
        name, probability, _ = choose([.40,.55,.02,.02,.01], {'round'})
        self.assertEqual(name,'square')
        self.assertGreater(probability,.9)

    def test_missing_pegs_are_not_excluded(self):
        self.assertEqual(choose([.05,.05,.05,.80,.05], {'round'})[0], 'keyed')

    def test_uninformative_crop_rejected(self):
        self.assertIsNone(choose([.2]*5, {'round','square','d_flat','keyed'})[0])

    def test_frame_conjugation_and_pose_gate(self):
        prior = np.eye(4); prior[:3,3] = [.4,.1,.8]
        camera = np.eye(4); camera[:3,:3] = [[0,0,1],[-1,0,0],[0,-1,0]]; camera[:3,3] = [.1,0,1.2]
        result = camera @ (np.linalg.inv(camera) @ prior)
        self.assertTrue(pose_gate(prior,result))
        result[0,3] += .02
        self.assertFalse(pose_gate(prior,result))

    def test_invalid_rotation_rejected(self):
        bad = np.eye(4); bad[0,0] = -1
        self.assertFalse(pose_gate(np.eye(4),bad))

    def test_color_instances_and_holes(self):
        rgb = np.full((120,200,3),128,np.uint8)
        rgb[20:70,20:70] = [20,80,220]
        rgb[30:90,110:175] = [230,190,20]
        rgb[45:60,130:145] = 10
        found = proposals(rgb, ['blue block','yellow block'])
        self.assertEqual(len(found),2)
        self.assertTrue(found[1]['mask'][50,135])
        self.assertFalse(np.logical_and(found[0]['mask'], found[1]['mask']).any())

    def test_empty_scene(self):
        self.assertEqual(proposals(np.full((120,200,3),128,np.uint8), ['blue block']), [])

    def test_bad_inventory_input(self):
        self.assertIsNone(choose([float('nan')]*5)[0])


if __name__ == '__main__':
    unittest.main()
