import sys
import unittest
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'tools'))
from score_calibration_perception import orientation_errors, score


def pose(axis, angle):
    result = np.eye(4)
    result[:3, :3] = Rotation.from_euler(axis, angle, degrees=True).as_matrix()
    return result


class PoseScoring(unittest.TestCase):
    def test_mating_symmetry_does_not_hide_d_key_reversal(self):
        for shape in ('d_flat', 'keyed'):
            result = orientation_errors(pose('z', 179), np.eye(4), shape)
            self.assertTrue(result['reversed_180'])
            self.assertGreater(result['mating_deg'], 178)
        self.assertAlmostEqual(orientation_errors(pose('z', 91), np.eye(4), 'square')['mating_deg'], 1)
        self.assertAlmostEqual(orientation_errors(pose('z', 73), np.eye(4), 'round')['mating_deg'], 0)

    def test_axis_reversal_is_not_free_round_symmetry(self):
        result = orientation_errors(pose('x', 180), np.eye(4), 'round')
        self.assertAlmostEqual(result['mating_deg'], 180)
        self.assertIsNone(result['twist_deg'])
        self.assertFalse(result['reversed_180'])

    def test_wrong_type_never_counts_as_pose_success(self):
        result = score({'keyed_peg': np.eye(4)}, {'d_flat_peg': np.eye(4)})
        self.assertEqual(result['joint_success'], 0)
        self.assertFalse(result['rows'][0]['identity_correct'])

    def test_missing_objects_remain_in_denominator(self):
        result = score({}, {'keyed_peg': np.eye(4)})
        self.assertEqual(result['gt_count'], 1)
        self.assertEqual(result['missing_gt'], ['keyed_peg'])


if __name__ == '__main__':
    unittest.main()
