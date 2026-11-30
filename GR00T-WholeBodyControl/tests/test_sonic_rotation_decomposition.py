import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from gear_sonic.trl.utils.rotation_conversion import decompose_rotation_aa, quaternion_multiply_np


class RotationDecompositionTests(unittest.TestCase):
    def check_rotations(self, rotvecs):
        rotvecs = np.asarray(rotvecs, dtype=np.float64)
        with np.errstate(divide="raise", invalid="raise"):
            twist, swing = decompose_rotation_aa(rotvecs, np.array([0, 1, 0]))
        for quat in (twist, swing):
            self.assertTrue(np.isfinite(quat).all())
            np.testing.assert_allclose(np.linalg.norm(quat, axis=1), 1.0, atol=1e-12)
            # This is the SciPy call that crashed on the first streamed pose.
            Rotation.from_quat(quat[:, [1, 2, 3, 0]]).as_euler("XYZ")
        combined = quaternion_multiply_np(twist, swing)
        actual = Rotation.from_quat(combined[:, [1, 2, 3, 0]]).as_matrix()
        np.testing.assert_allclose(actual, Rotation.from_rotvec(rotvecs).as_matrix(), atol=1e-12)
        return twist, swing

    def test_zero_elbow_rotation_produces_identity(self):
        twist, swing = self.check_rotations([[0, 0, 0]])
        np.testing.assert_array_equal(twist, [[1, 0, 0, 0]])
        np.testing.assert_array_equal(swing, [[1, 0, 0, 0]])

    def test_near_zero_and_mixed_batch_preserve_original_rotation(self):
        self.check_rotations([[0, 0, 0], [1e-12, -1e-12, 2e-12], [0.3, -0.7, 0.2], [0, 1.1, 0]])

    def test_perpendicular_half_turn_has_finite_decomposition(self):
        twist, _ = self.check_rotations([[np.pi, 0, 0], [0, 0, np.pi]])
        np.testing.assert_array_equal(twist, [[1, 0, 0, 0], [1, 0, 0, 0]])

    def test_invalid_tracking_is_rejected_instead_of_becoming_identity(self):
        for value in (np.nan, np.inf):
            with self.assertRaisesRegex(ValueError, "finite"):
                decompose_rotation_aa([[value, 0, 0]], [0, 1, 0])
        with self.assertRaisesRegex(ValueError, "nonzero"):
            decompose_rotation_aa([[0, 0, 0]], [0, 0, 0])


if __name__ == "__main__":
    unittest.main()
