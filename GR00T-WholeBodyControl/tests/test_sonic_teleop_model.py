import importlib.util
import unittest

import numpy as np


@unittest.skipUnless(importlib.util.find_spec("pinocchio"), "requires the Teleop container's Pinocchio")
class SonicTeleopModelTests(unittest.TestCase):
    def test_official_model_and_three_point_calibration_without_headset(self):
        from gear_sonic.scripts.pico_manager_thread_server import ThreePointPose

        processor = ThreePointPose()
        try:
            self.assertEqual(type(processor._robot_model).__module__,
                             "gear_sonic.data.robot_model.robot_model")
            raw = np.zeros((24, 7), dtype=np.float32)
            raw[:, 6] = 1.0
            raw[22, :3] = [0.2, 1.0, 0.3]
            raw[23, :3] = [-0.2, 1.0, 0.3]
            raw[12, :3] = [0.0, 1.4, 0.0]
            self.assertTrue(processor.calibrate_now(raw))
            poses = processor.process_smpl_pose(raw)
            self.assertEqual(poses.shape, (3, 7))
            self.assertTrue(np.isfinite(poses).all())
        finally:
            processor.close()
