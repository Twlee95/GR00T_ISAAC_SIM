import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

from gear_sonic.sonic_xr_pipeline.sonic_isaac.startup_diagnostics import StartupDiagnostics, make_report


class StartupDiagnosticsTests(unittest.TestCase):
    def setUp(self):
        self.adapter = SimpleNamespace(
            indices={"body": np.arange(29)}, effort_limits=np.full(29, 88.0),
            snapshot_state=lambda: {"robot": {
                "joint_position": np.zeros(29), "joint_applied_torque": np.zeros(29),
                "root_position_w": [0, 0, 0.75], "root_quaternion_wxyz": [1, 0, 0, 0],
            }},
        )
        self.record = {"body": {key: np.zeros(29) for key in ("q", "kp", "kd", "requested_torque")}}

    def test_report_identifies_target_error_and_limit(self):
        self.record["body"]["q"][3] = 0.8
        self.record["body"]["requested_torque"][3] = 100
        result = make_report(self.adapter, self.record, 0.25, 1.0)
        self.assertEqual(result["largest_joint_error"]["name"], "left_knee_joint")
        self.assertEqual(result["pd_estimate_over_limit"], ["left_knee_joint"])
        self.assertEqual(result["root_height_m"], 0.75)

    def test_logging_is_bounded_and_reset_restarts_sampling(self):
        diagnostic = StartupDiagnostics()
        with patch("builtins.print") as output:
            for stamp in (0, 0.02, 0.24, 0.26, 0.5, 1, 2):
                diagnostic.observe(self.adapter, self.record, stamp)
            self.assertEqual(output.call_count, 4)
            diagnostic.reset()
            diagnostic.observe(self.adapter, self.record, 0)
            self.assertEqual(output.call_count, 5)


if __name__ == "__main__":
    unittest.main()
