"""Warmup initializes math, never manufactures a captured body frame."""
from pathlib import Path
import sys
import unittest
from unittest.mock import Mock, patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac import smpl_stream


class WarmupTests(unittest.TestCase):
    def test_warmup_discards_math_results_and_does_not_convert_raw(self):
        converter = smpl_stream.SmplConverter.__new__(smpl_stream.SmplConverter)
        converter._from_axis_angles = Mock(return_value={"initialization_only": True})
        converter.convert = Mock(side_effect=AssertionError("must not fabricate a PICO frame"))
        with patch.object(smpl_stream, "hand_reference") as hand:
            self.assertIsNone(converter.warmup())
        self.assertEqual(converter._from_axis_angles.call_count, 3)
        for call in converter._from_axis_angles.call_args_list:
            for value, shape in zip(call.args, ((69,), (3,), (3,))):
                self.assertEqual(value.shape, shape)
                np.testing.assert_array_equal(value, np.zeros(shape, np.float32))
        self.assertEqual(hand.call_count, 4)
        converter.convert.assert_not_called()

    def test_invalid_live_sample_still_skips_fk_after_warmup(self):
        converter = smpl_stream.SmplConverter.__new__(smpl_stream.SmplConverter)
        converter._from_axis_angles = Mock()
        raw = np.zeros((24, 7), np.float32)
        raw[:, 6] = 1
        output = converter.convert(raw, np.ones(24, np.uint8))
        self.assertFalse(output["valid"])
        self.assertTrue(np.isnan(output["body_pose"]).all())
        converter._from_axis_angles.assert_not_called()


if __name__ == "__main__":
    unittest.main()
