"""An old C++ control stream must never authorize a new simulator session."""

import unittest
from unittest.mock import Mock

from gear_sonic.sonic_xr_pipeline.sonic_isaac.session_control import SIM_ENDPOINT, SimulatorPlaybackRelay


class ExplicitPlayTests(unittest.TestCase):
    def test_stream_and_policy_readiness_alone_do_not_arm(self):
        send = Mock()
        relay = SimulatorPlaybackRelay(send)
        self.assertFalse(relay.arm_when_ready(True))
        send.assert_not_called()

    def test_play_waits_for_reference_then_requires_simulator_ack(self):
        send = Mock()
        relay = SimulatorPlaybackRelay(send)
        relay.request_play()
        self.assertFalse(relay.arm_when_ready(False))
        send.assert_not_called()
        self.assertTrue(relay.arm_when_ready(True))
        send.assert_called_once_with(SIM_ENDPOINT, "play", timeout_ms=2000)
        self.assertTrue(relay.arm_when_ready(True))
        self.assertEqual(send.call_count, 1)

    def test_failed_ack_cannot_arm_physics(self):
        send = Mock(side_effect=RuntimeError("no simulator"))
        relay = SimulatorPlaybackRelay(send)
        relay.request_play()
        with self.assertRaisesRegex(RuntimeError, "no simulator"):
            relay.arm_when_ready(True)
        self.assertFalse(relay.armed)

    def test_stop_removes_play_intent_and_requires_another_click(self):
        send = Mock()
        relay = SimulatorPlaybackRelay(send)
        relay.request_play()
        self.assertTrue(relay.arm_when_ready(True))
        relay.pause()
        send.assert_called_with(SIM_ENDPOINT, "pause", timeout_ms=2000)
        self.assertFalse(relay.arm_when_ready(True))
        relay.request_play()
        self.assertTrue(relay.arm_when_ready(True))
        self.assertEqual(send.call_count, 3)
