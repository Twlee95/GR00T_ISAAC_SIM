import time
import unittest
from unittest.mock import Mock

from gear_sonic.sonic_xr_pipeline.sonic_isaac.command_readiness import (
    ControlStartupGate, ControlStartupMonitor,
)


def body(stamp, *, stale=False):
    return {"enabled": [True] * 29, "received_monotonic_ns": stamp, "stale": stale}


class ControlStartupGateTest(unittest.TestCase):
    def setUp(self):
        self.gate = ControlStartupGate()

    def observe(self, index, stamp):
        self.gate.observe({"control_loop_type": "cpp", "index": index}, stamp)

    def test_init_commands_and_config_alone_never_start_physics(self):
        self.gate.observe({"robot_config": {}}, 0)
        self.assertFalse(self.gate.update(body(10_000_000), 10_000_000))

    def test_actual_inference_and_fresh_enabled_command_start(self):
        self.observe(0, 10_000_000)
        self.assertFalse(self.gate.update(body(12_000_000), 20_000_000))
        self.observe(1, 30_000_000)
        self.assertFalse(self.gate.update(body(0), 40_000_000))
        self.assertTrue(self.gate.update(body(32_000_000), 40_000_000))

    def test_stale_feedback_does_not_start_with_repeated_writer_commands(self):
        self.observe(0, 0)
        self.observe(1, 20_000_000)
        self.assertFalse(self.gate.update(body(300_000_000), 300_000_000))
        self.observe(1, 300_000_000)
        self.assertFalse(self.gate.update(body(300_000_000), 300_000_000))
        self.observe(2, 320_000_000)
        self.assertFalse(self.gate.update(body(322_000_000), 330_000_000))
        self.observe(3, 340_000_000)
        self.assertTrue(self.gate.update(body(342_000_000), 350_000_000))

    def test_once_started_never_pauses_on_missing_or_stale_data(self):
        self.observe(0, 0)
        self.observe(1, 20_000_000)
        self.assertTrue(self.gate.update(body(22_000_000), 30_000_000))
        for command in (None, body(20_000_000, stale=True),
                        {**body(20_000_000), "enabled": [False] * 29}):
            self.assertTrue(self.gate.update(command, 1_000_000_000))

    def test_missing_stale_disabled_or_future_commands_wait(self):
        self.observe(0, 0)
        self.observe(1, 20_000_000)
        for command in (None, body(20_000_000, stale=True), body(50_000_000),
                        {**body(20_000_000), "enabled": [False] * 29},
                        {**body(20_000_000), "enabled": [True] * 28}):
            self.assertFalse(self.gate.update(command, 40_000_000))

    def test_invalid_feedback_and_logger_restart(self):
        for message in (None, [], {"control_loop_type": "python", "index": 1},
                        {"control_loop_type": "cpp", "index": True},
                        {"control_loop_type": "cpp", "index": -1}):
            self.gate.observe(message, 0)
        self.assertFalse(self.gate.update(body(0), 0))
        self.observe(100, 0)
        self.observe(101, 20_000_000)
        self.observe(0, 40_000_000)
        self.assertFalse(self.gate.update(body(42_000_000), 50_000_000))
        self.observe(1, 60_000_000)
        self.assertTrue(self.gate.update(body(62_000_000), 70_000_000))

    def test_official_single_frame_msgpack_transport_and_latch(self):
        import msgpack
        import zmq

        context = zmq.Context()
        publisher = context.socket(zmq.PUB)
        publisher.setsockopt(zmq.LINGER, 0)
        port = publisher.bind_to_random_port("tcp://127.0.0.1")
        monitor = ControlStartupMonitor(f"tcp://127.0.0.1:{port}")
        try:
            deadline = time.monotonic() + 2
            index = 0
            while monitor.gate.samples < 2 and time.monotonic() < deadline:
                publisher.send(b"g1_debug" + msgpack.packb({"control_loop_type": "cpp", "index": index}))
                time.sleep(0.01)
                monitor.poll()
                index += 1
            self.assertGreaterEqual(monitor.gate.samples, 2)
            publisher.send(b"g1_debugINVALID")
            time.sleep(0.01)
            monitor.poll()
            bridge = Mock()
            bridge.snapshot.side_effect = lambda now: {"body": body(now)}
            self.assertTrue(monitor.update(bridge))
            bridge.snapshot.side_effect = AssertionError("startup latch should no longer poll commands")
            self.assertTrue(monitor.update(bridge))
            monitor.reset()
            self.assertFalse(monitor.gate.started)
            self.assertEqual(monitor.gate.samples, 0)
            bridge.snapshot.side_effect = lambda now: {"body": body(now)}
            self.assertFalse(monitor.update(bridge))
        finally:
            monitor.close()
            publisher.close()
            context.term()


if __name__ == "__main__":
    unittest.main()
