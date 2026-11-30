import time
import unittest

import numpy as np

from gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.recorded_smpl import (
    RecordedSmplSubscriber,
    _latest_pose,
)
from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message


def pose_packet(source_ns, newest_index=9, *, version=3, root=None):
    if root is None:
        root = ((1.0, 0.0, 0.0, 0.0), (0.5, 0.5, 0.5, 0.5))
    return pack_pose_message({
        "frame_index": np.array([newest_index - 1, newest_index], dtype=np.int64),
        "smpl_pose": np.arange(126, dtype=np.float32).reshape(2, 21, 3),
        "smpl_joints": np.arange(144, dtype=np.float32).reshape(2, 24, 3),
        "body_quat_w": np.asarray(root, dtype=np.float32),
        "timestamp_monotonic": np.array([source_ns * 1e-9], dtype=np.float64),
        "timestamp_realtime": np.array([1795000000.25], dtype=np.float64),
        "toggle_data_collection": np.array([True]),
        "toggle_data_abort": np.array([False]),
        "token_state": np.ones(64, dtype=np.float32),
    }, version=version)


class RecordedSmplPacketTests(unittest.TestCase):
    def test_latest_wire_row_retains_time_shape_and_values(self):
        row = _latest_pose(pose_packet(11_123_456_789), 11_200_000_000)
        self.assertTrue(row["valid"])
        self.assertEqual(row["frame_index"], 9)
        self.assertEqual(row["source_monotonic_ns"], 11_123_456_789)
        self.assertEqual(row["source_wall_time_ns"], 1_795_000_000_250_000_000)
        self.assertEqual(row["received_monotonic_ns"], 11_200_000_000)
        np.testing.assert_array_equal(row["body_pose"], np.arange(63, 126).reshape(21, 3))
        np.testing.assert_array_equal(row["joint_positions_local"], np.arange(72, 144).reshape(24, 3))
        np.testing.assert_array_equal(row["body_quat_wxyz"], [0.5, 0.5, 0.5, 0.5])
        self.assertNotIn("token_state", row)

    def test_missing_malformed_non_v3_or_invalid_quaternion(self):
        for packet in (
            b"pose",
            pose_packet(1_000_000_000)[:-1],
            pose_packet(1_000_000_000, version=4),
            pose_packet(1_000_000_000, root=((1, 0, 0, 0), (0, 0, 0, 0))),
            pose_packet(1_000_000_000, root=((1, 0, 0, 0), (1, np.nan, 0, 0))),
        ):
            with self.subTest(packet=packet[:10]), self.assertRaises(ValueError):
                _latest_pose(packet, 1_010_000_000)


class RecordedSmplTransportTests(unittest.TestCase):
    def setUp(self):
        import zmq

        self.context = zmq.Context()
        self.addCleanup(self.context.term)
        self.publisher = self.context.socket(zmq.XPUB)
        self.addCleanup(self.publisher.close, linger=0)
        port = self.publisher.bind_to_random_port("tcp://127.0.0.1")
        self.reader = RecordedSmplSubscriber(f"tcp://127.0.0.1:{port}")
        self.addCleanup(self.reader.close)
        self.assertTrue(self.publisher.poll(1000), "No pose topic subscription")
        self.assertEqual(self.publisher.recv(), b"\x01pose")

    def send_pose(self, stamp, index=9):
        self.publisher.send(pose_packet(stamp, index))
        self.assertTrue(self.reader._socket.poll(1000), "Pose was not delivered")

    def test_missing_future_recent_and_stale_samples_have_a_fixed_schema(self):
        empty = self.reader.sample()
        self.assertFalse(empty["valid"])
        stamp = time.monotonic_ns()
        self.send_pose(stamp)
        self.assertFalse(self.reader.sample(now_ns=stamp - 100)["valid"])
        fresh = self.reader.sample(now_ns=stamp + 100)
        self.assertEqual(fresh["frame_index"], 9)
        self.assertTrue(fresh["valid"])
        self.assertEqual(self.reader.sample(now_ns=stamp + 100_000_000)["frame_index"], 9)
        expired = self.reader.sample(now_ns=stamp + 251_000_000)
        self.assertFalse(expired["valid"])
        self.assertEqual(expired["frame_index"], -1)
        self.assertTrue(np.isnan(expired["body_pose"]).all())
        for name in fresh:
            self.assertEqual(np.asarray(fresh[name]).shape, np.asarray(expired[name]).shape)
            self.assertEqual(np.asarray(fresh[name]).dtype, np.asarray(expired[name]).dtype)

    def test_reset_drops_cached_and_queued_pre_reset_pose_but_accepts_restarted_index(self):
        stamp = time.monotonic_ns()
        self.send_pose(stamp, 20)
        self.assertTrue(self.reader.sample()["valid"])
        self.send_pose(stamp, 21)
        self.reader.reset()
        self.assertFalse(self.reader.sample()["valid"])
        self.send_pose(stamp, 22)
        self.assertFalse(self.reader.sample()["valid"])
        fresh = time.monotonic_ns()
        self.send_pose(fresh, 2)
        self.assertEqual(self.reader.sample()["frame_index"], 2)

    def test_malformed_packet_cannot_keep_validating_previous_pose(self):
        self.send_pose(time.monotonic_ns())
        self.assertTrue(self.reader.sample()["valid"])
        self.publisher.send(b"pose-invalid")
        self.assertTrue(self.reader._socket.poll(1000))
        self.assertFalse(self.reader.sample()["valid"])


if __name__ == "__main__":
    unittest.main()
