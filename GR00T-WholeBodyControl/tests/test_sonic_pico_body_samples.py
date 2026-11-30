from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from gear_sonic.utils.teleop import input_readers


def native_body(*, collapsed=False):
    joints = [
        SimpleNamespace(
            is_valid=True,
            pose=SimpleNamespace(
                position=(0.0, 0.0 if collapsed else index * 0.05, 0.0),
                orientation=(0.0, 0.0, 0.0, 0.98),
            ),
        )
        for index in range(24)
    ]
    return SimpleNamespace(joints=SimpleNamespace(joints=joints.__getitem__)), joints


class BodyValidationTests(unittest.TestCase):
    def test_native_frame_requires_every_joint(self):
        body, joints = native_body()
        accepted = input_readers._body_data_to_24x7(body)
        self.assertEqual(accepted.shape, (24, 7))
        np.testing.assert_array_equal(np.linalg.norm(accepted[:, 3:], axis=1), np.ones(24))
        joints[7].is_valid = False
        self.assertIsNone(input_readers._body_data_to_24x7(body))
        joints[7].is_valid = True
        joints.pop()
        self.assertIsNone(input_readers._body_data_to_24x7(body))

    def test_invalid_or_unusable_pose_is_rejected(self):
        for field, value in (
            ("position", (np.nan, 0, 0)),
            ("position", (0, np.inf, 0)),
            ("position", None),
            ("orientation", (0, 0, 0, 0)),
            ("orientation", (0, 0, 0, 2)),
        ):
            with self.subTest(field=field, value=value):
                body, joints = native_body()
                setattr(joints[6].pose, field, value)
                self.assertIsNone(input_readers._body_data_to_24x7(body))
        body, _ = native_body(collapsed=True)
        self.assertIsNone(input_readers._body_data_to_24x7(body))

    def test_bridge_frames_require_all_positions_and_orientations(self):
        _, joints = native_body()
        positions = [joint.pose.position for joint in joints]
        orientations = [joint.pose.orientation for joint in joints]
        self.assertIsNotNone(input_readers._body_data_to_24x7(dict(
            joint_positions=positions, joint_orientations=orientations)))
        self.assertIsNone(input_readers._body_data_to_24x7(dict(
            joint_positions=positions[:-1], joint_orientations=orientations)))


class ReaderFreshnessTests(unittest.TestCase):
    def setUp(self):
        with patch.object(input_readers, "IsaacTeleopClient"):
            self.reader = input_readers.IsaacTeleopReader()
        self.body = input_readers._body_data_to_24x7(native_body()[0])
        self.now = 10_000_000_000
        clock = patch.object(input_readers.time, "monotonic_ns", side_effect=lambda: self.now)
        clock.start()
        self.addCleanup(clock.stop)

    def test_sdk_capture_time_is_used_for_age_and_duplicate_detection(self):
        capture = self.now - 10_000_000
        sample = self.reader._store_body_sample(self.body, self.now, capture)
        self.assertEqual(sample["timestamp_ns"], capture)
        self.now += 20_000_000
        self.assertIsNone(self.reader._store_body_sample(self.body, self.now, capture))
        self.assertEqual(self.reader.get_latest()["timestamp_ns"], capture)
        # An identical real pose with a new capture time is still valid.
        sample = self.reader._store_body_sample(self.body, self.now, capture + 20_000_000)
        self.assertAlmostEqual(sample["dt"], 0.02)
        self.now += self.reader.MAX_BODY_FRAME_AGE_NS
        self.assertIsNone(self.reader.get_latest())

    def test_discard_rejects_cached_capture_and_inflight_poll(self):
        self.reader._store_body_sample(self.body, self.now, None)
        self.now += 10_000_000
        poll_started_before_discard = self.now - 1
        self.reader.discard_body_samples()
        self.assertIsNone(self.reader.get_latest())
        self.now += 10_000_000
        self.assertIsNone(self.reader._store_body_sample(
            self.body, poll_started_before_discard, None))
        self.assertIsNone(self.reader._store_body_sample(
            self.body, self.now, poll_started_before_discard))
        sample = self.reader._store_body_sample(self.body, self.now, None)
        self.assertEqual(sample["timestamp_ns"], self.now)
        self.assertEqual(sample["dt"], 0)

    def test_invalid_body_clears_cache_without_requiring_controller_loss(self):
        self.reader._store_body_sample(self.body, self.now, None)
        self.now += 20_000_000
        trigger = {"right_trigger_value": 0.5}
        self.reader._latest_controller = trigger
        self.assertIsNone(self.reader._store_body_sample(None, self.now, None))
        self.assertIsNone(self.reader.get_latest())
        self.assertEqual(self.reader.get_controller_data(), trigger)

    def test_stationary_fresh_frames_arm_a_new_pose_window_after_play(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager

        socket = Mock()
        three_point = Mock(enable_smpl_vis=False)
        three_point.process_smpl_pose.return_value = np.zeros((3, 7), np.float32)
        streamer = manager.PoseStreamer(
            socket, self.reader, three_point, num_frames_to_send=3,
            target_fps=50, use_cuda=False, record_dir="", record_format="npz",
        )

        def deliver_stationary_frames():
            # The first sample primes the interpolator.
            for _ in range(4):
                self.now += 20_000_000
                self.reader._store_body_sample(self.body, self.now, None)
                streamer.run_once()
                streamer.run_once()  # Same poll must not count twice.

        with patch.object(manager.time, "sleep"):
            for expected_packets in (1, 2):
                self.reader._store_body_sample(self.body, self.now, None)
                streamer.begin_gui_play()
                streamer.run_once()
                self.assertTrue(streamer.buffer_cleared)
                self.assertEqual(three_point.calibrate_now.call_count, expected_packets - 1)
                deliver_stationary_frames()
                self.assertFalse(streamer.buffer_cleared)
                self.assertEqual(socket.send.call_count, expected_packets)
                self.assertEqual(three_point.calibrate_now.call_count, expected_packets)
                self.assertEqual(streamer.step, expected_packets * 3)

            # Do not interpolate through an XR pause or reuse the old window.
            self.now += self.reader.MAX_BODY_FRAME_AGE_NS + 1
            self.reader._store_body_sample(self.body, self.now, None)
            streamer.run_once()
            self.assertTrue(streamer.buffer_cleared)
            self.assertEqual(socket.send.call_count, 2)


if __name__ == "__main__":
    unittest.main()
