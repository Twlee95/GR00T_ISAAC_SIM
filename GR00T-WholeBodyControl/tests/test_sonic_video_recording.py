import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

from gear_sonic.sonic_xr_pipeline.sonic_isaac.video_recording import CAMERAS, SimulationVideoRecorder


class VideoRecordingTests(unittest.TestCase):
    def environment(self):
        scene = {name: SimpleNamespace(data=SimpleNamespace(output={
            "rgb": np.full((1, 20, 24, 4), 127, dtype=np.uint8),
        })) for name in CAMERAS.values()}
        scene["robot"] = SimpleNamespace(data=SimpleNamespace(
            joint_pos=np.zeros((1, 43)), joint_vel=np.zeros((1, 43))))
        return SimpleNamespace(scene=scene)

    def test_reset_closes_file_and_next_play_uses_new_file(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = SimulationVideoRecorder(directory, 50)
            try:
                recorder.capture(self.environment(), 0.02)
                saved_path, output = recorder.reset(export_mp4=False)
                self.assertTrue(recorder.recorder.closed)
                self.assertIsNone(output)
                with h5py.File(saved_path) as file:
                    self.assertEqual(file.attrs["status"], "closed")
                recorder.capture(self.environment(), 0.02)
                self.assertNotEqual(saved_path, recorder.path)
            finally:
                recorder.close()
            for path in (saved_path, recorder.path):
                with h5py.File(path) as file:
                    self.assertEqual(len(file["episodes"]), 1)
                    episode = next(iter(file["episodes"].values()))
                    self.assertEqual(episode.attrs["committed_frames"], 1)
                    self.assertFalse(episode.attrs["success"])
                    self.assertFalse(episode.attrs["failure"])
                    self.assertEqual(episode["frames/obs/robot_learning/rgb"].shape, (1, 20, 24, 3))

    def test_ffmpeg_export_has_expected_frames_fps_and_dimensions(self):
        import imageio_ffmpeg
        with tempfile.TemporaryDirectory() as directory:
            recorder = SimulationVideoRecorder(directory, 50)
            try:
                for frame in range(3):
                    recorder.capture(self.environment(), frame / 50)
                saved_path, output_dir = recorder.reset()
                self.assertTrue(recorder.recorder.closed)
            finally:
                recorder.close()
            videos = list(output_dir.glob("*.mp4"))
            self.assertEqual(len(videos), len(CAMERAS))
            for path in videos:
                reader = imageio_ffmpeg.read_frames(str(path))
                try:
                    metadata = next(reader)
                    self.assertEqual(metadata["fps"], 50)
                    self.assertEqual(metadata["size"], (24, 20))
                    frames = list(reader)
                    self.assertEqual(len(frames), 3)
                    self.assertTrue(all(len(frame) == 20 * 24 * 3 for frame in frames))
                finally:
                    reader.close()

    def test_success_label_survives_reset_and_exports_only_that_episode(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = SimulationVideoRecorder(directory, 50)
            try:
                env = self.environment()
                recorder.capture(env, 0.02)
                recorder.capture(env, 0.04)
                recorder.finish_episode("success", "Part3 seated in Part1")
                saved, output = recorder.reset()
                self.assertTrue((output / "episode_000000_rgb.mp4").is_file())
                with h5py.File(saved) as file:
                    episode = file["episodes/episode_000000"]
                    self.assertEqual(episode.attrs["outcome"], "success")
                    self.assertTrue(episode.attrs["success"])
                    self.assertFalse(episode.attrs["failure"])
                    self.assertEqual(episode.attrs["committed_frames"], 2)
                recorder.capture(env, 0.02)
                self.assertNotEqual(recorder.path, saved)
                self.assertEqual(recorder.recorder.active_episode, "episode_000000")
            finally:
                recorder.close()

    def test_timed_out_episode_has_boolean_labels_duration_and_targets(self):
        with tempfile.TemporaryDirectory() as directory:
            with_actions = self.environment()
            recorder = SimulationVideoRecorder(directory, 50, joint_names=[f"joint_{i}" for i in range(43)])
            targets = np.linspace(-1, 1, 43, dtype=np.float32)
            robot_state = {"joint_torque": targets, "base_pos_w": np.zeros(3, dtype=np.float32)}
            invalid_smpl = {"valid": False, "body_pose": np.full((21, 3), np.nan, dtype=np.float32)}
            valid_smpl = {"valid": True, "body_pose": np.ones((21, 3), dtype=np.float32)}
            try:
                for idx, smpl in enumerate((invalid_smpl, valid_smpl)):
                    action = {"joint_pos": targets + idx, "joint_vel": targets + idx + 10,
                              "feedforward_torque": targets + idx + 20}
                    recorder.capture(with_actions, .02 * (idx + 1), action=action, robot_state=robot_state, smpl=smpl,
                                     wall_time_ns=200 + idx, monotonic_time_ns=100 + idx)
                recorder.finish_episode("failure", "time_limit")
                with h5py.File(recorder.path) as saved:
                    episode = saved["episodes/episode_000000"]
                    self.assertIsInstance(episode.attrs["success"], np.bool_)
                    self.assertIsInstance(episode.attrs["failure"], np.bool_)
                    self.assertFalse(episode.attrs["success"])
                    self.assertTrue(episode.attrs["failure"])
                    self.assertEqual(episode.attrs["reason"], "time_limit")
                    self.assertAlmostEqual(episode.attrs["sim_duration_s"], 0.04)
                    np.testing.assert_array_equal(episode["frames/action/joint_pos"][:], [targets, targets + 1])
                    np.testing.assert_array_equal(episode["frames/action/joint_vel"][:], [targets + k + 10 for k in (0, 1)])
                    np.testing.assert_array_equal(episode["frames/action/feedforward_torque"][:],
                                                  [targets + k + 20 for k in (0, 1)])
                    obs = episode["frames/obs/robot_learning"]
                    self.assertEqual(obs["joint_pos"].shape, (2, 43))
                    np.testing.assert_array_equal(obs["joint_torque"][:], [targets, targets])
                    np.testing.assert_array_equal(episode["frames/teleop/smpl/valid"][:], [False, True])
                    self.assertTrue(np.isnan(episode["frames/teleop/smpl/body_pose"][0]).all())
                    np.testing.assert_array_equal(episode["frames/monotonic_time_ns"][:], [100, 101])
            finally:
                recorder.close()

    def test_encoder_failure_keeps_hdf5_and_does_not_mark_export_successful(self):
        with tempfile.TemporaryDirectory() as directory:
            recorder = SimulationVideoRecorder(directory, 50)
            recorder.capture(self.environment(), 0.02)
            recorder.close()

            def failed_writer(*args, **kwargs):
                yield
                raise RuntimeError("encoder failed")

            with patch("imageio_ffmpeg.write_frames", failed_writer):
                with self.assertRaisesRegex(RuntimeError, "HDF5 retained"):
                    recorder.export_mp4()
            self.assertNotIn(recorder.path, recorder._exported)
            with h5py.File(recorder.path) as file:
                episode = next(iter(file["episodes"].values()))
                self.assertEqual(episode.attrs["committed_frames"], 1)
            self.assertEqual(list(recorder.path.with_suffix("").glob("*.mp4")), [])
