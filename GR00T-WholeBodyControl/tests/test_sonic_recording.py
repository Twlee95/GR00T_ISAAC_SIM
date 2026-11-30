"""Recorder tests need only numpy, h5py, and the standard library."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import h5py
import numpy as np


# Load the isolated module without importing optional Isaac/ROS dependencies.
_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "gear_sonic/sonic_xr_pipeline/sonic_isaac/recording.py"
)
_SPEC = importlib.util.spec_from_file_location("sonic_recording_under_test", _MODULE_PATH)
_MODULE = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_MODULE)
EpisodeRecorder = _MODULE.EpisodeRecorder
RecordingError = _MODULE.RecordingError


class EpisodeRecorderTest(unittest.TestCase):
    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.path = Path(self.directory.name) / "run.hdf5"

    def frame(self, index=0):
        return {
            "timestamp_ns": np.int64(1_800_000_000_000_000_001 + index),
            "robot": {
                "joint_position": np.array([0.25 + index, np.nan], dtype=np.float32),
                "valid": np.array([1, 0], dtype=np.uint8),
            },
            "camera": {
                "rgb": np.full((3, 4, 3), index, dtype=np.uint8),
                "present": np.bool_(True),
            },
        }

    def test_round_trip_dtypes_shapes_metadata_and_raw_invalid_values(self):
        metadata = {
            "units": {"joint_position": "rad", "timestamp_ns": "ns"},
            "frame_definitions": {"world": "right-handed, Z up"},
            "task_prompt": "Place the object on the marked shelf.",
        }
        with EpisodeRecorder(self.path, metadata, flush_every=2) as recorder:
            self.assertEqual(recorder.start_episode({"operator": "manual"}), "episode_000000")
            for index in range(3):
                self.assertEqual(recorder.append(self.frame(index)), index)
            self.assertEqual(recorder.committed_frames, 3)
            result = recorder.end_episode("success", "operator confirmed placement")
            self.assertEqual(result["outcome"], "success")
        with h5py.File(self.path, "r") as run:
            self.assertEqual(json.loads(run.attrs["metadata_json"]), metadata)
            episode = run["episodes/episode_000000"]
            self.assertEqual(json.loads(episode.attrs["metadata_json"]), {"operator": "manual"})
            self.assertEqual(episode.attrs["committed_frames"], 3)
            self.assertEqual(episode.attrs["pending_frame"], -1)
            self.assertEqual(episode.attrs["status"], "complete")
            self.assertEqual(episode.attrs["outcome"], "success")
            frames = episode["frames"]
            self.assertEqual(frames["timestamp_ns"].dtype, np.dtype("int64"))
            np.testing.assert_array_equal(
                frames["timestamp_ns"][:],
                np.array([1_800_000_000_000_000_001 + i for i in range(3)], dtype=np.int64),
            )
            self.assertEqual(frames["robot/joint_position"].shape, (3, 2))
            self.assertEqual(frames["robot/joint_position"].dtype, np.dtype("float32"))
            self.assertTrue(np.isnan(frames["robot/joint_position"][:, 1]).all())
            self.assertEqual(frames["robot/valid"].dtype, np.dtype("uint8"))
            self.assertEqual(frames["camera/rgb"].shape, (3, 3, 4, 3))
            self.assertEqual(frames["camera/present"].shape, (3,))
            self.assertIsNotNone(frames["camera/rgb"].chunks)

    def test_existing_file_is_never_overwritten(self):
        with EpisodeRecorder(self.path):
            pass
        original = self.path.read_bytes()
        with self.assertRaises(FileExistsError):
            EpisodeRecorder(self.path)
        self.assertEqual(self.path.read_bytes(), original)

    def test_entire_frame_is_validated_before_any_append(self):
        with EpisodeRecorder(self.path) as recorder:
            recorder.start_episode()
            recorder.append(self.frame())
            bad = self.frame(1)
            # timestamp_ns sorts last, after both camera and robot datasets.
            bad["timestamp_ns"] = np.array([123], dtype=np.int64)
            with self.assertRaisesRegex(ValueError, "expected shape"):
                recorder.append(bad)
            self.assertEqual(recorder.committed_frames, 1)
            self.assertEqual(recorder._episode.attrs["pending_frame"], -1)
            self.assertTrue(all(dataset.shape[0] == 1 for dataset in recorder._datasets.values()))
            recorder.append(self.frame(2))
            recorder.end_episode()

    def test_missing_extra_and_changed_dtype_rejected_without_rows(self):
        with EpisodeRecorder(self.path) as recorder:
            recorder.start_episode()
            recorder.append(self.frame())
            missing = self.frame()
            del missing["robot"]["valid"]
            extra = self.frame()
            extra["new_field"] = np.float32(1)
            changed_dtype = self.frame()
            changed_dtype["robot"]["valid"] = np.array([1, 0], dtype=np.int64)
            for frame, exception in ((missing, ValueError), (extra, ValueError), (changed_dtype, TypeError)):
                with self.subTest(frame=list(frame)):
                    with self.assertRaises(exception):
                        recorder.append(frame)
                    self.assertEqual(recorder.committed_frames, 1)
                    self.assertTrue(all(d.shape[0] == 1 for d in recorder._datasets.values()))

    def test_first_frame_validation_leaves_no_partial_schema(self):
        with EpisodeRecorder(self.path) as recorder:
            recorder.start_episode()
            with self.assertRaises(TypeError):
                recorder.append({"a": np.float32(1), "z": "not numeric"})
            self.assertEqual(len(recorder._episode["frames"]), 0)
            self.assertEqual(recorder._episode.attrs["schema_json"], "[]")
            self.assertEqual(recorder.committed_frames, 0)
            recorder.append(self.frame())

    def test_unknown_and_interrupted_labels_and_multiple_episodes(self):
        recorder = EpisodeRecorder(self.path)
        recorder.start_episode()
        recorder.append(self.frame())
        recorder.end_episode()
        recorder.start_episode({"task_prompt": "a different task"})
        recorder.append(self.frame())
        recorder.close()
        recorder.close()
        with h5py.File(self.path, "r") as run:
            completed = run["episodes/episode_000000"]
            interrupted = run["episodes/episode_000001"]
            self.assertEqual(completed.attrs["outcome"], "unknown")
            self.assertEqual(completed.attrs["status"], "complete")
            self.assertEqual(interrupted.attrs["outcome"], "unknown")
            self.assertEqual(interrupted.attrs["status"], "interrupted")
            self.assertEqual(interrupted.attrs["reason"], "recorder_closed_before_end_episode")
            self.assertEqual(run.attrs["status"], "closed")

    def test_explicit_outcomes_and_invalid_label(self):
        with EpisodeRecorder(self.path) as recorder:
            for outcome in ("unknown", "success", "failure", "aborted"):
                recorder.start_episode()
                result = recorder.end_episode(outcome, "operator label")
                self.assertEqual(result["outcome"], outcome)
            recorder.start_episode()
            with self.assertRaises(ValueError):
                recorder.end_episode("automatically_successful")
            self.assertIsNotNone(recorder.active_episode)

    def test_partial_write_keeps_complete_prefix_and_recovery_details(self):
        recorder = EpisodeRecorder(self.path, flush_every=10)
        recorder.start_episode()
        recorder.append(self.frame())
        original_write = recorder._write_field

        def fail_after_second_field(path, value, index):
            original_write(path, value, index)
            if path == "camera/rgb":
                raise OSError("simulated exhausted disk")

        with patch.object(recorder, "_write_field", side_effect=fail_after_second_field):
            with self.assertRaises(RecordingError) as failure:
                recorder.append(self.frame(1))
        self.assertEqual(failure.exception.recovery["committed_frames"], 1)
        self.assertEqual(failure.exception.recovery["field"], "camera/rgb")
        self.assertEqual(recorder.committed_frames, 1)
        with self.assertRaisesRegex(RuntimeError, "last write failed"):
            recorder.append(self.frame(2))
        recorder.close()
        with h5py.File(self.path, "r") as run:
            episode = run["episodes/episode_000000"]
            self.assertEqual(episode.attrs["committed_frames"], 1)
            self.assertEqual(episode.attrs["pending_frame"], 1)
            self.assertEqual(episode.attrs["status"], "write_failed")
            self.assertEqual(episode.attrs["outcome"], "unknown")
            recovery = json.loads(episode.attrs["recovery_json"])
            self.assertEqual(recovery["error_type"], "OSError")
            self.assertEqual(episode["frames/camera/rgb"].shape[0], 2)
            self.assertEqual(episode["frames/timestamp_ns"].shape[0], 1)

    def test_flush_interval_explicit_flush_and_episode_boundary(self):
        with EpisodeRecorder(self.path, flush_every=2) as recorder:
            recorder.start_episode()
            with patch.object(recorder._file, "flush", wraps=recorder._file.flush) as flush:
                recorder.append(self.frame())
                self.assertEqual(flush.call_count, 0)
                recorder.append(self.frame(1))
                self.assertEqual(flush.call_count, 2)
                recorder.flush()
                self.assertEqual(flush.call_count, 3)
                recorder.end_episode()
                self.assertEqual(flush.call_count, 4)
        with h5py.File(self.path, "r") as run:
            self.assertEqual(run["episodes/episode_000000"].attrs["committed_frames"], 2)

    def test_context_exception_marks_interruption(self):
        with self.assertRaisesRegex(RuntimeError, "caller failed"):
            with EpisodeRecorder(self.path) as recorder:
                recorder.start_episode()
                recorder.append(self.frame())
                raise RuntimeError("caller failed")
        with h5py.File(self.path, "r") as run:
            self.assertEqual(run["episodes/episode_000000"].attrs["status"], "interrupted")

    def test_empty_array_scalar_and_complex_are_lossless(self):
        with EpisodeRecorder(self.path) as recorder:
            recorder.start_episode()
            for _ in range(2):
                recorder.append({"empty": np.empty((0, 3), dtype=np.float64), "complex": np.complex64(2 + 3j)})
            recorder.end_episode()
        with h5py.File(self.path, "r") as run:
            frames = run["episodes/episode_000000/frames"]
            self.assertEqual(frames["empty"].shape, (2, 0, 3))
            self.assertEqual(frames["complex"].dtype, np.dtype("complex64"))
            np.testing.assert_array_equal(frames["complex"][:], [2 + 3j, 2 + 3j])

    def test_invalid_configuration_and_usage(self):
        for interval in (0, -1, True, 1.5):
            with self.assertRaises(ValueError):
                EpisodeRecorder(self.path, flush_every=interval)
            self.assertFalse(self.path.exists())
        with EpisodeRecorder(self.path) as recorder:
            with self.assertRaises(RuntimeError):
                recorder.append(self.frame())
            with self.assertRaises(RuntimeError):
                recorder.end_episode()
            recorder.start_episode()
            with self.assertRaises(RuntimeError):
                recorder.start_episode()
            for frame in ({}, {"bad/path": 1}, {"empty": {}}, {"masked": np.ma.array([1], mask=[True])}):
                with self.assertRaises((ValueError, TypeError)):
                    recorder.append(frame)
        with self.assertRaisesRegex(RuntimeError, "closed"):
            recorder.start_episode()


if __name__ == "__main__":
    unittest.main()
