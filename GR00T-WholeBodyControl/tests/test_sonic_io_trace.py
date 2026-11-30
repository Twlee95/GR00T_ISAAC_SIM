"""Diagnostics compare measured stages without arming or inventing downstream data."""
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import Mock

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac.io_trace import IOTrace, compare_arrays, decode_pose_packet, json_value, pose_summary
from sonic_isaac.xr_source import XRSource
from sonic_isaac.smpl_stream import SmplConverter, SonicPublisher


class TraceTests(unittest.TestCase):
    def test_unavailable_is_not_equal_and_nonfinite_is_not_valid(self):
        self.assertEqual(compare_arrays(None, np.zeros(3))["status"], "unavailable")
        self.assertEqual(compare_arrays(np.zeros(3), np.zeros(4))["status"], "shape_mismatch")
        result = compare_arrays([np.nan], [np.nan])
        self.assertTrue(result["equal"])
        self.assertFalse(result["all_finite"])
        self.assertFalse(result["within_atol"])
        self.assertEqual(json.loads(json.dumps(json_value(np.array([np.nan, np.inf, 1.])))), [None, None, 1.])

    def test_pose_summary_distinguishes_spatial_and_temporal_changes(self):
        pose = np.zeros((24, 7))
        pose[:, -1] = 1
        self.assertEqual(pose_summary(pose)["max_distance_from_pelvis_m"], 0)
        previous = pose.copy()
        pose[15, 1] = .7
        result = pose_summary(pose, previous)
        self.assertEqual(result["max_distance_from_pelvis_m"], .7)
        self.assertEqual(result["distinct_joint_positions"], 2)
        self.assertEqual(result["max_joint_displacement_since_previous_logged_sample_m"], .7)
        self.assertEqual(result["max_joint_rotation_since_previous_logged_sample_deg"], 0)
        self.assertFalse(result["change_since_previous_logged_sample"]["equal"])

    def test_quaternion_sign_flip_is_not_physical_motion(self):
        old = np.zeros((24, 7))
        old[:, -1] = 1
        new = old.copy()
        new[:, 3:] *= -1
        result = pose_summary(new, old)
        self.assertEqual(result["max_joint_rotation_since_previous_logged_sample_deg"], 0)

    def test_invalid_native_input_records_all_boundaries_without_fake_smpl(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = IOTrace(Path(folder) / "trace", interval_s=.001, max_samples=1)
            sample = XRSource.empty_sample()
            sample["raw"][:] = [0, 1.65, -.1, 0, 0, 0, 1]
            sample["valid"][:] = 1
            sample["frame_id"] = 7
            sample["host_poll_ns"] = 123
            boundary = {"status": "matched", "native_raw": sample["raw"].copy(),
                        "native_valid": sample["valid"].copy(),
                        "tensor_positions": sample["raw"][:, :3].copy(),
                        "tensor_orientations": sample["raw"][:, 3:].copy(),
                        "tensor_valid": sample["valid"].copy()}
            result = {"smpl": SmplConverter.empty_sample(), "reason": "degenerate_body_positions", "pose_sent": False}
            trace.input_sample(sample, boundary, result, reset_epoch=0, policy_generation=1)
            trace.input_sample(sample, boundary, result, reset_epoch=0, policy_generation=1)
            trace.close()
            rows = [json.loads(line) for line in (Path(folder) / "trace/python.jsonl").read_text().splitlines()]
            self.assertEqual(len(rows), 2)
            data = rows[-1]["data"]
            self.assertTrue(data["native_to_tensor"]["equal"])
            self.assertTrue(data["tensor_to_raw"]["equal"])
            self.assertEqual(data["smpl"]["status"], "not_produced")
            self.assertIsNone(data["smpl"]["values"])
            self.assertEqual(data["native_summary"]["max_distance_from_pelvis_m"], 0.)
            self.assertFalse(data["pose_publication"]["pose_sent"])

    def test_official_pose_pack_roundtrip_and_truncation(self):
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import pack_pose_message
        fields = {"smpl_pose": np.arange(126, dtype=np.float32).reshape(2,21,3),
                  "frame_index": np.array([7, 8], np.int64),
                  "timestamp_monotonic": np.array([1.25], np.float64)}
        message = pack_pose_message(fields, topic="pose")
        _, decoded = decode_pose_packet(message)
        for name, expected in fields.items():
            np.testing.assert_array_equal(decoded[name], expected)
        with self.assertRaises(ValueError):
            decode_pose_packet(message[:-1])

    def test_trace_directory_does_not_overwrite(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = IOTrace(Path(folder) / "trace")
            with self.assertRaises(FileExistsError):
                IOTrace(Path(folder) / "trace")
            trace.close()

    def test_write_and_close_failure_disable_diagnostics_without_raising(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = IOTrace(Path(folder) / "trace")
            trace._stream.close()
            broken = Mock()
            broken.write.side_effect = OSError("diagnostic disk full")
            broken.close.side_effect = OSError("flush failed again on close")
            trace._stream = broken
            self.assertFalse(trace.emit("fault_injection", {"value": 1}))
            self.assertIsNone(trace._stream)
            broken.close.assert_called_once()
            self.assertFalse(trace.due("xr_to_smpl"))
            trace.close()

    def test_lockstep_wire_records_one_measured_source_per_policy_frame(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = IOTrace(Path(folder) / "trace")
            smpl = SmplConverter.empty_sample()
            for value in smpl.values():
                if isinstance(value, np.ndarray):
                    value.fill(0)
            smpl["valid"] = True
            smpl["body_quat_w"][0] = 1
            publisher = SonicPublisher("/unused", target_fps=50, buffer_frames=3,
                                       converter=Mock(convert=Mock(return_value=smpl)), socket=Mock())
            publisher.io_trace = trace
            raw = np.zeros((24, 7), dtype=np.float32)
            raw[:, 1] = np.linspace(-.8, .8, 24)
            raw[:, 6] = 1
            valid = np.ones(24, np.uint8)
            publisher.start()
            publisher.convert_and_publish(raw, valid, {}, 1_000_000_000, 101)
            publisher.convert_and_publish(raw, valid, {}, 1_040_000_000, 102)
            publisher.convert_and_publish(raw, valid, {}, 1_080_000_000, 103)
            publisher.close()
            trace.close()
            rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
            packet = next(row["data"] for row in rows if row["stage"] == "zmq_publish")
            window = packet["reference_window"]
            self.assertEqual([x["frame_index"] for x in window], packet["fields"]["frame_index"])
            self.assertEqual([x["source_frame_left"] for x in window], [101, 102, 103])
            self.assertEqual([x["source_frame_right"] for x in window], [101, 102, 103])
            self.assertEqual([x["interpolation_alpha"] for x in window], [1., 1., 1.])
            self.assertEqual([x["target_host_ns"] for x in window],
                             [1_000_000_000, 1_040_000_000, 1_080_000_000])
            self.assertTrue(all(x["equal"] for x in packet["pack_roundtrip"].values()))

    def test_request_sampling_aligns_with_cpp_and_generations(self):
        with tempfile.TemporaryDirectory() as folder:
            trace = IOTrace(Path(folder) / "trace")
            self.assertTrue(trace.select_sequence("dds_received", 1, 121))
            self.assertFalse(trace.select_sequence("dds_received", 1, 122))
            self.assertTrue(trace.select_sequence("dds_received", 1, 150))
            self.assertTrue(trace.select_sequence("dds_received", 2, 151))
            trace.command_reply(200, 2, None)
            trace.close()
            rows = [json.loads(line) for line in (Path(folder) / "trace/python.jsonl").read_text().splitlines()]
            self.assertEqual(rows[-1]["data"]["status"], "no_fresh_lowcmd")
            self.assertIsNone(rows[-1]["data"]["body_command"])


if __name__ == "__main__":
    unittest.main()
