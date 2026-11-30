"""Pure CPU regression tests; no simulator, hardware, or learned model needed."""
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from types import SimpleNamespace, ModuleType

import numpy as np
from scipy.spatial.transform import Rotation

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sonic_isaac.smpl_stream import (
    SMPL_PARENTS, SmplConverter, SonicPublisher, local_axis_angles,
    validate_body, wrist_reference,
)
from sonic_isaac.xr_source import XRSource, controller_snapshot, empty_controller, existing_source, frame_timing


def neutral():
    raw = np.zeros((24, 7), np.float32)
    # Spatially distinct fixture; orientations alone cannot establish a body.
    raw[:, 1] = np.linspace(-.8, .8, 24)
    # Official Ry(pi) correction produces identity from this input.
    raw[:, 4] = 1
    return raw


class FakeSocket:
    def __init__(self):
        self.messages = []

    def send(self, message):
        self.messages.append(message)


class FakeConverter:
    def convert(self, raw, valid):
        out = SmplConverter.empty_sample()
        for key, value in out.items():
            if isinstance(value, np.ndarray):
                value.fill(0)
        out["valid"] = True
        out["body_quat_w"][0] = 1
        return out


class FakeThreePoint:
    def __init__(self):
        self.calibrated = 0

    def calibrate_now(self, raw):
        self.calibrated += 1
        return np.asarray(raw).shape == (24, 7)

    def process_smpl_pose(self, raw):
        out = np.zeros((3, 7), np.float32)
        out[:, 3] = 1.0
        return out

    def close(self):
        pass


class ConversionTests(unittest.TestCase):
    def test_global_local_rotation_roundtrip_including_right_hand(self):
        rng = np.random.default_rng(7)
        local_rots = Rotation.from_rotvec(rng.normal(size=(24, 3)) * .2)
        globals_ = [local_rots[0]]
        for i in range(1, 24):
            globals_.append(globals_[int(SMPL_PARENTS[i])] * local_rots[i])
        correction = Rotation.from_euler("y", np.pi)
        raw = neutral().astype(np.float64)
        raw[:, 3:] = [(r * correction.inv()).as_quat() for r in globals_]
        raw[0, :3] = [.5, 1.2, -.7]
        body, orient, transl = local_axis_angles(raw)
        actual = Rotation.from_rotvec(np.concatenate([orient[None], body.reshape(23, 3)]))
        np.testing.assert_allclose(actual.as_matrix(), local_rots.as_matrix(), atol=1e-7)
        np.testing.assert_allclose(transl, raw[0, :3])
        self.assertEqual(SMPL_PARENTS[23], 21)

    def test_reject_invalid_and_zero_quaternions(self):
        raw = neutral()
        valid = np.ones(24, np.uint8)
        self.assertTrue(validate_body(raw, valid)[0])
        valid[10] = 0
        self.assertEqual(validate_body(raw, valid)[1], "tracking_invalid")
        valid[10] = 1
        raw[10, 3:] = 0
        self.assertEqual(validate_body(raw, valid)[1], "zero_quaternion")
        raw[10, 0] = np.nan
        self.assertEqual(validate_body(raw, valid)[1], "nonfinite_pose")

    def test_identity_wrist_mapping_is_finite(self):
        np.testing.assert_array_equal(wrist_reference(np.zeros(69)), np.zeros(29))

    def test_reject_collapsed_runtime_sample_despite_valid24(self):
        raw = neutral()
        raw[:, :3] = [0.0, 1.6506431, -.1]
        raw[:, 3:] = [0.0, 0.0, 0.0, 1.0]
        original = raw.copy()
        valid = np.ones(24, np.uint8)
        self.assertEqual(validate_body(raw, valid), (False, "degenerate_body_positions"))
        np.testing.assert_array_equal(raw, original)
        np.testing.assert_array_equal(valid, np.ones(24, np.uint8))
        # Tiny floating point noise is not evidence of a usable skeleton.
        raw[15, 0] += .0001
        self.assertFalse(validate_body(raw, valid)[0])
        # Identical quaternions alone are allowed when positions have extent.
        raw[:, 1] += np.linspace(-.8, .8, 24)
        self.assertTrue(validate_body(raw, valid)[0])

    def test_right_wrist_pitch_has_official_mirrored_sign(self):
        pose = np.zeros((23, 3))
        pose[19, 1] = .3
        pose[20, 1] = .3
        targets = wrist_reference(pose.reshape(69))
        self.assertAlmostEqual(float(targets[25]), .3, places=6)
        self.assertAlmostEqual(float(targets[26]), -.3, places=6)

    def test_missing_fk_asset_fails_before_model_import(self):
        with self.assertRaisesRegex(FileNotFoundError, "human_joints_info.pkl"):
            SmplConverter("/this/directory/is/absent")

    def test_controller_missing_has_explicit_invalid_not_fake_zero(self):
        out = controller_snapshot(None, None)
        self.assertFalse(out["available"])
        self.assertTrue(np.isnan(out["trigger"]))

    def test_delayed_result_uses_source_poll_time_not_retrieval_time(self):
        session = SimpleNamespace(
            last_context=SimpleNamespace(graph_time=SimpleNamespace(real_time_ns=1_000_000_000)),
            last_step_info=SimpleNamespace(returned_age_s=.6),
        )
        timing = frame_timing(session, 1_500_000_000)
        self.assertEqual(timing["host_poll_ns"], 1_000_000_000)
        self.assertEqual(timing["host_return_ns"], 1_500_000_000)
        self.assertTrue(timing["host_poll_timestamp_available"])
        self.assertFalse(timing["host_poll_timestamp_estimated"])
        session.last_context = None
        fallback = frame_timing(session, 1_500_000_000)
        self.assertEqual(fallback["host_poll_ns"], 900_000_000)
        self.assertTrue(fallback["host_poll_timestamp_estimated"])
        session.last_step_info = None
        self.assertEqual(frame_timing(session, 1_500_000_000)["host_poll_ns"], -1)


class PublisherTests(unittest.TestCase):
    def setUp(self):
        # Exercise protocol with the existing official wire builder, available
        # under the caller's PYTHONPATH (repository root).
        self.socket = FakeSocket()
        self.publisher = SonicPublisher(
            "/unused", target_fps=50, buffer_frames=2,
            converter=FakeConverter(), socket=self.socket,
        )
        self.raw, self.valid = neutral(), np.ones(24, np.uint8)
        self.controllers = {"left": empty_controller(), "right": empty_controller()}

    def sample(self, ns):
        return self.publisher.convert_and_publish(self.raw, self.valid, self.controllers, ns, 4)

    def test_explicit_arm_pause_invalid_and_wire_shapes(self):
        first = self.sample(1_000_000_000)
        self.assertTrue(first["smpl"]["valid"])
        self.assertFalse(first["pose_sent"])
        self.assertEqual(self.socket.messages, [])
        self.publisher.start()
        self.assertFalse(self.sample(1_020_000_000)["pose_sent"])
        sent = self.sample(1_040_000_000)
        self.assertTrue(sent["pose_sent"])
        pose = self.socket.messages[0]
        header = json.loads(pose[4:4 + 1280].rstrip(b"\0"))
        shapes = {x["name"]: x["shape"] for x in header["fields"]}
        self.assertEqual(shapes["smpl_pose"], [2, 21, 3])
        self.assertEqual(shapes["smpl_joints"], [2, 24, 3])
        self.assertEqual(shapes["joint_pos"], [2, 29])
        self.assertTrue(self.socket.messages[1].startswith(b"command"))
        self.assertFalse(self.sample(1_040_000_000)["valid"])
        self.valid[3] = 0
        invalid = self.sample(1_060_000_000)
        self.assertFalse(invalid["pose_sent"])
        self.assertFalse(self.publisher.armed)
        self.assertTrue(np.isnan(invalid["smpl"]["body_pose"]).all())
        self.valid[3] = 1
        self.assertFalse(self.sample(1_080_000_000)["pose_sent"])
        self.publisher.stop()
        count = len(self.socket.messages)
        self.assertFalse(self.sample(1_100_000_000)["pose_sent"])
        self.assertEqual(len(self.socket.messages), count)

    def test_controller_hands_and_timestamps_in_wire_packet(self):
        self.controllers["left"].update(available=True, trigger=1.0, squeeze=.7)
        self.controllers["right"].update(available=True, trigger=0.0, squeeze=.9)
        self.publisher.start()
        self.sample(1_000_000_000)
        self.sample(1_020_000_000)
        msg = self.socket.messages[0]
        header = json.loads(msg[4:4 + 1280].rstrip(b"\0"))
        offset = 4 + 1280
        arrays = {}
        dtypes = {"f32": "<f4", "f64": "<f8", "i64": "<i8"}
        for field in header["fields"]:
            count = int(np.prod(field["shape"]))
            dtype = np.dtype(dtypes[field["dtype"]])
            arrays[field["name"]] = np.frombuffer(msg, dtype=dtype, count=count, offset=offset).reshape(field["shape"])
            offset += count * dtype.itemsize
        np.testing.assert_allclose(arrays["left_hand_joints"], [0, .7, .7, -1, -1.5, -1, -1.5])
        np.testing.assert_array_equal(arrays["right_hand_joints"], np.zeros(7))
        self.assertAlmostEqual(float(arrays["timestamp_monotonic"][0]), 1.02)
        self.assertAlmostEqual(float(arrays["left_grip"][0]), .7, places=6)

    def test_policy_timeline_is_contiguous_despite_slow_wall_clock(self):
        self.controllers["right"].update(available=True, thumbstick=np.array([1.0, 0.0], np.float32))
        self.publisher.start()
        first = self.sample(1_000_000_000)
        self.assertEqual(first["reference_frames_added"], 1)
        next_ = self.sample(1_200_000_000)
        self.assertEqual(next_["reference_frames_added"], 1)
        # Heading follows the official 50-Hz policy interval, not the 200-ms
        # wall delay between these deliberately slow samples.
        self.assertAlmostEqual(float(next_["heading_increment"]), -1.5 * .95 / 50, places=6)
        self.assertEqual(next_["reference_timestamp_ns"], 1_200_000_000)
        third = self.sample(1_400_000_000)
        self.assertEqual(third["reference_frames_added"], 1)
        self.assertEqual(third["pose_frame_index"], 2)
        # Every sliding packet advances by one policy frame.  Host time may
        # advance by much more without creating holes in the wire sequence.
        pose_messages = [m for m in self.socket.messages if m.startswith(b"pose")]
        windows = []
        for message in pose_messages:
            header = json.loads(message[4:4 + 1280].rstrip(b"\0"))
            offset = 4 + 1280
            for field in header["fields"]:
                count = int(np.prod(field["shape"]))
                dtype = np.dtype({"f32": "<f4", "f64": "<f8", "i64": "<i8"}[field["dtype"]])
                if field["name"] == "frame_index":
                    windows.append(np.frombuffer(message, dtype=dtype, count=count, offset=offset).tolist())
                    break
                offset += count * dtype.itemsize
        self.assertEqual(windows, [[0, 1], [1, 2]])
        # An outage requires the operator to arm again; it never resumes itself.
        gap = self.sample(2_000_000_000)
        self.assertEqual(gap["reference_frames_added"], 0)
        self.assertFalse(gap["pose_sent"])
        self.assertFalse(self.publisher.armed)
        self.assertEqual(gap["reason"], "source_gap_requires_start")

    def test_collapsed_body_disarms_without_publishing_pose(self):
        self.publisher.start()
        self.raw[:, :3] = [0, 1.6506431, -.1]
        result = self.sample(1_000_000_000)
        self.assertEqual(result["reason"], "degenerate_body_positions")
        self.assertFalse(self.publisher.armed)
        self.assertFalse(result["pose_sent"])
        self.assertFalse(result["smpl"]["valid"])
        self.assertFalse(any(m.startswith(b"pose") for m in self.socket.messages))

    def test_planner_vr3pt_sends_left_stick_forward_in_demo_heading(self):
        socket = FakeSocket()
        publisher = SonicPublisher(
            "/unused", target_fps=50, converter=FakeConverter(), socket=socket,
            control_mode="planner_vr3pt", initial_heading=np.pi / 2,
        )
        publisher._three_point = FakeThreePoint()
        controllers = {"left": empty_controller(), "right": empty_controller()}
        controllers["left"].update(
            available=True, thumbstick=np.array([0.0, 1.0], np.float32),
            trigger=0.0, squeeze=0.0,
        )
        controllers["right"].update(
            available=True, thumbstick=np.array([0.0, 0.0], np.float32),
            trigger=0.0, squeeze=0.0,
        )
        publisher.start()
        result = publisher.convert_and_publish(self.raw, self.valid, controllers, 1_000_000_000, 9)
        self.assertTrue(result["pose_sent"])
        self.assertEqual(result["reason"], "planner_published")
        planner = socket.messages[0]
        self.assertTrue(planner.startswith(b"planner"))

        # Planner packets are independent current targets, not a sliding SMPL
        # history; slow lockstep rendering must not disarm an otherwise fresh
        # sample merely because its source timestamp advanced by >250 ms.
        later = publisher.convert_and_publish(
            self.raw, self.valid, controllers, 1_400_000_000, 10
        )
        self.assertTrue(later["pose_sent"])
        self.assertTrue(publisher.armed)
        header = json.loads(planner[7:7 + 1280].rstrip(b"\0"))
        offset = 7 + 1280
        arrays = {}
        dtypes = {"f32": "<f4", "i32": "<i4"}
        for field in header["fields"]:
            count = int(np.prod(field["shape"]))
            dtype = np.dtype(dtypes[field["dtype"]])
            arrays[field["name"]] = np.frombuffer(
                planner, dtype=dtype, count=count, offset=offset,
            ).reshape(field["shape"])
            offset += count * dtype.itemsize
        self.assertEqual(int(arrays["mode"][0]), 1)
        np.testing.assert_allclose(arrays["movement"], [0.0, 1.0, 0.0], atol=1e-6)
        np.testing.assert_allclose(arrays["facing"], [0.0, 1.0, 0.0], atol=1e-6)
        self.assertEqual(arrays["vr_position"].shape, (9,))
        self.assertEqual(arrays["vr_orientation"].shape, (12,))
        command = socket.messages[1]
        self.assertTrue(command.startswith(b"command"))
        self.assertEqual(command[7 + 1280 + 2], 1)  # planner flag


class CaptureHookTests(unittest.TestCase):
    def test_hook_extends_existing_pipeline_and_restores(self):
        class Graph:
            def __init__(self, leaves=()):
                self.leaves = leaves
            def get_leaf_nodes(self):
                return self.leaves
            def output_types(self):
                return {"action": None, "existing_control": None}
            def output(self, key):
                return (self, key)
        class Source(Graph):
            FULL_BODY = "full_body"
            LEFT = "left"
            RIGHT = "right"
            def __init__(self, name):
                self.name = name
        class ControllerSource(Source):
            pass
        class BodySource(Source):
            pass
        class Combiner(Graph):
            def __init__(self, outputs):
                self.outputs = outputs
        class Lifecycle:
            def __init__(self):
                self.controllers = ControllerSource("controllers")
                self._pipeline = Graph([self.controllers])
            def _try_start_session(self):
                return True
        class Session:
            def step(self):
                return {}
        def mod(**attrs):
            value = ModuleType("mock")
            value.__dict__.update(attrs)
            return value
        modules = {
            "isaaclab_teleop": mod(),
            "isaaclab_teleop.session_lifecycle": mod(TeleopSessionLifecycle=Lifecycle),
            "isaacteleop": mod(), "isaacteleop.retargeting_engine": mod(),
            "isaacteleop.retargeting_engine.deviceio_source_nodes": mod(FullBodySource=BodySource, ControllersSource=ControllerSource),
            "isaacteleop.retargeting_engine.interface": mod(OutputCombiner=Combiner),
            "isaacteleop.retargeting_engine.tensor_types": mod(FullBodyInputIndex=object, ControllerInputIndex=object),
            "isaacteleop.teleop_session_manager": mod(TeleopSession=Session),
        }
        original_start, original_step = Lifecycle._try_start_session, Session.step
        with patch.dict(sys.modules, modules):
            source = XRSource().install_capture()
            try:
                lifecycle = Lifecycle()
                lifecycle._try_start_session()
                self.assertIsInstance(lifecycle._pipeline, Combiner)
                self.assertIn("action", lifecycle._pipeline.outputs)
                self.assertIn("existing_control", lifecycle._pipeline.outputs)
                self.assertIn(source._BODY, lifecycle._pipeline.outputs)
                self.assertIs(lifecycle._pipeline.outputs[source._LEFT][0], lifecycle.controllers)
                self.assertIs(lifecycle._pipeline.outputs[source._RIGHT][0], lifecycle.controllers)
                old = lifecycle._pipeline
                lifecycle._try_start_session()
                self.assertIs(lifecycle._pipeline, old)
            finally:
                source.close()
        self.assertIs(Lifecycle._try_start_session, original_start)
        self.assertIs(Session.step, original_step)

    def test_existing_source_identity_deduplication_and_ambiguity(self):
        class Source:
            pass
        one, two = Source(), Source()
        graph = SimpleNamespace(get_leaf_nodes=lambda: [one, one])
        self.assertIs(existing_source(graph, Source, required=True), one)
        graph.get_leaf_nodes = lambda: [one, two]
        with self.assertRaisesRegex(RuntimeError, "Multiple"):
            existing_source(graph, Source, required=True)
        graph.get_leaf_nodes = lambda: []
        with self.assertRaisesRegex(RuntimeError, "no Source"):
            existing_source(graph, Source, required=True)
        self.assertIsNone(existing_source(graph, Source))


if __name__ == "__main__":
    unittest.main()
