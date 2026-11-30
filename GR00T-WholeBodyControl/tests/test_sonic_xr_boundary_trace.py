"""Same-context DeviceIO/SDK boundary diagnostics, without any XR session."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac.xr_source import XRSource


class Indices:
    JOINT_POSITIONS = 0
    JOINT_ORIENTATIONS = 1
    JOINT_VALID = 2


class Group(dict):
    is_none = False

    def set_none(self):
        self.is_none = True


class Graph:
    def __init__(self, leaves):
        self.leaves = leaves

    def get_leaf_nodes(self):
        return self.leaves

    def output_types(self):
        return {"action": None}

    def output(self, name):
        return SimpleNamespace(module=self, output_name=name)


class ControllersSource(Graph):
    LEFT, RIGHT = "left", "right"

    def __init__(self):
        super().__init__([self])


class FullBodySource(Graph):
    FULL_BODY = "full_body"

    def __init__(self, name="body"):
        super().__init__([self])
        self.name = name
        self.calls = []

    def _compute_fn(self, inputs, outputs, context):
        self.calls.append((inputs, outputs, context))
        body = inputs["deviceio_full_body"][0].data
        group = outputs[self.FULL_BODY]
        if body is None:
            group.set_none()
            return "original-result"
        pos, quat, valid = np.zeros((24, 3), np.float32), np.zeros((24, 4), np.float32), np.zeros(24, np.uint8)
        if body.joints is not None:
            for index in range(24):
                joint = body.joints.joints(index)
                p, q = joint.pose.position, joint.pose.orientation
                pos[index], quat[index], valid[index] = [p.x, p.y, p.z], [q.x, q.y, q.z, q.w], joint.is_valid
        group.update({Indices.JOINT_POSITIONS: pos, Indices.JOINT_ORIENTATIONS: quat, Indices.JOINT_VALID: valid})
        return "original-result"


class Combiner(Graph):
    def __init__(self, outputs):
        self.output_mapping = outputs
        super().__init__([leaf for selector in outputs.values() for leaf in selector.module.get_leaf_nodes()])


class Session:
    def __init__(self, source):
        # Mimic compilation retaining the callable during session creation.
        self.compute_fn = source._compute_fn
        self.queue = []
        self.last_context = None
        self.last_step_info = SimpleNamespace(returned_frame_id=0, returned_age_s=0.)

    def compute(self, stamp, tracked, frame_id):
        inputs = {"deviceio_full_body": [tracked]}
        outputs = {"full_body": Group()}
        context = SimpleNamespace(graph_time=SimpleNamespace(real_time_ns=stamp))
        result = self.compute_fn(inputs, outputs, context)
        return frame_id, context, outputs["full_body"], result

    def step(self):
        frame_id, self.last_context, group, _ = self.queue.pop(0)
        self.last_step_info.returned_frame_id = frame_id
        return {XRSource._BODY: group}


class Lifecycle:
    def __init__(self, body):
        self._body = body
        self._pipeline = Graph([ControllersSource(), body])
        self._session = None

    def _try_start_session(self):
        self._session = Session(self._body)
        return True


def native_pose(offset=0.):
    joints = []
    raw = np.empty((24, 7), np.float64)
    valid = np.empty(24, np.uint8)
    for index in range(24):
        # Keep different positions, orientations and validity per joint. A
        # value beyond float32 precision checks the native side stays intact.
        raw[index] = [offset + index + .123456789, index * .2, -index * .3,
                      index * .01, index * .02, index * .03, 1.]
        valid[index] = index % 3 != 0
        p, q = raw[index, :3], raw[index, 3:]
        joints.append(SimpleNamespace(
            pose=SimpleNamespace(position=SimpleNamespace(x=p[0], y=p[1], z=p[2]),
                                 orientation=SimpleNamespace(x=q[0], y=q[1], z=q[2], w=q[3])),
            is_valid=bool(valid[index]),
        ))
    tracked = SimpleNamespace(data=SimpleNamespace(joints=SimpleNamespace(joints=joints.__getitem__)))
    return tracked, raw, valid


def module(**attributes):
    result = ModuleType("fake_boundary_sdk")
    result.__dict__.update(attributes)
    return result


class BoundaryTraceTests(unittest.TestCase):
    def setUp(self):
        modules = {
            "isaaclab_teleop": module(),
            "isaaclab_teleop.session_lifecycle": module(TeleopSessionLifecycle=Lifecycle),
            "isaacteleop": module(), "isaacteleop.retargeting_engine": module(),
            "isaacteleop.retargeting_engine.deviceio_source_nodes": module(FullBodySource=FullBodySource, ControllersSource=ControllersSource),
            "isaacteleop.retargeting_engine.interface": module(OutputCombiner=Combiner),
            "isaacteleop.retargeting_engine.tensor_types": module(FullBodyInputIndex=Indices, ControllerInputIndex=object),
            "isaacteleop.teleop_session_manager": module(TeleopSession=Session),
        }
        self.module_patch = patch.dict(sys.modules, modules)
        self.module_patch.start()
        self.addCleanup(self.module_patch.stop)

    def capture(self, enabled=True, source=None):
        capture = XRSource(trace_inputs=enabled).install_capture()
        self.addCleanup(capture.close)
        source = source or FullBodySource()
        lifecycle = Lifecycle(source)
        lifecycle._try_start_session()
        device = SimpleNamespace(_session_lifecycle=lifecycle)
        return capture, source, lifecycle._session, device

    def returned(self, capture, session, device, frame):
        session.queue.append(frame)
        result = session.step()
        return result, capture.get_snapshot(device)

    def test_distinct_native_values_and_sdk_tensors_are_detached_and_passthrough(self):
        original_class_fn = FullBodySource._compute_fn
        untouched = FullBodySource()
        capture, source, session, device = self.capture()
        self.assertIs(FullBodySource._compute_fn, original_class_fn)
        self.assertNotIn("_compute_fn", vars(untouched))
        tracked, raw, valid = native_pose()
        frame = session.compute(100, tracked, 1)
        self.assertEqual(frame[3], "original-result")
        self.assertEqual(len(source.calls), 1)
        self.assertIs(source.calls[0][0]["deviceio_full_body"][0], tracked)
        self.assertIs(source.calls[0][2], frame[1])
        # Native memory can be reused as soon as the compute call completes.
        tracked.data.joints.joints(0).pose.position.x = 999.
        result, sample = self.returned(capture, session, device, frame)
        self.assertIs(result[XRSource._BODY], frame[2])
        boundary = sample["io_boundary"]
        self.assertEqual(boundary["status"], "matched")
        self.assertEqual(boundary["graph_time_ns"], 100)
        self.assertEqual(boundary["native_status"], "present")
        self.assertEqual(boundary["tensor_status"], "present")
        self.assertEqual(boundary["native_raw"].dtype, np.float64)
        self.assertEqual(boundary["tensor_positions"].dtype, np.float32)
        np.testing.assert_array_equal(boundary["native_raw"], raw)
        np.testing.assert_array_equal(boundary["native_valid"], valid)
        np.testing.assert_array_equal(boundary["tensor_positions"], raw[:, :3].astype(np.float32))
        np.testing.assert_array_equal(boundary["tensor_orientations"], raw[:, 3:].astype(np.float32))
        np.testing.assert_array_equal(boundary["tensor_valid"], valid)
        np.testing.assert_array_equal(sample["raw"], raw.astype(np.float32))
        frame[2][Indices.JOINT_POSITIONS][:] = -999
        np.testing.assert_array_equal(boundary["tensor_positions"], raw[:, :3].astype(np.float32))

    def test_native_is_captured_before_the_original_compute(self):
        body = FullBodySource()
        original = body._compute_fn
        def mutating_original(inputs, outputs, context):
            inputs["deviceio_full_body"][0].data.joints.joints(0).pose.position.x = -55.
            return original(inputs, outputs, context)
        body._compute_fn = mutating_original
        capture, _, session, device = self.capture(source=body)
        tracked, raw, _ = native_pose()
        _, sample = self.returned(capture, session, device, session.compute(200, tracked, 1))
        np.testing.assert_array_equal(sample["io_boundary"]["native_raw"], raw)
        self.assertEqual(sample["io_boundary"]["tensor_positions"][0, 0], -55.)
        capture.close()
        self.assertIs(body._compute_fn, mutating_original)

    def test_native_and_tensor_absence_is_explicit(self):
        capture, _, session, device = self.capture()
        tracked = SimpleNamespace(data=None)
        _, sample = self.returned(capture, session, device, session.compute(300, tracked, 1))
        boundary = sample["io_boundary"]
        self.assertEqual(boundary["native_status"], "absent")
        self.assertEqual(boundary["tensor_status"], "absent")
        for key in ("native_raw", "native_valid", "tensor_positions", "tensor_orientations", "tensor_valid"):
            self.assertIsNone(boundary[key])
        tracked.data = SimpleNamespace(joints=None)
        _, sample = self.returned(capture, session, device, session.compute(400, tracked, 2))
        boundary = sample["io_boundary"]
        self.assertEqual(boundary["native_status"], "joints_absent")
        self.assertIsNone(boundary["native_raw"])
        self.assertIsNone(boundary["native_valid"])
        self.assertEqual(boundary["tensor_status"], "present")
        np.testing.assert_array_equal(boundary["tensor_positions"], np.zeros((24, 3)))

    def test_pipelined_out_of_order_returns_select_exact_context(self):
        capture, _, session, device = self.capture()
        frames = {stamp: session.compute(stamp, native_pose(stamp)[0], index)
                  for index, stamp in enumerate((600, 800, 700), 1)}
        for stamp in (800, 600, 700):
            _, sample = self.returned(capture, session, device, frames[stamp])
            self.assertEqual(sample["io_boundary"]["graph_time_ns"], stamp)
            np.testing.assert_array_equal(sample["io_boundary"]["native_raw"], native_pose(stamp)[1])

    def test_unknown_return_clock_never_uses_latest_or_estimated_clock(self):
        capture, _, session, device = self.capture()
        known = session.compute(900, native_pose(9)[0], 1)
        for frame_id, stamp in enumerate((None, 0, -1, 900.5), 2):
            _, sample = self.returned(capture, session, device, session.compute(stamp, native_pose(8)[0], frame_id))
            boundary = sample["io_boundary"]
            self.assertEqual(boundary["status"], "returned_timestamp_unavailable")
            self.assertIsNone(boundary["native_raw"])
        _, sample = self.returned(capture, session, device, known)
        self.assertEqual(sample["io_boundary"]["status"], "matched")
        missing = (10, SimpleNamespace(graph_time=SimpleNamespace(real_time_ns=950)), known[2], None)
        _, sample = self.returned(capture, session, device, missing)
        self.assertEqual(sample["io_boundary"]["status"], "missing_matching_compute")
        self.assertIsNone(sample["io_boundary"]["native_raw"])

    def test_duplicate_clock_is_ambiguous_and_memory_is_bounded(self):
        capture, _, session, device = self.capture()
        session.compute(1000, native_pose(1)[0], 1)
        duplicate = session.compute(1000, native_pose(2)[0], 2)
        _, sample = self.returned(capture, session, device, duplicate)
        self.assertEqual(sample["io_boundary"]["status"], "ambiguous_compute_timestamp")
        self.assertIsNone(sample["io_boundary"]["native_raw"])
        with ThreadPoolExecutor(max_workers=4) as pool:
            frames = list(pool.map(lambda index: session.compute(2000 + index, native_pose(index)[0], index),
                                   range(capture._TRACE_BUFFER_LIMIT + 32)))
        self.assertEqual(len(capture._trace_frames), capture._TRACE_BUFFER_LIMIT)
        evicted = next(frame for frame in frames if frame[1].graph_time.real_time_ns not in capture._trace_frames)
        _, sample = self.returned(capture, session, device, evicted)
        self.assertEqual(sample["io_boundary"]["status"], "missing_matching_compute")

    def test_diagnostic_errors_do_not_change_compute_or_its_exceptions(self):
        capture, source, session, device = self.capture()
        with patch.object(capture, "_capture_native_boundary", side_effect=RuntimeError("native probe failed")), \
             patch.object(capture, "_capture_tensor_boundary", side_effect=ValueError("tensor probe failed")):
            frame = session.compute(4000, native_pose()[0], 1)
        _, sample = self.returned(capture, session, device, frame)
        self.assertEqual(len(source.calls), 1)
        self.assertEqual(frame[3], "original-result")
        self.assertEqual(sample["io_boundary"]["native_status"], "capture_error")
        self.assertEqual(sample["io_boundary"]["tensor_status"], "capture_error")
        # Original exceptions are not mistaken for diagnostic failures.
        with self.assertRaises(AttributeError):
            session.compute(4001, object(), 2)

    def test_disabled_by_default_and_owned_hooks_restore_only_their_instance(self):
        self.assertFalse(XRSource()._trace_inputs)
        capture, source, session, device = self.capture(enabled=False)
        self.assertNotIn("_compute_fn", vars(source))
        _, sample = self.returned(capture, session, device, session.compute(5000, native_pose()[0], 1))
        self.assertNotIn("io_boundary", sample)
        capture.close()
        enabled, body, _, _ = self.capture()
        self.assertIn("_compute_fn", vars(body))
        enabled.close()
        self.assertNotIn("_compute_fn", vars(body))
        self.assertFalse(enabled._trace_frames)
        enabled, body, _, _ = self.capture()
        replacement = lambda *args: None
        body._compute_fn = replacement
        enabled.close()
        self.assertIs(body._compute_fn, replacement)


class InstalledSDKBoundaryTests(unittest.TestCase):
    def test_real_deviceio_schema_and_graph_converter_without_an_xr_session(self):
        try:
            from isaacteleop.retargeting_engine.deviceio_source_nodes import FullBodySource as SDKBody
            from isaacteleop.retargeting_engine.interface import ComputeContext, GraphTime, OutputCombiner, TensorGroup
            from isaacteleop.retargeting_engine.tensor_types import FullBodyInputIndex
            from isaacteleop.schema import FullBodyPosePicoT, FullBodyPosePicoTrackedT
            import isaaclab_teleop.session_lifecycle  # required by install_capture
        except ImportError as error:
            self.skipTest(f"Requires installed Isaac Teleop / Isaac Lab SDK: {error}")
        source = SDKBody("boundary_smoke")
        original = SDKBody._compute_fn
        capture = XRSource(trace_inputs=True).install_capture()
        self.addCleanup(capture.close)
        capture._wrap_body_compute(source, FullBodyInputIndex)
        graph = OutputCombiner({"body": source.output(SDKBody.FULL_BODY)})
        for stamp, tracked, expected_status in (
            (6000, FullBodyPosePicoTrackedT(FullBodyPosePicoT()), "present"),
            (6001, FullBodyPosePicoTrackedT(), "absent"),
        ):
            group = TensorGroup(source.input_spec()["deviceio_full_body"])
            group[0] = tracked
            context = ComputeContext(graph_time=GraphTime(sim_time_ns=0, real_time_ns=stamp))
            outputs = graph({source.name: {"deviceio_full_body": group}}, context)
            record = capture._returned_boundary(SimpleNamespace(last_context=context))
            self.assertEqual(record["status"], "matched")
            self.assertEqual(record["native_status"], expected_status)
            self.assertEqual(record["tensor_status"], expected_status)
            if expected_status == "present":
                np.testing.assert_array_equal(record["native_raw"][:, :3], outputs["body"][FullBodyInputIndex.JOINT_POSITIONS])
                np.testing.assert_array_equal(record["tensor_orientations"], outputs["body"][FullBodyInputIndex.JOINT_ORIENTATIONS])
            else:
                self.assertTrue(outputs["body"].is_none)
                self.assertIsNone(record["native_raw"])
                self.assertIsNone(record["tensor_positions"])
        capture.close()
        self.assertIs(SDKBody._compute_fn, original)
        self.assertNotIn("_compute_fn", vars(source))


if __name__ == "__main__":
    unittest.main()
