"""Real installed SDK graph smoke test; does not create any OpenXR session.

Run in teleop Docker after installation. The CPU-only host suite skips this
when the Isaac Teleop / Isaac Lab packages are absent.
"""
from pathlib import Path
import ast
import sys
import types
import unittest
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from sonic_isaac.xr_source import XRSource, controller_snapshot, demo_controller_source, existing_source


class RealSDKGraphTests(unittest.TestCase):
    @staticmethod
    def demo_pipeline():
        path = Path(__file__).resolve().parents[2] / "official_task/locomanipulation_g1_env_cfg.py"
        module = ast.parse(path.read_text())
        factory = next(node for node in module.body if isinstance(node, ast.FunctionDef)
                       and node.name == "_build_g1_locomanipulation_pipeline")
        namespace = {}
        exec(compile(ast.Module(body=[factory], type_ignores=[]), str(path), "exec"), namespace)
        return namespace[factory.name]()

    def test_graph_and_capture_without_starting_xr(self):
        try:
            from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle
            from isaacteleop.retargeting_engine.interface import OutputCombiner, TensorGroup
            from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
            from isaacteleop.retargeting_engine.tensor_types import (
                ControllerInput, ControllerInputIndex, FullBodyInput, FullBodyInputIndex,
            )
            from isaacteleop.teleop_session_manager import TeleopSession
        except ImportError as error:
            self.skipTest(f"Requires installed Isaac Teleop/Isaac Lab SDK: {error}")
        original_start = TeleopSessionLifecycle._try_start_session
        original_step = TeleopSession.step
        capture = XRSource().install_capture()
        try:
            existing = ControllersSource("existing")
            lifecycle = TeleopSessionLifecycle.__new__(TeleopSessionLifecycle)
            lifecycle._pipeline = OutputCombiner({
                "action": existing.output(ControllersSource.LEFT),
                "_controller_right": existing.output(ControllersSource.RIGHT),
            })
            # This sentinel makes the original method return before any Kit or
            # runtime calls; the new graph itself uses real installed classes.
            lifecycle._session = object()
            with patch.object(ControllersSource, "__init__", side_effect=AssertionError("duplicate controller tracker")):
                self.assertTrue(lifecycle._try_start_session())
            self.assertIn(capture._BODY, lifecycle._pipeline.output_types())
            self.assertIn("_controller_right", lifecycle._pipeline.output_types())
            self.assertEqual(len(lifecycle._pipeline.get_leaf_nodes()), 2)
            self.assertIs(existing_source(lifecycle._pipeline, ControllersSource), existing)
            self.assertIs(lifecycle._pipeline.output_mapping[capture._LEFT].module, existing)
            self.assertIs(lifecycle._pipeline.output_mapping[capture._RIGHT].module, existing)
            ctrl = TensorGroup(ControllerInput())
            for name in ("GRIP_POSITION", "AIM_POSITION"):
                ctrl[getattr(ControllerInputIndex, name)] = np.ones(3, np.float32)
            for name in ("GRIP_ORIENTATION", "AIM_ORIENTATION"):
                ctrl[getattr(ControllerInputIndex, name)] = np.array([0, 0, 0, 1], np.float32)
            for name in ("GRIP_IS_VALID", "AIM_IS_VALID"):
                ctrl[getattr(ControllerInputIndex, name)] = True
            for name in ("PRIMARY_CLICK", "SECONDARY_CLICK", "MENU_CLICK", "THUMBSTICK_CLICK",
                         "SQUEEZE_VALUE", "TRIGGER_VALUE", "THUMBSTICK_X", "THUMBSTICK_Y"):
                ctrl[getattr(ControllerInputIndex, name)] = .5
            snapshot = controller_snapshot(ctrl, ControllerInputIndex)
            self.assertEqual(snapshot["trigger"], .5)
            self.assertTrue(snapshot["grip_valid"])
            body = TensorGroup(FullBodyInput())
            body[FullBodyInputIndex.JOINT_POSITIONS] = np.ones((24, 3), np.float32)
            body[FullBodyInputIndex.JOINT_ORIENTATIONS] = np.tile(np.array([0, 0, 0, 1], np.float32), (24, 1))
            body[FullBodyInputIndex.JOINT_VALID] = np.ones(24, np.uint8)
            session = TeleopSession.__new__(TeleopSession)
            session._last_step_info = types.SimpleNamespace(returned_frame_id=4, returned_age_s=.5)
            session._last_context = types.SimpleNamespace(
                graph_time=types.SimpleNamespace(real_time_ns=1_000_000_000)
            )
            capture._original_step = lambda *a, **kw: {
                capture._BODY: body, capture._LEFT: ctrl, capture._RIGHT: ctrl,
            }
            lifecycle._session = session
            session.step()
            device = types.SimpleNamespace(_session_lifecycle=lifecycle)
            sample = capture.get_snapshot(device)
            self.assertEqual(sample["raw"].shape, (24, 7))
            self.assertEqual(sample["valid"].sum(), 24)
            self.assertEqual(sample["frame_id"], 4)
            self.assertEqual(sample["host_poll_ns"], 1_000_000_000)
            self.assertTrue(sample["host_poll_timestamp_available"])
            self.assertFalse(sample["xr_capture_available"])
            self.assertIsNone(capture.get_snapshot(device))
        finally:
            capture._original_step = original_step
            capture.close()
        self.assertIs(TeleopSession.step, original_step)
        self.assertIs(TeleopSessionLifecycle._try_start_session, original_start)

    def test_actual_demo_factory_reuses_controller_and_body_sources(self):
        try:
            from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle
            from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource, FullBodySource
            from isaacteleop.retargeting_engine.interface import OutputCombiner
        except ImportError as error:
            self.skipTest(f"Requires installed Isaac Teleop / Isaac Lab SDK: {error}")
        # Compile only this factory from the real Demo dependency. Importing
        # the whole task would initialize scene/Kit modules, which this test
        # deliberately avoids. The function itself constructs real SDK nodes.
        pipeline = self.demo_pipeline()
        controller = existing_source(pipeline, ControllersSource, required=True)
        tracker = controller.get_tracker()
        body = FullBodySource("already_existing_body")
        pipeline = OutputCombiner({"action": pipeline.output("action"), "existing_body": body.output(FullBodySource.FULL_BODY)})
        capture = XRSource().install_capture()
        try:
            lifecycle = TeleopSessionLifecycle.__new__(TeleopSessionLifecycle)
            lifecycle._pipeline, lifecycle._session = pipeline, object()
            with patch.object(ControllersSource, "__init__", side_effect=AssertionError("new controller")), \
                 patch.object(FullBodySource, "__init__", side_effect=AssertionError("new body tracker")):
                self.assertTrue(lifecycle._try_start_session())
            graph = lifecycle._pipeline
            self.assertIs(existing_source(graph, ControllersSource), controller)
            self.assertIs(existing_source(graph, ControllersSource).get_tracker(), tracker)
            self.assertIs(existing_source(graph, FullBodySource), body)
            self.assertIs(graph.output_mapping[capture._LEFT].module, controller)
            self.assertIs(graph.output_mapping[capture._RIGHT].module, controller)
            self.assertIs(graph.output_mapping[capture._BODY].module, body)
            self.assertIn("action", graph.output_types())
        finally:
            capture.close()

    def test_real_lifecycle_start_preserves_sdk_button_tracker_but_archives_demo(self):
        try:
            from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle
            from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource, FullBodySource
        except ImportError as error:
            self.skipTest(f"Requires installed Isaac Teleop / Isaac Lab SDK: {error}")
        pipeline = self.demo_pipeline()
        original = existing_source(pipeline, ControllersSource, required=True)
        original_tracker = original.get_tracker()
        lifecycle = TeleopSessionLifecycle.__new__(TeleopSessionLifecycle)
        lifecycle._cfg = types.SimpleNamespace(
            pipeline_builder=lambda: pipeline, control_channel_uuid=None, retargeters_to_tune=None,
        )
        lifecycle._cloudxr_env_file = None
        lifecycle._session = object()  # original _try_start_session returns before OpenXR
        original_constructor = ControllersSource.__init__
        constructed = []
        constructed_sources = []
        def count_controllers(instance, name):
            constructed.append(name)
            original_constructor(instance, name)
            constructed_sources.append(instance)
        capture = XRSource().install_capture()
        try:
            # Exercise the *installed lifecycle wrapping*, not just the factory.
            with patch.object(ControllersSource, "__init__", count_controllers):
                lifecycle.start()
            self.assertEqual(constructed, ["_button_controllers"])
            graph = lifecycle._pipeline
            controllers = [node for node in graph.get_leaf_nodes() if isinstance(node, ControllersSource)]
            self.assertEqual(len(controllers), 2)  # original Demo + SDK button source, no archive source
            self.assertIs(demo_controller_source(graph, ControllersSource), original)
            self.assertIs(graph.output_mapping[capture._LEFT].module, original)
            self.assertIs(graph.output_mapping[capture._RIGHT].module, original)
            self.assertIs(original.get_tracker(), original_tracker)
            # Capture forwards the SDK's existing outputs through its combiner;
            # the right-button selector therefore points to that graph, not
            # directly to the SDK controller leaf.
            forwarded = graph.output_mapping[lifecycle._CONTROLLER_RIGHT_KEY]
            sdk_graph = forwarded.module
            self.assertIs(sdk_graph, graph.output_mapping["action"].module)
            self.assertIs(sdk_graph.output_mapping["action"].module, pipeline)
            self.assertEqual(forwarded.output_name, lifecycle._CONTROLLER_RIGHT_KEY)
            sdk_selector = sdk_graph.output_mapping[forwarded.output_name]
            sdk_button = sdk_selector.module
            self.assertEqual(sdk_selector.output_name, ControllersSource.RIGHT)
            self.assertIs(sdk_button, constructed_sources[0])
            self.assertIsNot(sdk_button, original)
            self.assertEqual(sdk_button.name, "_button_controllers")
            self.assertIsNot(sdk_button.get_tracker(), original_tracker)
            self.assertEqual({id(node) for node in controllers}, {id(original), id(sdk_button)})
            self.assertIsNotNone(existing_source(graph, FullBodySource))
        finally:
            capture.close()

    def test_demo_controller_source_follows_repeated_action_wrappers(self):
        try:
            from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
            from isaacteleop.retargeting_engine.interface import OutputCombiner
        except ImportError as error:
            self.skipTest(f"Requires installed Isaac Teleop / Isaac Lab SDK: {error}")
        pipeline = self.demo_pipeline()
        original = existing_source(pipeline, ControllersSource, required=True)
        original_tracker = original.get_tracker()
        buttons = ControllersSource("_button_controllers")
        for depth in range(1, 4):
            pipeline = OutputCombiner({
                "action": pipeline.output("action"),
                "_controller_right": buttons.output(ControllersSource.RIGHT),
            })
            with self.subTest(depth=depth):
                with self.assertRaisesRegex(RuntimeError, "Multiple ControllersSource"):
                    existing_source(pipeline, ControllersSource)
                resolved = demo_controller_source(pipeline, ControllersSource)
                self.assertIs(resolved, original)
                self.assertIs(resolved.get_tracker(), original_tracker)
                controllers = [node for node in pipeline.get_leaf_nodes() if isinstance(node, ControllersSource)]
                self.assertEqual({id(node) for node in controllers}, {id(original), id(buttons)})


if __name__ == "__main__":
    unittest.main()
