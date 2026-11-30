"""Foreground controls, timestamp gating, and physics-row schema helpers."""
import importlib
import json
from pathlib import Path
import socket
import sys
import tempfile
import unittest
import threading
from unittest.mock import Mock, patch
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac.control import ControlServer, HeadsetControlBridge
from sonic_isaac.runner import (
    HeadsetStatus, advance_startup, build_sonic_input_pipeline,
    configure_current_frame_retargeting, configure_sonic_input_pipeline,
    sample_is_fresh, stack_samples,
)
from sonic_isaac.recording import EpisodeRecorder
from sonic_isaac.xr_source import XRSource
from sonic_isaac.smpl_stream import SmplConverter


class RunnerTests(unittest.TestCase):
    def test_sonic_runner_requires_exact_current_xr_frame(self):
        cfg = SimpleNamespace(retargeting_execution=None)

        class Execution:
            def __init__(self, mode):
                self.mode = SimpleNamespace(value=mode)

        execution = configure_current_frame_retargeting(cfg, Execution)
        self.assertIs(cfg.retargeting_execution, execution)
        self.assertEqual(execution.mode.value, "sync")

    def test_sonic_runner_rejects_unresolved_sync_configuration(self):
        cfg = SimpleNamespace(retargeting_execution=None)

        class BrokenExecution:
            def __init__(self, mode):
                self.mode = "pipelined"

        with self.assertRaisesRegex(RuntimeError, "exact-current-frame"):
            configure_current_frame_retargeting(cfg, BrokenExecution)
        self.assertIsNone(cfg.retargeting_execution)

    def test_sonic_runner_replaces_demo_action_with_capture_only_pipeline(self):
        original = Mock(name="demo_wrist_ik_pipeline")
        cfg = SimpleNamespace(pipeline_builder=original)

        selected = configure_sonic_input_pipeline(cfg)

        self.assertIs(selected, build_sonic_input_pipeline)
        self.assertIs(cfg.pipeline_builder, build_sonic_input_pipeline)
        original.assert_not_called()

    def test_disabled_overlay_never_imports_or_creates_xr_widget(self):
        with patch.dict(sys.modules, {"isaaclab_mimic.ui.instruction_display": None}):
            status = HeadsetStatus(enabled=False)
            status.show("READY")
            status.show("ACTIVE")
            status.show("PAUSED")
        self.assertIsNone(status.display)
        self.assertIsNone(status.previous)

    def test_prewarm_never_arms_without_start_or_valid_body(self):
        policy = SimpleNamespace(**{name: threading.Event() for name in
                                   ("ready", "streaming", "pose_published", "smpl_ready", "controlling")},
                                 send_start_key=Mock())
        publisher = SimpleNamespace(armed=False, start=Mock())
        policy.ready.set()
        self.assertEqual(advance_startup(policy, publisher, requested=False, tracking_ok=True), "waiting_start")
        self.assertEqual(advance_startup(policy, publisher, requested=True, tracking_ok=False), "waiting_tracking")
        publisher.start.assert_not_called()
        policy.send_start_key.assert_not_called()

    def test_start_remains_pending_across_warmup_and_needs_mode_and_pose(self):
        policy = SimpleNamespace(**{name: threading.Event() for name in
                                   ("ready", "streaming", "pose_published", "smpl_ready", "controlling")},
                                 send_start_key=Mock())
        publisher = SimpleNamespace(armed=False)
        publisher.start = Mock(side_effect=lambda: setattr(publisher, "armed", True))
        advance = lambda: advance_startup(policy, publisher, requested=True, tracking_ok=True)
        self.assertEqual(advance(), "warming_policy")
        policy.ready.set()
        self.assertEqual(advance(), "waiting_stream")
        publisher.start.assert_called_once()
        policy.streaming.set()
        self.assertEqual(advance(), "waiting_stream")
        policy.send_start_key.assert_not_called()
        policy.pose_published.set()
        self.assertEqual(advance(), "waiting_control")
        policy.send_start_key.assert_called_once_with(planner=False)
        policy.controlling.set()
        self.assertEqual(advance(), "ready")
        policy.streaming.clear()
        self.assertEqual(advance(), "waiting_stream")

    def test_planner_start_uses_official_mode_without_private_lockstep_gate(self):
        policy = SimpleNamespace(**{name: threading.Event() for name in
                                   ("ready", "streaming", "planner_mode", "pose_published", "smpl_ready", "controlling")},
                                 send_start_key=Mock())
        publisher = SimpleNamespace(armed=False, uses_planner=True)
        publisher.start = Mock(side_effect=lambda: setattr(publisher, "armed", True))
        policy.ready.set()
        policy.planner_mode.set()
        policy.pose_published.set()
        self.assertEqual(
            advance_startup(policy, publisher, requested=True, tracking_ok=True),
            "waiting_control",
        )
        policy.send_start_key.assert_called_once_with(planner=True)

    def test_headset_start_stop_and_no_repeated_auto_resume(self):
        bridge = HeadsetControlBridge()
        event = lambda active, reset=False: SimpleNamespace(is_active=active, should_reset=reset)
        self.assertEqual(bridge.commands(event(None)), [])
        self.assertEqual(bridge.commands(event(False)), [])
        self.assertEqual(bridge.commands(event(True)), ["start"])
        # SDK RUNNING is a level, not a repeated user request. Even after a
        # watchdog pause, staying RUNNING must not automatically rearm.
        self.assertEqual(bridge.commands(event(True)), [])
        self.assertEqual(bridge.commands(event(False)), ["pause"])
        self.assertEqual(bridge.commands(event(False)), [])
        self.assertEqual(bridge.commands(event(True)), ["start"])

    def test_headset_initial_start_and_reset_priority(self):
        bridge = HeadsetControlBridge()
        event = lambda active, reset=False: SimpleNamespace(is_active=active, should_reset=reset)
        self.assertEqual(bridge.commands(event(True)), ["start"])
        self.assertEqual(bridge.commands(event(True, True)), ["reset", "start"])
        self.assertEqual(bridge.commands(event(True, True)), [])
        self.assertEqual(bridge.commands(event(True)), [])
        self.assertEqual(bridge.commands(event(None)), [])
        self.assertEqual(bridge.commands(event(False)), ["pause"])
        self.assertEqual(bridge.commands(event(True)), ["start"])

    def test_timestamp_gating_including_future_and_unknown(self):
        for stamp, expected in ((-1, False), (0, False), (1_001_000_000, False),
                                (900_000_000, True), (700_000_000, False)):
            self.assertEqual(sample_is_fresh({"host_poll_ns": stamp}, 1_000_000_000, .25), expected)

    def test_substep_arrays_and_schema_change(self):
        out = stack_samples([{"body": {"q": np.zeros(29)}, "t": np.int64(i)} for i in range(4)])
        self.assertEqual(out["body"]["q"].shape, (4, 29))
        self.assertEqual(out["t"].dtype, np.dtype("int64"))
        with self.assertRaises(ValueError):
            stack_samples([{"a": 1}, {"b": 1}])

    def test_raw_smpl_schema_can_be_recorded_without_invented_values(self):
        with tempfile.TemporaryDirectory() as folder:
            with EpisodeRecorder(Path(folder) / "run.hdf5") as rec:
                rec.start_episode()
                frame = {"pico": XRSource.empty_sample(), "smpl": SmplConverter.empty_sample()}
                rec.append(frame)
                rec.append(frame)
                self.assertEqual(rec.committed_frames, 2)

    def test_control_validation_and_own_socket_cleanup(self):
        with tempfile.TemporaryDirectory() as folder:
            path = str(Path(folder) / "control.sock")
            server = ControlServer(path)
            with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as client:
                client.bind(str(Path(folder) / "client.sock"))
                client.settimeout(1)
                client.sendto(b"\xff", path)
                self.assertEqual(server.poll(), [])
                self.assertIn("error", json.loads(client.recv(4096)))
                client.sendto(b"start", path)
                commands = server.poll()
                self.assertEqual(commands[0][0], "start")
                server.reply(commands[0][1], {"ok": True})
                self.assertEqual(json.loads(client.recv(4096)), {"ok": True})
            server.close()
            server.close()
            self.assertFalse(Path(path).exists())


if __name__ == "__main__":
    unittest.main()
