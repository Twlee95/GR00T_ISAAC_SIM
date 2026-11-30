"""Policy child ownership/readiness tests without a controller or GPU."""

import importlib.util
import io
from pathlib import Path
import signal
import unittest
from unittest.mock import patch


_MODULE = Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline/sonic_isaac/policy_process.py"
_SPEC = importlib.util.spec_from_file_location("sonic_policy_process_test_module", _MODULE)
mod = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(mod)


class FakeProcess:
    pid = 987654
    def __init__(self, output=""):
        self.stdout = io.StringIO(output)
        self.returncode = None
        self.wait_calls = []
    def poll(self):
        return self.returncode
    def wait(self, timeout=None):
        self.wait_calls.append(timeout)
        self.returncode = 0
        return 0


class PolicyTests(unittest.TestCase):
    def test_constructor_never_starts_and_command_is_loopback(self):
        with patch.object(mod.subprocess, "Popen") as launch:
            policy = mod.PolicyProcess("/tmp/sonic-repo", "/tmp/sonic-binary")
        launch.assert_not_called()
        self.assertFalse(policy.started)
        self.assertEqual(policy.command[1], "lo")
        self.assertEqual(policy.command[policy.command.index("--zmq-host") + 1], "127.0.0.1")
        self.assertEqual(policy.command[policy.command.index("--input-type") + 1], "zmq_manager")
        self.assertIn("--disable-crc-check", policy.command)
        self.assertIn("--sim-lockstep", policy.command)

    def test_verified_log_markers_and_wrong_lines(self):
        policy = mod.PolicyProcess("/tmp/repo", "/tmp/bin")
        policy._consume_line("some hint says Init Done someday\n")
        self.assertFalse(policy.ready.is_set())
        policy._consume_line("Init Done\n")
        self.assertTrue(policy.ready.is_set())
        policy._consume_line("[ZMQManager] Switched to: STREAMED MOTION mode (safety reset)\n")
        self.assertTrue(policy.streaming.is_set())
        self.assertFalse(policy.smpl_ready.is_set())
        policy._consume_line("[SIM-SMPL] ready mode=0 joints=24 poses=21\n")
        self.assertFalse(policy.smpl_ready.is_set())
        policy._consume_line("[SIM-SMPL] ready mode=2 joints=24 poses=21\n")
        self.assertTrue(policy.smpl_ready.is_set())
        policy._consume_line("[SIM-SMPL] not-ready\n")
        self.assertFalse(policy.smpl_ready.is_set())
        policy._consume_line("[SIM-SMPL] ready mode=2 joints=24 poses=21\n")
        policy._consume_line("[Control] DEBUG: operator_state.start=true, transitioning to CONTROL state\n")
        self.assertTrue(policy.controlling.is_set())
        policy._consume_line("[ZMQManager] Switched to: PLANNER mode\n")
        self.assertFalse(policy.streaming.is_set())
        self.assertFalse(policy.smpl_ready.is_set())

    def test_start_key_requires_pose_and_only_sent_once(self):
        lines = "Init Done\n[ZMQManager] Switched to: STREAMED MOTION mode (safety reset)\n"
        process, output = FakeProcess(lines), io.StringIO()
        policy = mod.PolicyProcess("/tmp/repo", "/tmp/bin", log_stream=output)
        with patch.object(mod.pty, "openpty", return_value=(61, 62)), \
             patch.object(mod.os, "close") as close, \
             patch.object(mod.os, "write", return_value=1) as write, \
             patch.object(mod.os, "killpg") as kill, \
             patch.object(mod.subprocess, "Popen", return_value=process) as launch:
            policy.start()
            policy._reader_thread.join(2)
            self.assertEqual(launch.call_args.kwargs["stdin"], 62)
            self.assertTrue(launch.call_args.kwargs["start_new_session"])
            self.assertEqual(output.getvalue(), lines)
            write.assert_not_called()
            with self.assertRaisesRegex(RuntimeError, "published pose"):
                policy.send_start_key()
            policy.mark_pose_published()
            self.assertTrue(policy.send_start_key())
            self.assertFalse(policy.send_start_key())
            write.assert_called_once_with(61, b"]")
            with self.assertRaisesRegex(RuntimeError, "already running"):
                policy.start()
            policy.stop()
            kill.assert_called_once_with(process.pid, signal.SIGINT)
            self.assertFalse(policy.controlling.is_set())
            self.assertFalse(policy.pose_published.is_set())
            self.assertFalse(policy.smpl_ready.is_set())
            self.assertIn(((61,),), [tuple(call)[:1] for call in close.call_args_list])

    def test_new_generation_clears_start_gates(self):
        policy = mod.PolicyProcess("/tmp/repo", "/tmp/bin", log_stream=io.StringIO())
        process = FakeProcess()
        with patch.object(mod.pty, "openpty", return_value=(61, 62)), \
             patch.object(mod.os, "close"), patch.object(mod.os, "killpg"), \
             patch.object(mod.subprocess, "Popen", return_value=process):
            policy.ready.set()
            policy.streaming.set()
            policy.pose_published.set()
            policy.smpl_ready.set()
            policy.start()
            self.assertEqual(policy.generation, 1)
            self.assertFalse(policy.ready.is_set())
            self.assertFalse(policy.streaming.is_set())
            self.assertFalse(policy.pose_published.is_set())
            self.assertFalse(policy.smpl_ready.is_set())
            policy.stop()


if __name__ == "__main__":
    unittest.main()
