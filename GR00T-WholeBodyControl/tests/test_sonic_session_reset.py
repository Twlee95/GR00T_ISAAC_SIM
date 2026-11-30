import tempfile
import threading
import time
import unittest
import sys
from types import SimpleNamespace
from unittest.mock import Mock, call, patch

from gear_sonic.sonic_xr_pipeline.sonic_isaac import session_control
from gear_sonic.sonic_xr_pipeline.sonic_isaac.policy_session import PolicySession
from gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim import reset_scene
from gear_sonic.sonic_xr_pipeline.sonic_isaac.dds_bridge import DDSBridge


class SessionResetTests(unittest.TestCase):
    def test_episode_completion_notification_does_not_wait_for_teleop(self):
        import zmq

        with tempfile.TemporaryDirectory() as directory, zmq.Context() as context:
            endpoint = "ipc://" + directory + "/episode"
            with session_control.episode_completion_socket(context, receive=False, endpoint=endpoint) as sender:
                self.assertFalse(session_control.report_episode_completion(sender, "success"))
                with session_control.episode_completion_socket(context, receive=True, endpoint=endpoint) as receiver:
                    self.assertIsNone(session_control.poll_episode_completion(receiver))
                    self.assertTrue(sender.poll(2000, zmq.POLLOUT))
                    for outcome in ("success", "failure"):
                        self.assertTrue(session_control.report_episode_completion(sender, outcome))
                        self.assertTrue(receiver.poll(2000, zmq.POLLIN))
                        self.assertEqual(session_control.poll_episode_completion(receiver), outcome)
                    self.assertIsNone(session_control.poll_episode_completion(receiver))

    def test_reset_waits_for_policy_stop_before_scene_reset_and_prepare(self):
        with patch.object(session_control, "session_command") as send:
            session_control.reset_session()
        self.assertEqual(send.call_args_list, [
            call(session_control.SIM_ENDPOINT, "resetting"),
            call(session_control.POLICY_ENDPOINT, "reset"),
            call(session_control.SIM_ENDPOINT, "reset", timeout_ms=600000),
            call(session_control.POLICY_ENDPOINT, "prepare", timeout_ms=120000),
            call(session_control.SIM_ENDPOINT, "ready"),
        ])

    def test_reset_failure_does_not_prepare_policy(self):
        with patch.object(session_control, "session_command", side_effect=[None, None, RuntimeError("scene"), None]) as send:
            with self.assertRaisesRegex(RuntimeError, "scene"):
                session_control.reset_session()
        self.assertNotIn(call(session_control.POLICY_ENDPOINT, "prepare", timeout_ms=120000), send.call_args_list)
        self.assertEqual(send.call_args_list[-1], call(session_control.SIM_ENDPOINT, "failed", timeout_ms=3000))

    def test_ready_notification_waits_for_successful_initialization(self):
        with patch.object(session_control, "session_command", side_effect=[None, None, None, RuntimeError("load"), None]) as send:
            with self.assertRaisesRegex(RuntimeError, "load"):
                session_control.reset_session()
        self.assertNotIn(call(session_control.SIM_ENDPOINT, "ready"), send.call_args_list)

    def test_commands_received_during_success_reset_are_cleared_before_ready(self):
        events = Mock()
        with patch.object(session_control, "session_command", events.send):
            session_control.reset_session(before_ready=events.clear_gui)
        self.assertEqual(events.mock_calls[-3:], [
            call.send(session_control.POLICY_ENDPOINT, "prepare", timeout_ms=120000),
            call.clear_gui(),
            call.send(session_control.SIM_ENDPOINT, "ready"),
        ])

    def test_policy_ready_requires_current_launch_signal(self):
        session = PolicySession()
        session.command = [sys.executable, "-c", "import os,time; time.sleep(.1); "
                           "open(os.environ['SONIC_SIM_READY_FILE'],'w').write('ready'); time.sleep(30)"]
        try:
            session.prepare(wait_ready=True, timeout=2)
            previous = session.ready_file
            self.assertTrue(previous.is_file())
            session.reset()
            self.assertFalse(previous.exists())
            session.prepare(wait_ready=True, timeout=2)
            self.assertNotEqual(previous, session.ready_file)
        finally:
            session.reset()

    def test_policy_exit_during_loading_is_not_ready(self):
        session = PolicySession()
        session.command = [sys.executable, "-c", "raise SystemExit(1)"]
        try:
            with self.assertRaisesRegex(RuntimeError, "exited before"):
                session.prepare(wait_ready=True, timeout=2)
        finally:
            session.reset()

    def test_policy_loading_timeout_is_not_ready(self):
        session = PolicySession()
        session.command = [sys.executable, "-c", "import time; time.sleep(30)"]
        try:
            with self.assertRaisesRegex(RuntimeError, "timed out"):
                session.prepare(wait_ready=True, timeout=0.1)
        finally:
            session.reset()

    def test_scene_reset_clears_targets_and_rearms_startup(self):
        events = Mock()
        env = SimpleNamespace(reset=events.env_reset)
        adapter = SimpleNamespace(bridge=events.bridge, reset=events.adapter_reset,
                                  publish_state=events.publish_state)
        reset_scene(env, adapter, events.startup)
        self.assertEqual(events.mock_calls, [call.env_reset(), call.bridge.clear_commands(),
                         call.adapter_reset(), call.startup.reset(),
                         call.publish_state(0.0, request_command=False)])

    def test_clear_commands_does_not_reuse_last_policy_after_reset(self):
        bridge = DDSBridge(connect=False)
        motor = SimpleNamespace(q=1, dq=0, kp=20, kd=2, tau=0, mode=1)
        bridge._on_command("body", SimpleNamespace(motor_cmd=[motor] * 29), received_ns=100)
        bridge.clear_commands()
        self.assertIsNone(bridge.snapshot(200)["body"])
        self.assertEqual(bridge.latest_receive_sequence(), 1)

    def test_policy_prepare_uses_existing_deploy_and_sim_only_confirmation(self):
        session = PolicySession(["--extra-args", "--disable-crc-check"])
        with patch("subprocess.Popen") as spawn:
            session.prepare(confirm=True)
        args, kwargs = spawn.call_args
        self.assertEqual(args[0][:3], ["bash", "gear_sonic_deploy/deploy.sh", "sim"])
        self.assertIn("policy/sonic_v1_1/model", args[0])
        self.assertIn("policy/sonic_v1_1/observation_config.yaml", args[0])
        self.assertEqual(kwargs["env"]["SONIC_SIM_AUTO_CONFIRM"], "1")
        self.assertTrue(kwargs["start_new_session"])
        session._ready_directory.cleanup()

    def test_policy_reset_stops_child_and_prepare_creates_new_process(self):
        session = PolicySession()
        session.command = [sys.executable, "-c", "import time; time.sleep(30)"]
        try:
            session.prepare()
            old = session.process
            session.reset()
            self.assertIsNotNone(old.poll())
            self.assertIsNone(session.process)
            session.prepare(confirm=True)
            self.assertNotEqual(old.pid, session.process.pid)
        finally:
            session.reset()

    def test_control_channel_acknowledges_reset(self):
        with tempfile.TemporaryDirectory() as directory:
            endpoint = "ipc://" + directory + "/control"
            server = session_control.SessionControlServer(endpoint)
            errors = []
            def request():
                try:
                    session_control.session_command(endpoint, "reset", timeout_ms=2000)
                except Exception as exc:
                    errors.append(exc)
            thread = threading.Thread(target=request)
            thread.start()
            try:
                deadline = time.monotonic() + 2
                command = None
                while command is None and time.monotonic() < deadline:
                    command = server.poll()
                    time.sleep(0.005)
                self.assertEqual(command, "reset")
                server.reply()
                thread.join(2)
                self.assertFalse(thread.is_alive())
                self.assertEqual(errors, [])
            finally:
                server.close()
                thread.join(3)


if __name__ == "__main__":
    unittest.main()
