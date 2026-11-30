import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

from gear_sonic.utils.teleop.gui_control import (
    GuiCommandInbox, TELEOP_CONTROL_CHANNEL_UUID, decode_gui_command,
)


def gui_payload(command):
    return json.dumps({"type": "teleop_command", "message": {"command": command}}).encode()


class GuiControlTests(unittest.TestCase):
    def setUp(self):
        # These manager tests stub the stream transport. Stub only the new
        # acknowledged simulator RPC; exercise the actual playback relay.
        stub = patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.session_control.session_command")
        self.simulator_requests = stub.start()
        self.addCleanup(stub.stop)
        completion = patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.session_control.episode_completion_socket")
        completion.start()
        self.addCleanup(completion.stop)

    def test_gui_reset_clears_stream_and_can_play_again(self):
        self._check_reset_then_play(outcome=None)

    def test_success_triggers_same_reset_and_waits_for_new_play(self):
        self._check_reset_then_play(outcome="success")

    def test_timeout_triggers_same_reset_and_waits_for_new_play(self):
        self._check_reset_then_play(outcome="failure")

    def _check_reset_then_play(self, *, outcome):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        from gear_sonic.sonic_xr_pipeline.sonic_isaac import session_control
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE
        reader = Mock()
        reader.get_control_commands.side_effect = [
            ["start"], ["start"] if outcome is not None else ["reset"], [], ["start"], KeyboardInterrupt,
        ]
        reader.get_controller_data.return_value = None
        reader.get_latest.return_value = None
        context = Mock()
        pose = Mock(buffer_cleared=False)
        three_point = Mock()
        planner = Mock()
        with patch.object(manager, "_init_input_source", return_value=reader), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", (type(reader),)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=three_point), \
             patch.object(manager, "PoseStreamer", return_value=pose), \
             patch.object(manager, "PlannerStreamer", return_value=planner), \
             patch.object(session_control, "poll_episode_completion",
                          side_effect=[None, outcome, None, None, None, None]), \
             patch.object(session_control, "reset_session") as reset, \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="isaac-teleop")
        reset.assert_called_once()
        pose.on_mode_exit.assert_called_once()
        reader.discard_body_samples.assert_called_once()
        self.assertEqual(pose.begin_gui_play.call_count, 2)
        three_point.reset.assert_called_once()
        self.assertEqual(pose.run_once.call_count, 2)
        commands = [c.args[0][len(b"command") + HEADER_SIZE:]
                    for c in context.socket.return_value.send.call_args_list
                    if c.args[0].startswith(b"command")]
        self.assertTrue(commands)
        self.assertTrue(all(c == b"\x01\x00\x00" for c in commands))

    def test_gui_formats_and_invalid_payloads(self):
        for payload, expected in ((gui_payload("start teleop"), "start"),
                                  (gui_payload("STOP"), "pause"), (gui_payload("RESET"), "reset"),
                                  (b"START", "start"), (b"play", "start"),
                                  (b'{"type":"teleop_command","message":"start teleop"}', "start")):
            self.assertEqual(decode_gui_command(payload), expected)
        for payload in (None, b"\xff", b"restart", b"[]", b"true", b'"START"',
                        b'{"type":"other","message":{"command":"START"}}',
                        b'{"type":"teleop_command","message":{"command":42}}'):
            self.assertIsNone(decode_gui_command(payload))

    def test_commands_are_kept_in_order_until_manager_drains(self):
        inbox = GuiCommandInbox()
        inbox.receive(SimpleNamespace(data=[SimpleNamespace(payload=gui_payload("START")),
                                            SimpleNamespace(payload=b"ignored")]))
        inbox.receive(SimpleNamespace(data=[SimpleNamespace(payload=gui_payload("STOP"))]))
        self.assertEqual(inbox.drain(), ["start", "pause"])
        self.assertEqual(inbox.drain(), [])

    def test_actual_sdk_channel_and_message_schema(self):
        from isaaclab_teleop.control_events import TELEOP_CONTROL_CHANNEL_UUID as sdk_uuid
        from isaacteleop.schema import MessageChannelMessages, MessageChannelMessagesTrackedT
        self.assertEqual(TELEOP_CONTROL_CHANNEL_UUID, sdk_uuid)
        inbox = GuiCommandInbox()
        inbox.receive(MessageChannelMessagesTrackedT([MessageChannelMessages(gui_payload("START"))]))
        self.assertEqual(inbox.drain(), ["start"])

    def test_client_registers_tracker_and_receives_commands_in_same_deviceio_session(self):
        from gear_sonic.utils.teleop import isaac_teleop_client as module
        session = Mock()
        tracker = Mock()
        tracker.get_messages.return_value = SimpleNamespace(
            data=[SimpleNamespace(payload=gui_payload("START"))])
        full_body_tracker = Mock()
        full_body = object()
        full_body_tracker.get_body_pose.side_effect = [
            SimpleNamespace(data=full_body),
            SimpleNamespace(data=full_body, timestamp=SimpleNamespace(sample_time_local_common_clock=123)),
        ]
        oxr_context = Mock()
        oxr_context.__enter__ = Mock(return_value=Mock())
        oxr_context.__exit__ = Mock(return_value=False)
        deviceio_context = Mock()
        deviceio_context.__enter__ = Mock(return_value=session)
        deviceio_context.__exit__ = Mock(return_value=False)
        with patch.dict(module.os.environ, {"SKIP_CXR_LAUNCH": "1", "SONIC_CHECK_WEBXR_GATEWAY": "0"}), \
             patch.object(module.deviceio, "MessageChannelTracker", return_value=tracker) as create_tracker, \
             patch.object(module.deviceio.DeviceIOSession, "get_required_extensions", return_value=[]) as extensions, \
             patch.object(module.deviceio.DeviceIOSession, "run", return_value=deviceio_context), \
             patch.object(module.oxr, "OpenXRSession", return_value=oxr_context), \
             patch.object(module.deviceio, "HeadTracker", return_value=Mock()), \
             patch.object(module.deviceio, "HandTracker", return_value=Mock()), \
             patch.object(module.deviceio, "ControllerTracker", return_value=Mock()), \
             patch.object(module.deviceio, "FullBodyTracker" if hasattr(module.deviceio, "FullBodyTracker")
                          else "FullBodyTrackerPico", return_value=full_body_tracker):
            client = module.IsaacTeleopClient()
            client.start_streaming()
            try:
                create_tracker.assert_called_once_with(TELEOP_CONTROL_CHANNEL_UUID, "teleop_command")
                self.assertIn(tracker, extensions.call_args.args[0])
                raw = client._get_tracker_data()
                tracker.get_messages.assert_called_once_with(session)
                self.assertIs(raw["full_body"], full_body)
                self.assertIsNone(raw["body_capture_ns"])
                self.assertGreater(raw["poll_started_ns"], 0)
                self.assertEqual(client.get_control_commands(), ["start"])
                self.assertEqual(client.get_control_commands(), [])
                self.assertEqual(client._get_tracker_data()["body_capture_ns"], 123)
            finally:
                client.close()

    def test_reader_forwards_controls_without_polling_tracking_on_manager_thread(self):
        from gear_sonic.utils.teleop.input_readers import IsaacTeleopReader
        reader = IsaacTeleopReader.__new__(IsaacTeleopReader)
        reader._client = Mock()
        reader._client.get_control_commands.return_value = ["start"]
        self.assertEqual(reader.get_control_commands(), ["start"])
        reader._client._get_tracker_data.assert_not_called()

    def test_headset_connection_retried_after_two_seconds(self):
        from gear_sonic.utils.teleop import input_readers
        reader = input_readers.IsaacTeleopReader.__new__(input_readers.IsaacTeleopReader)
        reader._client = Mock(_exit_stack=None)
        reader._stop = Mock()
        reader._stop.is_set.side_effect = [False, False, True]
        reader._period = 1 / 90
        with patch.object(input_readers.time, "monotonic", side_effect=[0.0, 2.0]), \
             patch.object(input_readers.time, "sleep"):
            reader._run()
        self.assertEqual(reader._client.start_streaming.call_count, 2)
        reader._client._get_tracker_data.assert_not_called()

    def test_manager_gui_play_stop_and_replay_without_controller_combo(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE

        class FakeReader:
            def __init__(self):
                self.batches = iter([["start"], [], ["pause"], ["start"]])
            def get_control_commands(self):
                try:
                    return next(self.batches)
                except StopIteration:
                    raise KeyboardInterrupt
            def get_controller_data(self):
                return None
            def get_latest(self):
                return {"body_poses_np": "body sample"}
            def stop(self):
                pass

        context = Mock()
        socket = context.socket.return_value
        three_point = Mock()
        planner = Mock()
        pose = Mock(buffer_cleared=False)
        with patch.object(manager, "_init_input_source", return_value=FakeReader()), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", (FakeReader,)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=three_point), \
             patch.object(manager, "PoseStreamer", return_value=pose), \
             patch.object(manager, "PlannerStreamer", return_value=planner), \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="isaac-teleop")
        packets = [call.args[0] for call in socket.send.call_args_list]
        commands = [tuple(packet[len(b"command") + HEADER_SIZE:])
                    for packet in packets if packet.startswith(b"command")]
        self.assertEqual(commands[0], (1, 0, 0))
        self.assertIn((0, 1, 1), commands)
        self.assertEqual(commands[-1], (1, 0, 0))
        self.assertEqual(pose.begin_gui_play.call_count, 2)
        three_point.calibrate_now.assert_not_called()
        self.assertEqual(pose.run_once.call_count, 3)
        planner.run_once.assert_not_called()
        socket.close.assert_called_once()

    def test_gui_play_republishes_start_for_late_deploy(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE

        class FakeReader:
            def __init__(self):
                self.batches = iter([["start"], []])
            def get_control_commands(self):
                try:
                    return next(self.batches)
                except StopIteration:
                    raise KeyboardInterrupt
            def get_controller_data(self):
                return None
            def get_latest(self):
                return None
            def stop(self):
                pass

        context = Mock()
        pose = Mock(buffer_cleared=False)
        with patch.object(manager, "_init_input_source", return_value=FakeReader()), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", (FakeReader,)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=Mock()), \
             patch.object(manager, "PoseStreamer", return_value=pose), \
             patch.object(manager, "PlannerStreamer", return_value=Mock()), \
             patch.object(manager.time, "monotonic", side_effect=[0, 0, 0, 1, 1, 1, 2]), \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="isaac-teleop")
        starts = [call.args[0][len(b"command") + HEADER_SIZE:]
                  for call in context.socket.return_value.send.call_args_list
                  if call.args[0].startswith(b"command")]
        self.assertEqual(starts, [b"\x01\x00\x00"] * 3)

    def test_controller_combo_cannot_start_isaac_without_gui_play(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        reader = Mock()
        reader.get_control_commands.side_effect = [[], KeyboardInterrupt]
        reader.get_controller_data.return_value = {
            "right_primary_click": 1, "right_secondary_click": 1,
            "left_primary_click": 1, "left_secondary_click": 1,
        }
        context = Mock()
        planner = Mock()
        with patch.object(manager, "_init_input_source", return_value=reader), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", (type(reader),)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=Mock()), \
             patch.object(manager, "PoseStreamer", return_value=Mock()), \
             patch.object(manager, "PlannerStreamer", return_value=planner), \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="isaac-teleop")
        planner.run_once.assert_not_called()
        self.assertFalse(any(call.args[0].startswith(b"command")
                             for call in context.socket.return_value.send.call_args_list))

    def test_gui_play_waits_for_first_full_body_packet_before_start(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE
        reader = Mock()
        reader.get_control_commands.side_effect = [["start"], [], [], KeyboardInterrupt]
        reader.get_controller_data.return_value = None
        reader.get_latest.return_value = None
        context = Mock()
        socket = context.socket.return_value
        pose = Mock(buffer_cleared=True)

        def run_pose():
            if pose.run_once.call_count < 3:
                self.assertFalse(any(call.args[0].startswith(b"command")
                                     for call in socket.send.call_args_list))
            else:
                socket.send(b"pose-first-full-body-packet")
                pose.buffer_cleared = False

        pose.run_once.side_effect = run_pose
        with patch.object(manager, "_init_input_source", return_value=reader), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", (type(reader),)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=Mock()), \
             patch.object(manager, "PoseStreamer", return_value=pose), \
             patch.object(manager, "PlannerStreamer", return_value=Mock()), \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="isaac-teleop")
        packets = [call.args[0] for call in socket.send.call_args_list]
        commands = [p for p in packets if p.startswith(b"command")]
        self.assertEqual(len(commands), 1)
        self.assertEqual(commands[0][len(b"command") + HEADER_SIZE:], b"\x01\x00\x00")
        self.assertLess(packets.index(b"pose-first-full-body-packet"), packets.index(commands[0]))

    def test_legacy_xrt_start_behavior_is_preserved(self):
        from gear_sonic.scripts import pico_manager_thread_server as manager
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import HEADER_SIZE
        reader = Mock()
        reader.get_latest.return_value = None
        context = Mock()
        with patch.object(manager, "_init_input_source", return_value=reader), \
             patch.object(manager, "_ISAAC_TELEOP_READERS", ()), \
             patch.object(manager, "get_abxy_buttons", side_effect=[(True,) * 4, KeyboardInterrupt]), \
             patch.object(manager, "get_controller_inputs", return_value=(False, 0, 0, 0, 0)), \
             patch.object(manager, "get_axis_clicks", return_value=(False, False)), \
             patch.object(manager.zmq, "Context", return_value=context), \
             patch.object(manager, "ThreePointPose", return_value=Mock()), \
             patch.object(manager, "PoseStreamer", return_value=Mock()), \
             patch.object(manager, "PlannerStreamer", return_value=Mock()), \
             patch.object(manager.time, "sleep"):
            manager.run_pico_manager(input_source="xrt")
        reader.get_control_commands.assert_not_called()
        commands = [call.args[0][len(b"command") + HEADER_SIZE:]
                    for call in context.socket.return_value.send.call_args_list
                    if call.args[0].startswith(b"command")]
        self.assertEqual(commands, [b"\x01\x00\x01"])


if __name__ == "__main__":
    unittest.main()
