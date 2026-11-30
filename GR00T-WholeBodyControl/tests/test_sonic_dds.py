"""DDS command contract tests; no simulator, network, or Unitree SDK required."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from types import ModuleType
import threading
import time
import copy
import unittest
from unittest.mock import patch

import numpy as np


_MODULE = Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline/sonic_isaac/dds_bridge.py"
_SPEC = importlib.util.spec_from_file_location("sonic_dds_test_module", _MODULE)
dds = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(dds)


def message(size=29, value=1.0, *, hands=False):
    return SimpleNamespace(mode_pr=0, motor_cmd=[
        SimpleNamespace(q=value, dq=value * 2, kp=10.0, kd=1.0, tau=value * 3,
                        mode=(0x10 | index) if hands else 1)
        for index in range(size)
    ])


def echo_message(seq, value=1.0, *, flags=dds.SONIC_SYNC_ACK):
    result = message(value=value)
    result.reserve = [dds.SONIC_SYNC_MAGIC, seq & 0xFFFFFFFF, seq >> 32, flags]
    return result


def state_observation():
    return {
        "body_q": np.arange(29), "body_dq": np.zeros(29), "body_ddq": np.zeros(29),
        "body_tau_est": np.zeros(29), "floating_base_pose": [1, 2, 3, 1, 0, 0, 0],
        "floating_base_vel_world": [10, 11, 12, 13, 14, 15],
        "floating_base_acc_body": [1, 2, 3], "base_ang_vel_body": [4, 5, 6],
        "secondary_imu_quat": [1, 0, 0, 0], "torso_ang_vel_body": [7, 8, 9],
        "left_hand_q": np.zeros(7), "left_hand_dq": np.zeros(7),
        "right_hand_q": np.zeros(7), "right_hand_dq": np.zeros(7), "time": 1.25,
    }


def offline_transport():
    """An explicit in-memory transport; it never initializes a DDS participant."""
    bridge = dds.DDSBridge(connect=False)
    imu = lambda: SimpleNamespace(quaternion=[0.] * 4, gyroscope=[0.] * 3, accelerometer=[0.] * 3)
    bridge._messages = {
        "body": SimpleNamespace(motor_state=[SimpleNamespace() for _ in range(35)],
                                imu_state=imu(), tick=0, reserve=[0] * 4),
        "torso": imu(),
        "odom": SimpleNamespace(position=[0.] * 3, orientation=[0.] * 4,
                                linear_velocity=[0.] * 3, angular_velocity=[0.] * 3, tick=0),
        "left_hand": SimpleNamespace(motor_state=[SimpleNamespace() for _ in range(7)]),
        "right_hand": SimpleNamespace(motor_state=[SimpleNamespace() for _ in range(7)]),
    }
    bridge.writes = []
    for key in bridge._messages:
        bridge._publishers[key] = SimpleNamespace(
            Write=lambda value, key=key: bridge.writes.append((key, copy.deepcopy(value))))
    return bridge


class DDSTests(unittest.TestCase):
    def test_order_is_resolved_by_name_not_usd_index(self):
        names = list(reversed(dds.BODY_JOINT_NAMES + dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES))
        indices = dds.map_joint_names(names, dds.BODY_JOINT_NAMES)
        self.assertEqual(tuple(names[i] for i in indices), dds.BODY_JOINT_NAMES)
        self.assertEqual(len(set(dds.BODY_JOINT_NAMES)), 29)
        self.assertEqual(dds.LEFT_HAND_JOINT_NAMES[0], "left_hand_thumb_0_joint")
        with self.assertRaisesRegex(ValueError, "Missing"):
            dds.map_joint_names(names[1:], [names[0]])
        with self.assertRaisesRegex(ValueError, "unique"):
            dds.map_joint_names(["a", "a"], ["a"])

    def test_torque_composition_limits_and_disable(self):
        tau = dds.compute_pd_torque(
            [1, 2, 3], [0.5, 0.5, 0.5], [2, 1, 4], [0, 0, 0],
            10, 2, [1, 1, 1], [5, 6, 7], enabled=[True, True, False],
        )
        np.testing.assert_allclose(tau, [5, -6, 0])
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            dds.compute_pd_torque([0], [0], [1], [0], -1, 0, [0], 10)
        with self.assertRaisesRegex(ValueError, "finite"):
            dds.compute_pd_torque([0], [0], [np.nan], [0], 1, 0, [0], 10)

    def test_snapshot_is_detached_and_complete(self):
        bridge = dds.DDSBridge(connect=False)
        original = message()
        bridge._on_command("body", original, received_ns=100)
        original.motor_cmd[0].q = 999
        first = bridge.snapshot(200)["body"]
        self.assertEqual(first["receive_seq"], 1)
        self.assertEqual(first["received_monotonic_ns"], 100)
        self.assertFalse(first["stale"])
        self.assertEqual(first["q"][0], 1)
        first["q"][0] = -123
        self.assertEqual(bridge.snapshot(200)["body"]["q"][0], 1)
        bridge._on_command("body", message(value=2), received_ns=300)
        self.assertEqual(bridge.snapshot(300)["body"]["receive_seq"], 2)
        bridge.close()
        bridge._on_command("body", message(value=3), received_ns=400)
        self.assertEqual(bridge.snapshot(400)["body"]["receive_seq"], 2)
        self.assertTrue(bridge.snapshot(400)["body"]["stale"])

    def test_hands_use_dex3_status_bit_not_motor_id(self):
        bridge = dds.DDSBridge(connect=False)
        hand = message(7, hands=True)
        hand.motor_cmd[2].mode = 2  # motor id present but status disabled
        bridge._on_command("left_hand", hand, received_ns=100)
        result = bridge.snapshot(100)["left_hand"]
        np.testing.assert_array_equal(result["enabled"], [True, True, False, True, True, True, True])
        self.assertIsNone(bridge.snapshot(100)["right_hand"])

    def test_reject_malformed_without_refreshing_watchdog(self):
        bridge = dds.DDSBridge(connect=False)
        bridge._on_command("body", message(), received_ns=100)
        bad = message()
        bad.motor_cmd[15].q = np.nan
        bridge._on_command("body", bad, received_ns=1_000_000_000)
        bridge._on_command("body", message(2), received_ns=1_000_000_000)
        result = bridge.snapshot(1_000_000_000)["body"]
        self.assertTrue(result["stale"])
        self.assertEqual(result["receive_seq"], 1)
        self.assertEqual(bridge.rejected_commands["body"], 2)

    def test_latest_policy_command_is_retained_until_replaced(self):
        bridge = dds.DDSBridge(timeout_s=0.1, connect=False)
        q = np.full(29, 0.4)
        initial = bridge.safe_command("body", q, hold_kp=20, hold_kd=2, now_ns=0)
        np.testing.assert_allclose(initial["q"], q)
        self.assertTrue(initial["watchdog_hold"])
        bridge._on_command("body", message(value=1), received_ns=100)
        fresh = bridge.safe_command("body", q, hold_kp=20, hold_kd=2, now_ns=200)
        self.assertFalse(fresh["watchdog_hold"])
        np.testing.assert_allclose(fresh["q"], 1)
        stale = bridge.safe_command("body", q, hold_kp=20, hold_kd=2, now_ns=200_000_000)
        self.assertTrue(stale["stale"])
        self.assertFalse(stale["watchdog_hold"])
        for key in ("q", "dq", "kp", "kd", "tau", "enabled", "mode"):
            np.testing.assert_array_equal(stale[key], fresh[key])
        # Measured joint drift must not replace the policy's target.
        stale2 = bridge.safe_command("body", q + 0.2, hold_kp=20, hold_kd=2, now_ns=300_000_000)
        np.testing.assert_allclose(stale2["q"], 1)
        bridge.reset_watchdog()
        reset = bridge.safe_command("body", q + 0.2, hold_kp=20, hold_kd=2, now_ns=300_000_000)
        np.testing.assert_allclose(reset["q"], 1)
        bridge._on_command("body", message(value=2), received_ns=400_000_000)
        fresh2 = bridge.safe_command("body", q, hold_kp=20, hold_kd=2, now_ns=400_000_001)
        self.assertFalse(fresh2["watchdog_hold"])
        np.testing.assert_allclose(fresh2["q"], 2)
        bridge.close()
        closed = bridge.safe_command("body", q, hold_kp=20, hold_kd=2, now_ns=500_000_000)
        self.assertTrue(closed["watchdog_hold"])

    def test_force_hold_for_xr_dropout(self):
        bridge = dds.DDSBridge(connect=False)
        bridge._on_command("body", message(value=2), received_ns=100)
        frame = bridge.safe_command("body", np.full(29, 0.7), hold_kp=10, hold_kd=1,
                                    force_hold=True, now_ns=101)
        self.assertFalse(frame["stale"])
        self.assertTrue(frame["watchdog_hold"])
        np.testing.assert_allclose(frame["q"], 0.7)

    def test_atomic_swap_under_concurrent_callback(self):
        bridge = dds.DDSBridge(connect=False)
        errors = []
        def writer():
            for i in range(1, 200):
                bridge._on_command("body", message(value=float(i)), received_ns=i)
        thread = threading.Thread(target=writer)
        thread.start()
        while thread.is_alive():
            frame = bridge.snapshot(1_000)["body"]
            if frame is not None:
                if not np.all(frame["q"] == frame["q"][0]):
                    errors.append("partial q")
                if not np.all(frame["dq"] == 2 * frame["q"]):
                    errors.append("mixed frame")
        thread.join()
        self.assertEqual(errors, [])
        self.assertEqual(bridge.snapshot(1_000)["body"]["receive_seq"], 199)

    def test_state_sequence_tick_heartbeat_and_reset_contract(self):
        bridge = offline_transport()
        bridge._state_sequence = (0x12345678 << 32) + 0xFFFFFFFE
        obs = state_observation()
        seq = bridge.publish_state(obs, request_command=True)
        self.assertEqual(seq, (0x12345678 << 32) + 0xFFFFFFFF)
        self.assertEqual(bridge.pending_request_seq, seq)
        self.assertEqual(bridge.writes[-1][0], "body")
        low = bridge.writes[-1][1]
        self.assertEqual(low.tick, 1250)
        self.assertEqual(low.reserve, [dds.SONIC_SYNC_MAGIC, 0xFFFFFFFF, 0x12345678, 1])
        obs["body_q"][0] = 999
        bridge.republish_state(seq)
        self.assertEqual(bridge.writes[-1][1].motor_state[0].q, 0)
        self.assertEqual(bridge.writes[-1][1].reserve, low.reserve)
        self.assertEqual(bridge.pending_request_seq, seq)
        with self.assertRaisesRegex(RuntimeError, "pending"):
            bridge.publish_state(obs)
        bridge.reset_watchdog()
        self.assertIsNone(bridge.pending_request_seq)
        obs["time"] = 0
        seq2 = bridge.publish_state(obs)
        self.assertEqual(seq2, seq + 1)
        self.assertEqual(bridge.writes[-1][1].reserve, [dds.SONIC_SYNC_MAGIC, 0, 0x12345679, 0])
        self.assertEqual(bridge.writes[-1][1].tick, 0)

    def test_exact_ack_only_and_captured_body_target_is_stable(self):
        bridge = offline_transport()
        seq = bridge.publish_state(state_observation(), request_command=True)
        published = bridge._pending_request["published_ns"]
        for cmd, stamp in (
            (message(), published + 1),
            (echo_message(seq - 1), published + 1),
            (echo_message(seq + 1), published + 1),
            (echo_message(seq, flags=0), published + 1),
            (echo_message(seq, flags=3), published + 1),
            (echo_message(seq), published - 1),
        ):
            bridge._on_command("body", cmd, received_ns=stamp)
            self.assertIsNone(bridge.wait_for_command(seq, 0))
        bridge._on_command("body", echo_message(seq, value=2), received_ns=published + 1)
        # A later unmatched callback must not overwrite the response already
        # accepted for this request, even before the waiter wakes.
        bridge._on_command("body", message(value=9), received_ns=published + 2)
        with patch.object(dds.time, "monotonic_ns", return_value=published + 3):
            captured = bridge.wait_for_command(seq, 0)
        self.assertIsNotNone(captured)
        self.assertIsNone(bridge.pending_request_seq)
        self.assertEqual(captured["ack_state_seq"], seq)
        self.assertEqual(captured["ack_state_seq"].dtype, np.dtype("uint64"))
        self.assertTrue(captured["sync_available"])
        self.assertEqual(captured["request_published_monotonic_ns"], published)
        q = np.full(29, .4)
        for substep in range(4):
            result = bridge.safe_command("body", q, hold_kp=10, hold_kd=1,
                                         command_frame=captured, expected_state_seq=seq,
                                         now_ns=published + 10 + substep)
            self.assertFalse(result["watchdog_hold"])
            self.assertFalse(result["sync_mismatch"])
            np.testing.assert_array_equal(result["q"], 2)
        captured["q"][0] = 123
        self.assertEqual(bridge.snapshot(published + 10)["body"]["q"][0], 9)
        stale = bridge.safe_command("body", q, hold_kp=10, hold_kd=1,
                                    command_frame=captured, expected_state_seq=seq,
                                    now_ns=published + bridge.timeout_ns + 2)
        self.assertTrue(stale["watchdog_hold"])
        wrong = bridge.safe_command("body", q, hold_kp=10, hold_kd=1,
                                    command_frame=captured, expected_state_seq=seq + 1,
                                    now_ns=published + 10)
        self.assertTrue(wrong["sync_mismatch"])
        self.assertTrue(wrong["watchdog_hold"])
        bridge.cancel_request()
        cancelled = bridge.safe_command("body", q, hold_kp=10, hold_kd=1,
                                        command_frame=captured, expected_state_seq=seq,
                                        now_ns=published + 10)
        self.assertTrue(cancelled["watchdog_hold"])

    def test_command_schema_stable_for_missing_legacy_ack_and_hold(self):
        bridge = offline_transport()
        kwargs = dict(hold_kp=10, hold_kd=1)
        missing = bridge.safe_command("body", np.zeros(29), **kwargs)
        bridge._on_command("body", message())
        legacy = bridge.safe_command("body", np.zeros(29), **kwargs)
        seq = bridge.publish_state(state_observation(), request_command=True)
        bridge._on_command("body", echo_message(seq))
        frame = bridge.wait_for_command(seq, 0)
        ack = bridge.safe_command("body", np.zeros(29), expected_state_seq=seq,
                                  command_frame=frame, **kwargs)
        hold = bridge.safe_command("body", np.zeros(29), expected_state_seq=seq,
                                   command_frame=frame, force_hold=True, **kwargs)
        schema = lambda cmd: {key: (np.asarray(value).shape, np.asarray(value).dtype) for key, value in cmd.items()}
        self.assertEqual(schema(missing), schema(legacy))
        self.assertEqual(schema(missing), schema(ack))
        self.assertEqual(schema(missing), schema(hold))
        for side in ("left_hand", "right_hand"):
            missing_hand = bridge.safe_command(side, np.zeros(7), **kwargs)
            bridge._on_command(side, message(7, hands=True))
            hand = bridge.safe_command(side, np.zeros(7), **kwargs)
            self.assertEqual(schema(missing_hand), schema(hand))
            self.assertFalse(hand["sync_available"])
            with self.assertRaisesRegex(ValueError, "Only body"):
                bridge.safe_command(side, np.zeros(7), expected_state_seq=seq, **kwargs)

    def test_malformed_sync_reserve_rejected_but_legacy_remains_supported(self):
        bridge = dds.DDSBridge(connect=False)
        for reserve in ([dds.SONIC_SYNC_MAGIC, -1, 0, 1],
                        [dds.SONIC_SYNC_MAGIC, 0, 1 << 32, 1],
                        [dds.SONIC_SYNC_MAGIC, 0, 1],
                        [dds.SONIC_SYNC_MAGIC, 1.0, 0, 1]):
            cmd = message()
            cmd.reserve = reserve
            bridge._on_command("body", cmd)
        self.assertEqual(bridge.rejected_commands["body"], 4)
        self.assertIsNone(bridge.snapshot()["body"])
        cmd.reserve = [0, 123, 456, 789]
        bridge._on_command("body", cmd)
        self.assertFalse(bridge.snapshot()["body"]["sync_available"])

    def test_wait_timeout_cancel_close_and_callback_wakeup(self):
        bridge = offline_transport()
        seq = bridge.publish_state(state_observation(), request_command=True)
        self.assertIsNone(bridge.wait_for_command(seq, 0.001))
        self.assertEqual(bridge.pending_request_seq, seq)
        with self.assertRaises(ValueError):
            bridge.cancel_request(seq + 1)
        result = []
        started = threading.Event()
        def waiter():
            started.set()
            result.append(bridge.wait_for_command(seq, 2))
        thread = threading.Thread(target=waiter)
        thread.start()
        self.assertTrue(started.wait(1))
        bridge._on_command("body", echo_message(seq))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsNotNone(result[0])
        seq = bridge.publish_state(state_observation(), request_command=True)
        started.clear()
        thread = threading.Thread(target=waiter)
        thread.start()
        self.assertTrue(started.wait(1))
        bridge.close()
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsNone(result[-1])
        self.assertIsNone(bridge.pending_request_seq)

    def test_async_wait_returns_only_a_new_validated_lowcmd(self):
        bridge = dds.DDSBridge(connect=False)
        self.assertEqual(bridge.latest_receive_sequence(), 0)
        self.assertIsNone(bridge.wait_for_new_command(0, 0))
        bridge._on_command("body", message(value=1))
        first_sequence = bridge.latest_receive_sequence()
        self.assertEqual(first_sequence, 1)
        self.assertIsNone(bridge.wait_for_new_command(first_sequence, 0))

        result = []
        started = threading.Event()
        def waiter():
            started.set()
            result.append(bridge.wait_for_new_command(first_sequence, 2))
        thread = threading.Thread(target=waiter)
        thread.start()
        self.assertTrue(started.wait(1))
        bridge._on_command("body", message(value=2))
        thread.join(1)
        self.assertFalse(thread.is_alive())
        self.assertIsNotNone(result[0])
        self.assertEqual(result[0]["receive_seq"], 2)
        np.testing.assert_array_equal(result[0]["q"], 2)

        with self.assertRaisesRegex(ValueError, "Unknown"):
            bridge.wait_for_new_command(0, 0, group="feet")
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            bridge.wait_for_new_command(-1, 0)

    def test_publication_failure_burns_sequence_and_invalid_state_does_not_write(self):
        bridge = offline_transport()
        initial = bridge._state_sequence
        invalid = state_observation()
        invalid["body_q"][10] = -1
        invalid["secondary_imu_quat"] = [0, 0, 0, 0]
        with self.assertRaises(ValueError):
            bridge.publish_state(invalid, request_command=True)
        self.assertEqual(bridge.writes, [])
        self.assertEqual(bridge._state_sequence, initial)
        bridge._publishers["body"].Write = lambda value: False
        with self.assertRaisesRegex(RuntimeError, "body"):
            bridge.publish_state(state_observation(), request_command=True)
        self.assertEqual(bridge._state_sequence, initial + 1)
        self.assertIsNone(bridge.pending_request_seq)
        bridge._on_command("body", echo_message(initial + 1))
        self.assertIsNone(bridge.wait_for_command(initial + 1, 0))
        self.assertTrue(all(key != "body" for key, _ in bridge.writes))

    def test_transport_is_loopback_only_and_state_frames_are_explicit(self):
        initialized = []
        channels = []
        class FakeChannel:
            def __init__(self, topic, kind):
                self.topic, self.kind, self.closed = topic, kind, False
                self.last = None
                channels.append(self)
            def Init(self, *args):
                self.init_args = args
                # A synchronous first callback must already see initialized locks.
                if args:
                    args[0](message(29 if self.topic == "rt/lowcmd" else 7,
                                    hands=self.topic != "rt/lowcmd"))
            def Write(self, value):
                self.last = value
                return True
            def Close(self):
                self.closed = True
        def imu():
            return SimpleNamespace(quaternion=[0.0] * 4, gyroscope=[0.0] * 3, accelerometer=[0.0] * 3)
        def lowstate():
            return SimpleNamespace(motor_state=[SimpleNamespace() for _ in range(35)], imu_state=imu(), tick=0, reserve=[0] * 4)
        def handstate():
            return SimpleNamespace(motor_state=[SimpleNamespace() for _ in range(7)])
        def odostate():
            return SimpleNamespace(position=[0.0] * 3, orientation=[0.0] * 4,
                                   linear_velocity=[0.0] * 3, angular_velocity=[0.0] * 3, tick=0)
        modules = {name: ModuleType(name) for name in (
            "unitree_sdk2py", "unitree_sdk2py.core", "unitree_sdk2py.core.channel",
            "unitree_sdk2py.idl", "unitree_sdk2py.idl.default", "unitree_sdk2py.idl.unitree_hg",
            "unitree_sdk2py.idl.unitree_hg.msg", "unitree_sdk2py.idl.unitree_hg.msg.dds_",
        )}
        channel = modules["unitree_sdk2py.core.channel"]
        channel.ChannelFactoryInitialize = lambda *args: initialized.append(args)
        channel.ChannelPublisher = channel.ChannelSubscriber = FakeChannel
        defaults = modules["unitree_sdk2py.idl.default"]
        defaults.unitree_hg_msg_dds__LowState_ = lowstate
        defaults.unitree_hg_msg_dds__IMUState_ = imu
        defaults.unitree_hg_msg_dds__HandState_ = handstate
        defaults.unitree_hg_msg_dds__OdoState_ = odostate
        kinds = modules["unitree_sdk2py.idl.unitree_hg.msg.dds_"]
        for name in ("LowCmd_", "LowState_", "IMUState_", "HandCmd_", "HandState_", "OdoState_"):
            setattr(kinds, name, object)
        with patch.dict("sys.modules", modules):
            bridge = dds.DDSBridge()
        self.assertEqual(initialized, [(0, "lo")])
        obs = {
            "body_q": np.arange(29), "body_dq": np.zeros(29), "body_ddq": np.zeros(29),
            "body_tau_est": np.zeros(29), "floating_base_pose": [1, 2, 3, 1, 0, 0, 0],
            "floating_base_vel_world": [10, 11, 12, 13, 14, 15],
            "floating_base_acc_body": [1, 2, 3], "base_ang_vel_body": [4, 5, 6],
            "secondary_imu_quat": [1, 0, 0, 0], "torso_ang_vel_body": [7, 8, 9],
            "left_hand_q": np.zeros(7), "left_hand_dq": np.zeros(7),
            "right_hand_q": np.zeros(7), "right_hand_dq": np.zeros(7), "time": 1.25,
        }
        bridge.publish_state(obs)
        by_topic = {channel.topic: channel for channel in channels}
        self.assertEqual(by_topic["rt/lowstate"].last.imu_state.gyroscope, [4, 5, 6])
        self.assertEqual(by_topic["rt/secondary_imu"].last.gyroscope, [7, 8, 9])
        self.assertEqual(by_topic["rt/odostate"].last.angular_velocity, [13, 14, 15])
        self.assertEqual(by_topic["rt/lowstate"].last.motor_state[28].q, 28)
        self.assertEqual(by_topic["rt/lowstate"].last.tick, 1250)
        bridge.close()
        bridge.close()
        self.assertTrue(all(channel.closed for channel in channels))


if __name__ == "__main__":
    unittest.main()
