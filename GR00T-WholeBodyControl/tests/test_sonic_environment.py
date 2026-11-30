"""Coordinate, mapping, snapshot and actuation checks without Isaac runtime."""

import ast
import importlib
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np


_PACKAGE = "_sonic_environment_test_package"
package = ModuleType(_PACKAGE)
package.__path__ = [str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline/sonic_isaac")]
sys.modules[_PACKAGE] = package
envmod = importlib.import_module(_PACKAGE + ".environment")
dds = importlib.import_module(_PACKAGE + ".dds_bridge")


class Proxy:
    def __init__(self, value):
        self.torch = np.asarray(value)


class FakeScene(dict):
    pass


class XYZWData(SimpleNamespace):
    @property
    def root_link_pose_w(self):
        """Root link pose; the orientation is provided in (x, y, z, w) format."""
        return self.__dict__["root_link_pose_w"]

    @root_link_pose_w.setter
    def root_link_pose_w(self, value):
        self.__dict__["root_link_pose_w"] = value


class FakeActuatorTargets:
    """GA collection input buffers, distinct from deprecated articulation buffers."""

    def __init__(self, robot):
        self.robot = robot
        self.position = np.zeros((1, len(robot.joint_names)), dtype=np.float32)
        self.velocity = np.zeros_like(self.position)
        self.effort = np.zeros_like(self.position)

    def _set(self, field, value, full_data):
        assert full_data is True
        array = value.numpy().copy()
        assert array.shape == self.position.shape
        assert array.dtype == np.float32
        setattr(self, field, array)
        setattr(self.robot, {"position": "last_q", "velocity": "last_dq", "effort": "last_effort"}[field], array)

    def set_position_index(self, *, value, full_data=False):
        self._set("position", value, full_data)

    def set_velocity_index(self, *, value, full_data=False):
        self._set("velocity", value, full_data)

    def set_effort_index(self, *, value, full_data=False):
        self._set("effort", value, full_data)


def fake_env():
    names = list(reversed(dds.BODY_JOINT_NAMES + dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES))
    quat = np.array([0, 0, 2 ** -0.5, 2 ** -0.5])  # native Isaac 6 xyzw yaw 90 deg
    pose = np.concatenate(([0, 0, 0.75], quat))[None]
    data = XYZWData(
        joint_pos=Proxy(np.arange(43)[None] * 0.01), joint_vel=Proxy(np.zeros((1, 43))),
        joint_acc=Proxy(np.zeros((1, 43))), joint_effort_limits=Proxy(np.full((1, 43), 5.0)),
        applied_torque=Proxy(np.full((1, 43), 0.2)), computed_torque=Proxy(np.full((1, 43), 0.3)),
        root_link_pose_w=Proxy(pose), root_link_vel_w=Proxy([[0, 2, 0, 1, 0, 0]]),
        body_link_pose_w=Proxy(np.tile(pose[:, None, :], (1, 4, 1))),
        body_link_vel_w=Proxy(np.tile(np.array([[[0, 2, 0, 1, 0, 0]]]), (1, 4, 1))),
        body_com_acc_w=Proxy(np.zeros((1, 4, 6))),
    )
    robot = SimpleNamespace(joint_names=names, body_names=["pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link"], data=data)
    def deprecated_setter(**kwargs):
        raise AssertionError("Deprecated articulation target buffer bypasses GA actuator collection")

    robot.set_joint_effort_target_index = deprecated_setter
    robot.set_joint_position_target_index = deprecated_setter
    robot.set_joint_velocity_target_index = deprecated_setter
    robot.last_kp = np.zeros((1, 43), dtype=np.float32)
    robot.last_kd = np.zeros((1, 43), dtype=np.float32)
    robot.gain_write_counts = {"stiffness": 0, "damping": 0}

    def gain_write(name, tensor):
        robot.gain_write_counts[name] += 1
        setattr(robot, {"stiffness": "last_kp", "damping": "last_kd"}[name], tensor.numpy().copy())

    robot.write_joint_stiffness_to_sim_index = lambda *, stiffness: gain_write("stiffness", stiffness)
    robot.write_joint_damping_to_sim_index = lambda *, damping: gain_write("damping", damping)
    robot.actuators = SimpleNamespace(target_command=FakeActuatorTargets(robot))
    robot.submitted_effort = None

    def write_data_to_sim():
        # GA's implicit executor evaluates feedback at the scene write boundary;
        # writing a target alone must not submit a command or run physics.
        targets = robot.actuators.target_command
        requested = (
            robot.last_kp * (targets.position - robot.data.joint_pos.torch)
            + robot.last_kd * (targets.velocity - robot.data.joint_vel.torch)
            + targets.effort
        )
        limits = robot.data.joint_effort_limits.torch
        robot.submitted_effort = np.clip(requested, -limits, limits)

    robot.write_data_to_sim = write_data_to_sim
    scene = FakeScene(robot=robot)
    scene.sensors = {
        name: SimpleNamespace(body_names=[name + "_link"], data=SimpleNamespace(net_forces_w=Proxy([[[0, 0, 2]]])))
        for name in ("contact_left_foot", "contact_right_foot", "contact_left_hand", "contact_right_hand")
    }
    scene.rigid_objects = {"object2": SimpleNamespace(data=XYZWData(root_link_pose_w=Proxy(pose), root_link_vel_w=Proxy(np.zeros((1, 6)))))}
    scene.write_data_to_sim = write_data_to_sim
    return SimpleNamespace(num_envs=1, scene=scene, device="cpu", cfg=SimpleNamespace(sim=SimpleNamespace(gravity=(0, 0, -9.81))))


class FakeTensor:
    def __init__(self, value):
        self.value = np.asarray(value)
    def unsqueeze(self, axis):
        return FakeTensor(np.expand_dims(self.value, axis))
    def detach(self):
        return self
    def cpu(self):
        return self
    def numpy(self):
        return self.value


def fake_torch():
    torch = ModuleType("torch")
    torch.float32 = np.float32
    torch.as_tensor = lambda value, **kwargs: FakeTensor(np.asarray(value, dtype=kwargs["dtype"]))
    return torch


def receive_motors(bridge, group, *, q=0.5, dq=0.2, kp=1.0, kd=0.1, tau=0.05, disabled=()):
    size = 29 if group == "body" else 7
    motors = [SimpleNamespace(q=q, dq=dq, kp=kp, kd=kd, tau=tau,
                             mode=(1 if group == "body" else 0x10 | index) if index not in disabled else 0)
              for index in range(size)]
    bridge._on_command(group, SimpleNamespace(mode_pr=0, motor_cmd=motors))


class EnvironmentTests(unittest.TestCase):
    def test_all_enabled_finger_limits_match_official_urdf(self):
        import xml.etree.ElementTree as ET
        path = Path(__file__).resolve().parents[1] / "gear_sonic/data/assets/robot_description/urdf/g1/main.urdf"
        if not path.is_file():
            self.skipTest("Download the official training robot first")
        joints = {joint.attrib["name"]: joint for joint in ET.parse(path).getroot().findall("joint")}
        for name in dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES:
            effort = float(joints[name].find("limit").attrib["effort"])
            self.assertEqual(envmod.JOINT_EFFORT_LIMITS[name], effort, name)

    def test_demo_forward_rotation_faces_workcell_positive_y(self):
        np.testing.assert_allclose(
            envmod.DEMO_FORWARD_ROT_XYZW,
            [0.0, 0.0, 2**-0.5, 2**-0.5],
        )

    def test_official_sonic_effort_limit_contract(self):
        expected = np.array([
            139, 139, 88, 139, 50, 50,
            139, 139, 88, 139, 50, 50,
            88, 50, 50,
            25, 25, 25, 25, 25, 5, 5,
            25, 25, 25, 25, 25, 5, 5,
        ], dtype=float)
        np.testing.assert_array_equal(envmod.SONIC_BODY_EFFORT_LIMITS, expected)

        names = list(reversed(dds.BODY_JOINT_NAMES))
        limits = np.empty(29)
        for name, value in zip(dds.BODY_JOINT_NAMES, expected):
            limits[names.index(name)] = value
        indices = envmod.validate_sonic_body_effort_limits(names, limits)
        np.testing.assert_array_equal(limits[indices], expected)

        limits[names.index("left_hip_pitch_joint")] = 88
        with self.assertRaisesRegex(RuntimeError, "left_hip_pitch_joint: simulator=88, sonic=139"):
            envmod.validate_sonic_body_effort_limits(names, limits)

    def test_official_limits_and_unscaled_v11_watchdog_hold_gains(self):
        settings = importlib.import_module(_PACKAGE + ".actuation_settings")
        adapter = envmod.IsaacAdapter(fake_env(), bridge=dds.DDSBridge(connect=False))
        for got, expected in zip(adapter.hold_gains["body"], envmod.JOINT_GAINS):
            np.testing.assert_array_equal(got, expected)
        self.assertFalse(adapter.metadata()["body_drive_gains"]["dds_gain_override"])
        self.assertEqual(settings.JOINT_EFFORT_LIMITS["left_hand_thumb_0_joint"], 2.45)
        self.assertEqual(settings.JOINT_EFFORT_LIMITS["right_hand_index_0_joint"], 1.4)
        baseline_kp, baseline_kd = envmod._body_hold_gains()
        np.testing.assert_array_equal(settings.JOINT_GAINS[0], baseline_kp)
        np.testing.assert_array_equal(settings.JOINT_GAINS[1], baseline_kd)
        self.assertEqual(settings.GAIN_SCALE, 1.0)
        np.testing.assert_allclose(adapter.hold_gains["left_hand"][0], np.full(7, 1.5))
        np.testing.assert_allclose(adapter.hold_gains["left_hand"][1], np.full(7, 0.1))

    def test_real_demo_asset_hand_names_and_order(self):
        # Successful current Demo joint table in /tmp/isaaclab_teleop.log,
        # 2026-09-20, indices 29..42. Do not assume MuJoCo's joint ordering.
        names = [f"body_{i}" for i in range(29)] + [
            "left_hand_index_0_joint", "left_hand_middle_0_joint", "left_hand_thumb_0_joint",
            "right_hand_index_0_joint", "right_hand_middle_0_joint", "right_hand_thumb_0_joint",
            "left_hand_index_1_joint", "left_hand_middle_1_joint", "left_hand_thumb_1_joint",
            "right_hand_index_1_joint", "right_hand_middle_1_joint", "right_hand_thumb_1_joint",
            "left_hand_thumb_2_joint", "right_hand_thumb_2_joint",
        ]
        np.testing.assert_array_equal(dds.map_joint_names(names, dds.LEFT_HAND_JOINT_NAMES), [31, 37, 41, 29, 35, 30, 36])
        np.testing.assert_array_equal(dds.map_joint_names(names, dds.RIGHT_HAND_JOINT_NAMES), [34, 40, 42, 32, 38, 33, 39])

    def test_quaternion_convention_detected_and_converted_without_guessing(self):
        self.assertEqual(envmod.quaternion_order_from_doc("Quaternion (w, x, y, z)"), "wxyz")
        self.assertEqual(envmod.quaternion_order_from_doc("Quaternion (x,y,z,w)"), "xyzw")
        with self.assertRaises(RuntimeError):
            envmod.quaternion_order_from_doc("Quaternion")
        with self.assertRaises(RuntimeError):
            envmod.detect_quaternion_order(SimpleNamespace())
        with self.assertRaises(ValueError):
            envmod.IsaacAdapter(fake_env(), quaternion_order="guess")
        source = np.array([[1., 2, 3, 0, 0, 0, 1]])
        converted = envmod.pose_to_wxyz(source, "xyzw")
        np.testing.assert_array_equal(converted, [[1, 2, 3, 1, 0, 0, 0]])
        np.testing.assert_array_equal(source, [[1, 2, 3, 0, 0, 0, 1]])

    def test_quaternion_rotation_and_heading(self):
        quat = [2 ** -0.5, 0, 0, 2 ** -0.5]
        np.testing.assert_allclose(envmod.quat_inverse_apply_wxyz(quat, [1, 0, 0]), [0, -1, 0], atol=1e-12)
        heading, direction, speed = envmod.heading_and_movement(quat, [0, 2, 4])
        self.assertAlmostEqual(heading, np.pi / 2)
        np.testing.assert_allclose(direction, [0, 1, 0])
        self.assertEqual(speed, 2)
        _, stopped, _ = envmod.heading_and_movement(quat, [0, 0, 10])
        np.testing.assert_array_equal(stopped, np.zeros(3))

    def test_proxy_snapshot_preserves_objects_contacts_and_frames(self):
        env = fake_env()
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        state = adapter.snapshot_state()
        self.assertEqual(adapter.metadata()["coordinate_conventions"]["isaac_native_quaternion"], "xyzw")
        np.testing.assert_allclose(state["robot"]["root_quaternion_wxyz"], [2**-0.5, 0, 0, 2**-0.5])
        np.testing.assert_allclose(state["objects"]["object2"]["quaternion_wxyz"], [2**-0.5, 0, 0, 2**-0.5])
        np.testing.assert_allclose(state["robot"]["root_angular_velocity_b"], [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(state["robot"]["root_linear_velocity_b"], [2, 0, 0], atol=1e-12)
        self.assertIn("object2", state["objects"])
        self.assertTrue(state["contacts"]["contact_left_foot"]["in_contact"][0])
        env.scene["robot"].data.joint_pos.torch[:] = -999
        self.assertTrue(np.all(state["robot"]["joint_position"] >= 0))

    def test_publish_state_separates_body_imu_and_world_velocity(self):
        env = fake_env()
        bridge = dds.DDSBridge(connect=False)
        captured = []
        bridge.publish_state = lambda obs, **kwargs: captured.append(obs) or 123
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        self.assertEqual(adapter.publish_state(0.5, request_command=True), 123)
        obs = captured[0]
        np.testing.assert_allclose(obs["floating_base_pose"][3:], [2**-0.5, 0, 0, 2**-0.5])
        np.testing.assert_allclose(obs["secondary_imu_quat"], [2**-0.5, 0, 0, 2**-0.5])
        np.testing.assert_allclose(obs["base_ang_vel_body"], [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(obs["torso_ang_vel_body"], [0, -1, 0], atol=1e-12)
        np.testing.assert_allclose(obs["floating_base_vel_world"], [0, 2, 0, 1, 0, 0])
        np.testing.assert_allclose(obs["floating_base_acc_body"], [0, 0, 9.81])
        self.assertEqual(obs["body_q"][0], env.scene["robot"].data.joint_pos.torch[0, -1])

    def test_effort_output_order_limit_and_fixed_record_fields(self):
        env = fake_env()
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        motors = [SimpleNamespace(q=2, dq=0, kp=20, kd=2, tau=0, mode=1) for _ in range(29)]
        bridge._on_command("body", SimpleNamespace(mode_pr=0, motor_cmd=motors))
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            record = adapter.apply_command()
        self.assertEqual(env.scene["robot"].last_effort.shape, (1, 43))
        np.testing.assert_allclose(env.scene["robot"].last_effort[0, adapter.indices["body"]], 5)
        self.assertTrue(record["body"]["received_available"])
        self.assertFalse(record["left_hand"]["received_available"])
        self.assertEqual(record["body"]["received_q"].shape, (29,))
        np.testing.assert_array_equal(record["body"]["kp"], np.full(29, 20))
        np.testing.assert_array_equal(record["body"]["kd"], np.full(29, 2))
        self.assertTrue(np.all(record["body"]["requested_torque"] > record["body"]["clipped_torque"]))

    def test_repeated_state_publish_timings_subtract_only_each_calls_reads(self):
        adapter = envmod.IsaacAdapter(fake_env(), bridge=dds.DDSBridge(connect=False))
        adapter.bridge.publish_state = lambda obs, **kwargs: None
        adapter.perf = {"p_reads_total": 7.0, "p_math": 5.0}
        clock = iter(np.arange(1000) * 0.001)
        math_increments = []
        with patch.object(envmod.time, "monotonic", side_effect=lambda: next(clock)):
            for sim_time in (0.005, 0.010, 0.015, 0.020):
                previous = adapter.perf["p_math"]
                adapter.publish_state(sim_time)
                math_increments.append(adapter.perf["p_math"] - previous)
        self.assertGreater(math_increments[0], 0.0)
        np.testing.assert_allclose(math_increments, np.full(4, math_increments[0]), atol=1e-10)

    def test_missing_torso_or_unknown_joint_fails_before_dds(self):
        env = fake_env()
        env.scene["robot"].body_names[1] = "missing_torso"
        with self.assertRaisesRegex(ValueError, "torso_link"):
            envmod.IsaacAdapter(env, bridge=dds.DDSBridge(connect=False))

    def test_production_requires_movable_dex3_before_connecting_dds(self):
        env = fake_env()
        env.cfg.sonic_require_dex3 = True
        env.scene["robot"].joint_names = list(reversed(dds.BODY_JOINT_NAMES))
        with patch.object(envmod, "DDSBridge") as bridge_factory:
            with self.assertRaisesRegex(RuntimeError, "43 movable joints"):
                envmod.IsaacAdapter(env)
        bridge_factory.assert_not_called()

    def test_implicit_drive_retains_dds_gains_velocity_and_latest_policy_target(self):
        env = fake_env()
        robot = env.scene["robot"]
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        motors = [SimpleNamespace(q=0.5, dq=0.2, kp=1, kd=1, tau=0.1, mode=1) for _ in range(29)]
        bridge._on_command("body", SimpleNamespace(mode_pr=0, motor_cmd=motors))
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            adapter.apply_implicit_command()
            robot.data.joint_pos.torch[:] = 0.3
            adapter.apply_implicit_command()
        indices = adapter.indices["body"]
        np.testing.assert_allclose(robot.last_q[0, indices], 0.5)
        np.testing.assert_allclose(robot.last_dq[0, indices], 0.2)
        np.testing.assert_array_equal(robot.last_kp[0, indices], np.ones(29))
        np.testing.assert_array_equal(robot.last_kd[0, indices], np.ones(29))
        self.assertEqual(robot.gain_write_counts, {"stiffness": 1, "damping": 1})

    def test_ga_collection_submits_body_and_hands_and_recomputes_each_substep(self):
        env = fake_env()
        robot = env.scene["robot"]
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        receive_motors(bridge, "body", q=0.4, dq=0.3, kp=2.0, kd=0.7, tau=0.2)
        receive_motors(bridge, "left_hand", q=0.7, dq=-0.2, kp=3.0, kd=0.4, tau=0.1, disabled=(2,))
        receive_motors(bridge, "right_hand", q=0.9, dq=0.1, kp=0.0, kd=0.0, tau=0.3)
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            record = adapter.apply_implicit_command()
        self.assertIsNone(robot.submitted_effort)
        env.scene.write_data_to_sim()
        np.testing.assert_allclose(robot.submitted_effort[0], record["articulation_effort_target"], atol=2e-7)
        position_target = record["articulation_position_target"]
        velocity_target = record["articulation_velocity_target"]
        feedforward_torque = record["articulation_feedforward_torque"]
        self.assertEqual(position_target.dtype, np.float32)
        self.assertEqual(velocity_target.dtype, np.float32)
        self.assertEqual(feedforward_torque.dtype, np.float32)
        np.testing.assert_array_equal(position_target, robot.last_q[0])
        np.testing.assert_array_equal(velocity_target, robot.last_dq[0])
        np.testing.assert_array_equal(feedforward_torque, robot.last_effort[0])
        left = adapter.indices["left_hand"]
        right = adapter.indices["right_hand"]
        np.testing.assert_allclose(robot.last_q[0, left[[0, 1, 3, 4, 5, 6]]], 0.7)
        self.assertEqual(position_target[left[2]], np.float32(robot.data.joint_pos.torch[0, left[2]]))
        self.assertEqual(velocity_target[left[2]], 0.0)
        self.assertEqual(feedforward_torque[left[2]], 0.0)
        self.assertEqual(robot.last_kp[0, left[2]], 0.0)
        self.assertEqual(robot.last_kd[0, left[2]], 0.0)
        self.assertEqual(robot.submitted_effort[0, left[2]], 0.0)
        np.testing.assert_allclose(robot.last_kp[0, right], 0.0)
        np.testing.assert_allclose(robot.submitted_effort[0, right], 0.3)
        first = robot.submitted_effort.copy()
        robot.data.joint_pos.torch[:] += 0.1
        robot.data.joint_vel.torch[:] = -0.2
        env.scene.write_data_to_sim()
        body = adapter.indices["body"]
        np.testing.assert_allclose(robot.submitted_effort[0, body] - first[0, body], -2.0 * 0.1 + 0.7 * 0.2, atol=2e-7)
        self.assertEqual(robot.gain_write_counts, {"stiffness": 1, "damping": 1})

    def test_gain_writes_follow_dds_changes_masks_hold_and_reset(self):
        env = fake_env()
        robot = env.scene["robot"]
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        body = adapter.indices["body"]
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            receive_motors(bridge, "body", kp=3.0, kd=0.4)
            adapter.apply_implicit_command()
            adapter.apply_implicit_command()
            self.assertEqual(robot.gain_write_counts, {"stiffness": 1, "damping": 1})
            receive_motors(bridge, "body", kp=4.0, kd=0.4)
            adapter.apply_implicit_command()
            self.assertEqual(robot.gain_write_counts, {"stiffness": 2, "damping": 1})
            receive_motors(bridge, "body", kp=4.0, kd=0.4, disabled=(0,))
            adapter.apply_implicit_command()
            self.assertEqual(robot.gain_write_counts, {"stiffness": 3, "damping": 2})
            self.assertEqual(robot.last_kp[0, body[0]], 0.0)
            held = adapter.apply_implicit_command(force_hold=True)
            np.testing.assert_array_equal(held["articulation_position_target"], robot.last_q[0])
            np.testing.assert_array_equal(held["articulation_position_target"],
                                          robot.data.joint_pos.torch[0].astype(np.float32))
            np.testing.assert_array_equal(held["articulation_velocity_target"], np.zeros(43, dtype=np.float32))
            np.testing.assert_array_equal(held["articulation_feedforward_torque"], np.zeros(43, dtype=np.float32))
            np.testing.assert_allclose(robot.last_kp[0, body], adapter.hold_gains["body"][0], rtol=1e-7)
            np.testing.assert_array_equal(held["body"]["received_kp"], np.full(29, 4.0))
            self.assertTrue(held["body"]["watchdog_hold"])
            counts = dict(robot.gain_write_counts)
            adapter.reset()
            adapter.apply_implicit_command(force_hold=True)
            self.assertEqual(robot.gain_write_counts, {name: count + 1 for name, count in counts.items()})

    def test_explicit_effort_clears_implicit_pd_and_can_switch_back(self):
        env = fake_env()
        robot = env.scene["robot"]
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        receive_motors(bridge, "body", q=0.6, dq=0.1, kp=2.0, kd=0.5, tau=0.05)
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            adapter.apply_implicit_command()
            explicit = adapter.apply_command()
            env.scene.write_data_to_sim()
            np.testing.assert_allclose(robot.submitted_effort[0], explicit["articulation_effort_target"], atol=2e-7)
            np.testing.assert_array_equal(robot.last_kp, np.zeros((1, 43)))
            np.testing.assert_array_equal(robot.last_kd, np.zeros((1, 43)))
            adapter.apply_implicit_command()
            np.testing.assert_allclose(robot.last_kp[0, adapter.indices["body"]], 2.0)

    def test_invalid_dds_gains_never_reach_native_drives(self):
        env = fake_env()
        bridge = dds.DDSBridge(connect=False)
        adapter = envmod.IsaacAdapter(env, bridge=bridge)
        receive_motors(bridge, "body", kp=float("nan"))
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            record = adapter.apply_implicit_command()
        self.assertTrue(record["body"]["watchdog_hold"])
        self.assertFalse(record["body"]["received_available"])
        np.testing.assert_allclose(env.scene["robot"].last_kp[0, adapter.indices["body"]], adapter.hold_gains["body"][0], rtol=1e-7)

    def test_io_trace_records_exact_setter_values_and_joint_mapping(self):
        env = fake_env()
        adapter = envmod.IsaacAdapter(env, bridge=dds.DDSBridge(connect=False))
        adapter.trace_io = True
        with patch.dict("sys.modules", {"torch": fake_torch()}):
            record = adapter.apply_command(force_hold=True)
        diagnostic = record["io_diagnostic"]
        np.testing.assert_array_equal(diagnostic["setter_effort_float32"], env.scene["robot"].last_effort[0])
        self.assertEqual(diagnostic["setter_effort_float32"].dtype, np.float32)
        np.testing.assert_array_equal(diagnostic["mapping"]["body"]["articulation_indices"], adapter.indices["body"])
        np.testing.assert_array_equal(diagnostic["mapping"]["body"]["measured_q_before"], env.scene["robot"].data.joint_pos.torch[0, adapter.indices["body"]])


class InstalledSDKContractTests(unittest.TestCase):
    def test_installed_ga_public_setters_accept_value_and_select_collection_buffer(self):
        # Run this check inside the teleop container. Loading only these methods
        # from the actual SDK AST avoids importing Kit or opening a simulator.
        path = Path("/opt/IsaacLab/source/isaaclab/isaaclab/actuators/actuator_collection.py")
        if not path.is_file():
            self.skipTest("Installed GA SDK source is available in the teleop container")
        tree = ast.parse(path.read_text())
        sdk_class = next(node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "ActuatorTargetCommand")
        names = {"__init__", "set_position_index", "set_velocity_index", "set_effort_index"}
        sdk_class.body = [node for node in sdk_class.body if isinstance(node, ast.FunctionDef) and node.name in names]
        module = ast.Module(body=[ast.ImportFrom(module="__future__", names=[ast.alias(name="annotations")], level=0), sdk_class], type_ignores=[])
        namespace = {}
        exec(compile(ast.fix_missing_locations(module), str(path), "exec"), namespace)
        buffers = {field: object() for field in ("position", "velocity", "effort")}
        collection = SimpleNamespace(**{
            {"position": "_joint_pos_target", "velocity": "_joint_vel_target", "effort": "_joint_effort_target"}[field]: buffer
            for field, buffer in buffers.items()
        })
        targets = namespace["ActuatorTargetCommand"](collection)
        calls = []
        targets._set_index = lambda *args: calls.append(args)
        for field, buffer in buffers.items():
            value = np.zeros((1, 43), dtype=np.float32)
            setter = getattr(targets, f"set_{field}_index")
            setter(value=value, full_data=True)
            got_field, got_buffer, got_value, env_ids, joint_ids, full_data = calls[-1]
            self.assertEqual(got_field, field)
            self.assertIs(got_buffer, buffer)
            self.assertIs(got_value, value)
            self.assertIsNone(env_ids)
            self.assertIsNone(joint_ids)
            self.assertTrue(full_data)
            with self.assertRaises(TypeError):
                setter(target=value)


if __name__ == "__main__":
    unittest.main()
