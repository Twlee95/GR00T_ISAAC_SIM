"""Verify recording indexes against native MuJoCo without launching Kit."""

from types import SimpleNamespace
import unittest

import mujoco
import numpy as np

from gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.recorded_robot_state import CpuRecordedRobotState


_KNEE = "/World/envs/env_0/Robot/Physics/right_knee_joint"
_THUMB = "/World/envs/env_0/Robot/Physics/left_hand_thumb_0_joint"


class RobotData:
    def __init__(self):
        self.body_link_pose_w = np.array([[
            [10, 20, 30, 0.5, 0.5, 0.5, -0.5],
            [1, 2, 3, 0.6, 0, 0, 0.8],
            [40, 50, 60, 0, -0.6, 0, 0.8],
        ]])
        self.root_link_vel_w = np.array([[1, 2, 3, 4, 5, 6]], dtype=float)

    @property
    def root_link_pose_w(self):
        """The pose quaternion is (x, y, z, w)."""
        return self.body_link_pose_w[:, 1]


class RecordedRobotStateTests(unittest.TestCase):
    def setUp(self):
        model = mujoco.MjModel.from_xml_string(f"""
          <mujoco>
            <option gravity="0 0 0"/>
            <worldbody>
              <body pos="1 0 0">
                <freejoint name="object_free"/>
                <geom size="0.1"/>
              </body>
              <body pos="2 0 0">
                <joint name="{_KNEE.replace('/', '_')}"/>
                <geom size="0.1"/>
              </body>
              <body pos="3 0 0">
                <joint name="{_THUMB.replace('/', '_')}"/>
                <geom size="0.1"/>
              </body>
            </worldbody>
            <actuator>
              <motor joint="{_KNEE.replace('/', '_')}" gear="2"/>
              <motor joint="{_THUMB.replace('/', '_')}"/>
            </actuator>
          </mujoco>
        """)
        self.mj_data = mujoco.MjData(model)
        self.mj_data.ctrl[:] = [3, -2]
        self.mj_data.qfrc_applied[:] = [11, 12, 13, 14, 15, 16, 0.25, -0.5]
        mujoco.mj_step(model, self.mj_data)

        self.robot = SimpleNamespace(
            body_names=("right_wrist_yaw_link", "pelvis", "left_wrist_yaw_link"),
            joint_names=("left_hand_thumb_0_joint", "right_knee_joint"),
            data=RobotData(),
            cfg=SimpleNamespace(prim_path="{ENV_REGEX_NS}/Robot"),
        )
        self.solver = SimpleNamespace(
            model=SimpleNamespace(device="cpu", world_count=1, joint_label=[
                "/World/envs/env_0/Object2/Physics/left_hand_thumb_0_joint", _KNEE, _THUMB,
            ]),
            use_mujoco_cpu=True,
            mj_model=model,
            mj_data=self.mj_data,
        )

    def test_post_step_pose_and_native_torque_in_public_order(self):
        env = SimpleNamespace(scene={"robot": self.robot}, sim=SimpleNamespace(
            physics_manager=SimpleNamespace(_solver=self.solver),
        ))
        sampler = CpuRecordedRobotState.from_environment(env)
        state = sampler.sample()
        np.testing.assert_array_equal(state["base_pos_w"], [1, 2, 3])
        np.testing.assert_array_equal(state["base_quat_wxyz"], [0.8, 0.6, 0, 0])
        np.testing.assert_array_equal(state["base_lin_vel_w"], [1, 2, 3])
        np.testing.assert_array_equal(state["base_ang_vel_w"], [4, 5, 6])
        np.testing.assert_array_equal(state["left_hand_pos_w"], [40, 50, 60])
        np.testing.assert_array_equal(state["left_hand_quat_wxyz"], [0.8, 0, -0.6, 0])
        np.testing.assert_array_equal(state["right_hand_pos_w"], [10, 20, 30])
        np.testing.assert_array_equal(state["right_hand_quat_wxyz"], [-0.5, 0.5, 0.5, 0.5])
        np.testing.assert_array_equal(state["joint_torque"], [-2, 6])
        np.testing.assert_array_equal(state["joint_direct_torque"], [-0.5, 0.25])
        self.assertEqual(sampler.metadata["left_hand_link"], "left_wrist_yaw_link")
        self.assertEqual(sampler.metadata["right_hand_link"], "right_wrist_yaw_link")

        self.mj_data.qfrc_actuator[:] = 0
        self.mj_data.qfrc_applied[:] = 0
        self.robot.data.body_link_pose_w[:] = 0
        np.testing.assert_array_equal(state["joint_torque"], [-2, 6])
        np.testing.assert_array_equal(state["joint_direct_torque"], [-0.5, 0.25])
        np.testing.assert_array_equal(state["base_pos_w"], [1, 2, 3])

    def test_missing_native_joint_fails_with_its_name(self):
        self.robot.joint_names = ("missing_joint",)
        with self.assertRaisesRegex(RuntimeError, "missing_joint"):
            CpuRecordedRobotState(self.robot, self.solver)

    def test_gpu_solver_cannot_sample_cpu_actuation(self):
        self.solver.use_mujoco_cpu = False
        with self.assertRaisesRegex(ValueError, "single native MuJoCo world"):
            CpuRecordedRobotState(self.robot, self.solver)


if __name__ == "__main__":
    unittest.main()
