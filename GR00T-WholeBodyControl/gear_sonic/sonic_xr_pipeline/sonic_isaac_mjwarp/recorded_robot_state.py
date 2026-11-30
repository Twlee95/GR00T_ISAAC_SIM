"""Sample the G1 recording observations from the CPU MuJoCo workcell."""

import numpy as np

from ..sonic_isaac.environment import detect_quaternion_order, pose_to_wxyz, to_numpy


BASE_LINK = "pelvis"
HAND_LINKS = ("left_wrist_yaw_link", "right_wrist_yaw_link")


class CpuRecordedRobotState:
    """Cache articulation-to-MuJoCo indexing and read state after a physics frame."""

    @classmethod
    def from_environment(cls, env):
        manager = env.sim.physics_manager
        if isinstance(manager, str):
            from isaaclab.utils.string import string_to_callable

            manager = string_to_callable(str(manager))
        return cls(env.scene["robot"], manager._solver)

    def __init__(self, robot, solver):
        import mujoco

        if not solver.use_mujoco_cpu or str(solver.model.device) != "cpu" or solver.model.world_count != 1:
            raise ValueError("CPU robot state recording requires a single native MuJoCo world")

        self._robot = robot
        self._solver = solver
        self._quaternion_order = detect_quaternion_order(robot.data)
        body_names = tuple(robot.body_names)
        self._body_indices = [body_names.index(link) for link in (BASE_LINK, *HAND_LINKS)]

        # Newton preserves the USD path in each joint label and compiles it
        # with underscores as the native joint name. The articulation's
        # public joint order need not match either of those source orders.
        robot_root = robot.cfg.prim_path.rstrip("/").rsplit("/", 1)[-1]
        robot_path_component = f"/{robot_root}/"
        native_joint_names = {}
        for label in solver.model.joint_label:
            if robot_path_component in label:
                joint_name = label.rsplit("/", 1)[-1]
                if joint_name in native_joint_names:
                    raise RuntimeError(f"Duplicate Newton robot joint label for {joint_name}")
                native_joint_names[joint_name] = label.replace("/", "_")

        model = solver.mj_model
        dof_indices = []
        for joint_name in robot.joint_names:
            native_name = native_joint_names.get(joint_name)
            joint_id = -1 if native_name is None else mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, native_name)
            if joint_id < 0 or model.jnt_type[joint_id] != mujoco.mjtJoint.mjJNT_HINGE:
                raise RuntimeError(f"No native MuJoCo hinge matches articulation joint {joint_name}")
            dof_indices.append(int(model.jnt_dofadr[joint_id]))
        self._dof_indices = np.asarray(dof_indices, dtype=np.intp)
        self.metadata = {
            "base_link": BASE_LINK,
            "left_hand_link": HAND_LINKS[0],
            "right_hand_link": HAND_LINKS[1],
            "reference_frame": "simulation_world",
            "quaternion_order": "wxyz",
            "position_units": "m",
            "linear_velocity_units": "m/s",
            "angular_velocity_units": "rad/s",
            "joint_torque_units": "N*m",
            "joint_torque_source": (
                "MuJoCo mjData.qfrc_actuator from the last physics substep, in articulation joint order"
            ),
            "joint_direct_torque_source": (
                "MuJoCo mjData.qfrc_applied from the last physics substep, in articulation joint order"
            ),
        }

    def sample(self):
        # Newton recomputes link poses from the integrated native state.
        # MuJoCo's kinematic caches are evaluated before integration.
        data = self._robot.data
        poses = pose_to_wxyz(to_numpy(data.body_link_pose_w)[0, self._body_indices], self._quaternion_order)
        base, left, right = poses
        velocity = to_numpy(data.root_link_vel_w)[0]
        native_data = self._solver.mj_data
        return {
            "base_pos_w": base[:3],
            "base_quat_wxyz": base[3:],
            "base_lin_vel_w": velocity[:3],
            "base_ang_vel_w": velocity[3:],
            "left_hand_pos_w": left[:3],
            "left_hand_quat_wxyz": left[3:],
            "right_hand_pos_w": right[:3],
            "right_hand_quat_wxyz": right[3:],
            "joint_torque": native_data.qfrc_actuator[self._dof_indices],
            "joint_direct_torque": native_data.qfrc_applied[self._dof_indices],
        }
