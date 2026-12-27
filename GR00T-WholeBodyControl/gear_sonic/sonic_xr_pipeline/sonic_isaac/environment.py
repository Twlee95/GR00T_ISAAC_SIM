"""Existing Isaac Demo scene with direct SONIC DDS motor control.

Importing this module is simulator-independent. ``build_environment`` must be
called only after Isaac Lab AppLauncher has started the simulation application.
The runner owns physics stepping and calls apply_command before each step.
"""

from __future__ import annotations

import math
import re
import time

import numpy as np

from .dds_bridge import (
    BODY_JOINT_NAMES, LEFT_HAND_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES,
    DDSBridge, compute_pd_torque, map_joint_names,
)
from .actuation_settings import GAIN_SCALE, HAND_GAINS, JOINT_GAINS, JOINT_EFFORT_LIMITS


# Official g1_model_12_dex body effort limits in DDS order.
SONIC_BODY_EFFORT_LIMITS = np.asarray([JOINT_EFFORT_LIMITS[name] for name in BODY_JOINT_NAMES])

# The Demo workcell is laid out along world +Y: the table and Part3 are in
# front of the original G1 pose, whose native Isaac quaternion is xyzw.
# SONIC's training robot normally starts along +X, so copying that init state
# verbatim turns the robot 90 degrees away from this workcell.


## 로봇의 초기 회전을 나타내는 Quaternion
DEMO_FORWARD_ROT_XYZW = (0.0, 0.0, 2**-0.5, 2**-0.5)


def validate_sonic_body_effort_limits(joint_names, effort_limits):
    """Fail before control if the simulator differs from the Isaac effort limits."""
    indices = map_joint_names(tuple(joint_names), BODY_JOINT_NAMES)
    actual = np.asarray(effort_limits, dtype=np.float64)[indices]
    if actual.shape != SONIC_BODY_EFFORT_LIMITS.shape or not np.allclose(
        actual, SONIC_BODY_EFFORT_LIMITS, rtol=0.0, atol=1e-6
    ):
        mismatches = [
            f"{name}: simulator={got:g}, sonic={want:g}"
            for name, got, want in zip(BODY_JOINT_NAMES, actual, SONIC_BODY_EFFORT_LIMITS)
            if not np.isclose(got, want, rtol=0.0, atol=1e-6)
        ]
        raise RuntimeError("SONIC actuator limit mismatch: " + "; ".join(mismatches))
    return indices


def to_numpy(value):
    """Copy a legacy torch tensor or current Isaac Lab ProxyArray to host."""
    if hasattr(value, "torch"):
        value = value.torch
        if callable(value):
            value = value()
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value).copy()


def _first(data, *names):
    for name in names:
        try:
            value = getattr(data, name)
        except (AttributeError, NotImplementedError):
            continue
        if value is not None:
            return to_numpy(value)[0]
    raise RuntimeError(f"Isaac data field unavailable: {' / '.join(names)}")


def quaternion_order_from_doc(doc):
    """Read an explicit SDK convention; never guess from quaternion values."""
    compact = re.sub(r"\s+", "", doc or "").lower()
    orders = [order for order, spelled in (("xyzw", "x,y,z,w"), ("wxyz", "w,x,y,z"))
              if f"({spelled})" in compact or f"({order})" in compact]
    if len(orders) != 1:
        raise RuntimeError("Cannot determine Isaac quaternion order from the installed pose API documentation")
    return orders[0]


def detect_quaternion_order(data):
    """Resolve the actual pose property contract, including abstract base docs."""
    for cls in type(data).__mro__:
        for field in ("root_link_pose_w", "root_pose_w"):
            member = cls.__dict__.get(field)
            if member is not None:
                try:
                    return quaternion_order_from_doc(getattr(member, "__doc__", ""))
                except RuntimeError:
                    pass
    raise RuntimeError("Installed Isaac pose API has no explicit quaternion order; pass a verified quaternion_order")


def pose_to_wxyz(pose, order):
    """Copy native xyz+quaternion poses into canonical xyz+wxyz at the boundary."""
    pose = np.asarray(pose).copy()
    if pose.shape[-1] != 7 or not np.isfinite(pose).all():
        raise ValueError("Expected finite (...,7) Isaac poses")
    if order == "xyzw":
        pose[..., 3:] = pose[..., [6, 3, 4, 5]]
    elif order != "wxyz":
        raise ValueError("quaternion_order must be 'auto', 'xyzw', or 'wxyz'")
    return pose


def quat_inverse_apply_wxyz(quat, vector):
    """Rotate world vector into the frame with world orientation quat (wxyz)."""
    quat = np.asarray(quat, dtype=np.float64)
    vector = np.asarray(vector, dtype=np.float64)
    if quat.shape[-1] != 4 or vector.shape[-1] != 3:
        raise ValueError("Expected quaternion (...,4) and vector (...,3)")
    if quat.ndim == 1 and vector.ndim == 1:
        # Same formula written out: numpy.cross is slow for one 3-vector (called 12x per frame).
        w, x, y, z = quat.tolist()
        a, b, c = vector.tolist()
        length = math.sqrt(w * w + x * x + y * y + z * z)
        if not math.isfinite(length) or length < 1e-8:
            raise ValueError("Invalid quaternion")
        w, x, y, z = w / length, -x / length, -y / length, -z / length
        tx, ty, tz = 2 * (y * c - z * b), 2 * (z * a - x * c), 2 * (x * b - y * a)
        return np.array([a + w * tx + y * tz - z * ty,
                         b + w * ty + z * tx - x * tz,
                         c + w * tz + x * ty - y * tx])
    norm = np.linalg.norm(quat, axis=-1, keepdims=True)
    if not np.isfinite(quat).all() or np.any(norm < 1e-8):
        raise ValueError("Invalid quaternion")
    quat = quat / norm
    imag = -quat[..., 1:]
    cross = 2 * np.cross(imag, vector)
    return vector + quat[..., :1] * cross + np.cross(imag, cross)


def heading_and_movement(root_quat_wxyz, linear_velocity_w):
    q = np.asarray(root_quat_wxyz, dtype=np.float64)
    if q.shape != (4,) or not np.isfinite(q).all() or np.linalg.norm(q) < 1e-8:
        raise ValueError("Expected finite nonzero wxyz root quaternion")
    w, x, y, z = q / np.linalg.norm(q)
    heading = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    velocity = np.asarray(linear_velocity_w, dtype=np.float64)
    speed = float(np.linalg.norm(velocity[:2]))
    direction = np.zeros(3, dtype=np.float64)
    if speed > 1e-6:
        direction[:2] = velocity[:2] / speed
    return heading, direction, speed


def build_environment(args):
    """Instantiate the SONIC-specific specialization of the Demo scene."""
    from gear_sonic.isaac_utils.asset_behaviors import enable_asset_behavior_extensions
    enable_asset_behavior_extensions()
    from isaaclab.envs import ManagerBasedRLEnv
    from gear_sonic.sonic_xr_pipeline.official_task.sonic_demo_g1_env_cfg import SonicDemoG1EnvCfg

    physics_hz = float(getattr(args, "physics_hz", 200))
    record_hz = float(getattr(args, "record_hz", 50))
    if not np.isfinite([physics_hz, record_hz]).all() or min(physics_hz, record_hz) <= 0:
        raise ValueError("physics_hz and record_hz must be positive and finite")
    ratio = physics_hz / record_hz
    if not np.isclose(ratio, round(ratio)) or ratio < 1:
        raise ValueError("physics_hz must be an integer multiple of record_hz")

    cfg = SonicDemoG1EnvCfg()
    cfg.seed = int(getattr(args, "seed", 0))
    cfg.sim.device = str(getattr(args, "device", "cuda:0"))
    cfg.isaac_teleop.sim_device = cfg.sim.device
    cfg.sim.dt = 1.0 / physics_hz
    cfg.decimation = int(round(ratio))
    cfg.sim.render_interval = cfg.decimation
    strip = {part.strip() for part in str(getattr(args, "strip_scene", "") or "").split(",") if part.strip()}
    unknown = strip - {"objects", "kitchen"}
    if unknown:
        raise ValueError(f"--strip-scene accepts objects,kitchen; got {sorted(unknown)}")
    if "objects" in strip:
        # Diagnostic: remove the three rigid objects (rock, Part3, lid).
        cfg.scene.object = None
        cfg.scene.object2 = None
        cfg.scene.object3 = None
    if "kitchen" in strip:
        # Diagnostic: remove the Kitchen USD (visual + colliders); the flat trimesh floor stays.
        cfg.scene.kitchen = None
    if strip:
        print(f"[SONIC-ISAAC] DIAGNOSTIC scene strip: {sorted(strip)}", flush=True)
    if getattr(args, "record", False):
        # Only the robot-view camera is needed for the dataset; the front/side
        # demo cameras are not created, so they are not rendered either.
        from gear_sonic.sonic_xr_pipeline.robot_dataset_capture import install_robot_dataset_camera
        install_robot_dataset_camera(cfg)
        side_size = getattr(args, "side_cam", None)
        if side_size:
            # Opt-in third-person side view (existing Demo pose); the front camera stays off.
            from gear_sonic.sonic_xr_pipeline.demo_cameras import install_demo_cameras
            install_demo_cameras(cfg)
            cfg.scene.demo_cam_front = None
            cfg.scene.demo_cam_side.width, cfg.scene.demo_cam_side.height = side_size
            print(f"[SONIC-VIDEO] side camera enabled: {side_size[0]}x{side_size[1]}", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    robot = env.scene["robot"]
    limits = _first(robot.data, "joint_effort_limits", "joint_effort_limits_sim")
    validate_sonic_body_effort_limits(robot.joint_names, limits)
    print(
        "[SONIC-ISAAC] Official g1_model_12_dex effort limits; DDS targets and gains retained; "
        "SONIC baseline gains used only for watchdog holds",
        flush=True,
    )
    return env, cfg


def _body_hold_gains():
    """Official SONIC hardware-order gains for a measured-pose watchdog hold."""
    armatures = {"large": 0.025101925, "medium": 0.010177520, "small": 0.003609725, "wrist": 0.00425}
    kinds = ("large", "large", "medium", "large", "small", "small") * 2
    kinds += ("medium", "small", "small")
    kinds += ("small", "small", "small", "small", "small", "wrist", "wrist") * 2
    arm = np.asarray([armatures[name] for name in kinds])
    frequency = 10 * 2 * math.pi
    kp, kd = arm * frequency**2, 4 * arm * frequency
    kp[[4, 5, 10, 11, 13, 14]] *= 2
    kd[[4, 5, 10, 11, 13, 14]] *= 2
    return kp, kd


class IsaacAdapter:
    """Map the Demo G1 articulation to official SONIC hardware command order."""

    def __init__(self, env, command_timeout=0.25, *, bridge=None, contact_threshold_n=1.0, quaternion_order="auto",
                 require_contact_sensors=True):
        if int(env.num_envs) != 1:
            raise ValueError("SONIC interactive recording supports one Isaac environment")
        self.env = env
        self.robot = env.scene["robot"]
        if quaternion_order not in ("auto", "xyzw", "wxyz"):
            raise ValueError("quaternion_order must be 'auto', 'xyzw', or 'wxyz'")
        self.quaternion_order = detect_quaternion_order(self.robot.data) if quaternion_order == "auto" else quaternion_order
        self.joint_names = tuple(self.robot.joint_names)
        self.body_names = tuple(self.robot.body_names)
        self.indices = {"body": map_joint_names(self.joint_names, BODY_JOINT_NAMES)}
        # Production teleop uses the enabled Dex3 model (29 body + 14 fingers).
        # Body-only diagnostic environments can omit both hands deliberately.
        hand_names = set(LEFT_HAND_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES)
        present = hand_names & set(self.joint_names)
        if present and present != hand_names:
            raise RuntimeError("G1 articulation has a partial Dex3 joint set")
        if not present and getattr(env.cfg, "sonic_require_dex3", False):
            raise RuntimeError("SONIC teleop requires 43 movable joints (29 body + 14 Dex3); imported hands are fixed or absent")
        if present:
            self.indices["left_hand"] = map_joint_names(self.joint_names, LEFT_HAND_JOINT_NAMES)
            self.indices["right_hand"] = map_joint_names(self.joint_names, RIGHT_HAND_JOINT_NAMES)
        if set(np.concatenate(list(self.indices.values()))) != set(range(len(self.joint_names))):
            raise RuntimeError("G1 articulation has joints outside the 29-body (+ optional 14-Dex3) command map")
        print(
            "[SONIC-ISAAC] Mapped movable joints: "
            + ", ".join(f"{group}={len(indices)}" for group, indices in self.indices.items()),
            flush=True,
        )
        self.pelvis_index, self.torso_index, *_ = map_joint_names(
            self.body_names, ("pelvis", "torso_link", "left_ankle_roll_link", "right_ankle_roll_link")
        )
        self.effort_limits = _first(self.robot.data, "joint_effort_limits", "joint_effort_limits_sim")
        if self.effort_limits.shape != (len(self.joint_names),) or not np.isfinite(self.effort_limits).all() or np.any(self.effort_limits <= 0):
            raise RuntimeError("Simulator must expose positive finite effort limits for every G1 joint")
        self.contact_threshold_n = float(contact_threshold_n)
        if not np.isfinite(self.contact_threshold_n) or self.contact_threshold_n < 0:
            raise ValueError("contact_threshold_n must be finite and nonnegative")
        self.sensor_names = tuple(name for name in env.scene.sensors if name.startswith("contact_"))
        for name in ("contact_left_foot", "contact_right_foot", "contact_left_hand", "contact_right_hand"):
            if require_contact_sensors and name not in self.sensor_names:
                raise RuntimeError(f"Required contact sensor is missing: {name}")
        self.object_names = tuple(env.scene.rigid_objects.keys())
        self.object_quaternion_orders = {
            name: detect_quaternion_order(env.scene.rigid_objects[name].data) if quaternion_order == "auto" else quaternion_order
            for name in self.object_names
        }
        self.hold_gains = {
            "body": tuple(gain.copy() for gain in JOINT_GAINS),
            "left_hand": tuple(np.full(7, value) for value in HAND_GAINS),
            "right_hand": tuple(np.full(7, value) for value in HAND_GAINS),
        }
        self.bridge = bridge if bridge is not None else DDSBridge(timeout_s=command_timeout)
        # Native gain writes synchronize with the physics backend. Keep them out
        # of unchanged frames, but force a write after every environment reset.
        self._applied_drive_gains = {"stiffness": None, "damping": None}
        # Diagnostic only: a dict here collects per-field publish timings (SONIC_PERF_DETAIL=1).
        self.perf = None

    def metadata(self):
        def asset_path(asset):
            spawn = getattr(getattr(asset, "cfg", None), "spawn", None)
            return str(getattr(spawn, "asset_path", "") or getattr(spawn, "usd_path", ""))

        return {
            "joint_names": list(self.joint_names), "body_names": list(self.body_names),
            "body_hardware_joint_names": list(BODY_JOINT_NAMES),
            "left_hand_hardware_joint_names": list(LEFT_HAND_JOINT_NAMES),
            "right_hand_hardware_joint_names": list(RIGHT_HAND_JOINT_NAMES),
            "hardware_to_articulation_indices": {key: value.tolist() for key, value in self.indices.items()},
            "effort_limits_nm": self.effort_limits.tolist(),
            "sensor_body_names": {name: list(self.env.scene.sensors[name].body_names or []) for name in self.sensor_names},
            "contact_threshold_n": self.contact_threshold_n,
            "object_names": list(self.object_names),
            "seed": getattr(self.env.cfg, "seed", None),
            "body_drive_gains": {
                "source": "received DDS gains; SONIC baseline only for watchdog holds",
                "gain_scale": GAIN_SCALE,
                "dds_gain_override": False,
                "kp_kd_fields": "watchdog hold baseline in hardware joint order",
                "joint_names": list(BODY_JOINT_NAMES),
                "kp": JOINT_GAINS[0].tolist(), "kd": JOINT_GAINS[1].tolist(),
            },
            "asset_paths": {
                "robot": asset_path(self.robot),
                "rigid_objects": {name: asset_path(self.env.scene.rigid_objects[name]) for name in self.object_names},
            },
            "coordinate_conventions": {
                "world": "Isaac world, Z up", "quaternion": "wxyz",
                "isaac_native_quaternion": self.quaternion_order,
                "object_native_quaternions": dict(self.object_quaternion_orders),
                "root_pose_reference": "pelvis/root link origin", "linear_velocity": "m/s",
                "angular_velocity": "rad/s", "joint_position": "rad", "joint_velocity": "rad/s",
                "joint_torque": "Nm, actuator-applied; not net joint/contact wrench",
                "contact_force": "N, sensor net contact force in Isaac world",
                "heading": "rad, world yaw of root +X axis",
                "movement_direction_w": "unit horizontal measured velocity; zero when speed < 1e-6 m/s",
                "base_imu_acceleration": "pelvis COM world acceleration minus gravity, rotated to pelvis frame",
            },
            "dds": {"interface": "lo", "domain": 0,
                    "synchronization": "official asynchronous LowState/LowCmd; each Isaac interval uses one atomically copied fresh LowCmd"},
        }

    def snapshot_state(self):
        data = self.robot.data
        root_pose = pose_to_wxyz(_first(data, "root_link_pose_w", "root_pose_w"), self.quaternion_order)
        root_vel = _first(data, "root_link_vel_w", "root_vel_w")
        heading, movement, speed = heading_and_movement(root_pose[3:], root_vel[:3])
        state = {
            "robot": {
                "joint_position": _first(data, "joint_pos"),
                "joint_velocity": _first(data, "joint_vel"),
                "joint_acceleration": _first(data, "joint_acc"),
                "joint_applied_torque": _first(data, "applied_torque"),
                "joint_computed_torque": _first(data, "computed_torque"),
                "root_position_w": root_pose[:3], "root_quaternion_wxyz": root_pose[3:],
                "root_linear_velocity_w": root_vel[:3], "root_angular_velocity_w": root_vel[3:],
                "root_linear_velocity_b": quat_inverse_apply_wxyz(root_pose[3:], root_vel[:3]),
                "root_angular_velocity_b": quat_inverse_apply_wxyz(root_pose[3:], root_vel[3:]),
                "heading": np.asarray(heading), "movement_direction_w": movement,
                "horizontal_speed": np.asarray(speed),
            },
            "objects": {}, "contacts": {},
        }
        for name in self.object_names:
            obj = self.env.scene.rigid_objects[name]
            pose = pose_to_wxyz(_first(obj.data, "root_link_pose_w", "root_pose_w"), self.object_quaternion_orders[name])
            velocity = _first(obj.data, "root_link_vel_w", "root_vel_w")
            state["objects"][name] = {
                "position_w": pose[:3], "quaternion_wxyz": pose[3:],
                "linear_velocity_w": velocity[:3], "angular_velocity_w": velocity[3:],
            }
        for name in self.sensor_names:
            sensor = self.env.scene.sensors[name]
            forces = _first(sensor.data, "net_forces_w")
            magnitude = np.linalg.norm(forces, axis=-1)
            state["contacts"][name] = {
                "net_forces_w": forces, "force_norm": magnitude,
                "in_contact": magnitude > self.contact_threshold_n,
            }
        return state

    def publish_state(self, sim_time, *, request_command=False):
        perf = self.perf
        start = time.monotonic()
        previous_reads_ms = 0.0 if perf is None else perf.get("p_reads_total", 0.0)

        def read(label, source, *names):
            # Each read is one Isaac data property access + GPU->CPU copy.
            if perf is None:
                return _first(source, *names)
            t0 = time.monotonic()
            value = _first(source, *names)
            elapsed = (time.monotonic() - t0) * 1e3
            perf["p_" + label] = perf.get("p_" + label, 0.0) + elapsed
            perf["p_reads_total"] = perf.get("p_reads_total", 0.0) + elapsed
            return value

        data = self.robot.data
        pose = pose_to_wxyz(read("root_pose", data, "root_link_pose_w", "root_pose_w"), self.quaternion_order)
        velocity = read("root_vel", data, "root_link_vel_w", "root_vel_w")
        body_pose = pose_to_wxyz(read("body_pose", data, "body_link_pose_w", "body_pose_w"), self.quaternion_order)
        body_vel = read("body_vel", data, "body_link_vel_w", "body_vel_w")
        body_acc = read("body_acc", data, "body_com_acc_w", "body_acc_w")
        torso_quat = body_pose[self.torso_index, 3:]
        gravity = np.asarray(self.env.cfg.sim.gravity, dtype=np.float64)
        positions, velocities = read("joint_pos", data, "joint_pos"), read("joint_vel", data, "joint_vel")
        obs = {
            "time": float(sim_time),
            "body_q": positions[self.indices["body"]],
            "body_dq": velocities[self.indices["body"]],
            "body_ddq": read("joint_acc", data, "joint_acc")[self.indices["body"]],
            "body_tau_est": read("applied_torque", data, "applied_torque")[self.indices["body"]],
            "floating_base_pose": pose, "floating_base_vel_world": velocity,
            "floating_base_acc_body": quat_inverse_apply_wxyz(pose[3:], body_acc[self.pelvis_index, :3] - gravity),
            "base_ang_vel_body": quat_inverse_apply_wxyz(pose[3:], velocity[3:]),
            "secondary_imu_quat": torso_quat,
            "torso_ang_vel_body": quat_inverse_apply_wxyz(torso_quat, body_vel[self.torso_index, 3:]),
        }
        for side in ("left_hand", "right_hand"):
            if side in self.indices:
                obs[side + "_q"] = positions[self.indices[side]]
                obs[side + "_dq"] = velocities[self.indices[side]]
            else:
                # Fixed fingers (training URDF): publish a neutral 7-DoF hand state.
                obs[side + "_q"] = np.zeros(7)
                obs[side + "_dq"] = np.zeros(7)
        if perf is None:
            return self.bridge.publish_state(obs, request_command=request_command)
        t0 = time.monotonic()
        result = self.bridge.publish_state(obs, request_command=request_command)
        end = time.monotonic()
        perf["p_dds"] = perf.get("p_dds", 0.0) + (end - t0) * 1e3
        current_reads_ms = perf.get("p_reads_total", 0.0) - previous_reads_ms
        perf["p_math"] = perf.get("p_math", 0.0) + ((t0 - start) * 1e3 - current_reads_ms)
        return result

    def apply_command(self, force_hold=False, *, expected_state_seq=None, command_frame=None):
        """Set full articulation effort target; runner subsequently writes/steps scene."""
        import torch

        q, dq = _first(self.robot.data, "joint_pos"), _first(self.robot.data, "joint_vel")
        requested, clipped = np.zeros(len(q)), np.zeros(len(q))
        record = {}
        for group, indices in self.indices.items():
            kp_hold, kd_hold = self.hold_gains[group]
            command = self.bridge.safe_command(
                group, q[indices], hold_kp=kp_hold, hold_kd=kd_hold, force_hold=force_hold,
                **({"expected_state_seq": expected_state_seq, "command_frame": command_frame}
                   if group == "body" and command_frame is not None else {}),
            )
            raw_torque = command["tau"] + command["kp"] * (command["q"] - q[indices]) + command["kd"] * (command["dq"] - dq[indices])
            raw_torque = np.where(command["enabled"], raw_torque, 0.0)
            effort = compute_pd_torque(
                q[indices], dq[indices], command["q"], command["dq"], command["kp"], command["kd"],
                command["tau"], self.effort_limits[indices], command["enabled"],
            )
            requested[indices], clipped[indices] = raw_torque, effort
            record[group] = {key: np.asarray(value).copy() for key, value in command.items()}
            record[group]["requested_torque"] = raw_torque
            record[group]["clipped_torque"] = effort
        effort_tensor = torch.as_tensor(clipped, dtype=torch.float32, device=self.env.device).unsqueeze(0)
        # The collection owns the command buffers consumed by GA compute/submit.
        # Disable native PD here: it was already evaluated above, and an earlier
        # implicit command must not add a second PD contribution.
        self._write_drive_gains(np.zeros(len(q)), np.zeros(len(q)))
        self.robot.actuators.target_command.set_effort_index(value=effort_tensor, full_data=True)
        record["articulation_requested_torque"] = requested
        record["articulation_effort_target"] = clipped
        if getattr(self, "trace_io", False):
            # Exact float32 tensor passed to the setter, not its float64 precursor.
            record["io_diagnostic"] = {
                "setter_effort_float32": effort_tensor.detach().cpu().numpy()[0].copy(),
                "mapping": {group: {
                    "articulation_indices": indices.copy(), "measured_q_before": q[indices].copy(),
                    "measured_dq_before": dq[indices].copy(), "effort_limits": self.effort_limits[indices].copy(),
                } for group, indices in self.indices.items()},
            }
        return record

    def _write_drive_gains(self, stiffness, damping):
        """Update the native control gains only when their float32 values change.

        The GA implicit executor reads the control object's gain buffers during
        scene.write_data_to_sim(), not actuator configuration defaults.
        """
        import torch

        for name, values in (("stiffness", stiffness), ("damping", damping)):
            values = np.asarray(values, dtype=np.float32)
            previous = self._applied_drive_gains[name]
            if previous is None or not np.array_equal(values, previous):
                tensor = torch.as_tensor(values, dtype=torch.float32, device=self.env.device).unsqueeze(0)
                setter = getattr(self.robot, f"write_joint_{name}_to_sim_index")
                setter(**{name: tensor})
                self._applied_drive_gains[name] = values.copy()

    def apply_implicit_command(self, force_hold=False, *, expected_state_seq=None, command_frame=None):
        """Write SONIC drive targets and return the submitted values in articulation order."""
        import torch

        q, dq = _first(self.robot.data, "joint_pos"), _first(self.robot.data, "joint_vel")
        target_q = q.copy()
        target_dq = np.zeros(len(q), dtype=np.float64)
        stiffness = np.zeros(len(q), dtype=np.float64)
        damping = np.zeros(len(q), dtype=np.float64)
        feedforward = np.zeros(len(q), dtype=np.float64)
        requested = np.zeros(len(q), dtype=np.float64)
        clipped = np.zeros(len(q), dtype=np.float64)
        record = {}
        for group, indices in self.indices.items():
            kp_hold, kd_hold = self.hold_gains[group]
            command = self.bridge.safe_command(
                group, q[indices], hold_kp=kp_hold, hold_kd=kd_hold, force_hold=force_hold,
                **({"expected_state_seq": expected_state_seq, "command_frame": command_frame}
                   if group == "body" and command_frame is not None else {}),
            )
            enabled = np.asarray(command["enabled"], dtype=bool)
            target_q[indices] = np.where(enabled, command["q"], q[indices])
            target_dq[indices] = np.where(enabled, command["dq"], 0.0)
            stiffness[indices] = np.where(enabled, command["kp"], 0.0)
            damping[indices] = np.where(enabled, command["kd"], 0.0)
            feedforward[indices] = np.where(enabled, command["tau"], 0.0)
            raw_torque = (
                feedforward[indices]
                + stiffness[indices] * (target_q[indices] - q[indices])
                + damping[indices] * (target_dq[indices] - dq[indices])
            )
            effort = np.clip(raw_torque, -self.effort_limits[indices], self.effort_limits[indices])
            requested[indices], clipped[indices] = raw_torque, effort
            record[group] = {key: np.asarray(value).copy() for key, value in command.items()}
            record[group]["requested_torque"] = raw_torque
            record[group]["clipped_torque"] = effort

        def tensor(value):
            return torch.as_tensor(value, dtype=torch.float32, device=self.env.device).unsqueeze(0)

        # Keep the same float32 values used by the native setters on the host
        # so recording can use them without a device readback.
        position_target = np.asarray(target_q, dtype=np.float32)
        velocity_target = np.asarray(target_dq, dtype=np.float32)
        feedforward_torque = np.asarray(feedforward, dtype=np.float32)
        q_tensor, dq_tensor = tensor(position_target), tensor(velocity_target)
        tau_tensor = tensor(feedforward_torque)
        targets = self.robot.actuators.target_command
        targets.set_position_index(value=q_tensor, full_data=True)
        targets.set_velocity_index(value=dq_tensor, full_data=True)
        targets.set_effort_index(value=tau_tensor, full_data=True)
        self._write_drive_gains(stiffness, damping)
        record["articulation_position_target"] = position_target
        record["articulation_velocity_target"] = velocity_target
        record["articulation_feedforward_torque"] = feedforward_torque
        # These estimates combine feedforward and the PD terms at the current pose.
        record["articulation_requested_torque"] = requested
        record["articulation_effort_target"] = clipped
        if getattr(self, "trace_io", False):
            record["io_diagnostic"] = {
                "setter_position_float32": q_tensor.detach().cpu().numpy()[0].copy(),
                "setter_velocity_float32": dq_tensor.detach().cpu().numpy()[0].copy(),
                "setter_stiffness_float32": self._applied_drive_gains["stiffness"].copy(),
                "setter_damping_float32": self._applied_drive_gains["damping"].copy(),
                "setter_feedforward_float32": tau_tensor.detach().cpu().numpy()[0].copy(),
                "mapping": {group: {
                    "articulation_indices": indices.copy(), "measured_q_before": q[indices].copy(),
                    "measured_dq_before": dq[indices].copy(), "effort_limits": self.effort_limits[indices].copy(),
                } for group, indices in self.indices.items()},
            }
        return record

    def reset(self):
        self.bridge.reset_watchdog()
        self._applied_drive_gains = {"stiffness": None, "damping": None}

    def close(self):
        self.bridge.close()
