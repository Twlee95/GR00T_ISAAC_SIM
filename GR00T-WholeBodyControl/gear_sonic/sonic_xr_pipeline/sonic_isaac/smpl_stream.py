"""Official SONIC SMPL conventions and ZMQ streamed-motion packets.

The input remains raw OpenXR. We reproduce the local NVIDIA full-body
conversion (including its Ry(pi) joint-frame correction), without inventing
an OpenXR/Unity reflection. A hardware stance/turn test is still required to
validate that convention for the installed PICO runtime.
"""
from __future__ import annotations

from collections import deque
from pathlib import Path
import time
import numpy as np
from scipy.spatial.transform import Rotation

from .xr_source import PICO_JOINT_NAMES


SMPL_PARENTS = np.array([
    -1, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8,
    9, 9, 9, 12, 13, 14, 16, 17, 18, 19, 20, 21,
], dtype=np.int64)
POLICY_JOINT_NAMES = tuple(PICO_JOINT_NAMES[:22]) + ("left_thumb_proxy", "right_thumb_proxy")
MIN_BODY_SPREAD_M = 0.001
JOYSTICK_DEADZONE = 0.15


def validate_body(raw, valid) -> tuple[bool, str]:
    raw = np.asarray(raw)
    valid = np.asarray(valid)
    if raw.shape != (24, 7) or valid.shape != (24,):
        return False, "invalid_shape"
    if not np.all(valid):
        return False, "tracking_invalid"
    if not np.isfinite(raw).all():
        return False, "nonfinite_pose"
    norms = np.linalg.norm(raw[:, 3:], axis=1)
    if np.any(norms < 1e-6):
        return False, "zero_quaternion"
    # Reject grossly corrupt orientations rather than silently normalizing them.
    if np.any(np.abs(norms - 1.0) > 0.1):
        return False, "nonunit_quaternion"
    # A 24/24 validity mask can accompany an unusable upstream placeholder.
    # Keep the raw sample/mask intact in the archive, but never arm or publish
    # a skeleton whose every joint lies within 1 mm of its pelvis.
    spread = np.linalg.norm(raw[:, :3].astype(np.float64) - raw[0, :3], axis=1).max()
    if spread <= MIN_BODY_SPREAD_M:
        return False, "degenerate_body_positions"
    return True, "ok"


def local_axis_angles(raw, parents=SMPL_PARENTS) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """NVIDIA PICO joint-frame correction, then parent-relative rotations."""
    raw = np.asarray(raw, dtype=np.float64)
    if raw.shape != (24, 7):
        raise ValueError("Expected PICO (24,7) positions/quaternions xyzw")
    parents = np.asarray(parents)
    if parents.shape != (24,) or parents[0] != -1 or any(not 0 <= parents[i] < i for i in range(1, 24)):
        raise ValueError("Parents must be a root-first 24-joint tree")
    global_rots = Rotation.from_quat(raw[:, 3:]) * Rotation.from_euler("y", np.pi)
    local = [global_rots[0]]
    local.extend(global_rots[int(parents[i])].inv() * global_rots[i] for i in range(1, 24))
    aa = np.asarray([r.as_rotvec() for r in local], dtype=np.float32)
    return aa[1:].reshape(69), aa[0], raw[0, :3].astype(np.float32).copy()


def wrist_reference(body_pose) -> np.ndarray:
    """Official manager's wrist mapping, with a finite identity-rotation limit."""
    pose = np.asarray(body_pose).reshape(23, 3)
    joints = np.zeros(29, np.float32)
    for elbow_idx, wrist_idx, output_ids, sign in (
        (17, 19, (23, 25, 27), 1.0),
        (18, 20, (24, 26, 28), -1.0),
    ):
        q = Rotation.from_rotvec(pose[elbow_idx]).as_quat()
        twist = np.array([0.0, q[1], 0.0, q[3]])
        norm = np.linalg.norm(twist)
        if norm < 1e-8:
            twist = np.array([0.0, 0.0, 0.0, 1.0])
        else:
            twist /= norm
        swing = Rotation.from_quat(twist).inv() * Rotation.from_quat(q)
        elbow_euler = swing.as_euler("XYZ")
        wrist_euler = Rotation.from_rotvec(pose[wrist_idx]).as_euler("XYZ")
        joints[list(output_ids)] = [
            sign * (elbow_euler[0] + wrist_euler[0]),
            sign * wrist_euler[1], elbow_euler[2] + wrist_euler[2],
        ]
    return joints


def hand_reference(side, trigger, squeeze=0.0):
    """Official manager's trigger gesture through its pure-NumPy G1 solver.

    This matches generate_finger_data: trigger > .5 selects the middle-finger
    close preset; squeeze does not change the preset in that implementation.
    The raw continuous trigger and squeeze remain separate archive fields.
    """
    from gear_sonic.utils.teleop.solver.hand.g1_gripper_ik_solver import G1GripperInverseKinematicsSolver
    fingers = np.zeros((25, 4, 4), np.float32)
    fingers[4, 0, 3] = 1.0
    if trigger > .5:
        fingers[14, 0, 3] = 1.0
    return np.asarray(G1GripperInverseKinematicsSolver(side=side)({"position": fingers}), np.float32).reshape(7)


def _nlerp(q0, q1, alpha):
    """Official streamer's shortest-arc normalized quaternion interpolation."""
    q0, q1 = np.asarray(q0), np.asarray(q1)
    q1 = np.where(np.sum(q0 * q1, axis=-1, keepdims=True) < 0, -q1, q1)
    out = (1 - alpha) * q0 + alpha * q1
    return out / np.linalg.norm(out, axis=-1, keepdims=True)


def interpolate_smpl(previous, current, alpha):
    """Interpolate only between measured frames; never extrapolate future poses."""
    if not 0 <= alpha <= 1:
        raise ValueError("Interpolation requires bracketing measured samples")
    out = dict(current)
    for name in ("body_pose", "global_orient"):
        shape = current[name].shape
        q0 = Rotation.from_rotvec(previous[name].reshape(-1, 3)).as_quat()
        q1 = Rotation.from_rotvec(current[name].reshape(-1, 3)).as_quat()
        out[name] = Rotation.from_quat(_nlerp(q0, q1, alpha)).as_rotvec().reshape(shape).astype(np.float32)
    out["body_quat_w"] = _nlerp(previous["body_quat_w"], current["body_quat_w"], alpha).astype(np.float32)
    for name in ("transl", "joint_positions", "joint_positions_local"):
        out[name] = ((1 - alpha) * previous[name] + alpha * current[name]).astype(np.float32)
    out["joint_reference"] = wrist_reference(out["body_pose"])
    return out


class DefaultReferenceThreePoint:
    """Official PICO 3-point transform calibrated to SONIC's built-in G1 pose.

    NVIDIA's ``ThreePointPose`` normally obtains the same reference through a
    separate ``gear_sonic.data.robot_model`` package.  That optional package is
    absent from the Isaac Teleop image, while the deployed C++ controller
    publishes its canonical wrist targets in ``input_interface.hpp``.  Using
    those exact controller defaults keeps the runtime self-contained and does
    not fabricate a robot state.
    """

    DEFAULT_WRIST_POS = np.array([
        [0.0903, 0.1615, -0.2411],
        [0.1280, -0.1522, -0.2461],
    ], dtype=np.float32)
    DEFAULT_WRIST_QUAT_WXYZ = np.array([
        [0.7295, 0.3145, 0.5533, -0.2506],
        [0.7320, -0.2639, 0.5395, 0.3217],
    ], dtype=np.float32)

    def __init__(self):
        from gear_sonic.scripts.pico_manager_thread_server import _process_3pt_pose
        self._process = _process_3pt_pose
        self._neck_inverse = None
        self._wrist_position_offset = None
        self._wrist_rotation_offset = None

    def calibrate_now(self, raw):
        pose = self._process(np.asarray(raw, np.float32))
        if pose.shape != (3, 7) or not np.isfinite(pose).all():
            return False
        neck = Rotation.from_quat(pose[2, 3:], scalar_first=True)
        self._neck_inverse = neck.inv()
        corrected_pos = self._neck_inverse.apply(pose[:2, :3])
        corrected_rot = [
            self._neck_inverse * Rotation.from_quat(pose[i, 3:], scalar_first=True)
            for i in range(2)
        ]
        self._wrist_position_offset = corrected_pos - self.DEFAULT_WRIST_POS
        self._wrist_rotation_offset = [
            Rotation.from_quat(self.DEFAULT_WRIST_QUAT_WXYZ[i], scalar_first=True) * corrected_rot[i].inv()
            for i in range(2)
        ]
        print("[SONIC-ISAAC-VR3PT] Calibrated to deployed SONIC G1 reference", flush=True)
        return True

    def process_smpl_pose(self, raw):
        pose = self._process(np.asarray(raw, np.float32))
        if self._neck_inverse is None:
            return pose
        calibrated = pose.copy()
        for i in range(2):
            calibrated[i, :3] = (
                self._neck_inverse.apply(pose[i, :3]) - self._wrist_position_offset[i]
            )
            corrected = self._neck_inverse * Rotation.from_quat(pose[i, 3:], scalar_first=True)
            calibrated[i, 3:] = (
                self._wrist_rotation_offset[i] * corrected
            ).as_quat(scalar_first=True)
        neck = self._neck_inverse * Rotation.from_quat(pose[2, 3:], scalar_first=True)
        calibrated[2, 3:] = neck.as_quat(scalar_first=True)
        calibrated[2, :3] = np.array([0.0, 0.0, 0.05]) + 0.35 * neck.apply([0.0, 0.0, 1.0])
        return calibrated.astype(np.float32)

    def close(self):
        pass


class SmplConverter:
    """FK through official gear_sonic helpers; no model imports before init."""
    def __init__(self, repo_root, device="cpu"):
        self.asset = Path(repo_root).resolve() / "gear_sonic/data/human/human_joints_info.pkl"
        if not self.asset.is_file():
            raise FileNotFoundError(
                f"Missing SONIC human FK asset: {self.asset}. Run "
                "bash scripts/setup_sonic_isaac.sh --install inside the existing Docker."
            )
        import torch
        from gear_sonic.trl.utils import torch_transform
        from gear_sonic.isaac_utils import rotations
        self.torch = torch
        self.ops = torch_transform
        self.rotations = rotations
        self.device = torch.device(device)

    @staticmethod
    def empty_sample() -> dict:
        return {
            "valid": False,
            "body_pose": np.full(69, np.nan, np.float32),
            "global_orient": np.full(3, np.nan, np.float32),
            "transl": np.full(3, np.nan, np.float32),
            "joint_positions": np.full((24, 3), np.nan, np.float32),
            "joint_positions_local": np.full((24, 3), np.nan, np.float32),
            "body_quat_w": np.full(4, np.nan, np.float32),
            "joint_reference": np.full(29, np.nan, np.float32),
        }

    @staticmethod
    def metadata() -> dict:
        return {
            "conversion": "NVIDIA compute_from_body_poses convention, corrected right-hand parent 21",
            "calibration_status": "requires on-device neutral stance, turning, forward-motion validation",
            "parents": SMPL_PARENTS.tolist(),
            "body_pose": "23 parent-relative axis-angle rotations (69), radians",
            "global_orient": "root axis-angle before official Y-up to Z-up correction, radians",
            "transl": "raw PICO pelvis position in OpenXR base space, metres",
            "joint_positions": "official human FK output, Z-up; no transl added",
            "joint_positions_local": "official FK joints with corrected root orientation removed",
            "joint_names": list(POLICY_JOINT_NAMES),
            "body_quat_w": "SONIC corrected root orientation quaternion wxyz",
            "policy_body_pose": "first 63 elements only, 21 non-root body joints",
            "validation": "requires all 24 SDK validity bits, finite positions/orientations, near-unit quaternions, and at least one joint >1 mm from pelvis; does not establish full anatomical plausibility or hardware origin",
        }

    def _from_axis_angles(self, body, orient, transl) -> dict:
        """Shared FK path for conversion and initialization-only math warmup."""
        torch, ops = self.torch, self.ops
        with torch.inference_mode():
            body_t = torch.as_tensor(body, device=self.device).unsqueeze(0)
            orient_t = torch.as_tensor(orient, device=self.device).unsqueeze(0)
            root_q = self.rotations.smpl_root_ytoz_up(ops.angle_axis_to_quaternion(orient_t))
            joints = ops.compute_human_joints(
                body_pose=body_t[:, :63],
                global_orient=ops.quaternion_to_angle_axis(root_q),
                human_joints_info_path=str(self.asset),
            )
            root_q = self.rotations.remove_smpl_base_rot(root_q, w_last=False)
            local = ops.quat_apply(ops.quat_inv(root_q).unsqueeze(1).repeat(1, 24, 1), joints)
            out = {
                "valid": True, "body_pose": body, "global_orient": orient, "transl": transl,
                "joint_positions": joints[0].cpu().numpy().astype(np.float32, copy=True),
                "joint_positions_local": local[0].cpu().numpy().astype(np.float32, copy=True),
                "body_quat_w": root_q[0].cpu().numpy().astype(np.float32, copy=True),
                "joint_reference": wrist_reference(body),
            }
        if not all(np.isfinite(v).all() for v in out.values()):
            raise RuntimeError("SONIC SMPL conversion produced non-finite values")
        return out

    def warmup(self) -> None:
        """Initialize FK/JIT and hand helpers before the policy state watchdog.

        Neutral axis angles are numerical initialization inputs, NOT captured
        PICO samples. Results are discarded: no publisher, timestamp, frame ID,
        validity mask or dataset is touched. The live conversion uses this same
        FK path so its first real input does not pay the initial JIT cost.
        """
        for _ in range(3):
            self._from_axis_angles(np.zeros(69, np.float32), np.zeros(3, np.float32),
                                   np.zeros(3, np.float32))
        for side in ("left", "right"):
            hand_reference(side, 0.0)
            hand_reference(side, 1.0)

    def convert(self, raw, valid) -> dict:
        ok, _ = validate_body(raw, valid)
        if not ok:
            return self.empty_sample()
        return self._from_axis_angles(*local_axis_angles(raw))


class SonicPublisher:
    """Explicitly armed full-body stream to official zmq_manager input.

    convert_and_publish still returns archive data while paused. Each packet
    contains only fresh accepted input frames; no synthetic future poses.
    """
    def __init__(self, repo_root, bind="tcp://127.0.0.1:5556", target_fps=50,
                 buffer_frames=5, device="cpu", converter=None, socket=None,
                 control_mode="streamed", initial_heading=0.0):
        if target_fps <= 0 or buffer_frames < 1:
            raise ValueError("target_fps and buffer_frames must be positive")
        from gear_sonic.utils.teleop.zmq.zmq_planner_sender import (
            build_command_message, build_planner_message, pack_pose_message,
        )
        if control_mode not in ("streamed", "planner_vr3pt"):
            raise ValueError("control_mode must be 'streamed' or 'planner_vr3pt'")
        self.converter = converter if converter is not None else SmplConverter(repo_root, device=device)
        self._pack = pack_pose_message
        self._command = build_command_message
        self._planner_pack = build_planner_message
        self._owns_socket = socket is None
        if socket is None:
            import zmq
            socket = zmq.Context.instance().socket(zmq.PUB)
            socket.setsockopt(zmq.SNDHWM, 5)
            socket.setsockopt(zmq.LINGER, 0)
            socket.bind(bind)
        self.socket = socket
        self.target_fps = float(target_fps)
        self.control_mode = control_mode
        self.initial_heading = float(initial_heading)
        self._buffer = deque(maxlen=int(buffer_frames))
        self._armed = False
        self._last_stamp = None
        self._last_publish_stamp = None
        self._previous_stream = None
        self._next_frame = 0
        self._heading = self.initial_heading
        self._closed = False
        self._arm_first_ns = None
        self._arm_last_ns = None
        self.io_trace = None
        self._three_point = None
        self._vr3pt_calibrated = False

    @staticmethod
    def empty_sample() -> dict:
        return SmplConverter.empty_sample()

    def metadata(self) -> dict:
        out = SmplConverter.metadata()
        out["control_mode"] = self.control_mode
        out["wire_format"] = (
            "official planner + command topics; SLOW_WALK from left stick, facing from right stick, VR 3-point + hands"
            if self.uses_planner else
            "official pack_pose_message version=3; pose + command topics"
        )
        out["packet_timing"] = "host monotonic source poll timestamps; no device capture timestamp"
        out["resampling"] = (
            "planner: one current measured VR 3-point target and joystick command per policy interval"
            if self.uses_planner else
            "one current measured SMPL reference is appended per asynchronous policy interval; "
            "wire frame IDs are contiguous and never follow slower wall-clock elapsed time; "
            "no extrapolation; source gaps over 250 ms clear history"
        )
        out["hands"] = "official G1 gripper solver, trigger>0.5 middle-close preset; squeeze archived but not used by the official gesture helper"
        return out

    @property
    def uses_planner(self):
        return self.control_mode == "planner_vr3pt"

    def _get_three_point(self):
        if self._three_point is None:
            self._three_point = DefaultReferenceThreePoint()
        return self._three_point

    def prepare(self):
        """Load planner FK assets before live XR samples are subject to watchdogs."""
        if self.uses_planner:
            self._get_three_point()

    @property
    def armed(self):
        return self._armed

    def start(self):
        self._armed = True
        self._buffer.clear()
        self._last_publish_stamp = None
        self._previous_stream = None
        self._arm_first_ns = None
        self._arm_last_ns = None
        self._vr3pt_calibrated = False

    def stop(self):
        if self._armed and not self._closed:
            self.socket.send(self._command(start=False, stop=True, planner=self.uses_planner))
        self._armed = False
        self._buffer.clear()
        self._last_publish_stamp = None
        self._previous_stream = None

    def reset(self):
        self.stop()
        self._last_stamp = None
        self._heading = self.initial_heading
        # Keep wire frame indices increasing: receiver can reject reused IDs.

    def convert_and_publish(self, raw, valid, controllers, timestamp_ns, source_frame_id=-1):
        stamp = int(timestamp_ns)
        ok, reason = validate_body(raw, valid)
        result = {
            "smpl": self.empty_sample(), "pose_sent": False,
            "pose_frame_index": np.int64(-1), "source_frame_id": np.int64(source_frame_id),
            "source_timestamp_ns": np.int64(stamp), "send_monotonic_ns": np.int64(-1),
            "valid": False, "reason": reason, "heading": np.float32(self._heading),
            "heading_increment": np.float32(0), "fps": np.float32(0),
            "reference_timestamp_ns": np.int64(-1), "reference_frames_added": np.int64(0),
        }
        if not ok or stamp <= 0:
            self.stop()
            if stamp <= 0:
                result["reason"] = "invalid_timestamp"
            return result
        if self._last_stamp is not None and stamp <= self._last_stamp:
            result["reason"] = "duplicate_or_out_of_order"
            return result
        dt = (stamp - self._last_stamp) * 1e-9 if self._last_stamp is not None else 0.0
        self._last_stamp = stamp
        smpl = self.converter.convert(raw, valid)
        result.update(smpl=smpl, valid=bool(smpl["valid"]), reason="paused" if not self._armed else "buffering")
        if not smpl["valid"]:
            self.stop()
            return result
        result["fps"] = np.float32(1 / dt if dt > 0 else 0)
        if not self._armed:
            return result
        previous = self._previous_stream
        # A streamed-SMPL packet is a sliding temporal window, so a source gap
        # invalidates that history.  Planner mode is different: every packet is
        # an independent current joystick/VR3-point target.  A slow lockstep
        # simulator may legitimately poll it less often than 250 ms; actual XR
        # loss is guarded by the runner's host-receipt watchdog.
        if (not self.uses_planner and previous is not None and
                stamp - previous[0] > 250_000_000):
            self.stop()
            result["reason"] = "source_gap_requires_start"
            return result
        self._previous_stream = (stamp, smpl, int(source_frame_id))

        # The Isaac runner advances exactly one 50-Hz *simulation* policy
        # interval per call, even when rendering makes that interval take
        # substantially longer than 20 ms of wall time.  Advancing frame IDs
        # from host elapsed time used to skip 6--11 IDs per policy interval;
        # StreamedMotionMerger then performed a CATCH-UP reset on every packet.
        # Append exactly one current measured reference for the one policy
        # interval that will be advanced.  The raw PICO timestamps remain in
        # the archive and on the packet; the policy timeline remains contiguous.
        index = self._next_frame
        self._next_frame += 1
        self._buffer.append((index, smpl, stamp, int(source_frame_id), int(source_frame_id), 1.0))
        added = 1
        right = controllers.get("right", {})
        right_stick = np.asarray(right.get("thumbstick", [0.0, 0.0]))
        rx = float(right_stick[0]) if right.get("available", False) and np.isfinite(right_stick[0]) else 0.0
        # Match the official PoseStreamingThread YawAccumulator.  The policy
        # advances one reference at target_fps even when the heavy Isaac render
        # loop takes longer in wall time.  Using the raw PICO poll interval here
        # made the same thumbstick input rotate 5--8x too far per policy frame.
        policy_dt = 0.95 / self.target_fps
        heading_increment = -1.5 * rx * policy_dt if abs(rx) >= 0.15 else 0.0
        self._heading += heading_increment
        self._last_publish_stamp = stamp
        result.update(
            pose_frame_index=np.int64(self._buffer[-1][0]), heading=np.float32(self._heading),
            heading_increment=np.float32(heading_increment),
            reference_timestamp_ns=np.int64(stamp),
            reference_frames_added=np.int64(added),
        )
        if self.uses_planner:
            left = controllers.get("left", {})
            left_stick = np.asarray(left.get("thumbstick", [0.0, 0.0]))
            lx = float(left_stick[0]) if left.get("available", False) and np.isfinite(left_stick[0]) else 0.0
            ly = float(left_stick[1]) if left.get("available", False) and np.isfinite(left_stick[1]) else 0.0
            raw_mag = float(np.clip(np.hypot(lx, ly), 0.0, 1.0))
            if raw_mag < JOYSTICK_DEADZONE:
                movement = np.zeros(3, np.float32)
                mode = 0  # LocomotionMode.IDLE
                speed = -1.0
            else:
                mag = min(1.0, (raw_mag - JOYSTICK_DEADZONE) / (1.0 - JOYSTICK_DEADZONE))
                movement_local = np.array([-lx, ly], np.float32) * (mag / raw_mag)
                facing_xy = np.array([np.cos(self._heading), np.sin(self._heading)], np.float32)
                rotation_facing = np.array(
                    [[-facing_xy[1], facing_xy[0]], [facing_xy[0], facing_xy[1]]],
                    np.float32,
                )
                movement = np.r_[rotation_facing @ movement_local, np.float32(0.0)]
                mode = 1  # LocomotionMode.SLOW_WALK: safe 0.1--0.6 m/s
                speed = 0.1 + 0.5 * mag
            facing = [np.cos(self._heading), np.sin(self._heading), 0.0]
            three_point = self._get_three_point()
            if not self._vr3pt_calibrated:
                if not three_point.calibrate_now(np.asarray(raw, np.float32)):
                    self.stop()
                    result["reason"] = "vr3pt_calibration_failed"
                    return result
                self._vr3pt_calibrated = True
            vr3pt = three_point.process_smpl_pose(np.asarray(raw, np.float32))
            left_trigger = float(controllers.get("left", {}).get("trigger", 0.0) or 0.0)
            left_grip = float(controllers.get("left", {}).get("squeeze", 0.0) or 0.0)
            right_trigger = float(controllers.get("right", {}).get("trigger", 0.0) or 0.0)
            right_grip = float(controllers.get("right", {}).get("squeeze", 0.0) or 0.0)
            left_hand = hand_reference("left", left_trigger, left_grip)
            right_hand = hand_reference("right", right_trigger, right_grip)
            message = self._planner_pack(
                mode, movement, facing, speed=speed, height=-1.0,
                left_hand_position=left_hand,
                right_hand_position=right_hand,
                vr_3pt_position=vr3pt[:, :3].reshape(-1),
                vr_3pt_orientation=vr3pt[:, 3:].reshape(-1),
            )
            self.socket.send(message)
            send_ns = time.monotonic_ns()
            if self._arm_first_ns is None:
                self._arm_first_ns = send_ns
            if (self._arm_last_ns is None or
                (send_ns - self._arm_first_ns <= 2_000_000_000 and
                 send_ns - self._arm_last_ns >= 250_000_000)):
                self.socket.send(self._command(start=True, stop=False, planner=True))
                self._arm_last_ns = send_ns
            result.update(pose_sent=True, reason="planner_published",
                          send_monotonic_ns=np.int64(send_ns))
            return result
        if len(self._buffer) < self._buffer.maxlen:
            return result
        n = len(self._buffer)
        packet = {
            "smpl_pose": np.stack([x[1]["body_pose"][:63].reshape(21, 3) for x in self._buffer]),
            "smpl_joints": np.stack([x[1]["joint_positions_local"] for x in self._buffer]),
            "body_quat_w": np.stack([x[1]["body_quat_w"] for x in self._buffer]),
            "joint_pos": np.stack([x[1]["joint_reference"] for x in self._buffer]),
            "joint_vel": np.zeros((n, 29), np.float32),  # reference velocity, never measured state
            "frame_index": np.array([x[0] for x in self._buffer], np.int64),
            "heading_increment": np.array([heading_increment], np.float32),
            "timestamp_monotonic": np.array([stamp * 1e-9], np.float64),
            "timestamp_realtime": np.array([time.time()], np.float64),
            "pico_dt": np.array([dt], np.float32),
            "pico_fps": np.array([result["fps"]], np.float32),
        }
        for side in ("left", "right"):
            c = controllers.get(side, {})
            for field, source in (("trigger", "trigger"), ("grip", "squeeze")):
                value = c.get(source, 0.0) if c.get("available", False) else 0.0
                packet[f"{side}_{field}"] = np.array([value if np.isfinite(value) else 0.0], np.float32)
            packet[f"{side}_hand_joints"] = hand_reference(
                side, float(packet[f"{side}_trigger"][0]), float(packet[f"{side}_grip"][0])
            )
        message = self._pack(packet, topic="pose")
        self.socket.send(message)
        if self.io_trace is not None:
            self.io_trace.pose_packet(packet, message, source_frame_id=int(source_frame_id), source_timestamp_ns=stamp,
                                      reference_window=[{"frame_index": x[0], "target_host_ns": x[2],
                                                         "source_frame_left": x[4], "source_frame_right": x[3],
                                                         "interpolation_alpha": x[5]} for x in self._buffer])
        # Send after pose data, as in official manager. Bounded retries cover
        # PUB/SUB joining without endlessly reissuing an arm request.
        send_ns = time.monotonic_ns()
        if self._arm_first_ns is None:
            self._arm_first_ns = send_ns
        if (self._arm_last_ns is None or
            (send_ns - self._arm_first_ns <= 2_000_000_000 and send_ns - self._arm_last_ns >= 250_000_000)):
            self.socket.send(self._command(start=True, stop=False, planner=False))
            self._arm_last_ns = send_ns
        result.update(pose_sent=True, reason="published", send_monotonic_ns=np.int64(send_ns))
        return result

    def close(self):
        if self._closed:
            return
        self.stop()
        if self._owns_socket:
            self.socket.close(linger=0)
        if self._three_point is not None:
            self._three_point.close()
        self._closed = True
