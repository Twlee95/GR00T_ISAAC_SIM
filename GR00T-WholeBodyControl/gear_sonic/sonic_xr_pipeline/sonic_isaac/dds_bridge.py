"""Loopback-only Unitree DDS transport for an Isaac Sim G1.

The official SONIC deployment exchanges hardware-order LowState/LowCmd over
domain 0. This module deliberately has no network-interface option: it only
connects to ``lo``. Use SONIC's ``sim`` mode (CRC checking disabled).
All quaternion state fields are wxyz. IMU angular velocities are BODY-frame
rad/s, while odometry velocity is explicitly WORLD-frame m/s and rad/s.
"""

from __future__ import annotations

import os
import os
import select
import subprocess
import sys
import threading
import time
import operator
import secrets
from collections.abc import Sequence

import numpy as np


BODY_JOINT_NAMES = (
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
)
_HAND_SUFFIXES = (
    "thumb_0_joint", "thumb_1_joint", "thumb_2_joint", "index_0_joint",
    "index_1_joint", "middle_0_joint", "middle_1_joint",
)
LEFT_HAND_JOINT_NAMES = tuple("left_hand_" + name for name in _HAND_SUFFIXES)
RIGHT_HAND_JOINT_NAMES = tuple("right_hand_" + name for name in _HAND_SUFFIXES)
_GROUP_SIZES = {"body": 29, "left_hand": 7, "right_hand": 7}

# Legacy optional loopback synchronization fields.  The Isaac runner does not
# require them: the official SONIC controller is consumed asynchronously.
# LowState/LowCmd.reserve = [SON1 magic, sequence low32, sequence high32, flags].
# Only flags==1 requests / acknowledges a completed policy inference. LowState
# tick retains its official meaning: floor(simulation seconds * 1000) modulo 2^32.
SONIC_SYNC_MAGIC = 0x534F4E31
SONIC_SYNC_REQUEST = SONIC_SYNC_ACK = 1
_UINT64_MAX = (1 << 64) - 1


def _sequence(value):
    value = operator.index(value)
    if not 0 < value <= _UINT64_MAX:
        raise ValueError("State sequence must be a positive uint64")
    return value


def _command_sync(message):
    reserve = getattr(message, "reserve", None)
    if reserve is None or not len(reserve) or reserve[0] != SONIC_SYNC_MAGIC:
        return False, np.uint64(0), np.uint32(0)
    if len(reserve) != 4:
        raise ValueError("Malformed SONIC synchronization reserve")
    words = [operator.index(value) for value in reserve]
    if any(not 0 <= value <= 0xFFFFFFFF for value in words):
        raise ValueError("Synchronization reserve words must be uint32")
    seq = words[1] | (words[2] << 32)
    return words[3] == SONIC_SYNC_ACK and seq != 0, np.uint64(seq), np.uint32(words[3])


def map_joint_names(all_names: Sequence[str], requested: Sequence[str]) -> np.ndarray:
    """Return indices such that ``q[indices]`` follows requested hardware order."""
    all_names, requested = tuple(all_names), tuple(requested)
    if len(set(all_names)) != len(all_names):
        raise ValueError("Articulation joint names must be unique")
    if len(set(requested)) != len(requested):
        raise ValueError("Requested joint names must be unique")
    lookup = {name: index for index, name in enumerate(all_names)}
    missing = [name for name in requested if name not in lookup]
    if missing:
        raise ValueError(f"Missing G1 joints: {missing}")
    return np.asarray([lookup[name] for name in requested], dtype=np.int64)


def _vector(value, size: int, name: str, *, broadcast=False) -> np.ndarray:
    arr = np.asarray(value, dtype=np.float64)
    if broadcast and arr.ndim == 0:
        arr = np.full(size, arr.item(), dtype=np.float64)
    if arr.shape != (size,) or not np.isfinite(arr).all():
        raise ValueError(f"{name} must be finite shape ({size},), got {arr.shape}")
    return arr.copy()


def compute_pd_torque(q, dq, q_target, dq_target, kp, kd, tau_ff, effort_limits, enabled=None):
    """Compute clipped PD + feedforward torque in one explicitly mapped order."""
    q = np.asarray(q, dtype=np.float64)
    if q.ndim != 1:
        raise ValueError("q must be a one-dimensional joint vector")
    size = len(q)
    q, dq, q_target, dq_target, kp, kd, tau_ff, limits = (
        _vector(value, size, name, broadcast=name in {"kp", "kd", "effort_limits"})
        for name, value in (
            ("q", q), ("dq", dq), ("q_target", q_target), ("dq_target", dq_target),
            ("kp", kp), ("kd", kd), ("tau_ff", tau_ff), ("effort_limits", effort_limits),
        )
    )
    if (kp < 0).any() or (kd < 0).any() or (limits < 0).any():
        raise ValueError("kp, kd, and effort_limits must be nonnegative")
    result = np.clip(tau_ff + kp * (q_target - q) + kd * (dq_target - dq), -limits, limits)
    if enabled is not None:
        mask = np.asarray(enabled, dtype=bool)
        if mask.shape != (size,):
            raise ValueError(f"enabled must have shape ({size},)")
        result = np.where(mask, result, 0.0)
    return result


_STATE_FIELDS = (
    ("body_q", 29), ("body_dq", 29), ("body_ddq", 29), ("body_tau_est", 29),
    ("floating_base_pose", 7), ("floating_base_vel_world", 6),
    ("floating_base_acc_body", 3), ("base_ang_vel_body", 3),
    ("secondary_imu_quat", 4), ("torso_ang_vel_body", 3),
    ("left_hand_q", 7), ("left_hand_dq", 7), ("right_hand_q", 7), ("right_hand_dq", 7),
)
# One record = all state fields + sim_time + state_seq (low32, high32), as float64.
_RECORD_DOUBLES = sum(size for _, size in _STATE_FIELDS) + 3
_RECORD_BYTES = _RECORD_DOUBLES * 8
assert _RECORD_BYTES <= select.PIPE_BUF  # one record is written atomically


def _state_topics():
    from unitree_sdk2py.idl.default import (
        unitree_hg_msg_dds__LowState_ as LowStateDefault,
        unitree_hg_msg_dds__IMUState_ as IMUStateDefault,
        unitree_hg_msg_dds__HandState_ as HandStateDefault,
        unitree_hg_msg_dds__OdoState_ as OdoStateDefault,
    )
    from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_, IMUState_, HandState_, OdoState_

    return (
        ("body", "rt/lowstate", LowState_, LowStateDefault),
        ("torso", "rt/secondary_imu", IMUState_, IMUStateDefault),
        ("odom", "rt/odostate", OdoState_, OdoStateDefault),
        ("left_hand", "rt/dex3/left/state", HandState_, HandStateDefault),
        ("right_hand", "rt/dex3/right/state", HandState_, HandStateDefault),
    )


def _fill_messages(messages, arrays, sim_time, state_seq, flags):
    low = messages["body"]
    for index in range(29):
        motor = low.motor_state[index]
        for attr, key in (("q", "body_q"), ("dq", "body_dq"), ("ddq", "body_ddq"), ("tau_est", "body_tau_est")):
            setattr(motor, attr, float(arrays[key][index]))
    low.tick = int(sim_time * 1000) % (1 << 32)
    low.reserve[:] = [SONIC_SYNC_MAGIC, state_seq & 0xFFFFFFFF, state_seq >> 32, flags]
    low.imu_state.quaternion[:] = arrays["floating_base_pose"][3:].tolist()
    low.imu_state.gyroscope[:] = arrays["base_ang_vel_body"].tolist()
    low.imu_state.accelerometer[:] = arrays["floating_base_acc_body"].tolist()
    torso = messages["torso"]
    torso.quaternion[:] = arrays["secondary_imu_quat"].tolist()
    torso.gyroscope[:] = arrays["torso_ang_vel_body"].tolist()
    odom = messages["odom"]
    odom.tick = low.tick
    odom.position[:] = arrays["floating_base_pose"][:3].tolist()
    odom.orientation[:] = arrays["floating_base_pose"][3:].tolist()
    odom.linear_velocity[:] = arrays["floating_base_vel_world"][:3].tolist()
    odom.angular_velocity[:] = arrays["floating_base_vel_world"][3:].tolist()
    for side in ("left_hand", "right_hand"):
        for index in range(7):
            motor = messages[side].motor_state[index]
            motor.q = float(arrays[side + "_q"][index])
            motor.dq = float(arrays[side + "_dq"][index])


def _write_messages(publishers, messages):
    # Ancillary state first: LowState is the message the controller keys on.
    for key in (*[key for key in publishers if key != "body"], "body"):
        if publishers[key].Write(messages[key]) is False:
            raise RuntimeError(f"DDS state publication failed for {key}")


def _publisher_process_main(ready_fd):
    """Helper process: read state records from stdin and publish the newest one."""
    import signal

    signal.signal(signal.SIGINT, signal.SIG_IGN)  # exit on EOF, not on Ctrl+C
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher

    ChannelFactoryInitialize(0, "lo")
    publishers, messages = {}, {}
    # Same rule as DDSBridge._write_state: these topics are not published with STATE_MIN.
    skip = ("odom", "left_hand", "right_hand") if os.environ.get("SONIC_DDS_STATE_MIN", "0") == "1" else ()
    for key, topic, kind, default in _state_topics():
        messages[key] = default()
        if key in skip:
            continue
        publisher = ChannelPublisher(topic, kind)
        publisher.Init()
        publishers[key] = publisher
    print(f"[SONIC-DDS-PROC] helper pid={os.getpid()} publishes: {', '.join(publishers)}", flush=True)
    os.write(ready_fd, b"R")
    os.close(ready_fd)

    fd, parent, buffer = 0, os.getppid(), bytearray()
    sent = skipped = 0
    eof = False
    while not eof:
        if not select.select([fd], [], [], 0.5)[0]:
            if os.getppid() != parent:
                break  # the simulator is gone: never keep publishing its state
            continue
        # Drain everything that is queued, then publish only the newest record.
        while True:
            chunk = os.read(fd, 65536)
            if not chunk:
                eof = True
                break
            buffer += chunk
            if not select.select([fd], [], [], 0)[0]:
                break
        count = len(buffer) // _RECORD_BYTES
        if eof or not count:
            continue
        record = np.frombuffer(bytes(buffer[(count - 1) * _RECORD_BYTES:count * _RECORD_BYTES]), dtype=np.float64)
        del buffer[:count * _RECORD_BYTES]
        skipped += count - 1
        arrays, offset = {}, 0
        for name, size in _STATE_FIELDS:
            arrays[name] = record[offset:offset + size]
            offset += size
        sim_time = float(record[offset])
        state_seq = int(record[offset + 1]) | (int(record[offset + 2]) << 32)
        _fill_messages(messages, arrays, sim_time, state_seq, 0)
        _write_messages(publishers, messages)
        sent += 1
        if sent % 2000 == 0:
            print(f"[SONIC-DDS-PROC] sent={sent} skipped={skipped}", flush=True)
    print(f"[SONIC-DDS-PROC] exit: sent={sent} skipped={skipped}", flush=True)


class _StatePublisherProcess:
    def __init__(self, timeout_s=30.0):
        ready_read, ready_write = os.pipe()
        env = dict(os.environ)
        env["PYTHONPATH"] = os.pathsep.join(path for path in sys.path if path)
        code = f"from {__name__} import _publisher_process_main; _publisher_process_main({ready_write})"
        self.dropped = 0
        self._process = subprocess.Popen([sys.executable, "-u", "-c", code],
                                         stdin=subprocess.PIPE, pass_fds=(ready_write,), env=env)
        os.close(ready_write)
        try:
            if not select.select([ready_read], [], [], timeout_s)[0] or os.read(ready_read, 1) != b"R":
                self.close()
                raise RuntimeError("DDS publisher process did not start (see messages above)")
        finally:
            os.close(ready_read)
        os.set_blocking(self._process.stdin.fileno(), False)

    def send(self, arrays, sim_time, state_seq):
        record = np.concatenate([arrays[name] for name, _ in _STATE_FIELDS]
                                + [np.array([sim_time, state_seq & 0xFFFFFFFF, state_seq >> 32], dtype=np.float64)])
        try:
            os.write(self._process.stdin.fileno(), record.tobytes())
        except BlockingIOError:
            self.dropped += 1  # helper is far behind; physics must not wait
        except (BrokenPipeError, ValueError) as error:
            raise RuntimeError("DDS publisher process has exited") from error

    def close(self):
        try:
            self._process.stdin.close()  # EOF ends the helper
        except OSError:
            pass
        try:
            self._process.wait(2.0)
        except subprocess.TimeoutExpired:
            self._process.kill()
            self._process.wait()
        if self.dropped:
            print(f"[SONIC-DDS-PROC] records dropped by the simulator: {self.dropped}", flush=True)


class DDSBridge:
    """Snapshot-based command transport; callbacks never access Isaac objects.

    ``connect=False`` supplies the same command snapshots without importing SDK2,
    for unit tests. ``snapshot()`` returns independent copies for every group.
    ``safe_command()`` retains the last validated asynchronous policy command
    until a new one arrives, regardless of its age. Before the first command,
    it holds the measured position. Call it on the simulation thread.
    """

    def __init__(self, timeout_s=0.25, *, connect=True):
        if not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("timeout_s must be positive and finite")
        self.timeout_ns = int(timeout_s * 1e9)
        self._lock = threading.Lock()
        self._command_condition = threading.Condition(self._lock)
        self._publish_lock = threading.Lock()
        self._frames = {name: None for name in _GROUP_SIZES}
        self._sequences = {name: 0 for name in _GROUP_SIZES}
        self._hold_positions = {name: None for name in _GROUP_SIZES}
        self._closed = False
        self._channels = []
        self._publishers = {}
        self._messages = {}
        self._state_process = None
        # Random per-instance base prevents old DDS/controller sessions matching
        # the first request of a new bridge. No reset may reuse a sequence.
        self._state_sequence = secrets.randbits(63)
        self._pending_request = None
        self._completed_request = None
        self.rejected_commands = {name: 0 for name in _GROUP_SIZES}
        if connect:
            try:
                self._connect()
            except Exception:
                self.close()
                raise

    def _connect(self):
        from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
        from unitree_sdk2py.idl.default import (
            unitree_hg_msg_dds__LowState_ as LowStateDefault,
            unitree_hg_msg_dds__IMUState_ as IMUStateDefault,
            unitree_hg_msg_dds__HandState_ as HandStateDefault,
            unitree_hg_msg_dds__OdoState_ as OdoStateDefault,
        )
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_, IMUState_, HandCmd_, HandState_, OdoState_

        ChannelFactoryInitialize(0, "lo")
        for key, topic, kind, default in (
            ("body", "rt/lowstate", LowState_, LowStateDefault),
            ("torso", "rt/secondary_imu", IMUState_, IMUStateDefault),
            ("odom", "rt/odostate", OdoState_, OdoStateDefault),
            ("left_hand", "rt/dex3/left/state", HandState_, HandStateDefault),
            ("right_hand", "rt/dex3/right/state", HandState_, HandStateDefault),
        ):
            publisher = ChannelPublisher(topic, kind)
            self._channels.append(publisher)
            publisher.Init()
            self._publishers[key] = publisher
            self._messages[key] = default()
        # SONIC_DDS_BODY_CMD_ONLY=1 (Inspire hands): Dex3 hand commands are never applied
        # (inspire_hand.py: indices = body only), so skip rt/dex3/*/cmd (~500 Hz each).
        body_only = os.environ.get("SONIC_DDS_BODY_CMD_ONLY", "0") == "1"
        if body_only:
            print("[SONIC-DDS] body-only command subscription: rt/dex3/left|right/cmd skipped", flush=True)
        for group, topic, kind in (
            ("body", "rt/lowcmd", LowCmd_),
            ("left_hand", "rt/dex3/left/cmd", HandCmd_),
            ("right_hand", "rt/dex3/right/cmd", HandCmd_),
        ):
            if body_only and group != "body":
                continue
            subscriber = ChannelSubscriber(topic, kind)
            self._channels.append(subscriber)
            subscriber.Init(lambda message, group=group: self._on_command(group, message), 1)
        if os.environ.get("SONIC_DDS_PROCESS") == "1":
            self._state_process = _StatePublisherProcess()
            print("[SONIC-DDS-PROC] state publishing runs in a helper process", flush=True)

    def _on_command(self, group, message, *, received_ns=None):
        """SDK callback: validate/copy the complete message before atomic swap."""
        size = _GROUP_SIZES[group]
        try:
            if group == "body" and int(getattr(message, "mode_pr", 0)) != 0:
                raise ValueError("Only G1 pitch/roll joint command mode is supported")
            motors = message.motor_cmd
            if len(motors) < size:
                raise ValueError("Truncated motor command")
            fields = {
                field: _vector([getattr(motors[i], field) for i in range(size)], size, field)
                for field in ("q", "dq", "kp", "kd", "tau")
            }
            if (fields["kp"] < 0).any() or (fields["kd"] < 0).any():
                raise ValueError("Negative PD gains")
            modes = np.asarray([int(motors[i].mode) for i in range(size)], dtype=np.uint8)
            # Dex3 packs motor_id (low 4 bits), status (bits 4..6), timeout (7).
            fields["enabled"] = ((modes & 1) != 0) if group == "body" else (((modes >> 4) & 7) == 1)
            fields["mode"] = modes
            sync, seq, flags = _command_sync(message) if group == "body" else (False, np.uint64(0), np.uint32(0))
            fields.update(sync_available=sync, ack_state_seq=seq, ack_flags=flags,
                          request_published_monotonic_ns=np.int64(0), sync_mismatch=False)
            stamp = time.monotonic_ns() if received_ns is None else int(received_ns)
            with self._lock:
                if self._closed:
                    return
                self._sequences[group] += 1
                fields["receive_seq"] = self._sequences[group]
                fields["received_monotonic_ns"] = stamp
                pending = self._pending_request
                if group == "body" and sync and pending is not None and seq == pending["seq"] and stamp >= pending["published_ns"]:
                    fields["request_published_monotonic_ns"] = np.int64(pending["published_ns"])
                    # Keep the first completed response even if later callbacks
                    # replace the asynchronous latest-command snapshot.
                    if pending["command"] is None:
                        pending["command"] = fields
                self._frames[group] = fields
                self._command_condition.notify_all()
        except (AttributeError, TypeError, ValueError, OverflowError):
            with self._lock:
                self.rejected_commands[group] += 1

    def _copy_frame(self, frame, now_ns):
        copied = {key: value.copy() if isinstance(value, np.ndarray) else value for key, value in frame.items()}
        age_ns = now_ns - frame["received_monotonic_ns"]
        copied["age_s"] = max(0, age_ns) * 1e-9
        copied["stale"] = self._closed or age_ns < 0 or age_ns > self.timeout_ns
        return copied

    def snapshot(self, now_ns=None):
        """Return detached command dictionaries with age_s/stale/received metadata."""
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        with self._lock:
            result = {}
            for name, frame in self._frames.items():
                if frame is None:
                    result[name] = None
                    continue
                result[name] = self._copy_frame(frame, now_ns)
            return result

    def latest_receive_sequence(self, group="body"):
        """Return the last validated DDS command sequence for ``group``."""
        if group not in _GROUP_SIZES:
            raise ValueError(f"Unknown command group: {group}")
        with self._lock:
            return self._sequences[group]

    def wait_for_new_command(self, after_sequence, timeout_s=0.25, *, group="body"):
        """Wait for a fresh official DDS command newer than ``after_sequence``.

        Unlike ``wait_for_command``, this does not expect a private sequence ACK
        from C++.  It is the adapter boundary for the stock asynchronous SONIC
        controller: LowState is published independently and the next LowCmd is
        copied atomically when its DDS callback arrives.
        """
        if group not in _GROUP_SIZES:
            raise ValueError(f"Unknown command group: {group}")
        after_sequence = operator.index(after_sequence)
        if after_sequence < 0:
            raise ValueError("after_sequence must be nonnegative")
        if not np.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        deadline = time.monotonic() + timeout_s
        with self._command_condition:
            while not self._closed:
                frame = self._frames[group]
                if frame is not None and frame["receive_seq"] > after_sequence:
                    result = self._copy_frame(frame, time.monotonic_ns())
                    if not result["stale"]:
                        return result
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._command_condition.wait(remaining)
            return None

    def safe_command(self, group, current_q, *, hold_kp, hold_kd, now_ns=None, force_hold=False,
                     expected_state_seq=None, command_frame=None):
        """Return the last policy command without replacing aged targets.

        A command can disable individual joints; those remain disabled.
        Age remains diagnostic metadata, not an asynchronous target timeout.
        ``force_hold`` lets the runner suspend policy targets during XR dropout.
        Raw received commands stay available through ``snapshot`` for recording.
        The first asynchronous physics step may pass an already validated
        body snapshot. Lockstep additionally passes the expected state ACK.
        """
        size = _GROUP_SIZES[group]
        current_q = _vector(current_q, size, "current_q")
        kp = _vector(hold_kp, size, "hold_kp", broadcast=True)
        kd = _vector(hold_kd, size, "hold_kd", broadcast=True)
        if (kp < 0).any() or (kd < 0).any():
            raise ValueError("Hold gains must be nonnegative")
        now_ns = time.monotonic_ns() if now_ns is None else int(now_ns)
        if expected_state_seq is not None:
            expected_state_seq = _sequence(expected_state_seq)
        if group != "body" and (expected_state_seq is not None or command_frame is not None):
            raise ValueError("Only body commands support the policy handshake")
        with self._lock:
            source = self._frames[group] if command_frame is None else command_frame
            frame = None if source is None else self._copy_frame(source, now_ns)
            completed = self._completed_request
            closed = self._closed
        if command_frame is not None:
            # Supplied snapshots are detached and may have been modified by a
            # caller; retain normal finite/gain/mask validation at this boundary.
            for key in ("q", "dq", "kp", "kd", "tau"):
                frame[key] = _vector(frame[key], size, key)
            if (frame["kp"] < 0).any() or (frame["kd"] < 0).any():
                raise ValueError("Negative PD gains")
            if np.asarray(frame["enabled"]).shape != (size,) or np.asarray(frame["mode"]).shape != (size,):
                raise ValueError("Malformed command mask")
        mismatch = expected_state_seq is not None and (
            frame is None or not frame["sync_available"] or frame["ack_flags"] != SONIC_SYNC_ACK
            or frame["ack_state_seq"] != expected_state_seq
            or completed is None or completed[0] != expected_state_seq
            or frame["request_published_monotonic_ns"] != completed[1]
            or frame["received_monotonic_ns"] < completed[1]
        )
        if frame is not None:
            frame["sync_mismatch"] = mismatch
        received = {
            "received_" + key: np.zeros(size) if frame is None else frame[key].copy()
            for key in ("q", "dq", "kp", "kd", "tau")
        }
        received["received_available"] = frame is not None
        received["received_enabled"] = np.zeros(size, dtype=bool) if frame is None else frame["enabled"].copy()
        hold = force_hold or closed or mismatch or frame is None
        if expected_state_seq is not None and frame is not None:
            hold = hold or frame["stale"]
        if not hold:
            self._hold_positions[group] = None
            frame["watchdog_hold"] = False
            frame.update(received)
            return frame
        if self._hold_positions[group] is None:
            self._hold_positions[group] = current_q.copy()
        return {
            "q": self._hold_positions[group].copy(), "dq": np.zeros(size),
            "kp": kp, "kd": kd, "tau": np.zeros(size),
            "enabled": np.ones(size, dtype=bool), "mode": np.zeros(size, dtype=np.uint8),
            "receive_seq": 0 if frame is None else frame["receive_seq"],
            "received_monotonic_ns": 0 if frame is None else frame["received_monotonic_ns"],
            "age_s": float("inf") if frame is None else frame["age_s"],
            "stale": frame is None or frame["stale"], "watchdog_hold": True,
            "sync_available": False if frame is None else frame["sync_available"],
            "ack_state_seq": np.uint64(0) if frame is None else frame["ack_state_seq"],
            "ack_flags": np.uint32(0) if frame is None else frame["ack_flags"],
            "request_published_monotonic_ns": np.int64(0) if frame is None else frame["request_published_monotonic_ns"],
            "sync_mismatch": mismatch,
            **received,
        }

    def reset_watchdog(self):
        """Call after a simulator reset so the next hold captures the new pose."""
        self._hold_positions = {name: None for name in _GROUP_SIZES}
        self.cancel_request()

    def clear_commands(self):
        """Discard previous policy targets after its writer has stopped."""
        with self._lock:
            self._frames = {name: None for name in _GROUP_SIZES}
        self.reset_watchdog()

    @property
    def pending_request_seq(self):
        """Outstanding inference token, or None. A successful wait consumes it."""
        with self._lock:
            return None if self._pending_request is None else self._pending_request["seq"]

    def cancel_request(self, state_seq=None):
        """Invalidate a timed-out/paused request and any previously latched ACK."""
        with self._command_condition:
            if state_seq is not None:
                state_seq = _sequence(state_seq)
                pending = self._pending_request
                if pending is not None and pending["seq"] != state_seq:
                    raise ValueError("Cannot cancel a different pending request")
                if pending is None and self._completed_request is not None and self._completed_request[0] != state_seq:
                    raise ValueError("Cannot cancel a different completed request")
            self._pending_request = None
            self._completed_request = None
            self._command_condition.notify_all()

    def wait_for_command(self, state_seq, timeout_s=0.25):
        """Wait for the exact fresh completed-inference ACK, never just new DDS.

        Returns a detached body command or None on timeout/cancel/close. Timeout
        leaves the token pending for exact-state heartbeats; callers must cancel
        before advancing the simulator or requesting another inference.
        """
        state_seq = _sequence(state_seq)
        if not np.isfinite(timeout_s) or timeout_s < 0:
            raise ValueError("timeout_s must be finite and nonnegative")
        deadline = time.monotonic() + timeout_s
        with self._command_condition:
            while not self._closed:
                pending = self._pending_request
                if pending is None or pending["seq"] != state_seq:
                    return None
                frame = pending["command"]
                if frame is not None:
                    result = self._copy_frame(frame, time.monotonic_ns())
                    if not result["stale"]:
                        self._completed_request = (state_seq, pending["published_ns"])
                        self._pending_request = None
                        return result
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return None
                self._command_condition.wait(remaining)
            return None

    def republish_state(self, state_seq):
        """Heartbeat the identical pending observation without another inference."""
        state_seq = _sequence(state_seq)
        with self._publish_lock:
            with self._lock:
                pending = self._pending_request
                if self._closed or pending is None or pending["seq"] != state_seq:
                    raise RuntimeError("No matching pending state to republish")
            try:
                self._write_state()
            except Exception:
                self.cancel_request(state_seq)
                raise
        return state_seq

    def _write_state(self):
        # Publish ancillary state first: the LowState request is the barrier
        # observed by the controller. DDS topics are not a multi-topic atomic
        # transaction, so only the LowState body/IMU snapshot is ACK-guaranteed.
        # SONIC_DDS_STATE_MIN=1: the SONIC deploy subscribes only rt/lowstate and rt/secondary_imu for
        # control (odostate is not subscribed; dex3 hand state only feeds its CSV state logger).
        skip = ("odom", "left_hand", "right_hand") if os.environ.get("SONIC_DDS_STATE_MIN", "0") == "1" else ()
        for key in (*[key for key in self._publishers if key != "body" and key not in skip], "body"):
            if self._publishers[key].Write(self._messages[key]) is False:
                raise RuntimeError(f"DDS state publication failed for {key}")

    def publish_state(self, obs, *, request_command=False):
        """Publish hardware-order Isaac state; reject ambiguous IMU conventions.

        Required keys: body_q/dq/ddq/tau_est (29), floating_base_pose (xyz+wxyz),
        floating_base_vel_world (linear+angular), floating_base_acc_body (3),
        base_ang_vel_body (3), secondary_imu_quat (wxyz), torso_ang_vel_body (3),
        left/right_hand_q/dq (7), time (simulation seconds).
        The explicit *_body/*_world suffixes prevent silently mislabelled IMUs.
        Returns a unique uint64-compatible state sequence. With request_command,
        simulation must remain frozen until its ACK or explicit cancellation.
        """
        if self._closed:
            raise RuntimeError("DDS bridge is closed")
        arrays = {}
        for name, size in (
            ("body_q", 29), ("body_dq", 29), ("body_ddq", 29), ("body_tau_est", 29),
            ("floating_base_pose", 7), ("floating_base_vel_world", 6),
            ("floating_base_acc_body", 3), ("base_ang_vel_body", 3),
            ("secondary_imu_quat", 4), ("torso_ang_vel_body", 3),
            ("left_hand_q", 7), ("left_hand_dq", 7), ("right_hand_q", 7), ("right_hand_dq", 7),
        ):
            arrays[name] = _vector(obs[name], size, name)
        for quat in (arrays["floating_base_pose"][3:], arrays["secondary_imu_quat"]):
            norm = np.linalg.norm(quat)
            if not 0.99 <= norm <= 1.01:
                raise ValueError("State quaternions must be unit wxyz")
            quat /= norm
        sim_time = float(obs["time"])
        if not np.isfinite(sim_time) or sim_time < 0:
            raise ValueError("time must be finite nonnegative simulation seconds")
        if not self._publishers:
            raise RuntimeError("DDS transport is not connected")
        with self._publish_lock:
            with self._lock:
                if self._closed:
                    raise RuntimeError("DDS bridge is closed")
                if self._pending_request is not None:
                    raise RuntimeError("Inference request pending; republish or cancel it first")
                if self._state_sequence == _UINT64_MAX:
                    raise OverflowError("DDS state sequence exhausted")
                self._state_sequence += 1
                state_seq = self._state_sequence
            if self._state_process is not None:
                if not request_command:
                    self._state_process.send(arrays, sim_time, state_seq)
                    return state_seq
                # Lockstep needs publish-then-ACK ordering: stop the helper for
                # good and publish from this process from now on.
                self._state_process.close()
                self._state_process = None
            _fill_messages(self._messages, arrays, sim_time, state_seq,
                           SONIC_SYNC_REQUEST if request_command else 0)
            with self._lock:
                if request_command:
                    self._completed_request = None
                    self._pending_request = {"seq": state_seq, "published_ns": time.monotonic_ns(), "command": None}
            try:
                self._write_state()
            except Exception:
                # A partially published token is burned, never reused/accepted.
                self.cancel_request()
                raise
            return state_seq

    def close(self):
        with self._lock:
            if self._closed:
                return
            self._closed = True
            self._pending_request = None
            self._completed_request = None
            self._command_condition.notify_all()
        if self._state_process is not None:
            self._state_process.close()
            self._state_process = None
        for channel in reversed(self._channels):
            try:
                channel.Close()
            except Exception:
                pass
        self._channels.clear()

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        self.close()

    def __del__(self):
        try:
            self.close()
        except Exception:
            pass
