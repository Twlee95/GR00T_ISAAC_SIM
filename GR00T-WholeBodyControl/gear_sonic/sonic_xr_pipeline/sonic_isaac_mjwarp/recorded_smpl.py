"""Read the latest PICO-derived SONIC pose packet for simulation recordings."""

import math
import time

import numpy as np

from ..sonic_isaac.io_trace import decode_pose_packet


def _empty_sample():
    return {
        "valid": np.bool_(False),
        "frame_index": np.int64(-1),
        "source_monotonic_ns": np.int64(-1),
        "source_wall_time_ns": np.int64(-1),
        "received_monotonic_ns": np.int64(-1),
        "body_pose": np.full((21, 3), np.nan, dtype=np.float32),
        "joint_positions_local": np.full((24, 3), np.nan, dtype=np.float32),
        "body_quat_wxyz": np.full(4, np.nan, dtype=np.float32),
    }


def _timestamp_ns(field):
    if field.shape != (1,) or field.dtype != np.float64:
        raise ValueError("Expected one float64 host timestamp")
    seconds = float(field[0])
    if not math.isfinite(seconds) or seconds <= 0:
        raise ValueError("Host timestamp cannot be represented in nanoseconds")
    fractional, whole = math.modf(seconds)
    nanoseconds = int(whole) * 1_000_000_000 + round(fractional * 1e9)
    if not 0 < nanoseconds < 2**63:
        raise ValueError("Host timestamp cannot be represented in nanoseconds")
    return np.int64(nanoseconds)


def _latest_pose(message, received_ns):
    header, fields = decode_pose_packet(message)
    if header.get("v") != 3:
        raise ValueError("Expected a SONIC pose v3 packet")
    indices = fields["frame_index"]
    if indices.ndim != 1 or indices.dtype != np.int64 or not len(indices) or indices[-1] < 0:
        raise ValueError("Invalid SONIC pose frame indices")

    def last_row(name, shape):
        field = fields[name]
        if field.shape != (len(indices), *shape) or field.dtype != np.float32:
            raise ValueError(f"Invalid SONIC shape or dtype for {name}")
        row = field[-1].copy()
        if not np.isfinite(row).all():
            raise ValueError(f"Nonfinite SONIC pose field {name}")
        return row

    body_pose = last_row("smpl_pose", (21, 3))
    joints = last_row("smpl_joints", (24, 3))
    root = last_row("body_quat_w", (4,))
    if not np.isclose(np.linalg.norm(root), 1.0, rtol=0, atol=0.01):
        raise ValueError("Invalid SONIC root quaternion")
    return {
        "valid": np.bool_(True),
        "frame_index": indices[-1],
        "source_monotonic_ns": _timestamp_ns(fields["timestamp_monotonic"]),
        "source_wall_time_ns": _timestamp_ns(fields["timestamp_realtime"]),
        "received_monotonic_ns": np.int64(received_ns),
        "body_pose": body_pose,
        "joint_positions_local": joints,
        "body_quat_wxyz": root,
    }


class RecordedSmplSubscriber:
    """Nonblocking subscriber for a publisher on the same host clock.

    The packet's latest row is the converted/interpolated reference sent to
    SONIC. Its timestamps describe the sender's latest source sample for the
    packet. The wire does not carry device time or per-joint tracking validity.
    """

    def __init__(self, endpoint="tcp://127.0.0.1:5556", *, max_age_s=0.25):
        if not math.isfinite(max_age_s) or max_age_s <= 0:
            raise ValueError("SMPL sample age must be finite and positive")
        import zmq

        self._zmq = zmq
        self._max_age_ns = int(max_age_s * 1e9)
        self._latest = None
        self._not_before_ns = time.monotonic_ns()
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        try:
            self._socket.setsockopt(zmq.LINGER, 0)
            self._socket.setsockopt(zmq.CONFLATE, 1)
            self._socket.setsockopt(zmq.SUBSCRIBE, b"pose")
            self._socket.connect(endpoint)
        except Exception:
            self.close()
            raise

    def reset(self):
        """Invalidate cached and queued poses from before a recording boundary."""
        self._not_before_ns = time.monotonic_ns()
        self._latest = None

    def sample(self, *, now_ns=None):
        """Return one fixed-schema sample. Missing/expired poses contain NaNs."""
        try:
            message = self._socket.recv(flags=self._zmq.NOBLOCK)
        except self._zmq.Again:
            pass
        else:
            try:
                self._latest = _latest_pose(message, time.monotonic_ns())
            except (ValueError, KeyError, TypeError, OverflowError):
                self._latest = None

        if self._latest is not None:
            source_ns = int(self._latest["source_monotonic_ns"])
            sample_ns = time.monotonic_ns() if now_ns is None else now_ns
            age_ns = sample_ns - source_ns
            if source_ns < self._not_before_ns or age_ns > self._max_age_ns:
                self._latest = None
            elif age_ns >= 0:
                return self._latest
        return _empty_sample()

    def close(self):
        self._socket.close()
        self._context.term()
