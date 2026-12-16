"""Input source readers for body tracking data.

PicoReader         -- pulls data from XRoboToolkit SDK (Pico headset).
IsaacTeleopReader  -- in-process IsaacTeleop / CloudXR DeviceIO session.
"""

import json
import logging
import os
import threading
import time
from typing import Any

import numpy as np

logger = logging.getLogger(__name__)

try:
    import xrobotoolkit_sdk as xrt
except ImportError:
    xrt = None

try:
    from gear_sonic.utils.teleop.isaac_teleop_client import IsaacTeleopClient
except ImportError:
    IsaacTeleopClient = None

from gear_sonic.utils.teleop import track_diag as _TRACK_DIAG  # SONIC_TRACK_DIAG=1 (read-only)


class PicoReader:
    """Background reader that pulls Pico/XRT data and computes dt/FPS."""

    STALE_TIMEOUT = 5.0

    def __init__(self, max_queue_size: int = 15):
        del max_queue_size
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._fps_ema = 0.0
        self._last_stamp_ns = None
        self._latest = None
        self._lock = threading.Lock()
        self._last_new_data_time = time.monotonic()
        self._disconnected = threading.Event()

    def start(self):
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)

    def get_latest(self):
        with self._lock:
            return self._latest

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def clear_disconnect(self):
        self._disconnected.clear()
        self._last_new_data_time = time.monotonic()
        self._last_stamp_ns = None
        self._fps_ema = 0.0

    def get_timestamp_ns(self) -> int:
        if xrt is None:
            return 0
        return int(xrt.get_time_stamp_ns())

    def _run(self):
        last_report = time.time()
        while not self._stop.is_set():
            if xrt is None or not xrt.is_body_data_available():
                if (
                    time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()
                ):
                    logger.warning(
                        "[PicoReader] No new data for %.1fs, flagging disconnect",
                        self.STALE_TIMEOUT,
                    )
                    self._disconnected.set()
                time.sleep(0.001)
                continue

            stamp_ns = xrt.get_time_stamp_ns()
            prev_stamp_ns = self._last_stamp_ns
            if prev_stamp_ns is not None and stamp_ns == prev_stamp_ns:
                if (
                    time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()
                ):
                    logger.warning(
                        "[PicoReader] Timestamps stale for %.1fs, flagging disconnect",
                        self.STALE_TIMEOUT,
                    )
                    self._disconnected.set()
                time.sleep(0.000001)
                continue

            self._last_new_data_time = time.monotonic()
            if self._disconnected.is_set():
                logger.info("[PicoReader] Fresh data received, connection restored")
                self._disconnected.clear()

            device_dt = ((stamp_ns - prev_stamp_ns) * 1e-9) if prev_stamp_ns is not None else 0.0
            if device_dt > 0.0:
                inst = 1.0 / device_dt
                self._fps_ema = inst if self._fps_ema == 0.0 else (0.9 * self._fps_ema + 0.1 * inst)
            self._last_stamp_ns = stamp_ns

            try:
                body_poses = xrt.get_body_joints_pose()
                sample = {
                    "body_poses_np": np.array(body_poses),
                    "timestamp_realtime": time.time(),
                    "timestamp_monotonic": time.monotonic(),
                    "timestamp_ns": stamp_ns,
                    "dt": device_dt,
                    "fps": self._fps_ema,
                }
                with self._lock:
                    self._latest = sample

                now = time.time()
                if now - last_report >= 5.0:
                    logger.info(
                        "[PicoReader] dt_ts: %.2f ms, fps: %.2f",
                        device_dt * 1000.0,
                        self._fps_ema,
                    )
                    last_report = now
            except Exception:
                logger.exception("[PicoReader] read error")


def _attr_or_item(obj: Any, name: str, default: Any = None) -> Any:
    """Return ``obj.<name>`` if present, else ``obj[<name>]`` if dict-like, else ``default``."""
    if obj is None:
        return default
    sentinel = object()
    val = getattr(obj, name, sentinel)
    if val is not sentinel:
        return val
    if hasattr(obj, "get"):
        try:
            return obj.get(name, default)
        except Exception:
            return default
    return default


def _vec3(point: Any) -> tuple[float, float, float] | None:
    """Extract (x, y, z) from a point-like (.x/.y/.z attrs or 3-sequence)."""
    if point is None:
        return None
    x = _attr_or_item(point, "x")
    y = _attr_or_item(point, "y")
    z = _attr_or_item(point, "z")
    if x is not None and y is not None and z is not None:
        return float(x), float(y), float(z)
    try:
        return float(point[0]), float(point[1]), float(point[2])
    except Exception:
        return None


def _quat_xyzw(orientation: Any) -> tuple[float, float, float, float] | None:
    """Extract (qx, qy, qz, qw) from an orientation-like."""
    if orientation is None:
        return None
    qx = _attr_or_item(orientation, "x")
    qy = _attr_or_item(orientation, "y")
    qz = _attr_or_item(orientation, "z")
    qw = _attr_or_item(orientation, "w")
    if all(v is not None for v in (qx, qy, qz, qw)):
        return float(qx), float(qy), float(qz), float(qw)
    try:
        return (
            float(orientation[0]),
            float(orientation[1]),
            float(orientation[2]),
            float(orientation[3]),
        )
    except Exception:
        return None


# Number of joints in the IsaacTeleop FullBodyPosePicoT (XR_BD_body_tracking).
# Mirrors core.BodyJointPico.NUM_JOINTS in IsaacTeleop's schema bindings.
_NUM_BODY_JOINTS = 24
_MIN_BODY_SPREAD_M = 0.001
_MAX_QUATERNION_NORM_ERROR = 0.1

_UNRECOGNISED_SCHEMA_LOGGED: set[str] = set()


def _log_unrecognised_schema_once(body_data: Any) -> None:
    """One-shot diagnostic if ``body_data`` doesn't look like either schema we
    expect. Logs the type once per process so it doesn't flood the streamer.
    """
    type_name = type(body_data).__name__
    if type_name in _UNRECOGNISED_SCHEMA_LOGGED:
        return
    _UNRECOGNISED_SCHEMA_LOGGED.add(type_name)
    attrs = sorted(a for a in dir(body_data) if not a.startswith("_"))[:25]
    logger.warning(
        "[IsaacTeleopReader] Unrecognised body_data schema: type=%s attrs=%s. "
        "Update _body_data_to_24x7() to handle this layout.",
        type_name,
        attrs,
    )


def _body_data_to_24x7(body_data: Any) -> np.ndarray | None:
    """Convert ``FullBodyTrackerPico.get_body_pose().data`` to a (24, 7) array.

    A complete frame has 24 finite positions and usable orientations. Native
    samples must also mark all 24 joints valid.

    Two accepted schemas:

    Schema A — IsaacTeleop ``FullBodyPosePicoT`` (DeviceIO direct).
        Defined in IsaacTeleop's ``schema/full_body.fbs`` /
        ``schema/python/full_body_bindings.h``::

            FullBodyPosePicoT.joints                → BodyJointsPico (attr)
            BodyJointsPico.joints(index)            → BodyJointPose  (METHOD; index 0..23)
            BodyJointPose.is_valid                  → bool
            BodyJointPose.pose.position             → Point (.x .y .z)
            BodyJointPose.pose.orientation          → Quaternion (.x .y .z .w)

    Schema B — msgpack wire format published by ``teleop_ros2_ref`` (kept for
        compatibility with ROS2 bridges; consumed when ``body_data`` already
        looks like a dict with ``joint_positions`` / ``joint_orientations``).
    """
    if body_data is None:
        return None

    positions = _attr_or_item(body_data, "joint_positions")
    orientations = _attr_or_item(body_data, "joint_orientations")
    if positions is not None and orientations is not None:
        try:
            complete = len(positions) == len(orientations) == _NUM_BODY_JOINTS
        except TypeError:
            return None
        if not complete:
            return None
    else:
        get_joint = getattr(getattr(body_data, "joints", None), "joints", None)
        if not callable(get_joint):
            _log_unrecognised_schema_once(body_data)
            return None
        positions, orientations = [], []
        for i in range(_NUM_BODY_JOINTS):
            try:
                joint = get_joint(i)
            except (IndexError, RuntimeError, ValueError):
                return None
            if not getattr(joint, "is_valid", False):
                return None
            pose = getattr(joint, "pose", None)
            positions.append(getattr(pose, "position", None))
            orientations.append(getattr(pose, "orientation", None))

    body_poses = np.empty((_NUM_BODY_JOINTS, 7), dtype=np.float64)
    for i, (position, orientation) in enumerate(zip(positions, orientations)):
        try:
            pos, quat = _vec3(position), _quat_xyzw(orientation)
        except (TypeError, ValueError, OverflowError):
            return None
        if pos is None or quat is None:
            return None
        body_poses[i, :3] = pos
        body_poses[i, 3:] = quat

    if not np.isfinite(body_poses).all() or np.any(np.abs(body_poses) > np.finfo(np.float32).max):
        return None
    quat_norms = np.linalg.norm(body_poses[:, 3:], axis=1)
    if np.any(np.abs(quat_norms - 1.0) > _MAX_QUATERNION_NORM_ERROR):
        return None
    spread = np.linalg.norm(body_poses[:, :3] - body_poses[0, :3], axis=1).max()
    if spread <= _MIN_BODY_SPREAD_M:
        return None
    body_poses[:, 3:] /= quat_norms[:, None]
    return body_poses.astype(np.float32)


def _controller_inputs_to_dict_side(snapshot: Any) -> dict[str, Any] | None:
    """Project one ControllerSnapshot.inputs into the dict shape consumed by helpers."""
    if snapshot is None:
        return None
    inputs = _attr_or_item(snapshot, "inputs")
    if inputs is None:
        return None
    return {
        "trigger_value": float(_attr_or_item(inputs, "trigger_value", 0.0) or 0.0),
        "squeeze_value": float(_attr_or_item(inputs, "squeeze_value", 0.0) or 0.0),
        "thumbstick_x": float(_attr_or_item(inputs, "thumbstick_x", 0.0) or 0.0),
        "thumbstick_y": float(_attr_or_item(inputs, "thumbstick_y", 0.0) or 0.0),
        "thumbstick_click": float(_attr_or_item(inputs, "thumbstick_click", 0.0) or 0.0),
        "primary_click": float(_attr_or_item(inputs, "primary_click", 0.0) or 0.0),
        "secondary_click": float(_attr_or_item(inputs, "secondary_click", 0.0) or 0.0),
    }


def _build_controller_dict(raw: dict[str, Any] | None) -> dict[str, Any] | None:
    """Convert ``IsaacTeleopClient._get_tracker_data()`` into the controller dict
    schema that ``pico_manager_thread_server`` consumes (left/right trigger,
    squeeze, thumbstick, click, primary/secondary click)."""
    if raw is None:
        return None

    left = _controller_inputs_to_dict_side(raw.get("left_controller"))
    right = _controller_inputs_to_dict_side(raw.get("right_controller"))
    if left is None and right is None:
        return None

    out: dict[str, Any] = {}
    if left is not None:
        out["left_trigger_value"] = left["trigger_value"]
        out["left_squeeze_value"] = left["squeeze_value"]
        out["left_thumbstick"] = [left["thumbstick_x"], left["thumbstick_y"]]
        out["left_thumbstick_click"] = left["thumbstick_click"]
        out["left_primary_click"] = left["primary_click"]
        out["left_secondary_click"] = left["secondary_click"]
    if right is not None:
        out["right_trigger_value"] = right["trigger_value"]
        out["right_squeeze_value"] = right["squeeze_value"]
        out["right_thumbstick"] = [right["thumbstick_x"], right["thumbstick_y"]]
        out["right_thumbstick_click"] = right["thumbstick_click"]
        out["right_primary_click"] = right["primary_click"]
        out["right_secondary_click"] = right["secondary_click"]
    return out


class IsaacTeleopReader:
    """Background reader using the in-process IsaacTeleop / CloudXR DeviceIO session.

    Drop-in alternative to ``PicoReader`` — same ``get_latest()`` /
    ``get_controller_data()`` contract. Hosts the CloudXR runtime in-process
    via :class:`IsaacTeleopClient` (no separate publisher container, no host
    ``~/.cloudxr`` sharing required).
    """

    STALE_TIMEOUT = 5.0
    MAX_BODY_FRAME_AGE_NS = 250_000_000
    SESSION_RETRY_INTERVAL = 2.0

    def __init__(
        self,
        max_queue_size: int = 15,
        use_adb: bool = False,
        poll_hz: float = 90.0,
    ):
        del max_queue_size

        if IsaacTeleopClient is None:
            raise RuntimeError(
                "isaacteleop is required for --input-source isaac-teleop but was not "
                "found. Install via install_scripts/install_pico.sh, which runs:\n"
                "  uv pip install 'isaacteleop[cloudxr]~=1.3.0' --prerelease=allow "
                "--extra-index-url https://pypi.nvidia.com"
            )

        self._client = IsaacTeleopClient(use_adb=use_adb)
        self._period = 1.0 / max(1.0, float(poll_hz))

        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._lock = threading.Lock()
        self._ctrl_lock = threading.Lock()
        self._latest: dict[str, Any] | None = None
        self._latest_controller: dict[str, Any] | None = None
        self._fps_ema = 0.0
        self._last_stamp_ns: int | None = None
        self._last_capture_ns = 0
        self._body_poll_cutoff_ns = 0
        self._last_new_data_time = time.monotonic()
        self._disconnected = threading.Event()
        self._debug_controllers = os.environ.get("SONIC_DEBUG_CONTROLLERS", "0") == "1"
        self._next_controller_report = 0.0
        # Opt-in (start_pico_sonic_teleop.sh --inspire-retarget): hand tracking -> Inspire FTP
        # joints via dex-retargeting, published on ZMQ 5558 for T2 --hand inspire_ftp. None otherwise.
        from gear_sonic.utils.teleop.inspire_retarget import make_publisher
        self._inspire = make_publisher()
        # Opt-in (start_pico_sonic_teleop.sh --dex3-retarget): hand tracking -> Dex3-1 joints,
        # ZMQ 5559 for T2 --dex3-retarget (gear_sonic/utils/teleop/dex3_retarget.py). None otherwise.
        from gear_sonic.utils.teleop.dex3_retarget import make_publisher as make_dex3_publisher
        self._dex3 = make_dex3_publisher()

    def start(self) -> None:
        self._client.start_streaming()
        if not self._thread.is_alive():
            self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._inspire is not None:
            self._inspire.close()
        if self._dex3 is not None:
            self._dex3.close()
        try:
            self._client.close()
        except Exception:
            logger.exception("Failed to close IsaacTeleopClient cleanly")

    def get_latest(self) -> dict[str, Any] | None:
        with self._lock:
            sample = self._latest
            if sample and time.monotonic_ns() - sample["timestamp_ns"] <= self.MAX_BODY_FRAME_AGE_NS:
                return sample
            return None

    def discard_body_samples(self) -> None:
        """Require the next body sample to come from a poll started after this call."""
        with self._lock:
            self._body_poll_cutoff_ns = time.monotonic_ns()
            self._latest = None
            self._last_stamp_ns = None
            self._fps_ema = 0.0

    def get_controller_data(self) -> dict[str, Any] | None:
        with self._ctrl_lock:
            return self._latest_controller

    def _report_controller_inputs(self, controller, *, body_ready: bool, raw=None) -> None:
        """Report the current read, rather than the cached controller values."""
        if not self._debug_controllers:
            return
        now = time.monotonic()
        if now < self._next_controller_report:
            return
        self._next_controller_report = now + 0.5
        poses = {}
        for side in ("left", "right"):
            snapshot = (raw or {}).get(side + "_controller")
            poses[side] = None
            if snapshot is None:
                continue
            poses[side] = {}
            for name in ("grip_pose", "aim_pose"):
                tracked = _attr_or_item(snapshot, name)
                pose = _attr_or_item(tracked, "pose")
                poses[side][name] = {
                    "valid": bool(_attr_or_item(tracked, "is_valid", False)),
                    "position": _vec3(_attr_or_item(pose, "position")),
                    "orientation_xyzw": _quat_xyzw(_attr_or_item(pose, "orientation")),
                }
        print("[PICO-INPUT] " + json.dumps({
            "body_ready": body_ready,
            "controllers": controller,
            "controller_poses": poses,
        }, sort_keys=True), flush=True)

    def get_control_commands(self) -> list[str]:
        return self._client.get_control_commands()

    def send_gui_state(self, state: str) -> None:
        """Set the web client's Play state ("stopped" -> Play enabled; patched client only)."""
        self._client.send_gui_message({"type": "teleop_state", "message": {"state": state}})

    @property
    def disconnected(self) -> bool:
        return self._disconnected.is_set()

    def clear_disconnect(self) -> None:
        with self._lock:
            self._disconnected.clear()
            self._last_new_data_time = time.monotonic()
            self._last_stamp_ns = None
            self._fps_ema = 0.0

    def get_timestamp_ns(self) -> int:
        sample = self.get_latest()
        return int(sample["timestamp_ns"]) if sample else 0

    def _store_body_sample(
        self, body_poses: np.ndarray | None, poll_started_ns: int, capture_ns: int | None
    ) -> dict[str, Any] | None:
        # Both available clocks use host-monotonic nanoseconds. DeviceIO's
        # untimestamped live wrapper falls back to the start of the SDK poll.
        capture_ns = capture_ns if isinstance(capture_ns, int) and capture_ns > 0 else None
        stamp_ns = capture_ns or poll_started_ns
        with self._lock:
            if min(stamp_ns, poll_started_ns) <= self._body_poll_cutoff_ns:
                return None
            age_ns = time.monotonic_ns() - stamp_ns
            new_capture = capture_ns is None or capture_ns > self._last_capture_ns
            newer_sample = self._last_stamp_ns is None or stamp_ns > self._last_stamp_ns
            if body_poses is None or not 0 <= age_ns <= self.MAX_BODY_FRAME_AGE_NS:
                self._latest = None
            elif new_capture and newer_sample:
                previous = self._last_stamp_ns
                device_dt = (stamp_ns - previous) * 1e-9 if previous is not None else 0.0
                if device_dt > 0:
                    inst = 1.0 / device_dt
                    self._fps_ema = inst if self._fps_ema == 0.0 else 0.9 * self._fps_ema + 0.1 * inst
                self._last_stamp_ns = stamp_ns
                if capture_ns is not None:
                    self._last_capture_ns = capture_ns
                self._last_new_data_time = time.monotonic()
                if self._disconnected.is_set():
                    logger.info("[IsaacTeleopReader] Fresh data received, connection restored")
                    self._disconnected.clear()
                self._latest = {
                    "body_poses_np": body_poses,
                    "timestamp_realtime": time.time(),
                    "timestamp_monotonic": stamp_ns * 1e-9,
                    "timestamp_ns": stamp_ns,
                    "dt": device_dt,
                    "fps": self._fps_ema,
                }
                return self._latest

            if (time.monotonic() - self._last_new_data_time > self.STALE_TIMEOUT
                    and not self._disconnected.is_set()):
                logger.warning("[IsaacTeleopReader] No fresh full-body pose for %.1fs", self.STALE_TIMEOUT)
                self._disconnected.set()
            return None

    def _run(self) -> None:
        last_report = time.time()
        _retry_at = 0.0
        while not self._stop.is_set():
            if self._client._exit_stack is None:  # noqa: SLF001
                now = time.monotonic()
                if now >= _retry_at:
                    _retry_at = now + self.SESSION_RETRY_INTERVAL
                    try:
                        self._client.start_streaming()
                    except Exception:
                        logger.exception("[IsaacTeleopReader] session retry failed")
                if self._client._exit_stack is None:  # noqa: SLF001
                    time.sleep(self._period)
                    continue
            try:
                raw = self._client._get_tracker_data()  # noqa: SLF001
            except Exception:
                logger.exception("[IsaacTeleopReader] DeviceIO update failed")
                raw = None

            controller = _build_controller_dict(raw)
            with self._ctrl_lock:
                self._latest_controller = controller
            tracked = raw or {}
            body_poses = _body_data_to_24x7(tracked.get("full_body"))
            if self._inspire is not None:
                self._inspire.update(raw)
            if self._dex3 is not None:
                self._dex3.update(raw)
            if _TRACK_DIAG.ACTIVE is not None:
                _TRACK_DIAG.ACTIVE.observe(raw, body_poses)
            sample = self._store_body_sample(
                body_poses,
                tracked["poll_started_ns"] if raw is not None else time.monotonic_ns(),
                tracked.get("body_capture_ns"),
            )
            self._report_controller_inputs(controller, body_ready=sample is not None, raw=raw)

            now = time.time()
            if sample is not None and now - last_report >= 5.0:
                logger.info(
                    "[IsaacTeleopReader] dt: %.2f ms, fps: %.2f (%s)",
                    sample["dt"] * 1000.0,
                    sample["fps"],
                    "SDK capture clock" if tracked.get("body_capture_ns") else "host poll clock",
                )
                last_report = now

            time.sleep(self._period)

