"""Capture body/controllers from Isaac Lab's existing Kit OpenXR session.

No CloudXR launcher or second OpenXR session is created here. The hooks extend
the proven Isaac Lab retargeting graph and are confined to this process.
"""
from __future__ import annotations

import copy
from collections import OrderedDict
import operator
import threading
import time
import numpy as np


PICO_JOINT_NAMES = (
    "pelvis", "left_hip", "right_hip", "spine1", "left_knee", "right_knee",
    "spine2", "left_ankle", "right_ankle", "spine3", "left_foot", "right_foot",
    "neck", "left_collar", "right_collar", "head", "left_shoulder",
    "right_shoulder", "left_elbow", "right_elbow", "left_wrist", "right_wrist",
    "left_hand", "right_hand",
)


def empty_controller() -> dict:
    return {
        "available": False,
        "grip_position": np.full(3, np.nan, np.float32),
        "grip_orientation": np.full(4, np.nan, np.float32),
        "grip_valid": False,
        "aim_position": np.full(3, np.nan, np.float32),
        "aim_orientation": np.full(4, np.nan, np.float32),
        "aim_valid": False,
        "trigger": np.float32(np.nan), "squeeze": np.float32(np.nan),
        "thumbstick": np.full(2, np.nan, np.float32),
        "primary_click": False, "secondary_click": False,
        "menu_click": False, "thumbstick_click": False,
    }


def controller_snapshot(group, indices) -> dict:
    """Copy a ControllerInput group; missing tracking is explicitly marked."""
    out = empty_controller()
    if group is None or bool(getattr(group, "is_none", False)):
        return out
    out["available"] = True
    for name, enum_name in (
        ("grip_position", "GRIP_POSITION"),
        ("grip_orientation", "GRIP_ORIENTATION"),
        ("aim_position", "AIM_POSITION"),
        ("aim_orientation", "AIM_ORIENTATION"),
    ):
        out[name] = np.array(group[getattr(indices, enum_name)], np.float32, copy=True)
    for name, enum_name in (
        ("grip_valid", "GRIP_IS_VALID"), ("aim_valid", "AIM_IS_VALID"),
        ("primary_click", "PRIMARY_CLICK"), ("secondary_click", "SECONDARY_CLICK"),
        ("menu_click", "MENU_CLICK"), ("thumbstick_click", "THUMBSTICK_CLICK"),
    ):
        out[name] = bool(np.asarray(group[getattr(indices, enum_name)]).item())
    out["trigger"] = np.float32(np.asarray(group[indices.TRIGGER_VALUE]).item())
    out["squeeze"] = np.float32(np.asarray(group[indices.SQUEEZE_VALUE]).item())
    out["thumbstick"] = np.array([
        np.asarray(group[indices.THUMBSTICK_X]).item(),
        np.asarray(group[indices.THUMBSTICK_Y]).item(),
    ], np.float32)
    return out


def frame_timing(session, returned_ns: int) -> dict:
    """Use the returned frame's host poll clock, not its retrieval time.

    Installed TeleopSession._execute_step_request calls monotonic_ns() after
    DeviceIO update/poll and places it in GraphTime.real_time_ns. Both sync and
    pipelined return paths assign the corresponding context to last_context.
    If only request age exists, subtract it conservatively from retrieval time;
    never make an unknown-age result look newly sampled.
    """
    context = getattr(session, "last_context", None)
    graph = getattr(context, "graph_time", None)
    candidate = getattr(graph, "real_time_ns", None)
    info = getattr(session, "last_step_info", None)
    age = getattr(info, "returned_age_s", None)
    age = float(age) if age is not None else np.nan
    available = candidate is not None and 0 < int(candidate) <= int(returned_ns)
    estimated = False
    poll_ns = -1
    if available:
        poll_ns = int(candidate)
    elif np.isfinite(age) and age >= 0:
        poll_ns = int(returned_ns) - int(age * 1e9)
        estimated = poll_ns > 0
        if not estimated:
            poll_ns = -1
    return {
        "host_poll_ns": np.int64(poll_ns),
        "host_return_ns": np.int64(returned_ns),
        "host_poll_timestamp_available": bool(available),
        "host_poll_timestamp_estimated": bool(estimated),
        "retarget_age_s": np.float64(age),
    }


def existing_source(pipeline, source_type, *, required=False):
    """Find one existing raw source without creating a duplicate tracker.

    Outputs can reference a source several times; deduplicate by identity.
    Ambiguous graphs must be resolved explicitly, not selected by leaf order.
    """
    sources = {id(node): node for node in pipeline.get_leaf_nodes()
               if isinstance(node, source_type)}
    if len(sources) > 1:
        raise RuntimeError(f"Multiple {source_type.__name__} nodes in the existing XR graph; cannot choose an input source safely")
    if not sources and required:
        raise RuntimeError(f"Existing Demo XR graph has no {source_type.__name__}; refusing to create a separate controller tracker")
    return next(iter(sources.values()), None)


def demo_controller_source(pipeline, source_type):
    """Resolve the raw source feeding Demo actions, not SDK button polling.

    TeleopSessionLifecycle.start wraps the user's graph as its ``action``
    output and adds a separate ``_button_controllers`` source. Follow the
    action selector's graph lineage so auxiliary trackers cannot be mistaken
    for the original source. Unwrapped single-source test graphs also work.
    """
    visited = set()
    current = pipeline
    while True:
        if id(current) in visited:
            raise RuntimeError("Cycle in Demo action graph lineage")
        visited.add(id(current))
        selector = getattr(current, "output_mapping", {}).get("action")
        if selector is None:
            return existing_source(current, source_type, required=True)
        current = selector.module


class XRSource:
    """Install before creating/entering the Isaac Teleop device; close afterward."""
    _BODY = "_sonic_archive_body"
    _LEFT = "_sonic_archive_left"
    _RIGHT = "_sonic_archive_right"
    _TRACE_BUFFER_LIMIT = 128

    def __init__(self, trace_inputs: bool = False):
        self._installed = False
        self._latest = {}
        self._seen = None
        self._counter = 0
        self._trace_inputs = bool(trace_inputs)
        self._trace_lock = threading.Lock()
        self._trace_frames = OrderedDict()
        self._trace_hooks = []
        self._trace_active = False
        self._trace_hook_error = None

    @staticmethod
    def _context_timestamp(context):
        """Only exact integer graph clocks can identify a compute result."""
        candidate = getattr(getattr(context, "graph_time", None), "real_time_ns", None)
        if candidate is None or isinstance(candidate, (bool, np.bool_)):
            return None
        try:
            timestamp = operator.index(candidate)
        except TypeError:
            return None
        return timestamp if timestamp > 0 else None

    @staticmethod
    def _empty_boundary(timestamp, status):
        return {
            "graph_time_ns": timestamp, "status": status,
            "native_raw": None, "native_valid": None,
            "native_status": "unavailable",
            "tensor_positions": None, "tensor_orientations": None,
            "tensor_valid": None, "tensor_status": "unavailable",
        }

    @staticmethod
    def _capture_native_boundary(inputs, record):
        """Detach DeviceIO values before the SDK converter sees this input.

        Missing native data remains absent; SDK fallback zero tensors are not
        evidence that DeviceIO supplied a skeleton. Float64 keeps the native
        Python values for comparison with the converter's float32 tensors.
        """
        tracked = inputs["deviceio_full_body"][0]
        pose = None if tracked is None else tracked.data
        if pose is None:
            record["native_status"] = "absent"
            return
        if pose.joints is None:
            record["native_status"] = "joints_absent"
            return
        raw = np.empty((24, 7), dtype=np.float64)
        valid = np.empty(24, dtype=np.uint8)
        for index in range(24):
            joint = pose.joints.joints(index)
            position, orientation = joint.pose.position, joint.pose.orientation
            raw[index] = (position.x, position.y, position.z,
                          orientation.x, orientation.y, orientation.z, orientation.w)
            valid[index] = bool(joint.is_valid)
        record.update(native_raw=raw, native_valid=valid, native_status="present")

    @staticmethod
    def _capture_tensor_boundary(outputs, output_name, indices, record):
        group = outputs.get(output_name)
        if group is None or bool(getattr(group, "is_none", False)):
            record["tensor_status"] = "absent"
            return
        positions = np.array(group[indices.JOINT_POSITIONS], copy=True)
        orientations = np.array(group[indices.JOINT_ORIENTATIONS], copy=True)
        valid = np.array(group[indices.JOINT_VALID], copy=True)
        if positions.shape != (24, 3) or orientations.shape != (24, 4) or valid.shape != (24,):
            raise ValueError(f"Unexpected SDK body tensor shapes: {positions.shape}, {orientations.shape}, {valid.shape}")
        record.update(tensor_positions=positions, tensor_orientations=orientations,
                      tensor_valid=valid, tensor_status="present")

    def _wrap_body_compute(self, source, indices):
        """Wrap only this graph's body instance, before session compilation."""
        if any(item[0] is source for item in self._trace_hooks):
            return
        original = source._compute_fn
        had_instance_attribute = "_compute_fn" in vars(source)
        original_attribute = vars(source).get("_compute_fn")

        def compute_with_boundary(inputs, outputs, context):
            record = None
            # Diagnostics must never prevent the original converter from
            # running, change its arguments, or swallow its own exceptions.
            try:
                timestamp = self._context_timestamp(context)
                if timestamp is not None:
                    record = self._empty_boundary(timestamp, "matched")
                    try:
                        self._capture_native_boundary(inputs, record)
                    except Exception as error:
                        record["native_status"] = "capture_error"
                        record["native_error"] = f"{type(error).__name__}: {error}"[:300]
            except Exception:
                pass
            result = original(inputs, outputs, context)
            if record is not None:
                try:
                    try:
                        self._capture_tensor_boundary(outputs, source.FULL_BODY, indices, record)
                    except Exception as error:
                        record["tensor_status"] = "capture_error"
                        record["tensor_error"] = f"{type(error).__name__}: {error}"[:300]
                    with self._trace_lock:
                        if self._trace_active:
                            if timestamp in self._trace_frames:
                                # Reused clocks cannot establish a unique
                                # native/output pairing; never guess.
                                record = self._empty_boundary(timestamp, "ambiguous_compute_timestamp")
                            self._trace_frames[timestamp] = record
                            while len(self._trace_frames) > self._TRACE_BUFFER_LIMIT:
                                self._trace_frames.popitem(last=False)
                except Exception:
                    pass
            return result

        source._compute_fn = compute_with_boundary
        self._trace_hooks.append((source, had_instance_attribute, original_attribute, compute_with_boundary))

    def _returned_boundary(self, session):
        """Select only the exact returned context, including pipelined returns."""
        try:
            timestamp = self._context_timestamp(getattr(session, "last_context", None))
            if timestamp is None:
                return self._empty_boundary(None, "returned_timestamp_unavailable")
            with self._trace_lock:
                record = self._trace_frames.pop(timestamp, None)
            if record is not None:
                return record
            record = self._empty_boundary(timestamp, "missing_matching_compute")
            if self._trace_hook_error is not None:
                record["hook_error"] = self._trace_hook_error
            return record
        except Exception as error:
            record = self._empty_boundary(None, "capture_error")
            record["error"] = f"{type(error).__name__}: {error}"[:300]
            return record

    @staticmethod
    def empty_sample() -> dict:
        return {
            "raw": np.full((24, 7), np.nan, np.float32),
            "valid": np.zeros(24, np.uint8),
            "controllers": {"left": empty_controller(), "right": empty_controller()},
            "host_poll_ns": np.int64(-1), "host_wall_ns": np.int64(-1),
            "host_return_ns": np.int64(-1),
            "host_poll_timestamp_available": False,
            "host_poll_timestamp_estimated": False,
            "retarget_age_s": np.float64(np.nan),
            "frame_id": np.int64(-1), "xr_capture_ns": np.int64(-1),
            "xr_capture_available": False,
        }

    @staticmethod
    def metadata() -> dict:
        return {
            "pico_joint_names": list(PICO_JOINT_NAMES),
            "raw_columns": ["x", "y", "z", "qx", "qy", "qz", "qw"],
            "raw_reference": "DeviceIO/OpenXR base space, unchanged; runtime-selected origin",
            "raw_units": "metres; unit quaternion xyzw",
            "timing": "host_poll_ns is returned frame GraphTime.real_time_ns (host monotonic after DeviceIO poll), NOT headset capture time; host_return_ns is retrieval time",
            "timing_fallback": "if graph time absent, subtract returned_age_s from host_return_ns conservatively and mark estimated; if both absent host_poll_ns=-1",
            "xr_capture_timestamp_available": False,
            "controller_capture": "unchanged raw outputs of the existing Demo ControllersSource; no additional ControllerTracker",
            "validity": "raw SDK validity bits are preserved, not proof of anatomical plausibility or actual device capture freshness",
        }

    def install_capture(self):
        if self._installed:
            return self
        from isaaclab_teleop.session_lifecycle import TeleopSessionLifecycle
        from isaacteleop.retargeting_engine.deviceio_source_nodes import FullBodySource, ControllersSource
        from isaacteleop.retargeting_engine.interface import OutputCombiner
        from isaacteleop.retargeting_engine.tensor_types import FullBodyInputIndex, ControllerInputIndex
        from isaacteleop.teleop_session_manager import TeleopSession

        if getattr(TeleopSessionLifecycle, "_sonic_archive_hook_owner", None) is not None:
            raise RuntimeError("Another XRSource capture is already installed in this process")
        self._lifecycle_type = TeleopSessionLifecycle
        self._session_type = TeleopSession
        self._original_start = TeleopSessionLifecycle._try_start_session
        self._original_step = TeleopSession.step
        owner = self

        def start_with_capture(lifecycle):
            if lifecycle._pipeline is not None and getattr(lifecycle, "_sonic_archive_owner", None) is not owner:
                previous = lifecycle._pipeline
                controllers = demo_controller_source(previous, ControllersSource)
                source = existing_source(previous, FullBodySource)
                if source is None:
                    source = FullBodySource(name=owner._BODY)
                if owner._trace_inputs:
                    try:
                        owner._wrap_body_compute(source, FullBodyInputIndex)
                    except Exception as error:
                        owner._trace_hook_error = f"{type(error).__name__}: {error}"[:300]
                # GraphExecutable/OutputCombiner exposes output_types();
                # output_spec() belongs to leaf BaseRetargeter implementations.
                outputs = {name: previous.output(name) for name in previous.output_types()}
                outputs.update({
                    owner._BODY: source.output(FullBodySource.FULL_BODY),
                    owner._LEFT: controllers.output(ControllersSource.LEFT),
                    owner._RIGHT: controllers.output(ControllersSource.RIGHT),
                })
                lifecycle._pipeline = OutputCombiner(outputs)
                lifecycle._sonic_archive_owner = owner
            return owner._original_start(lifecycle)

        def step_and_capture(session, *args, **kwargs):
            result = owner._original_step(session, *args, **kwargs)
            # Capture on the caller thread after the matching retargeter result.
            # Polling the tracker independently here would mix different frames.
            if owner._BODY not in result:
                return result
            info = getattr(session, "last_step_info", None)
            frame_id = getattr(info, "returned_frame_id", None)
            if frame_id is None:
                frame_id = getattr(session, "frame_count", None)
            if frame_id is None:
                owner._counter += 1
                frame_id = owner._counter
            key = (id(session), int(frame_id))
            if owner._latest.get("_key") == key:
                return result
            snapshot = owner.empty_sample()
            snapshot.update({
                **frame_timing(session, time.monotonic_ns()),
                "host_wall_ns": np.int64(time.time_ns()),
                "frame_id": np.int64(frame_id), "_key": key,
            })
            body = result.get(owner._BODY)
            if body is not None and not bool(getattr(body, "is_none", False)):
                pos = np.array(body[FullBodyInputIndex.JOINT_POSITIONS], np.float32, copy=True)
                quat = np.array(body[FullBodyInputIndex.JOINT_ORIENTATIONS], np.float32, copy=True)
                valid = np.array(body[FullBodyInputIndex.JOINT_VALID], np.uint8, copy=True)
                if pos.shape != (24, 3) or quat.shape != (24, 4) or valid.shape != (24,):
                    raise RuntimeError(f"Unexpected PICO schema: {pos.shape}, {quat.shape}, {valid.shape}")
                snapshot["raw"] = np.concatenate((pos, quat), axis=1)
                snapshot["valid"] = valid
            snapshot["controllers"] = {
                "left": controller_snapshot(result.get(owner._LEFT), ControllerInputIndex),
                "right": controller_snapshot(result.get(owner._RIGHT), ControllerInputIndex),
            }
            if owner._trace_inputs:
                snapshot["io_boundary"] = owner._returned_boundary(session)
            owner._latest = snapshot
            return result

        self._start_hook = start_with_capture
        self._step_hook = step_and_capture
        TeleopSessionLifecycle._sonic_archive_hook_owner = self
        TeleopSessionLifecycle._try_start_session = self._start_hook
        TeleopSession.step = self._step_hook
        self._trace_active = self._trace_inputs
        self._installed = True
        return self

    def get_snapshot(self, device) -> dict | None:
        lifecycle = getattr(device, "_session_lifecycle", None)
        session = getattr(lifecycle, "_session", None)
        key = self._latest.get("_key")
        if session is None or key is None or key[0] != id(session) or key == self._seen:
            return None
        self._seen = key
        return copy.deepcopy({k: v for k, v in self._latest.items() if not k.startswith("_")})

    def close(self):
        """Restore only hooks still owned by this instance; device must be closed first."""
        if not self._installed:
            return
        if self._lifecycle_type._try_start_session is self._start_hook:
            self._lifecycle_type._try_start_session = self._original_start
        if self._session_type.step is self._step_hook:
            self._session_type.step = self._original_step
        if getattr(self._lifecycle_type, "_sonic_archive_hook_owner", None) is self:
            del self._lifecycle_type._sonic_archive_hook_owner
        with self._trace_lock:
            self._trace_active = False
            self._trace_frames.clear()
        for source, had_attribute, original_attribute, hook in self._trace_hooks:
            if vars(source).get("_compute_fn") is hook:
                if had_attribute:
                    source._compute_fn = original_attribute
                else:
                    del source._compute_fn
        self._trace_hooks.clear()
        self._installed = False
        self._latest.clear()
