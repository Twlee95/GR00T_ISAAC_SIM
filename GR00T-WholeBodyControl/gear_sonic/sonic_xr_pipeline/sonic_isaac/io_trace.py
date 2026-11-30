"""Opt-in, bounded I/O evidence; never repairs input or changes control gates.

JSONL is separate from the training dataset and records invalid input as well.
The first observable PICO boundary here is the server's DeviceIO API, NOT the
headset's XRFrame or its network payload. Those remain explicitly unobserved.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import time

import numpy as np


def json_value(value):
    """Strict JSON; nonfinite measurements are null, not fabricated zeros."""
    if isinstance(value, np.ndarray):
        return json_value(value.tolist())
    if isinstance(value, np.generic):
        return json_value(value.item())
    if isinstance(value, dict):
        return {str(k): json_value(v) for k, v in value.items()}
    if isinstance(value, (tuple, list)):
        return [json_value(v) for v in value]
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def compare_arrays(left, right, *, atol=1e-6):
    if left is None or right is None:
        return {"status": "unavailable"}
    a, b = np.asarray(left), np.asarray(right)
    if a.shape != b.shape:
        return {"status": "shape_mismatch", "left_shape": list(a.shape), "right_shape": list(b.shape)}
    finite = np.isfinite(a) & np.isfinite(b)
    error = np.abs(a.astype(np.float64) - b.astype(np.float64))
    return {"status": "compared", "shape": list(a.shape),
            "equal": bool(np.array_equal(a, b, equal_nan=True)),
            "all_finite": bool(finite.all()),
            "within_atol": bool(finite.all() and np.all(error <= atol)),
            "max_abs_error": float(error[finite].max()) if finite.any() else None,
            "atol": atol}


def pose_summary(raw, previous=None):
    if raw is None:
        return {"status": "unavailable"}
    raw = np.asarray(raw)
    out = {"shape": list(raw.shape), "finite_values": int(np.isfinite(raw).sum()),
           "total_values": int(raw.size)}
    if raw.shape == (24, 7) and np.isfinite(raw).all():
        out.update(
            max_distance_from_pelvis_m=float(np.linalg.norm(raw[:, :3] - raw[0, :3], axis=1).max()),
            position_range_m=np.ptp(raw[:, :3], axis=0),
            quaternion_component_range=np.ptp(raw[:, 3:], axis=0),
            distinct_joint_positions=int(len(np.unique(raw[:, :3], axis=0))),
            distinct_joint_quaternion_representations=int(len(np.unique(raw[:, 3:], axis=0))),
        )
        if previous is not None and np.asarray(previous).shape == (24, 7) and np.isfinite(previous).all():
            old = np.asarray(previous, dtype=np.float64)
            out["max_joint_displacement_since_previous_logged_sample_m"] = float(
                np.linalg.norm(raw[:, :3] - old[:, :3], axis=1).max())
            norm0, norm1 = np.linalg.norm(old[:, 3:], axis=1), np.linalg.norm(raw[:, 3:], axis=1)
            if np.all(norm0 > 1e-6) and np.all(norm1 > 1e-6):
                dot = np.sum(old[:, 3:] * raw[:, 3:].astype(np.float64), axis=1) / (norm0 * norm1)
                out["max_joint_rotation_since_previous_logged_sample_deg"] = float(
                    np.degrees(2 * np.arccos(np.clip(np.abs(dot), 0, 1))).max())
    out["change_since_previous_logged_sample"] = compare_arrays(previous, raw)
    return out


def decode_pose_packet(message):
    """Inspect the exact bytes sent by the existing official v3 wire packer."""
    if not message.startswith(b"pose") or len(message) < 1284:
        raise ValueError("Not a complete pose packet")
    header = json.loads(message[4:1284].rstrip(b"\0"))
    types = {"f32": "<f4", "f64": "<f8", "i64": "<i8", "i32": "<i4", "u8": "u1", "bool": "?"}
    offset, fields = 1284, {}
    for field in header["fields"]:
        dtype = np.dtype(types[field["dtype"]])
        shape = tuple(field["shape"])
        count = math.prod(shape)
        if count < 0 or offset + count * dtype.itemsize > len(message):
            raise ValueError("Truncated pose field")
        fields[field["name"]] = np.frombuffer(message, dtype=dtype, count=count, offset=offset).reshape(shape).copy()
        offset += count * dtype.itemsize
    if offset != len(message):
        raise ValueError("Unparsed pose bytes")
    return header, fields


class IOTrace:
    """At most max_samples per stage, sampled at interval_s; no background work."""

    def __init__(self, directory, *, interval_s=1.0, max_samples=60):
        if interval_s <= 0 or max_samples < 1:
            raise ValueError("Invalid trace sampling limits")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=False)
        self.path = self.directory / "python.jsonl"
        self._stream = self.path.open("x", encoding="utf8")
        self._interval = interval_s
        self._limit = max_samples
        self._samples = {}
        self._previous = {}
        self._first_sequences = {}
        self._warned = False
        self.emit("trace_metadata", {
            "pico_browser_xrframe": "UNOBSERVED: native DeviceIO is the first captured server boundary",
            "correlation": "XR GraphTime/frame_id for conversion; pose frame_index for publication; local LowState sequence plus DDS LowCmd receive sequence for simulation",
            "policy_input_selection": "A published pose is not proof the policy consumed that pose; consult policy trace",
            "sampling": {"interval_s": interval_s, "max_samples_per_stage": max_samples},
            "nan_encoding": "null; summaries retain finite counts", "control_behavior": "unchanged",
        })

    def due(self, stage):
        count, stamp = self._samples.get(stage, (0, -math.inf))
        return self._stream is not None and count < self._limit and time.monotonic() - stamp >= self._interval

    def emit(self, stage, data, *, selected=False, **ids):
        count, _ = self._samples.get(stage, (0, 0))
        if self._stream is None or count >= self._limit or (not selected and not self.due(stage)):
            return False
        try:
            row = {"stage": stage, "host_monotonic_ns": time.monotonic_ns(), **ids, "data": data}
            self._stream.write(json.dumps(json_value(row), allow_nan=False, separators=(",", ":")) + "\n")
            self._stream.flush()
            count, _ = self._samples.get(stage, (0, 0))
            self._samples[stage] = count + 1, time.monotonic()
            return True
        except Exception as exc:
            if not self._warned:
                print(f"[IO-TRACE] diagnostic write failed (control unchanged): {exc}", flush=True)
                self._warned = True
            self.close()
            return False

    def input_sample(self, sample, boundary, publication, *, reset_epoch, policy_generation):
        if not self.due("xr_to_smpl"):
            return
        boundary = boundary or {"status": "unavailable"}
        native = boundary.get("native_raw")
        pos, quat = boundary.get("tensor_positions"), boundary.get("tensor_orientations")
        tensor = np.concatenate((pos, quat), axis=1) if pos is not None and quat is not None else None
        raw = sample["raw"]
        smpl_ran = bool(publication.get("smpl", {}).get("valid", False))
        smpl = publication.get("smpl", {})
        details = {
            "deviceio_boundary": boundary,
            "native_summary": pose_summary(native, self._previous.get("native")),
            "raw_24x7": raw, "raw_valid": sample["valid"],
            "raw_summary": pose_summary(raw, self._previous.get("raw")),
            "native_to_tensor": compare_arrays(native, tensor),
            "native_valid_to_tensor": compare_arrays(boundary.get("native_valid"), boundary.get("tensor_valid"), atol=0),
            "tensor_to_raw": compare_arrays(tensor, raw, atol=0),
            "smpl": {"status": "converted" if smpl_ran else "not_produced",
                     "reason": publication.get("reason"),
                     "values": smpl if smpl_ran else None,
                     "body_pose_change_since_previous_logged_sample": compare_arrays(
                         self._previous.get("smpl_body_pose"), smpl.get("body_pose") if smpl_ran else None)},
            "pose_publication": {k: v for k, v in publication.items() if k != "smpl"},
            "controllers": sample["controllers"],
        }
        if self.emit("xr_to_smpl", details, frame_id=int(sample["frame_id"]),
                     host_poll_ns=int(sample["host_poll_ns"]), reset_epoch=reset_epoch,
                     policy_generation=policy_generation):
            for key, value in (("native", native), ("raw", raw)):
                if value is not None:
                    self._previous[key] = np.asarray(value).copy()
            if smpl_ran:
                self._previous["smpl_body_pose"] = np.asarray(smpl["body_pose"]).copy()
            native_info, raw_info = details["native_summary"], details["raw_summary"]
            print(f"[IO-TRACE] frame={sample['frame_id']} "
                  f"native_distinct_positions={native_info.get('distinct_joint_positions')}/24 "
                  f"native_extent_m={native_info.get('max_distance_from_pelvis_m')} "
                  f"raw_extent_m={raw_info.get('max_distance_from_pelvis_m')} "
                  f"raw_motion_m={raw_info.get('max_joint_displacement_since_previous_logged_sample_m')} "
                  f"SMPL={details['smpl']['status']} reason={publication.get('reason')} "
                  f"ZMQ_sent={publication['pose_sent']}", flush=True)

    def pose_packet(self, fields, message, *, source_frame_id, source_timestamp_ns, reference_window=None):
        if not self.due("zmq_publish"):
            return
        try:
            header, decoded = decode_pose_packet(message)
            comparisons = {name: compare_arrays(fields.get(name), value) for name, value in decoded.items()}
            self.emit("zmq_publish", {"status": "socket_send_returned", "header": header,
                      "fields": decoded, "pack_roundtrip": comparisons,
                      "reference_window": reference_window,
                      "consumer_receipt": "unconfirmed: consult policy trace"},
                      source_frame_id=source_frame_id, source_timestamp_ns=source_timestamp_ns)
        except Exception as exc:
            self.emit("zmq_publish", {"status": "diagnostic_decode_error", "error": str(exc)})

    def simulation_step(self, *, request_seq, policy_generation, command_frame, substeps, pre, post, interval, sim_time):
        if not self.select_sequence("dds_to_simulation", policy_generation, request_seq):
            return
        comparisons = [
            {field: compare_arrays(command_frame[field], sub["body"][field], atol=0)
             for field in ("q", "dq", "kp", "kd", "tau")}
            for sub in substeps
        ]
        if self.emit("dds_to_simulation", {
            "dds_received_body_command": command_frame, "applied_substeps": substeps,
            "dds_to_substep_targets": comparisons, "pre": pre["robot"], "post": post["robot"],
            "joint_position_change": post["robot"]["joint_position"] - pre["robot"]["joint_position"],
            "dds_q_change_since_previous_logged_sample": compare_arrays(self._previous.get("dds_q"), command_frame["q"]),
            "note": "Target q and measured q are different physical quantities; PD/mapping/float32/clipping are explicit in substeps",
        }, selected=True, request_seq=int(request_seq), policy_generation=policy_generation, interval=interval, sim_time=sim_time):
            self._previous["dds_q"] = np.asarray(command_frame["q"]).copy()

    def select_sequence(self, stage, generation, sequence):
        selected = self.wants_sequence(stage, generation, sequence)
        key = stage, generation
        if key not in self._first_sequences:
            self._first_sequences[key] = int(sequence)
        return selected

    def wants_sequence(self, stage, generation, sequence):
        if self._stream is None or self._samples.get(stage, (0, 0))[0] >= self._limit:
            return False
        return (stage, generation) not in self._first_sequences or int(sequence) % 50 == 0

    def command_reply(self, request_seq, policy_generation, command_frame):
        if self.select_sequence("dds_received", policy_generation, request_seq):
            self.emit("dds_received", {
                "status": "fresh_lowcmd" if command_frame is not None else "no_fresh_lowcmd",
                "body_command": command_frame,
                "simulation_application": "not yet applied; consult dds_to_simulation for the same request_seq",
            }, selected=True, request_seq=int(request_seq), policy_generation=policy_generation)

    def close(self):
        stream, self._stream = self._stream, None
        if stream is not None:
            try:
                stream.close()
            except OSError:
                # TextIOWrapper.close may retry a failed flush. Diagnostics
                # must not propagate that error into robot/simulator control.
                pass
