"""Incremental, lossless HDF5 recording for manually labelled episodes.

One recorder owns one new file. Each episode contains ``frames/<nested path>``
datasets whose first axis is time. ``committed_frames`` is the number of complete
frames; readers must ignore any rows beyond that count after an interrupted write.
No sensor values are repaired, cast, or inferred, and task outcomes are supplied
by the caller. Include units, coordinate-frame definitions, and the task prompt
in the run/episode metadata; those JSON mappings are preserved verbatim.

The default flush interval is ten frames. Explicit ``flush()``, episode boundaries,
and ``close()`` also flush. HDF5 flush is not a guarantee against power loss; use a
flush interval of one when each complete frame needs prompt visibility on disk.
"""

from __future__ import annotations

import json
import math
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import h5py
import numpy as np


OUTCOMES = frozenset({"unknown", "success", "failure", "aborted"})
_NUMERIC_KINDS = frozenset("biufc")


class RecordingError(RuntimeError):
    """A partial append failed; ``recovery`` describes its complete prefix."""

    def __init__(self, message: str, recovery: dict[str, Any]) -> None:
        super().__init__(message)
        self.recovery = recovery


def _metadata_json(metadata: Mapping[str, Any] | None) -> str:
    if metadata is not None and not isinstance(metadata, Mapping):
        raise TypeError("metadata must be a JSON-compatible mapping or None")
    # NaN is allowed in measurement arrays, but is not a standard JSON value.
    return json.dumps(dict(metadata or {}), allow_nan=False, sort_keys=True)


def _flatten(frame: Mapping[str, Any], check_types: bool = True) -> dict[str, np.ndarray]:
    """Validate every leaf without touching the HDF5 file.

    ``check_types=False`` skips only the per-leaf HDF5 dtype probe; callers must then
    compare the result against an already validated schema (``append_many``).
    """
    if not isinstance(frame, Mapping) or not frame:
        raise ValueError("frame must be a nonempty nested mapping")
    flattened: dict[str, np.ndarray] = {}

    def visit(mapping: Mapping[str, Any], prefix: str) -> None:
        if not mapping:
            raise ValueError(f"empty mapping at {prefix!r} would omit a field")
        for key, value in mapping.items():
            if (
                not isinstance(key, str)
                or not key
                or key in {".", ".."}
                or "/" in key
                or "\x00" in key
            ):
                raise ValueError(f"invalid frame field name: {key!r}")
            path = f"{prefix}/{key}" if prefix else key
            if isinstance(value, Mapping):
                visit(value, path)
                continue
            if np.ma.isMaskedArray(value):
                raise TypeError(
                    f"{path}: supply raw values and an explicit validity field "
                    "instead of a masked array"
                )
            array = np.asarray(value)
            if not check_types:
                flattened[path] = array
                continue
            if array.dtype.kind not in _NUMERIC_KINDS:
                raise TypeError(f"{path}: expected numeric data, got {array.dtype}")
            if array.ndim > 31:
                raise ValueError(f"{path}: HDF5 supports at most 31 frame axes")
            try:
                h5type = h5py.h5t.py_create(array.dtype, logical=True)
                h5type.close()
            except (TypeError, ValueError) as exc:
                raise TypeError(f"{path}: unsupported HDF5 dtype {array.dtype}") from exc
            flattened[path] = array

    visit(frame, "")
    return dict(sorted(flattened.items()))


def _chunk_shape(shape: tuple[int, ...], itemsize: int) -> tuple[int, ...]:
    # One frame at a time, bounded spatial chunks even for large camera images.
    dimensions = [max(1, dimension) for dimension in shape]
    while dimensions and math.prod(dimensions) * itemsize > 1024 * 1024:
        axis = max(range(len(dimensions)), key=dimensions.__getitem__)
        dimensions[axis] = max(1, (dimensions[axis] + 1) // 2)
    return (1, *dimensions)


class EpisodeRecorder:
    """Write a new run file using exclusive creation (HDF5 mode ``x``).

    ``start_episode(metadata)`` starts an episode with an unknown outcome.
    ``append(frame)`` returns the zero-based frame index and enforces the first
    frame's exact field set, shapes, and dtypes on every subsequent frame.
    ``end_episode(outcome, reason)`` records an explicit operator decision.
    Closing an unfinished episode marks its status interrupted and keeps the
    outcome unknown. After a write failure, end the episode before starting a
    new one; the exception and ``recovery_json`` identify the readable prefix.

    Metadata may contain ``units``, ``frame_definitions``, ``task_prompt``, and
    other experiment provenance. It must be JSON-compatible. Per-episode
    metadata supplements run metadata without silently rewriting either.
    """

    def __init__(
        self,
        file_path: str | Path,
        metadata: Mapping[str, Any] | None = None,
        flush_every: int = 10,
        allocation_block: int = 1,
    ) -> None:
        if isinstance(flush_every, bool) or not isinstance(flush_every, int) or flush_every < 1:
            raise ValueError("flush_every must be a positive integer")
        if isinstance(allocation_block, bool) or not isinstance(allocation_block, int) or allocation_block < 1:
            raise ValueError("allocation_block must be a positive integer")
        metadata_text = _metadata_json(metadata)
        self.path = Path(file_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.flush_every = flush_every
        self.allocation_block = allocation_block
        self._lock = threading.RLock()
        self._episode: h5py.Group | None = None
        self._episode_name: str | None = None
        self._schema: dict[str, tuple[tuple[int, ...], np.dtype[Any]]] = {}
        self._datasets: dict[str, h5py.Dataset] = {}
        self._committed_frames = 0
        self._episode_count = 0
        self._write_failed = False
        self._closed = False
        self._file = h5py.File(self.path, "x")
        try:
            self._file.attrs["format"] = "sonic_isaac_episode_recording"
            self._file.attrs["schema_version"] = np.int64(1)
            self._file.attrs["created_wall_time_ns"] = np.int64(time.time_ns())
            self._file.attrs["metadata_json"] = metadata_text
            self._file.attrs["flush_every"] = np.int64(flush_every)
            self._file.attrs["allocation_block"] = np.int64(allocation_block)
            self._file.attrs["status"] = "recording"
            self._file.create_group("episodes")
            self._file.flush()
        except BaseException:
            self._file.close()
            self._closed = True
            raise

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def active_episode(self) -> str | None:
        return self._episode_name

    @property
    def committed_frames(self) -> int:
        return self._committed_frames

    def _require_open(self) -> None:
        if self._closed:
            raise RuntimeError("recorder is closed")

    def start_episode(self, metadata: Mapping[str, Any] | None = None) -> str:
        metadata_text = _metadata_json(metadata)
        with self._lock:
            self._require_open()
            if self._episode is not None:
                raise RuntimeError("end the active episode before starting another")
            name = f"episode_{self._episode_count:06d}"
            episode = self._file["episodes"].create_group(name)
            self._episode = episode
            self._episode_name = name
            self._episode_count += 1
            self._schema = {}
            self._datasets = {}
            self._committed_frames = 0
            self._write_failed = False
            episode.attrs["metadata_json"] = metadata_text
            episode.attrs["started_wall_time_ns"] = np.int64(time.time_ns())
            episode.attrs["status"] = "recording"
            episode.attrs["outcome"] = "unknown"
            episode.attrs["success"] = np.bool_(False)
            episode.attrs["failure"] = np.bool_(False)
            episode.attrs["reason"] = ""
            episode.attrs["committed_frames"] = np.int64(0)
            episode.attrs["pending_frame"] = np.int64(-1)
            episode.attrs["schema_json"] = "[]"
            episode.create_group("frames")
            self._file.flush()
            return name

    def _validate_schema(self, frame: dict[str, np.ndarray]) -> None:
        if not self._schema:
            return
        expected, actual = set(self._schema), set(frame)
        if expected != actual:
            raise ValueError(
                f"frame fields changed: missing={sorted(expected - actual)}, "
                f"extra={sorted(actual - expected)}"
            )
        for path, array in frame.items():
            shape, dtype = self._schema[path]
            if array.shape != shape:
                raise ValueError(f"{path}: expected shape {shape}, got {array.shape}")
            if array.dtype != dtype:
                raise TypeError(f"{path}: expected dtype {dtype}, got {array.dtype}")

    def _create_datasets(self, frame: dict[str, np.ndarray]) -> None:
        assert self._episode is not None
        frames_group = self._episode["frames"]
        schema = []
        for path, array in frame.items():
            parent, _, leaf = path.rpartition("/")
            group = frames_group.require_group(parent) if parent else frames_group
            self._datasets[path] = group.create_dataset(
                leaf,
                shape=(0, *array.shape),
                # A zero-sized frame axis still needs a positive chunk extent.
                maxshape=(None, *(max(1, dimension) for dimension in array.shape)),
                chunks=_chunk_shape(array.shape, array.dtype.itemsize),
                dtype=array.dtype,
            )
            self._schema[path] = (array.shape, array.dtype)
            schema.append({"path": path, "shape": list(array.shape), "dtype": array.dtype.str})
        self._episode.attrs["schema_json"] = json.dumps(schema, sort_keys=True)

    def _write_field(self, path: str, value: np.ndarray, frame_index: int) -> None:
        dataset = self._datasets[path]
        if frame_index >= dataset.shape[0]:
            capacity = max(frame_index + 1, dataset.shape[0] + self.allocation_block)
            dataset.resize((capacity, *value.shape))
        dataset[frame_index] = value

    def _trim_allocated_rows(self) -> None:
        if self.allocation_block == 1:
            return
        for path, dataset in self._datasets.items():
            shape, _ = self._schema[path]
            if dataset.shape[0] != self._committed_frames:
                dataset.resize((self._committed_frames, *shape))

    def append(self, frame: Mapping[str, Any]) -> int:
        with self._lock:
            self._require_open()
            if self._episode is None:
                raise RuntimeError("start an episode before appending frames")
            if self._write_failed:
                raise RuntimeError("the last write failed; end this episode before continuing")
            # All field names, types, and shapes are checked before any mutation.
            flattened = _flatten(frame)
            self._validate_schema(flattened)
            frame_index = self._committed_frames
            field: str | None = None
            stage = "mark_pending"
            try:
                self._episode.attrs.modify("pending_frame", np.int64(frame_index))
                if not self._schema:
                    stage = "create_datasets"
                    self._create_datasets(flattened)
                stage = "write_field"
                for field, value in flattened.items():
                    self._write_field(field, value, frame_index)
                should_flush = (frame_index + 1) % self.flush_every == 0
                if should_flush:
                    # Flush payload first, then publish its completed-prefix marker.
                    stage = "flush_payload"
                    self._file.flush()
                stage = "commit"
                self._episode.attrs.modify("committed_frames", np.int64(frame_index + 1))
                self._episode.attrs.modify("pending_frame", np.int64(-1))
                if should_flush:
                    stage = "flush_commit"
                    self._file.flush()
                self._committed_frames = frame_index + 1
                return frame_index
            except BaseException as exc:
                self._write_failed = True
                recovery = {
                    "episode": self._episode_name,
                    "committed_frames": frame_index,
                    "incomplete_frame": frame_index,
                    "stage": stage,
                    "field": field,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "reader_instruction": "Read only rows [:committed_frames] from every dataset.",
                }
                # An exhausted or unavailable disk may prevent even these writes.
                # Keep the original error and recovery details available in memory.
                try:
                    self._episode.attrs.modify("committed_frames", np.int64(frame_index))
                    self._episode.attrs.modify("pending_frame", np.int64(frame_index))
                    self._episode.attrs["status"] = "write_failed"
                    self._episode.attrs["recovery_json"] = json.dumps(recovery, sort_keys=True)
                    self._file.flush()
                except BaseException:
                    pass
                if not isinstance(exc, Exception):
                    raise
                raise RecordingError(
                    f"append failed in {stage}; episode {self._episode_name} has "
                    f"{frame_index} complete frames",
                    recovery,
                ) from exc

    def append_many(self, frames: list[Mapping[str, Any]]) -> int:
        """Append buffered frames with one resize and one write per field.

        Same file layout, schema rules and commit markers as repeated ``append``;
        the first frame is fully type-checked and every frame must match its schema.
        Returns the number of committed frames.
        """
        with self._lock:
            self._require_open()
            if self._episode is None:
                raise RuntimeError("start an episode before appending frames")
            if self._write_failed:
                raise RuntimeError("the last write failed; end this episode before continuing")
            if not frames:
                return self._committed_frames
            first = _flatten(frames[0])
            self._validate_schema(first)
            reference = self._schema or {path: (array.shape, array.dtype) for path, array in first.items()}
            flattened = [first]
            for offset, frame in enumerate(frames[1:], start=1):
                item = _flatten(frame, check_types=False)
                if set(item) != set(reference):
                    raise ValueError(f"buffered frame {offset}: fields differ from the first frame")
                for path, array in item.items():
                    shape, dtype = reference[path]
                    if array.shape != shape or array.dtype != dtype:
                        raise ValueError(f"buffered frame {offset} {path}: expected {shape} {dtype}, "
                                         f"got {array.shape} {array.dtype}")
                flattened.append(item)
            start = self._committed_frames
            stop = start + len(flattened)
            field: str | None = None
            stage = "mark_pending"
            try:
                self._episode.attrs.modify("pending_frame", np.int64(start))
                if not self._schema:
                    stage = "create_datasets"
                    self._create_datasets(first)
                stage = "write_field"
                for field in first:
                    shape, dtype = self._schema[field]
                    block = np.stack([item[field] for item in flattened]).astype(dtype, copy=False)
                    dataset = self._datasets[field]
                    if dataset.shape[0] < stop:
                        dataset.resize((stop, *shape))
                    dataset[start:stop] = block
                stage = "flush_payload"
                self._file.flush()
                stage = "commit"
                self._episode.attrs.modify("committed_frames", np.int64(stop))
                self._episode.attrs.modify("pending_frame", np.int64(-1))
                stage = "flush_commit"
                self._file.flush()
                self._committed_frames = stop
                return stop
            except BaseException as exc:
                self._write_failed = True
                recovery = {
                    "episode": self._episode_name,
                    "committed_frames": start,
                    "incomplete_frames": [start, stop],
                    "stage": stage,
                    "field": field,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                    "reader_instruction": "Read only rows [:committed_frames] from every dataset.",
                }
                try:
                    self._episode.attrs.modify("committed_frames", np.int64(start))
                    self._episode.attrs.modify("pending_frame", np.int64(start))
                    self._episode.attrs["status"] = "write_failed"
                    self._episode.attrs["recovery_json"] = json.dumps(recovery, sort_keys=True)
                    self._file.flush()
                except BaseException:
                    pass
                if not isinstance(exc, Exception):
                    raise
                raise RecordingError(
                    f"append_many failed in {stage}; episode {self._episode_name} has "
                    f"{start} complete frames",
                    recovery,
                ) from exc

    def flush(self) -> None:
        with self._lock:
            self._require_open()
            self._file.flush()

    def end_episode(
        self, outcome: str = "unknown", reason: str | None = None, *, sim_duration_s: float | None = None
    ) -> dict[str, Any]:
        if outcome not in OUTCOMES:
            raise ValueError(f"outcome must be one of {sorted(OUTCOMES)}, got {outcome!r}")
        if reason is not None and not isinstance(reason, str):
            raise TypeError("reason must be a string or None")
        with self._lock:
            self._require_open()
            if self._episode is None:
                raise RuntimeError("there is no active episode")
            status = "write_failed" if self._write_failed else "complete"
            summary = {
                "episode": self._episode_name,
                "committed_frames": self._committed_frames,
                "outcome": outcome,
                "status": status,
                "reason": reason or "",
            }
            if not self._write_failed:
                self._trim_allocated_rows()
            self._episode.attrs["outcome"] = outcome
            self._episode.attrs["success"] = np.bool_(outcome == "success" and status == "complete")
            self._episode.attrs["failure"] = np.bool_(outcome == "failure" and status == "complete")
            self._episode.attrs["reason"] = reason or ""
            self._episode.attrs["status"] = status
            if sim_duration_s is not None:
                self._episode.attrs["sim_duration_s"] = np.float64(sim_duration_s)
            self._episode.attrs["ended_wall_time_ns"] = np.int64(time.time_ns())
            self._file.flush()
            self._episode = None
            self._episode_name = None
            self._schema = {}
            self._datasets = {}
            return summary

    def close(self, *, sim_duration_s: float | None = None) -> None:
        with self._lock:
            if self._closed:
                return
            try:
                if self._episode is not None:
                    if not self._write_failed:
                        self._trim_allocated_rows()
                    self._episode.attrs["status"] = (
                        "write_failed" if self._write_failed else "interrupted"
                    )
                    self._episode.attrs["outcome"] = "unknown"
                    self._episode.attrs["reason"] = "recorder_closed_before_end_episode"
                    if sim_duration_s is not None:
                        self._episode.attrs["sim_duration_s"] = np.float64(sim_duration_s)
                    self._episode.attrs["ended_wall_time_ns"] = np.int64(time.time_ns())
                self._file.attrs["status"] = "closed"
                self._file.attrs["closed_wall_time_ns"] = np.int64(time.time_ns())
                self._file.flush()
            finally:
                self._file.close()
                self._closed = True
                self._episode = None
                self._episode_name = None
                self._datasets = {}
                self._schema = {}

    def __enter__(self) -> EpisodeRecorder:
        self._require_open()
        return self

    def __exit__(self, exc_type: Any, exc_value: Any, traceback: Any) -> None:
        self.close()
