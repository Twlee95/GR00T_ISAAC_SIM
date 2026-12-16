"""Incremental HDF5 recording and MP4 export independent of OpenCV codecs."""

from datetime import datetime, timezone
from pathlib import Path
import subprocess
import tempfile
import time

import h5py
import numpy as np

from .environment import to_numpy
from .recording import EpisodeRecorder


CAMERAS = {"rgb": "robot_pov_cam"}


def _copy_tree(value):
    """Independent copy of a nested frame: callers reuse dicts/arrays between frames
    (e.g. the action dict is updated in place every frame)."""
    if isinstance(value, dict):
        return {key: _copy_tree(item) for key, item in value.items()}
    return np.array(value, copy=True)


class SimulationVideoRecorder:
    def __init__(self, directory, fps, cameras=None, *, joint_names=None, metadata=None, buffer_frames=False,
                 recording_folders=False):
        self.directory = Path(directory)
        self.recording_folders = recording_folders
        self.fps = fps
        # key in HDF5/MP4 name -> scene camera name; default is the robot view only.
        self.cameras = dict(CAMERAS if cameras is None else cameras)
        self.joint_names = joint_names
        self.metadata = dict(metadata or {})
        # buffer_frames: keep the episode in memory and write it in one block per field at
        # episode end / close (no per-frame HDF5 calls). A killed process loses the buffer.
        self.buffer_frames = buffer_frames
        self._pending = []
        self.last_flush = None
        # Per-episode metadata (episode attrs metadata_json), read when an episode starts.
        # Callable or mapping; e.g. the GSR drill task's screw resistance T0.
        self.episode_metadata = None
        self._exported = set()
        self._new_file()

    def _new_file(self):
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
        name = f"sonic_video_{stamp}"
        directory = self.directory / f"{name}_rendered" if self.recording_folders else self.directory
        self.path = directory / f"{name}.hdf5"
        metadata = {**self.metadata, "fps": self.fps, "camera_names": self.cameras}
        if self.joint_names is not None:
            metadata["joint_names"] = list(self.joint_names)
        self.recorder = EpisodeRecorder(self.path, metadata)
        self._last_sim_time = 0.0

    def capture(self, env, sim_time, *, action=None, robot_state=None, scene_state=None, smpl=None,
                wall_time_ns=None, monotonic_time_ns=None):
        get_start = time.monotonic()
        images = {}
        for key, name in self.cameras.items():
            image = to_numpy(env.scene[name].data.output["rgb"])[0, ..., :3]
            if name == "robot_pov_cam":  # D435 colour stream: centre 4:3 crop + downscale
                from ..robot_dataset_capture import d435_stream_frame
                image = d435_stream_frame(image)
            if image.ndim != 3 or image.shape[-1] != 3 or image.dtype.name != "uint8":
                raise RuntimeError(f"Invalid RGB frame from {name}: {image.shape}, {image.dtype}")
            images[key] = image
        robot = env.scene["robot"]
        write_start = time.monotonic()
        if self.recorder.closed:
            self._new_file()
        if self.recorder.active_episode is None:
            metadata = self.episode_metadata() if callable(self.episode_metadata) else self.episode_metadata
            self.recorder.start_episode(metadata)
        frame = {
            "simulation_time": sim_time,
            "wall_time_ns": time.time_ns() if wall_time_ns is None else wall_time_ns,
            "obs": {"robot_learning": {
                **images, "joint_pos": to_numpy(robot.data.joint_pos)[0],
                "joint_vel": to_numpy(robot.data.joint_vel)[0],
            }},
        }
        if monotonic_time_ns is not None:
            frame["monotonic_time_ns"] = monotonic_time_ns
        if robot_state is not None:
            frame["obs"]["robot_learning"].update(robot_state)
        if scene_state is not None:
            # Full scene state for offline re-rendering (InteractiveScene.reset_to format, env 0).
            frame["scene_state"] = scene_state
        if action is not None:
            frame["action"] = action
        if smpl is not None:
            frame["teleop"] = {"smpl": smpl}
        if self.buffer_frames:
            self._pending.append(_copy_tree(frame))
        else:
            self.recorder.append(frame)
        self._last_sim_time = sim_time
        # Diagnostic: GPU->host image copy vs HDF5 append, in milliseconds.
        self.last_timing_ms = ((write_start - get_start) * 1e3, (time.monotonic() - write_start) * 1e3)

    def _flush_pending(self):
        if not self._pending or self.recorder.closed or self.recorder.active_episode is None:
            return
        count = len(self._pending)
        start = time.monotonic()
        try:
            self.recorder.append_many(self._pending)
        finally:
            self._pending = []
        elapsed_ms = (time.monotonic() - start) * 1e3
        self.last_flush = (count, elapsed_ms)
        print(f"[SONIC-VIDEO] 메모리에 모은 {count}프레임을 HDF5에 기록함 ({elapsed_ms:.0f} ms)", flush=True)

    def finish_episode(self, outcome, reason):
        # Frames this call saves: buffered frames, or frames already committed in the open episode.
        # 0 when the episode was already finished (e.g. time limit) or nothing was recorded.
        active = self.recorder.active_episode is not None and not self.recorder.closed
        self.last_saved_frames = len(self._pending) + (self.recorder.committed_frames if active else 0)
        self.last_saved_sim_s = self._last_sim_time
        self._flush_pending()
        if self.recorder.active_episode is not None:
            self.recorder.end_episode(outcome, reason, sim_duration_s=self._last_sim_time)
        self.close()

    def reset(self, *, export_mp4=True):
        self.finish_episode("unknown", "GUI reset")
        output = self.export_mp4() if export_mp4 else None
        return self.path, output

    def close(self):
        if not self.recorder.closed:
            self._flush_pending()
        self.recorder.close(sim_duration_s=self._last_sim_time)

    def export_mp4(self):
        if not self.recorder.closed:
            raise RuntimeError("Close the recording before MP4 export")
        output_dir = self.path.parent if self.recording_folders else self.path.with_suffix("")
        if self.path in self._exported:
            return output_dir
        # The Sim distribution supplies a no-FFmpeg OpenCV build. Use the
        # already installed imageio FFmpeg binary rather than replacing cv2.
        import imageio_ffmpeg
        output_dir.mkdir(exist_ok=True)
        with h5py.File(self.path, "r") as file:
            for episode_name, episode in file["episodes"].items():
                frame_count = int(episode.attrs["committed_frames"])
                if not frame_count:
                    continue
                frame_path = f"episodes/{episode_name}/frames/obs/robot_learning"
                for key in self.cameras:
                    frames = file[f"{frame_path}/{key}"]
                    if frames.ndim != 4 or frames.shape[-1] != 3 or frames.dtype.name != "uint8":
                        raise RuntimeError(f"Invalid recorded RGB frames: {frames.name}")
                    if len(frames) < frame_count:
                        raise RuntimeError(f"Missing committed frames: {frames.name}")
                    height, width = frames.shape[1:3]
                    destination = output_dir / f"{episode_name}_{key}.mp4"
                    with tempfile.NamedTemporaryFile(dir=output_dir, suffix=".mp4", delete=False) as temp:
                        temporary = Path(temp.name)
                    writer = imageio_ffmpeg.write_frames(
                        str(temporary), (width, height), fps=self.fps, codec="libx264",
                        macro_block_size=1,
                        pix_fmt_out="yuv420p" if width % 2 == height % 2 == 0 else "yuv444p",
                    )
                    try:
                        try:
                            writer.send(None)
                            for index in range(frame_count):
                                writer.send(frames[index])
                        finally:
                            writer.close()
                        # Do not report success or replace a prior export with
                        # an empty/unreadable file when an encoder exits early.
                        subprocess.run(
                            [imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(temporary),
                             "-frames:v", "1", "-f", "null", "-"],
                            check=True, capture_output=True, timeout=30,
                        )
                        temporary.replace(destination)
                    except Exception as exc:
                        raise RuntimeError(f"MP4 export failed for {frames.name}; HDF5 retained at {self.path}") from exc
                    finally:
                        temporary.unlink(missing_ok=True)
        self._exported.add(self.path)
        return output_dir
