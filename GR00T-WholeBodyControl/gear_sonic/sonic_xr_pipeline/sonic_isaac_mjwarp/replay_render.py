"""Offline robot-view rendering from a state-only SONIC recording.

Teleop records with ``--no-ego-cam`` (no camera, async rendering stays on). This script
rebuilds the same scene headless, writes each recorded frame's scene state with
``InteractiveScene.reset_to`` (no physics step), renders synchronously and stores the
robot-view RGB next to the recorded state/action, frame for frame.

Run inside the container:
    cd /workspace/wbc && PYTHONPATH=/workspace/wbc python3 -u -m \
        gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.replay_render \
        --record-dir "datasets/BlockPickNPlace." --scene rt758
Default is MP4 only (--video-only); --no-video-only also writes an RGB HDF5.
"""

import argparse
import json
import shutil
import subprocess
import tempfile
import time
from itertools import chain
from pathlib import Path
from types import SimpleNamespace

import h5py
import numpy as np

CAMERA_KEY = "rgb"
CAMERA_NAME = "robot_pov_cam"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--input", help="State-only HDF5 written by standalone_sim --no-ego-cam")
    sources.add_argument("--record-dir", type=Path, help="Render the newest closed recording missing an MP4")
    # Default on: GR00T/LeRobot training data stores camera frames as MP4, so the recorded HDF5
    # (state/action) plus the MP4 is enough. --no-video-only also writes <input>_rendered.hdf5
    # with uncompressed RGB (about 6.3 GB for a 37 MB recording).
    parser.add_argument("--video-only", action=argparse.BooleanOptionalAction, default=True,
                        help="Write MP4 next to the input HDF5 without producing an RGB HDF5 (default); "
                             "--no-video-only also writes <input>_rendered.hdf5 with RGB")
    parser.add_argument("--output", help="Output HDF5 (default: <input>_rendered.hdf5)")
    parser.add_argument("--episodes", nargs="*", default=None, help="Episode names to render (default: all)")
    parser.add_argument("--scene", choices=("part3", "rt758"), default="rt758")
    parser.add_argument("--rt758-root", default="/root/workspace/RT758-RBY1-Assembly")
    parser.add_argument("--physics-hz", type=float, default=200.0)
    parser.add_argument("--warmup-renders", type=int, default=8,
                        help="Extra renders of each episode's first frame before capture (not saved)")
    parser.add_argument("--export-mp4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--progress-every", type=int, default=100,
                        help="Print a progress line every N rendered frames (0: off)")
    args = parser.parse_args(argv)
    if args.record_dir is not None and not args.video_only:
        parser.error("--record-dir requires --video-only")
    if args.video_only and (args.output or not args.export_mp4):
        parser.error("--video-only cannot be combined with --output or --no-export-mp4")
    return args


def read_episode_states(episode):
    """{kind: {name: {component: (N, ...) array}}} from frames/scene_state."""
    if "frames/scene_state" not in episode:
        raise RuntimeError(f"{episode.name}: no frames/scene_state (record with the updated standalone_sim)")
    states = {}
    for kind, kind_group in episode["frames/scene_state"].items():
        for name, asset_group in kind_group.items():
            states.setdefault(kind, {})[name] = {key: asset_group[key][()] for key in asset_group}
    return states


def state_at(states, index, device):
    import torch

    return {kind: {name: {key: torch.as_tensor(values[index][None], device=device)
                          for key, values in components.items()}
                   for name, components in assets.items()}
            for kind, assets in states.items()}


def video_path(source, name):
    """MP4 next to the recording, named after it: <recording stem>_<episode>_rgb.mp4."""
    return source.parent / f"{source.stem}_{name}_{CAMERA_KEY}.mp4"


def has_video(source, name):
    # Older exports were named <episode>_rgb.mp4; treat them as done too.
    return video_path(source, name).is_file() or (source.parent / f"{name}_{CAMERA_KEY}.mp4").is_file()


def newest_unrendered_recording(directory):
    for path in sorted(directory.glob("sonic_video_*/sonic_video_*.hdf5"), reverse=True):
        if path.stem.endswith("_rendered"):
            continue
        try:
            file = h5py.File(path, "r")
        except OSError:
            # HDF5 may hold an exclusive lock while the simulator writes.
            continue
        with file:
            if file.attrs.get("status") != "closed":
                continue
            for name, episode in file["episodes"].items():
                if int(episode.attrs["committed_frames"]) and not has_video(path, name):
                    return path
    raise FileNotFoundError(f"No closed recording awaiting MP4 in {directory}")


def export_mp4(frames, fps, destination):
    import imageio_ffmpeg

    frames = iter(frames)
    first = next(frames)
    height, width = first.shape[:2]
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".mp4", delete=False) as temp:
        temporary = Path(temp.name)
    try:
        writer = imageio_ffmpeg.write_frames(
            str(temporary), (width, height), fps=fps, codec="libx264", macro_block_size=1,
            pix_fmt_out="yuv420p" if width % 2 == height % 2 == 0 else "yuv444p",
        )
        try:
            writer.send(None)
            for frame in chain((first,), frames):
                writer.send(frame)
        finally:
            writer.close()
        subprocess.run([imageio_ffmpeg.get_ffmpeg_exe(), "-v", "error", "-i", str(temporary),
                        "-frames:v", "1", "-f", "null", "-"], check=True, capture_output=True, timeout=30)
        temporary.replace(destination)
    finally:
        temporary.unlink(missing_ok=True)


def render_episode(env, camera, episode, count, fps, args, to_numpy, render_frozen_scene):
    states = read_episode_states(episode)
    recorded_q = episode["frames/obs/robot_learning/joint_pos"][()]
    start = time.monotonic()
    max_joint_error = 0.0
    for index in range(count):
        env.scene.reset_to(state_at(states, index, env.device), is_relative=False)
        env.sim.forward()
        env.scene.update(1.0 / fps)
        for _ in range(args.warmup_renders if index == 0 else 0):
            render_frozen_scene(env.sim)
        env.sim.render()
        image = to_numpy(camera.data.output["rgb"])[0, ..., :3]
        max_joint_error = max(max_joint_error, float(np.max(np.abs(
            to_numpy(env.scene["robot"].data.joint_pos)[0] - recorded_q[index]))))
        yield image
        done = index + 1
        if args.progress_every > 0 and (done % args.progress_every == 0 or done == count):
            rate = done / max(time.monotonic() - start, 1e-9)
            print(f"[REPLAY] {episode.name.rsplit('/', 1)[-1]}: {done}/{count} frames "
                  f"({100.0 * done / count:.0f}%), {rate:.1f} frames/s, ETA {(count - done) / rate:.0f} s",
                  flush=True)
    elapsed = time.monotonic() - start
    print(f"[REPLAY] {count} frames rendered in {elapsed:.1f} s; "
          f"replayed joint_pos max |error| {max_joint_error:.2e} rad", flush=True)


def main(argv=None):
    args = parse_args(argv)
    source = Path(args.input) if args.input else newest_unrendered_recording(args.record_dir)
    print(f"[REPLAY] input: {source}", flush=True)
    output = Path(args.output) if args.output else source.with_name(source.stem + "_rendered.hdf5")
    if not args.video_only and output.exists():
        raise FileExistsError(f"{output} exists; choose another --output")
    with h5py.File(source, "r") as file:
        metadata = json.loads(file.attrs["metadata_json"])
        names = sorted(file["episodes"]) if args.episodes is None else list(args.episodes)
        if args.video_only:
            if file.attrs.get("status") != "closed":
                raise ValueError(f"{source}: close the recording with Reset before rendering")
            names = [name for name in names if int(file["episodes"][name].attrs["committed_frames"])]
            if not names:
                raise ValueError(f"{source}: no committed frames")
            if args.record_dir is not None:
                names = [name for name in names if not has_video(source, name)]
    fps = float(metadata["fps"])
    if "scene_state" not in metadata:
        raise RuntimeError("Input has no scene_state metadata; record with the updated standalone_sim")

    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, xr=False, device="cpu", enable_cameras=True)
    from contextlib import ExitStack
    with ExitStack() as stack:
        from ..sonic_isaac.app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))
        from ..sonic_isaac.environment import to_numpy
        from ..sonic_isaac.rendering import render_frozen_scene
        from .environment import build_environment

        env_args = SimpleNamespace(
            physics_hz=args.physics_hz, record_hz=fps, cpu_mujoco=True, device="cpu", seed=0,
            scene=args.scene, rt758_root=args.rt758_root, record=True, ego_cam=True, side_cam=None,
            cpu_workers=0,
        )
        env, cfg = build_environment(env_args)
        stack.callback(env.close)
        env.reset()
        camera = env.scene[CAMERA_NAME]

        if not args.video_only:
            shutil.copyfile(source, output)
        with h5py.File(source if args.video_only else output, "r" if args.video_only else "r+") as file:
            if not args.video_only:
                metadata["camera_names"] = {CAMERA_KEY: CAMERA_NAME}
                metadata["offline_render"] = {
                    "source_file": str(source), "method": "InteractiveScene.reset_to + sim.forward + render, "
                    "no physics step; synchronous rendering", "warmup_renders": args.warmup_renders,
                }
                file.attrs["metadata_json"] = json.dumps(metadata, sort_keys=True)
            for name in names:
                episode = file["episodes"][name]
                count = int(episode.attrs["committed_frames"])
                if not count:
                    print(f"[REPLAY] {name}: no frames, skipped", flush=True)
                    continue
                print(f"[REPLAY] {name}: rendering {count} frames from {source.name}", flush=True)
                frames = render_episode(env, camera, episode, count, fps, args, to_numpy, render_frozen_scene)
                if args.video_only:
                    destination = video_path(source, name)
                    export_mp4(frames, fps, destination)
                    print(f"[REPLAY] {name}: MP4 {destination}", flush=True)
                    continue

                first = next(frames)
                images = episode["frames/obs/robot_learning"].create_dataset(
                    CAMERA_KEY, shape=(count, *first.shape), dtype=np.uint8, chunks=(1, *first.shape))
                for index, image in enumerate(chain((first,), frames)):
                    images[index] = image
                schema = json.loads(episode.attrs["schema_json"])
                schema.append({"path": f"obs/robot_learning/{CAMERA_KEY}", "shape": list(images.shape[1:]),
                               "dtype": images.dtype.str})
                episode.attrs["schema_json"] = json.dumps(sorted(schema, key=lambda item: item["path"]), sort_keys=True)
                if args.export_mp4:
                    destination = output.with_suffix("") / f"{name}_{CAMERA_KEY}.mp4"
                    export_mp4(images, fps, destination)
                    print(f"[REPLAY] {name}: MP4 {destination}", flush=True)
        if not args.video_only:
            print(f"[REPLAY] saved {output}", flush=True)


if __name__ == "__main__":
    raise SystemExit(main())
