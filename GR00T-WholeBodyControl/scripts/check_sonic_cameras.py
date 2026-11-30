"""Finite foreground camera/recording check; no DDS, policy, or physics stepping."""

from pathlib import Path
from types import SimpleNamespace
import argparse


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xr", action="store_true")
    parser.add_argument("--original-renderer", action="store_true", help="Reproduce the unmodified XR renderer")
    parser.add_argument("--record-check", action="store_true", help="Check HDF5 and MP4 in /tmp, not the user dataset")
    args = parser.parse_args()
    from gear_sonic.sonic_xr_pipeline.sonic_isaac.rendering import recording_kit_args
    from isaaclab.app import AppLauncher
    kit_args = "" if args.original_renderer else recording_kit_args(xr=args.xr, record=True)
    launcher = AppLauncher(headless=True, enable_cameras=True, xr=args.xr, kit_args=kit_args)
    env = None
    try:
        import cv2
        import carb.settings
        settings = carb.settings.get_settings()
        for name in ("/rtx/viewTile/limit", "/app/asyncRendering", "/renderer/multiGpu/maxGpuCount"):
            print("CAMERA_SETTING", name, settings.get(name), flush=True)
        from gear_sonic.sonic_xr_pipeline.sonic_isaac.environment import build_environment, to_numpy
        from gear_sonic.sonic_xr_pipeline.sonic_isaac.rendering import render_frozen_scene
        from gear_sonic.sonic_xr_pipeline.sonic_isaac.video_recording import CAMERAS
        env, cfg = build_environment(SimpleNamespace(record=True, device="cuda:0"))
        env.reset()
        for _ in range(20):
            env.scene.update(0.02)
            render_frozen_scene(env.sim)
            for key, name in CAMERAS.items():
                pixels = to_numpy(env.scene[name].data.output["rgb"])
        for key, name in CAMERAS.items():
            pixels = to_numpy(env.scene[name].data.output["rgb"])
            print("CAMERA_BASELINE", key, "mean", float(pixels.mean()), "max", int(pixels.max()), flush=True)
        for _ in range(20):
            render_frozen_scene(env.sim)
            for name in CAMERAS.values():
                env.scene[name].update(0.02, force_recompute=True)
        output = Path("/tmp/sonic_camera_check")
        output.mkdir(exist_ok=True)
        for key, name in CAMERAS.items():
            camera = env.scene[name]
            pixels = to_numpy(camera.data.output["rgb"])[0, ..., :3]
            cv2.imwrite(str(output / (key + ".png")), cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR))
            print("CAMERA_CHECK", key, "mean", float(pixels.mean()), "max", int(pixels.max()),
                  "pose", to_numpy(camera.data.pos_w).tolist(), flush=True)
            if not pixels.any():
                raise RuntimeError(f"Black camera output: {key}")
        print("CAMERA_CHECK_OUTPUT", output, flush=True)
        if args.record_check:
            import h5py
            from gear_sonic.sonic_xr_pipeline.sonic_isaac.video_recording import SimulationVideoRecorder
            video = SimulationVideoRecorder(output, 50)
            try:
                for frame in range(5):
                    env.scene.update(0.02)
                    render_frozen_scene(env.sim)
                    video.capture(env, frame * 0.02)
                saved, mp4_dir = video.reset()
                with h5py.File(saved, "r") as recording:
                    episode = next(iter(recording["episodes"].values()))
                    for key in CAMERAS:
                        frames = episode[f"frames/obs/robot_learning/{key}"][:]
                        assert all(frame.any() for frame in frames), f"Black HDF5 frame: {key}"
                        movie = next(mp4_dir.glob(f"*_{key}.mp4"))
                        capture = cv2.VideoCapture(str(movie))
                        count = 0
                        while True:
                            ok, frame = capture.read()
                            if not ok:
                                break
                            assert frame.any(), f"Black MP4 frame: {key}"
                            count += 1
                        capture.release()
                        assert count == 5, (key, count)
                        print("CAMERA_RECORD_OK", key, "HDF5 and MP4 frames", count, flush=True)
                print("CAMERA_RECORD_OUTPUT", mp4_dir, flush=True)
            finally:
                video.close()
    finally:
        if env is not None:
            env.close()
        launcher.app.close()


if __name__ == "__main__":
    main()
