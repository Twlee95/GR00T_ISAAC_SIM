"""Bounded, frozen-scene XR input probe. Never starts SONIC or applies commands."""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seconds", type=float, default=15)
    args = parser.parse_args()
    if not 1 <= args.seconds <= 60:
        parser.error("seconds must be between 1 and 60")
    # Reuse an existing runtime only; this diagnostic never restarts CloudXR.
    if os.environ.get("SONIC_REUSE_CLOUDXR") != "1":
        raise RuntimeError("Source the existing cloudxr.env and set SONIC_REUSE_CLOUDXR=1 before this probe")
    import numpy as np
    from types import SimpleNamespace
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, xr=True, device="cuda:0", enable_cameras=False)
    with ExitStack() as stack:
        from .app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))
        from .environment import build_environment
        from .xr_source import XRSource
        from .smpl_stream import validate_body
        from .runner import HeadsetStatus
        from isaaclab_teleop import create_isaac_teleop_device, poll_control_events
        repo = Path(__file__).resolve().parents[3]
        env, cfg = build_environment(SimpleNamespace())
        stack.callback(env.close)
        env.reset()
        source = XRSource().install_capture()
        stack.callback(source.close)
        teleop = create_isaac_teleop_device(
            cfg.isaac_teleop, sim_device="cuda:0", callbacks={},
            cloudxr_env_file=str(repo / "isaac-teleop-share/pico.env"),
            auto_launch_cloudxr=False,
        )
        stack.enter_context(teleop)
        teleop.reset()
        display = HeadsetStatus()
        deadline, next_report = time.monotonic() + args.seconds, 0.0
        samples = usable_samples = 0
        while launcher.app.is_running() and time.monotonic() < deadline:
            teleop.advance()
            # Deliberately observe but never act on START/STOP/RESET here.
            control = poll_control_events(teleop)
            sample = source.get_snapshot(teleop)
            if sample is not None:
                samples += 1
                usable, reason = validate_body(sample["raw"], sample["valid"])
                usable_samples += int(usable)
                if time.monotonic() >= next_report:
                    next_report = time.monotonic() + 2
                    positions = sample["raw"][:, :3]
                    finite = bool(np.isfinite(positions).all())
                    print("[XR-PROBE] " + json.dumps({
                        "frame_id": int(sample["frame_id"]),
                        "sdk_valid_joints": int(np.count_nonzero(sample["valid"])),
                        "usable": usable, "reason": reason,
                        "max_distance_from_pelvis_m": float(np.linalg.norm(positions - positions[0], axis=1).max()) if finite else None,
                        "controllers_available": {k: bool(v["available"]) for k, v in sample["controllers"].items()},
                        "pico_start_state": control.is_active,
                        "physics_advanced": False,
                    }), flush=True)
                    display.show("INPUT CHECK ONLY - ROBOT FROZEN\n" + reason)
            env.sim.render()
            time.sleep(.002)
        print("[XR-PROBE] COMPLETE " + json.dumps({"samples": samples, "usable_samples": usable_samples,
              "physics_advanced": False, "policy_started": False}), flush=True)


if __name__ == "__main__":
    main()
