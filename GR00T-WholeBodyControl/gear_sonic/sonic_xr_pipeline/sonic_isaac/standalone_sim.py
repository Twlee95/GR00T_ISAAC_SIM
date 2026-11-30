"""Independent Isaac Sim with optional XR display; no Teleop or policy child."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
import math
import signal
import time

import numpy as np


def positive(value):
    number = float(value)
    if not math.isfinite(number) or number <= 0:
        raise argparse.ArgumentTypeError("must be positive and finite")
    return number


def _gpu_sync(env):
    """Diagnostic only: wait for queued GPU work so each stage is timed on its own."""
    if str(env.device).startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def step_frame(env, adapter, physics_dt, substeps, sim_time, *, view_only=False, control_ready=True, play_requested=False, diagnostics=None,
               timings=None, state_seq=None, command_frame=None):
    if view_only:
        return sim_time
    if not play_requested or not control_ready:
        adapter.publish_state(sim_time, request_command=False)
        return sim_time
    from .perf_detail import ENABLED, PARTS
    if not ENABLED:
        timings = None
    # timings (diagnostic): per-frame ms summed over substeps for each stage.
    def mark(key, start):
        if timings is None:
            return time.monotonic()
        called = time.monotonic()
        _gpu_sync(env)
        now = time.monotonic()
        timings[key] = timings.get(key, 0.0) + (now - start) * 1e3
        # Part of the stage spent waiting for queued GPU work after the call returned.
        timings[key + "_wait"] = timings.get(key + "_wait", 0.0) + (now - called) * 1e3
        return now
    # DDS callbacks only update buffers. Only this thread touches the scene.
    # Async reads the latest LowCmd before every physics step and publishes the
    # refreshed state afterwards, as in the MuJoCo bridge. This does not run the
    # policy: its C++ inference clock remains 50 Hz. Lockstep instead holds the
    # one command acknowledging this frame's tagged state across all substeps.
    for substep in range(substeps):
        t = time.monotonic()
        if command_frame is None or substep == 0:
            if command_frame is None:
                record = adapter.apply_implicit_command()
            else:
                record = adapter.apply_implicit_command(expected_state_seq=state_seq, command_frame=command_frame)
                if record.get("body", {}).get("watchdog_hold", False):
                    print(f"[SONIC-LOCKSTEP] command for state {state_seq} rejected (mismatch/stale): holding pose",
                          flush=True)
            t = mark("apply_cmd", t)
            if diagnostics is not None and sim_time == 0.0:
                diagnostics.observe(adapter, record, sim_time)
        PARTS.run("write_sim", env.scene.write_data_to_sim)
        t = mark("write_sim", t)
        PARTS.run("sim_step", env.sim.step, render=False)
        t = mark("sim_step", t)
        env.scene.update(physics_dt)
        t = mark("scene_update", t)
        sim_time += physics_dt
        if command_frame is None:
            t = time.monotonic()
            PARTS.run("publish", adapter.publish_state, sim_time, request_command=False)
            mark("publish", t)
    if diagnostics is not None:
        diagnostics.observe(adapter, record, sim_time)
    # Lockstep: the next frame publishes this post-step state as its tagged request.
    if timings is not None:
        PARTS.count_frame()
        from .perf_detail import drain_asset_times
        drain_asset_times(timings)
    return sim_time


def reset_scene(env, adapter, startup):
    env.reset()
    adapter.bridge.clear_commands()
    adapter.reset()
    if startup is not None:
        startup.reset()
    adapter.publish_state(0.0, request_command=False)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xr", action="store_true", help="Render the Part3 scene to the existing CloudXR runtime")
    parser.add_argument("--xr-scene-height", type=float, default=0.15, metavar="METERS",
                        help="Raise the scene as seen in the headset by this many meters (default: 0.15); "
                             "adjusts only the XR viewpoint, not physical scene coordinates")
    parser.add_argument("--view-only", action="store_true", help="Frozen scene/display check: no physics, DDS transport, or policy commands")
    parser.add_argument("--physics-hz", type=positive, default=200)
    parser.add_argument("--state-hz", dest="record_hz", type=positive, default=50,
                        help="Frame/render/recording grouping rate (legacy option name); asynchronous "
                             "command reads and state publication follow physics-hz")
    parser.add_argument("--command-timeout", type=positive, default=0.25)
    parser.add_argument("--policy-feedback-endpoint", default="tcp://127.0.0.1:5557")
    parser.add_argument("--policy-feedback-topic", default="g1_debug")
    parser.add_argument("--duration", type=positive, help="Stop after this many wall-clock seconds, including control preparation")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--record", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--record-dir", default="datasets/sonic_video")
    parser.add_argument("--export-mp4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--strip-scene", default="",
                        help="Diagnostic: comma list of scene parts to remove: objects, kitchen")
    parser.add_argument("--sim-lockstep", action="store_true",
                        help="Opt-in: publish a tagged state each frame and step physics only with the policy "
                             "command acknowledging it (start the policy with --sim-lockstep too)")
    parser.add_argument("--lockstep-startup-wait", type=positive, default=0.05,
                        help="Seconds to wait for an ACK per frame before physics starts")
    parser.add_argument("--side-cam", nargs="?", const="640x360", default=None, metavar="WxH",
                        help="Also record the Demo side camera (default 640x360); needs --record")
    parser.add_argument("--foot-diag", action="store_true",
                        help="Diagnostic: log foot contact forces and foot height above the physics floor")
    args = parser.parse_args(argv)
    if not math.isfinite(args.xr_scene_height):
        parser.error("xr-scene-height must be finite")
    args.record = args.record and not args.view_only
    if args.side_cam is not None:
        try:
            width, height = (int(value) for value in args.side_cam.lower().split("x"))
        except ValueError:
            parser.error("--side-cam expects WxH, e.g. 640x360")
        if width <= 0 or height <= 0:
            parser.error("--side-cam size must be positive")
        args.side_cam = (width, height) if args.record else None
    ratio = args.physics_hz / args.record_hz
    if ratio < 1 or not math.isclose(ratio, round(ratio)):
        parser.error("physics-hz must be an integer multiple of state-hz")
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    from .simulation_lock import acquire_simulator_lock
    simulation_lease = acquire_simulator_lock()
    from isaaclab.app import AppLauncher
    from .rendering import recording_kit_args
    kit_args = recording_kit_args(xr=args.xr, record=args.record)
    launcher = AppLauncher(headless=args.headless, xr=args.xr, device=args.device,
                           enable_cameras=args.record, kit_args=kit_args)
    if kit_args:
        print("[SONIC-VIDEO] XR camera recording uses one rendering GPU", flush=True)
    video = None
    with ExitStack() as stack:
        stack.callback(simulation_lease.close)
        from .app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))
        from .environment import IsaacAdapter, build_environment
        env, cfg = build_environment(args)
        stack.callback(env.close)
        env.reset()
        from . import perf_detail
        if perf_detail.ENABLED and not args.view_only:
            perf_detail.describe_physics(env, cfg)
            perf_detail.install_write_timers(env)
        if args.view_only:
            from .dds_bridge import DDSBridge
            bridge = DDSBridge(connect=False, timeout_s=args.command_timeout)
            stack.callback(bridge.close)
        else:
            bridge = None
        adapter = IsaacAdapter(env, command_timeout=args.command_timeout, bridge=bridge)
        stack.callback(adapter.close)
        if args.record:
            from .video_recording import SimulationVideoRecorder
            cameras = {"rgb": "robot_pov_cam"}
            if args.side_cam:
                cameras["side"] = "demo_cam_side"
            video = SimulationVideoRecorder(args.record_dir, args.record_hz, cameras=cameras)
            stack.callback(video.close)
            print(f"[SONIC-VIDEO] HDF5: {video.path}; save and MP4 export on Reset or shutdown", flush=True)
        from .session_control import SIM_ENDPOINT, SessionControlServer
        control = SessionControlServer(SIM_ENDPOINT)
        stack.callback(control.close)
        startup = None
        if not args.view_only:
            from .command_readiness import ControlStartupMonitor
            startup = ControlStartupMonitor(args.policy_feedback_endpoint, args.policy_feedback_topic,
                                            args.command_timeout)
            stack.callback(startup.close)
        display = None
        from .xr_display import HeadsetStatus
        headset_status = HeadsetStatus(enabled=args.xr)
        reset_status = None
        if args.xr:
            from .xr_display import XRDisplay
            display = XRDisplay(cfg.xr, scene_height_m=args.xr_scene_height)
            stack.callback(display.close)
            print(f"[SONIC-XR] Scene height correction={args.xr_scene_height:+.3f} m "
                  "(viewpoint only)", flush=True)
        # Kit installs its own handlers during startup; register ours afterward.
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        sim_time = 0.0
        if not args.view_only:
            adapter.publish_state(sim_time, request_command=False)
        transport = "DDS disabled (view only)" if args.view_only else "DDS domain 0 / lo"
        print(f"[SONIC-SIM] READY: {transport}; XR={args.xr}; no Teleop or policy subprocess", flush=True)
        deadline = time.monotonic()
        view_started = deadline
        frames = 0
        next_xr_report = 0.0
        physics_running = False
        play_requested = False
        from .startup_diagnostics import StartupDiagnostics
        diagnostics = StartupDiagnostics()
        if not args.view_only:
            print("[SONIC-SIM] WAIT_PLAY: physics frozen; explicit GUI Play and fresh policy control required", flush=True)
        perf_work_ms, perf_wall0, perf_sim0 = [], time.monotonic(), sim_time
        perf_stage = {"physics": [], "render": [], "image_get": [], "hdf5_write": [], "other": []}
        perf_physics = {}
        next_lockstep_warn = 0.0
        if args.sim_lockstep and not args.view_only:
            print("[SONIC-LOCKSTEP] enabled: one tagged state per frame; physics steps only with its ACKed "
                  "policy command (policy must run with --sim-lockstep)", flush=True)
        foot_diag = None
        if args.foot_diag and not args.view_only:
            from .ground_contact import GROUND_HEIGHT
            robot_asset = env.scene["robot"]
            foot_ids = [list(robot_asset.body_names).index(f"{side}_ankle_roll_link") for side in ("left", "right")]
            pelvis_id = list(robot_asset.body_names).index("pelvis")
            foot_sensors = [env.scene.sensors[f"contact_{side}_foot"] for side in ("left", "right")]
            foot_diag = {"force": [[], []], "height": [[], []], "pelvis": []}
            print(f"[SONIC-FOOT] physics floor z={GROUND_HEIGHT:.4f} m; foot collision bottom is 0.035 m below "
                  f"ankle_roll_link origin when the foot is flat (main.urdf capsules: z=-0.025, r=0.01)", flush=True)
        while not stopped and launcher.app.is_running():
            frame_start = time.monotonic()
            command = control.poll()
            if command is not None:
                try:
                    if command in {"play", "pause"}:
                        requested = command == "play"
                        if not requested or not play_requested:
                            adapter.bridge.clear_commands()
                            adapter.reset()
                            if startup is not None:
                                startup.reset()
                        play_requested = requested
                        if not requested:
                            physics_running = False
                        print(f"[SONIC-SIM] GUI {command.upper()}: "
                              + ("waiting for fresh policy inference" if requested else "physics frozen"), flush=True)
                        control.reply()
                        continue
                    if command in {"resetting", "ready", "failed"}:
                        if command != "ready":
                            play_requested = False
                            physics_running = False
                            adapter.bridge.clear_commands()
                            if startup is not None:
                                startup.reset()
                        reset_status = {
                            "resetting": "리셋 중…\n정책을 다시 준비하고 있습니다.",
                            "ready": "리셋 완료, Play 가능",
                            "failed": "정책 초기화 실패\n터미널 로그를 확인해 주세요.",
                        }[command]
                        control.reply()
                        continue
                    if command != "reset":
                        raise ValueError(f"Unsupported simulator command: {command}")
                    play_requested = False
                    physics_running = False
                    if command != "reset":
                        raise ValueError("Simulator accepts reset only")
                    if video is not None:
                        print("[SONIC-VIDEO] RESET: closing HDF5 and exporting MP4", flush=True)
                        saved_path, output_dir = video.reset(export_mp4=args.export_mp4)
                        print(f"[SONIC-VIDEO] SAVED: {saved_path}; MP4: {output_dir}", flush=True)
                    reset_scene(env, adapter, startup)
                    if display is not None:
                        display.reset()
                    sim_time = 0.0
                    physics_running = False
                    diagnostics.reset()
                    print("[SONIC-SIM] RESET: scene and commands cleared; waiting for Play and new policy inference", flush=True)
                    control.reply()
                except Exception as exc:
                    control.reply(error=str(exc))
            elapsed = time.monotonic() - view_started
            if args.duration is not None and elapsed >= args.duration - 1e-9:
                break
            state_seq = command_frame = None
            lockstep_publish_ms = lockstep_wait_ms = 0.0
            if args.sim_lockstep and not args.view_only and play_requested:
                # Tagged request with the current (post-step) state; physics advances
                # only with the command that acknowledges exactly this state.
                request_start = time.monotonic()
                state_seq = adapter.publish_state(sim_time, request_command=True)
                wait_start = time.monotonic()
                timeout = args.command_timeout if physics_running else args.lockstep_startup_wait
                command_frame = adapter.bridge.wait_for_command(state_seq, timeout)
                lockstep_publish_ms = (wait_start - request_start) * 1e3
                lockstep_wait_ms = (time.monotonic() - wait_start) * 1e3
                if command_frame is None:
                    adapter.bridge.cancel_request(state_seq)
                    if physics_running and time.monotonic() >= next_lockstep_warn:
                        print(f"[SONIC-LOCKSTEP] no ACK for state {state_seq} within {timeout:.3f}s: "
                              "physics not advanced", flush=True)
                        next_lockstep_warn = time.monotonic() + 1.0
                    state_seq = None
                control_ready = command_frame is not None
                if control_ready and not physics_running:
                    print("[SONIC-SIM] PHYSICS_RUNNING (lockstep): first policy command acknowledging a "
                          "simulator state received", flush=True)
                    physics_running = True
                    reset_status = None
            else:
                control_ready = play_requested and startup is not None and startup.update(adapter.bridge)
                if control_ready and not physics_running:
                    print("[SONIC-SIM] PHYSICS_RUNNING: SONIC policy inference and DDS command ready; physics will keep running", flush=True)
                    physics_running = True
                    reset_status = None
            physics_start = time.monotonic()
            # Detailed stage timers synchronize CUDA. Keep them entirely off in
            # normal teleoperation; outer frame timings do not need GPU fences.
            frame_physics = {} if physics_running and perf_detail.ENABLED else None
            if frame_physics is not None and args.sim_lockstep:
                frame_physics["publish"] = lockstep_publish_ms
                frame_physics["policy_wait"] = lockstep_wait_ms
            adapter.perf = frame_physics if perf_detail.ENABLED else None
            step_kwargs = dict(view_only=args.view_only, control_ready=control_ready, diagnostics=diagnostics,
                               play_requested=play_requested, timings=frame_physics,
                               state_seq=state_seq, command_frame=command_frame)
            sim_time = step_frame(env, adapter, cfg.sim.dt, round(ratio), sim_time, **step_kwargs)
            adapter.perf = None
            if foot_diag is not None and physics_running:
                from .environment import to_numpy
                body_pose = to_numpy(robot_asset.data.body_link_pose_w)[0]
                for i in range(2):
                    forces = to_numpy(foot_sensors[i].data.net_forces_w)[0]
                    foot_diag["force"][i].append(float(np.linalg.norm(forces, axis=-1).sum()))
                    foot_diag["height"][i].append(float(body_pose[foot_ids[i], 2] - GROUND_HEIGHT))
                foot_diag["pelvis"].append(float(body_pose[pelvis_id, 2] - GROUND_HEIGHT))
            physics_ms = (time.monotonic() - physics_start) * 1e3
            render_ms = image_get_ms = hdf5_write_ms = 0.0
            if not control_ready:
                from .rendering import render_frozen_scene
                render_frozen_scene(env.sim)
            else:
                render_start = time.monotonic()
                env.sim.render()
                render_ms = (time.monotonic() - render_start) * 1e3
                if video is not None:
                    video.capture(env, sim_time)
                    image_get_ms, hdf5_write_ms = video.last_timing_ms
            if display is not None and time.monotonic() >= next_xr_report:
                print("[SONIC-XR] " + json.dumps(display.status()), flush=True)
                next_xr_report = time.monotonic() + 5
            if reset_status is not None:
                headset_status.show(reset_status)
            frames += 1
            if physics_running:
                work_ms = (time.monotonic() - frame_start) * 1e3
                perf_work_ms.append(work_ms)
                for key, value in (("physics", physics_ms), ("render", render_ms), ("image_get", image_get_ms),
                                   ("hdf5_write", hdf5_write_ms)):
                    perf_stage[key].append(value)
                perf_stage["other"].append(work_ms - physics_ms - render_ms - image_get_ms - hdf5_write_ms)
                for key, value in (frame_physics or {}).items():
                    perf_physics.setdefault(key, []).append(value)
                if time.monotonic() - perf_wall0 >= 5.0:
                    import numpy as _np
                    work = _np.asarray(perf_work_ms)
                    print(f"[SONIC-PERF] frames={len(work)} frame_work_ms median={_np.median(work):.1f} "
                          f"p90={_np.percentile(work, 90):.1f} max={work.max():.1f} "
                          f"sim/wall={(sim_time - perf_sim0) / (time.monotonic() - perf_wall0):.3f} "
                          f"(target {1000.0 / args.record_hz:.1f} ms)", flush=True)
                    print("[SONIC-PERF] stage median ms: " + ", ".join(
                        f"{key}={_np.median(values):.1f}" for key, values in perf_stage.items()), flush=True)
                    def _med(keys):
                        return ", ".join(f"{key}={_np.median(perf_physics[key]):.2f}" for key in keys)
                    main_keys = [k for k in perf_physics if not k.startswith(("w_", "p_")) and not k.endswith("_wait")]
                    wait_keys = [k for k in perf_physics if not k.startswith(("w_", "p_")) and k.endswith("_wait")]
                    print("[SONIC-PERF] physics split median ms per frame (4 substeps summed): " + _med(main_keys),
                          flush=True)
                    print("[SONIC-PERF]   of which GPU wait after call returned: " + _med(wait_keys), flush=True)
                    w_keys = [k for k in perf_physics if k.startswith("w_")]
                    if w_keys:
                        assets = _np.sum([perf_physics[k] for k in w_keys if not k.endswith("_wait")], axis=0)
                        other = _np.asarray(perf_physics["write_sim"]) - assets
                        print("[SONIC-DETAIL] write_sim per asset (4 substeps summed): " + _med(w_keys)
                              + f", scene_overhead={_np.median(other):.2f}", flush=True)
                    p_keys = [k for k in perf_physics if k.startswith("p_")]
                    if p_keys:
                        print("[SONIC-DETAIL] publish split per frame: " + _med(p_keys), flush=True)
                    perf_detail.PARTS.end_window()
                    if foot_diag is not None and foot_diag["pelvis"]:
                        parts = []
                        for i, side in enumerate(("left", "right")):
                            force = _np.asarray(foot_diag["force"][i])
                            height = _np.asarray(foot_diag["height"][i])
                            parts.append(f"{side}: contact(>1N)={100 * (force > 1.0).mean():.0f}% "
                                         f"force median={_np.median(force):.0f}N max={force.max():.0f}N "
                                         f"ankle_z-floor min={height.min():.4f} median={_np.median(height):.4f}")
                        pelvis = _np.asarray(foot_diag["pelvis"])
                        print("[SONIC-FOOT] " + " | ".join(parts)
                              + f" | pelvis_z-floor median={_np.median(pelvis):.3f}", flush=True)
                        foot_diag = {"force": [[], []], "height": [[], []], "pelvis": []}
                    perf_work_ms, perf_wall0, perf_sim0 = [], time.monotonic(), sim_time
                    perf_stage = {key: [] for key in perf_stage}
                    perf_physics = {}
            else:
                perf_work_ms, perf_wall0, perf_sim0 = [], time.monotonic(), sim_time
                perf_stage = {key: [] for key in perf_stage}
                perf_physics = {}
            deadline += 1.0 / args.record_hz
            remaining = deadline - time.monotonic()
            if remaining > 0:
                time.sleep(remaining)
            else:
                # Do not burst through old deadlines after a slow render.
                deadline = time.monotonic()
        received = adapter.bridge.latest_receive_sequence()
        print(f"[SONIC-SIM] STOP: frames={frames}, simulation_seconds={sim_time:.3f}, "
              f"dds_body_commands={received}", flush=True)
    if video is not None and args.export_mp4:
        print(f"[SONIC-VIDEO] MP4: {video.export_mp4()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
