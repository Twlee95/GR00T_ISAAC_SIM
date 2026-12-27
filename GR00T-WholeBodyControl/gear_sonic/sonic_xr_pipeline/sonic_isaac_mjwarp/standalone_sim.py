"""Run the SONIC Newton trial with GPU MuJoCo-Warp or experimental CPU MuJoCo."""

from __future__ import annotations

import argparse
import json
from contextlib import ExitStack
import math
import os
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


from . import arm_diag as _ARMDIAG


RENDER_SETTING_KEYS = (
    # XR profile (persistent and runtime paths; Omniverse Spatial XR settings reference)
    "/persistent/xr/profile/ar/foveation/mode", "/xr/profile/ar/foveation/mode",
    "/persistent/xr/profile/ar/renderQuality", "/xr/profile/ar/renderQuality",
    "/persistent/xr/profile/ar/render/resolutionMultiplier", "/xr/profile/ar/render/resolutionMultiplier",
    # RTX (Isaac Sim performance handbook / XR settings reference)
    "/rtx/ecoMode/enabled", "/persistent/renderer/raytracingOmm/enabled",
    "/rtx/post/dlss/execMode", "/rtx/post/aa/op", "/rtx/pathtracing/cached/retrace",
    "/rtx/rendermode", "/rtx/minimal/mode", "/rtx/sceneDb/ambientLightIntensity", "/renderer/multiGpu/enabled", "/renderer/multiGpu/activeGpus", "/renderer/activeGpu",
    "/app/asyncRendering", "/omni/replicator/asyncRendering",
    "/app/asyncRenderingLowLatency", "/app/omni.usd/asyncHandshake",
    "/rtx-transient/resourcemanager/texturestreaming/enabled",
    "/persistent/xr/profile/ar/foveation/warped/resolutionMultiplier", "/persistent/xr/profile/ar/foveation/warped/insetSize",
    # RT2 (RTPT) bounces/caching and real-time multi-GPU (omni.rtx.settings.core 0.7.2 widgets)
    "/rtx/rtpt/cached/enabled", "/rtx/rtpt/maxBounces", "/rtx/rtpt/maxSpecularAndTransmissionBounces",
    "/rtx/realtime/mgpu/enabled", "/rtx/realtime/mgpu/tileCount",
)


def render_overrides():
    """SONIC_RENDER_TUNE=1: render-cost settings to try (each overridable by its own env var).

    Sources: XR resolutionMultiplier (only if SONIC_XR_RES_SCALE is set; Omniverse Spatial XR
    settings, range 0.1-2.0); retrace 0.1
    (Isaac Sim performance handbook); Opacity Micro-Map (XR settings reference); RT2 has no
    reflections/translucency switch, so specular+transmission bounces go to the UI minimum 1
    (omni.rtx.settings.core rtpt_widgets.py).
    """
    overrides = {}
    # SONIC_REPLICATOR_ASYNC=1: Replicator copies /omni/replicator/asyncRendering into
    # /app/asyncRendering when a camera annotator starts capturing (omni.replicator.core
    # orchestrator.py _set_capture_settings). The Isaac Lab XR kit sets it false; true keeps
    # async rendering on while recording (camera frames may then lag the simulation state).
    if os.environ.get("SONIC_REPLICATOR_ASYNC", "0") == "1":
        overrides["/omni/replicator/asyncRendering"] = True
        overrides["/app/asyncRendering"] = True
    # SONIC_RT_AA_OP: RT2 offers only DLSS=3 / DLAA=4 (omni.rtx.settings.core rt_widgets.py);
    # 4 = DLAA (no super-resolution upscaling). Global: applies to the XR view and cameras.
    if os.environ.get("SONIC_RT_AA_OP"):
        overrides["/rtx/post/aa/op"] = int(os.environ["SONIC_RT_AA_OP"])
    # SONIC_RT_RENDERMODE=MinimalRendering: RTX - Minimal (Isaac Sim rendering modes reference; also
    # "Minimal"). It disables indirect light, uses only the first distant light, hard shadows.
    # SONIC_RT_MINIMAL_MODE sets /rtx/minimal/mode (0 = Real-Time 2.0 reference, i.e. no speed-up).
    if os.environ.get("SONIC_RT_RENDERMODE"):
        overrides["/rtx/rendermode"] = os.environ["SONIC_RT_RENDERMODE"]
    if os.environ.get("SONIC_RT_MINIMAL_MODE"):
        overrides["/rtx/minimal/mode"] = int(os.environ["SONIC_RT_MINIMAL_MODE"])
    if os.environ.get("SONIC_RT_AMBIENT"):
        overrides["/rtx/sceneDb/ambientLightIntensity"] = float(os.environ["SONIC_RT_AMBIENT"])
    # SONIC_RT_EXTRA="key=value,key=value": extra carb settings (kit args at launch, re-applied at Play).
    for item in filter(None, os.environ.get("SONIC_RT_EXTRA", "").split(",")):
        key, value = item.split("=", 1)
        value = value.strip()
        if value.lower() in ("true", "false"):
            parsed = value.lower() == "true"
        else:
            try:
                parsed = int(value)
            except ValueError:
                try:
                    parsed = float(value)
                except ValueError:
                    parsed = value
        overrides[key.strip()] = parsed
    if os.environ.get("SONIC_RENDER_TUNE", "0") != "1":
        return overrides
    overrides.update({
        "/rtx/pathtracing/cached/retrace": float(os.environ.get("SONIC_RT_RETRACE", "0.1")),
        "/persistent/renderer/raytracingOmm/enabled": os.environ.get("SONIC_RT_OMM", "1") == "1",
        "/rtx/rtpt/maxSpecularAndTransmissionBounces": int(os.environ.get("SONIC_RTPT_SPEC_BOUNCES", "1")),
    })
    # XR resolution is left unchanged unless SONIC_XR_RES_SCALE is given explicitly.
    if os.environ.get("SONIC_XR_RES_SCALE"):
        overrides["/persistent/xr/profile/ar/render/resolutionMultiplier"] = float(os.environ["SONIC_XR_RES_SCALE"])
    return overrides


def render_override_kit_args():
    return " ".join(f"--{key}={str(value).lower() if isinstance(value, bool) else value}"
                    for key, value in render_overrides().items())


def apply_render_overrides(tag):
    """Re-apply at runtime too, because the XR session changes some renderer settings at Play."""
    overrides = render_overrides()
    if not overrides:
        return
    import carb.settings
    settings = carb.settings.get_settings()
    for key, value in overrides.items():
        settings.set(key, value)
    print(f"[SONIC-RENDER-TUNE] {tag} applied " + json.dumps(overrides), flush=True)


def print_render_settings(tag):
    """Read-only: print current values of renderer/XR settings (None = not set)."""
    try:
        import carb.settings
        settings = carb.settings.get_settings()
        values = {key: settings.get(key) for key in RENDER_SETTING_KEYS}
        print(f"[SONIC-RENDER-SETTINGS] {tag} " + json.dumps(values, default=str), flush=True)
    except Exception as exc:
        print(f"[SONIC-RENDER-SETTINGS] {tag} unavailable: {exc}", flush=True)


def sample_scene_state(env):
    """Env-0 numpy copy of InteractiveScene.get_state(): articulation and rigid-object poses/velocities."""
    from ..sonic_isaac.environment import to_numpy
    state = env.scene.get_state(is_relative=False)
    result = {}
    for kind in ("articulation", "rigid_object"):
        for name, components in state.get(kind, {}).items():
            result.setdefault(kind, {})[name] = {key: to_numpy(value)[0] for key, value in components.items()}
    return result


def step_frame(env, adapter, physics_dt, substeps, sim_time, *, view_only=False, control_ready=True, play_requested=False, diagnostics=None,
               timings=None, state_seq=None, command_frame=None, action_out=None):
    if view_only:
        return sim_time
    if not play_requested or not control_ready:
        adapter.publish_state(sim_time, request_command=False)
        return sim_time
    from ..sonic_isaac.perf_detail import ENABLED, PARTS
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
            if _ARMDIAG.ACTIVE is not None:
                _ARMDIAG.ACTIVE.observe_command(record)
            if diagnostics is not None and sim_time == 0.0:
                diagnostics.observe(adapter, record, sim_time)
        if getattr(env, "drill_task", None) is not None:
            env.drill_task.tick()
        PARTS.run("write_sim", env.scene.write_data_to_sim)
        t = mark("write_sim", t)
        PARTS.run("sim_step", env.sim.step, render=False)
        t = mark("sim_step", t)
        if _ARMDIAG.ACTIVE is not None:
            _ARMDIAG.ACTIVE.observe_contacts()
        env.scene.update(physics_dt)
        t = mark("scene_update", t)
        sim_time += physics_dt
        if command_frame is None:
            t = time.monotonic()
            PARTS.run("publish", adapter.publish_state, sim_time, request_command=False)
            mark("publish", t)
    if action_out is not None:
        action_out.update(
            joint_pos=record["articulation_position_target"],
            joint_vel=record["articulation_velocity_target"],
            feedforward_torque=record["articulation_feedforward_torque"],
        )
    if diagnostics is not None:
        diagnostics.observe(adapter, record, sim_time)
    # Lockstep: the next frame publishes this post-step state as its tagged request.
    if timings is not None:
        PARTS.count_frame()
        from ..sonic_isaac.perf_detail import drain_asset_times
        drain_asset_times(timings)
    return sim_time


def reset_scene(env, adapter, startup):
    env.reset()
    if getattr(env, "drill_task", None) is not None:
        env.drill_task.reset()
    adapter.bridge.clear_commands()
    adapter.reset()
    if startup is not None:
        startup.reset()
    adapter.publish_state(0.0, request_command=False)


def warm_gpu_physics(env, physics_dt, substeps):
    """Pay for first-step GPU compilation before the DDS and XR sessions start."""
    print("[SONIC-SIM] Warming up GPU physics before Play", flush=True)
    start = time.monotonic()
    for _ in range(substeps):
        env.scene.write_data_to_sim()
        env.sim.step(render=False)
        env.scene.update(physics_dt)
    _gpu_sync(env)
    env.reset()
    print(f"[SONIC-SIM] GPU physics warmup complete ({time.monotonic() - start:.1f}s)", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", default=None)
    parser.add_argument("--cpu-mujoco", action="store_true",
                        help="Experimental native MuJoCo solver with CPU physics state")
    parser.add_argument("--cpu-workers", type=int, default=0,
                        help="MuJoCo worker threads within a CPU physics step (default: 0)")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--xr", action="store_true", help="Render the Part3 scene to the existing CloudXR runtime")
    parser.add_argument("--xr-scene-height", type=float, default=0.0, metavar="METERS",
                        help="Raise the scene as seen in the headset by this many meters (default: 0); "
                             "adjusts only the XR viewpoint, not physical scene coordinates")
    parser.add_argument("--xr-view-right", type=float, default=0.0, metavar="METERS",
                        help="Move the XR viewpoint this many meters to the right of the robot "
                             "(negative: left); turns with the robot; viewpoint only (default: 0)")
    parser.add_argument("--xr-view-back", type=float, default=0.0, metavar="METERS",
                        help="Move the XR viewpoint this many meters behind the robot "
                             "(negative: in front); turns with the robot; viewpoint only (default: 0)")
    parser.add_argument("--xr-anchor-rotation", choices=("follow", "fixed", "smoothed"), default="fixed",
                        help="XR view rotation: fixed = never turn, headset rotation only (FIXED, default; in "
                             "SONIC POSE mode the robot already turns with the operator, so following its yaw "
                             "would add the operator's turn twice); follow = turn with the robot instantly "
                             "(FOLLOW_PRIM); smoothed = turn with the robot with a 1 s lag (FOLLOW_PRIM_SMOOTHED)")
    parser.add_argument("--xr-realign-button", choices=("a", "b", "x", "y", "none"), default="y",
                        help="Press this face button alone (then release) to turn the XR view to the robot's "
                             "heading and put the viewpoint back at the --xr-view-right/--xr-view-back offset "
                             "in the robot's frame; view only, robot control unchanged (default: y; "
                             "SONIC uses face buttons only in combos, which cancel the press)")
    parser.add_argument("--xr-realign-key", default="y", metavar="KEY",
                        help="Also run the same view realign when KEY is pressed in this terminal "
                             "(T2; for hand tracking without controllers), e.g. y. Off by default")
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
    parser.add_argument("--record-dir", default=None,
                        help="Recording folder (default: datasets/Drill for --scene gsr, "
                             "datasets/BlockPickNPlace. otherwise)")
    parser.add_argument("--recording-folders", action=argparse.BooleanOptionalAction, default=True,
                        help="Store each recording and its MP4s together in a timestamped folder "
                             "(default on; --no-recording-folders writes HDF5 files directly in --record-dir)")
    parser.add_argument("--episode-timeout-s", type=positive, default=None,
                        help="Optional: end an active recorded episode as failed after this many simulation seconds")
    parser.add_argument("--episode-timeout-wall-s", type=positive, default=None,
                        help="Optional: end an active recorded episode as failed after this many wall-clock "
                             "seconds of running physics (paused time excluded). Default: no limit; the episode "
                             "is saved on GUI Reset or shutdown")
    parser.add_argument("--export-mp4", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--hdf5-buffer", action=argparse.BooleanOptionalAction, default=True,
                        help="Keep each episode's frames in memory and write them to HDF5 at episode end, "
                             "Reset or shutdown (no per-frame HDF5 calls). --no-hdf5-buffer writes every frame")
    parser.add_argument("--sim-lockstep", action="store_true",
                        help="Opt-in: publish a tagged state each frame and step physics only with the policy "
                             "command acknowledging it (start the policy with --sim-lockstep too)")
    parser.add_argument("--lockstep-startup-wait", type=positive, default=0.05,
                        help="Seconds to wait for an ACK per frame before physics starts")
    parser.add_argument("--side-cam", nargs="?", const="640x360", default=None, metavar="WxH",
                        help="Also record the Demo side camera (default 640x360); needs --record")
    parser.add_argument("--ego-cam", action=argparse.BooleanOptionalAction, default=True,
                        help="Render and record the robot-view (ego) camera; --no-ego-cam with --side-cam "
                             "records only the side view. The PICO XR view is unaffected")
    parser.add_argument("--scene", choices=("part3", "rt758", "gsr"), default="part3",
                        help="gsr: GSR hex-drive wall task; part3: Part3/Part1 workcell (default); rt758: RT758 RB-Y1 assembly workbench "
                             "(tabletop, bin, ArUco jig, 5 peg/socket pairs) with the same G1 and SONIC control")
    parser.add_argument("--rt758-root", default="/root/workspace/RT758-RBY1-Assembly",
                        help="Cloned RT758-RBY1-Assembly repository (reads sim/blocks and sim/markers.json)")
    parser.add_argument("--foot-diag", action="store_true",
                        help="Diagnostic: log foot contact forces and foot height above the physics floor")
    parser.add_argument("--hand", choices=("dex3", "inspire_ftp"), default="dex3",
                        help="dex3: existing robot (default, unchanged); inspire_ftp: G1 with Inspire FTP hands "
                             "(main_teleop_inspire_ftp.urdf; fingers held open, policy hand commands not applied)")
    parser.add_argument("--dex3-retarget", action="store_true",
                        help="--hand dex3 only: Dex3 fingers follow the T1 hand-tracking retarget "
                             "(start_pico_sonic_teleop.sh --dex3-retarget, ZMQ 5559) when samples are fresh; "
                             "policy hand command otherwise. Off by default")
    args = parser.parse_args(argv)
    if args.record_dir is None:
        args.record_dir = "datasets/Drill" if args.scene == "gsr" else "datasets/BlockPickNPlace."
    if args.scene == "gsr" and not args.cpu_mujoco:
        parser.error("--scene gsr requires --cpu-mujoco")
    if args.dex3_retarget and args.hand != "dex3":
        parser.error("--dex3-retarget requires --hand dex3")
    # Read by native_collisions.restore_cpu_collision_data inside the solver factory.
    os.environ["SONIC_HAND"] = args.hand
    args.device = args.device or ("cpu" if args.cpu_mujoco else "cuda:0")
    if args.cpu_mujoco and (args.device != "cpu" or args.foot_diag):
        parser.error("--cpu-mujoco requires CPU physics state and does not support --foot-diag")
    if args.cpu_workers < 0 or (args.cpu_workers and not args.cpu_mujoco):
        parser.error("--cpu-workers must be nonnegative and requires --cpu-mujoco when nonzero")
    if not math.isfinite(args.xr_scene_height):
        parser.error("xr-scene-height must be finite")
    if not (math.isfinite(args.xr_view_right) and math.isfinite(args.xr_view_back)):
        parser.error("xr-view-right and xr-view-back must be finite")
    args.record = args.record and not args.view_only
    if args.side_cam is not None:
        try:
            width, height = (int(value) for value in args.side_cam.lower().split("x"))
        except ValueError:
            parser.error("--side-cam expects WxH, e.g. 640x360")
        if width <= 0 or height <= 0:
            parser.error("--side-cam size must be positive")
        args.side_cam = (width, height) if args.record else None
    # --record --no-ego-cam without --side-cam: state-only recording (scene state, robot state,
    # actions; no camera is created, so Replicator leaves async rendering on). Images are
    # rendered offline from the recorded scene state (replay_render.py).
    args.state_only = bool(args.record and not args.ego_cam and not args.side_cam)
    ratio = args.physics_hz / args.record_hz
    if ratio < 1 or not math.isclose(ratio, round(ratio)):
        parser.error("physics-hz must be an integer multiple of state-hz")
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    from ..sonic_isaac.simulation_lock import acquire_simulator_lock
    simulation_lease = acquire_simulator_lock()
    from isaaclab.app import AppLauncher
    kit_args = ""
    multi_gpu = os.environ.get("SONIC_RENDER_MULTI_GPU", "0") == "1"
    if args.xr and multi_gpu:
        # Experimental (SONIC_RENDER_MULTI_GPU=1): RTX multi-GPU over GPUs 0,1 while the
        # primary render GPU stays 0 for CloudXR swapchain sharing.
        kit_args = ("--/renderer/multiGpu/enabled=true --/renderer/multiGpu/autoEnable=true "
                    "--/renderer/multiGpu/activeGpus=0,1 --/renderer/multiGpu/maxGpuCount=2 "
                    "--/renderer/activeGpu=0")
    elif args.xr:
        # CloudXR runs on physical GPU 0 on this host. Capping the GPU count
        # alone can select GPU 1 and prevent Vulkan swapchain image sharing.
        kit_args = ("--/renderer/multiGpu/enabled=false --/renderer/multiGpu/autoEnable=false "
                    "--/renderer/activeGpu=0")
    tune_args = render_override_kit_args()
    if tune_args:
        kit_args = (kit_args + " " + tune_args).strip()
        print(f"[SONIC-RENDER-TUNE] kit args: {tune_args}", flush=True)
    # Isaac Lab 3.0 kit_launcher forces headless unless the Kit visualizer is
    # requested ("--viz kit"); with --xr it would also pick the headless XR
    # experience. --no-headless therefore asks for the Kit visualizer explicitly.
    gui_kwargs = {} if args.headless else {"visualizer": ["kit"]}
    launcher = AppLauncher(headless=args.headless, xr=args.xr, device=args.device,
                           enable_cameras=args.record and not args.state_only, kit_args=kit_args, **gui_kwargs)
    if gui_kwargs:
        print("[SONIC-SIM] Desktop window requested: Kit visualizer enabled (--viz kit)", flush=True)
    if kit_args and multi_gpu:
        print("[SONIC-XR] Kit renderer multi-GPU (experimental): active GPUs 0,1, primary GPU 0", flush=True)
    elif kit_args:
        print("[SONIC-XR] Kit renderer uses CloudXR's physical GPU 0", flush=True)
    video = None
    with ExitStack() as stack:
        stack.callback(simulation_lease.close)
        from ..sonic_isaac.app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))
        from .environment import IsaacAdapter, build_environment
        env, cfg = build_environment(args)
        stack.callback(env.close)
        env.reset()
        if args.scene == "gsr":
            from .gsr_wall_drill.scene import DrillTask
            env.drill_task = DrillTask(env)
        if not args.cpu_mujoco and not args.view_only:
            warm_gpu_physics(env, cfg.sim.dt, round(ratio))
        from ..sonic_isaac import perf_detail
        if perf_detail.ENABLED and not args.view_only:
            perf_detail.describe_physics(env, cfg)
            perf_detail.install_write_timers(env)
        # Opt-in (SONIC_CONTACT_STATS=1): per-substep contact/constraint counts; off by default.
        from . import contact_stats as contact_stats_module
        contact_stats = None if args.view_only else contact_stats_module.install(env)
        if args.view_only:
            from ..sonic_isaac.dds_bridge import DDSBridge
            bridge = DDSBridge(connect=False, timeout_s=args.command_timeout)
            stack.callback(bridge.close)
        else:
            bridge = None
        if args.hand == "inspire_ftp":
            from .inspire_hand import InspireIsaacAdapter as IsaacAdapter
        elif args.dex3_retarget:
            from .dex3_retarget_hand import Dex3RetargetIsaacAdapter as IsaacAdapter
        adapter = IsaacAdapter(env, command_timeout=args.command_timeout, bridge=bridge,
                               require_contact_sensors=not args.cpu_mujoco)
        stack.callback(adapter.close)
        # Opt-in (SONIC_ARM_DIAG=1, CPU MuJoCo): left/right arm error, saturation and contacts.
        _ARMDIAG.ACTIVE = None if (args.view_only or not args.cpu_mujoco) else _ARMDIAG.install(env, adapter)
        recorded_action = robot_state_sampler = smpl_subscriber = None
        if args.record:
            from ..sonic_isaac.video_recording import SimulationVideoRecorder
            from .recorded_smpl import RecordedSmplSubscriber

            smpl_subscriber = RecordedSmplSubscriber()
            stack.callback(smpl_subscriber.close)
            metadata = {"action_timing": "applied_on_final_physics_substep"}
            if args.cpu_mujoco:
                from .recorded_robot_state import CpuRecordedRobotState

                robot_state_sampler = CpuRecordedRobotState.from_environment(env)
                metadata["robot_state"] = robot_state_sampler.metadata
            from ..sonic_isaac.environment import detect_quaternion_order
            metadata["scene_state"] = {
                "source": "InteractiveScene.get_state(is_relative=False), env 0, sampled after the "
                          "frame's physics substeps and before rendering (same instant as robot_state)",
                "quaternion_order": detect_quaternion_order(env.scene["robot"].data),
                "replay": "InteractiveScene.reset_to(state, is_relative=False) then render (replay_render.py)",
            }
            if args.state_only:
                print("[SONIC-VIDEO] state-only recording: no camera; scene state saved per frame for offline rendering",
                      flush=True)
            cameras = {"rgb": "robot_pov_cam"} if args.ego_cam else {}
            if args.side_cam:
                cameras["side"] = "demo_cam_side"
            video = SimulationVideoRecorder(args.record_dir, args.record_hz, cameras=cameras,
                                            joint_names=adapter.joint_names, metadata=metadata,
                                            buffer_frames=args.hdf5_buffer,
                                            recording_folders=args.recording_folders)
            recorded_action = {}
            stack.callback(video.close)
            print(f"[SONIC-VIDEO] HDF5: {video.path}; save and MP4 export on Reset or shutdown", flush=True)
            print(f"[SONIC-VIDEO] HDF5 frame buffering: {'on (written at episode end/Reset/shutdown)' if args.hdf5_buffer else 'off (written every frame)'}",
                  flush=True)
        from ..sonic_isaac.session_control import (
            SIM_ENDPOINT, SessionControlServer, episode_completion_socket, report_episode_completion,
        )
        control = SessionControlServer(SIM_ENDPOINT)
        stack.callback(control.close)
        task_success = None
        success_reason = "Part3 seated in Part1"
        if args.scene == "gsr":
            success_reason = "GSR wall screw seated"
            if video is not None:
                task_success = env.drill_task
                # Screw resistance T0 etc. into each episode's attrs metadata_json (episode start).
                video.episode_metadata = env.drill_task.on_episode_start
        if video is not None:
            episode_completions = episode_completion_socket(control.context, receive=False)
            stack.callback(episode_completions.close)
            limits = []
            if args.episode_timeout_wall_s is not None:
                limits.append(f"{args.episode_timeout_wall_s:g} wall-clock seconds")
            if args.episode_timeout_s is not None:
                limits.append(f"{args.episode_timeout_s:g} simulation seconds")
            if limits:
                print(f"[SONIC-SIM] Episode time limit: {' or '.join(limits)} (whichever first)", flush=True)
            else:
                print("[SONIC-SIM] Episode time limit: none; HDF5 saved on GUI Reset or shutdown", flush=True)
            if args.cpu_mujoco and args.scene == "part3":
                from .task_success import Part3SeatDetector

                task_success = Part3SeatDetector.from_environment(env)
                print("[SONIC-SIM] Part3 seated in Part1: save success, reset, then wait for Play", flush=True)
        startup = None
        if not args.view_only and not args.sim_lockstep:
            from ..sonic_isaac.command_readiness import ControlStartupMonitor
            startup = ControlStartupMonitor(args.policy_feedback_endpoint, args.policy_feedback_topic,
                                            args.command_timeout)
            stack.callback(startup.close)
        display = None
        from ..sonic_isaac.xr_display import HeadsetStatus
        headset_status = HeadsetStatus(enabled=args.xr)
        reset_status = None
        if args.xr:
            from isaaclab_teleop import XrAnchorRotationMode

            from ..sonic_isaac.xr_display import XRDisplay
            cfg.xr.anchor_rotation_mode = {
                "follow": XrAnchorRotationMode.FOLLOW_PRIM,
                "fixed": XrAnchorRotationMode.FIXED,
                "smoothed": XrAnchorRotationMode.FOLLOW_PRIM_SMOOTHED,
            }[args.xr_anchor_rotation]
            print(f"[SONIC-XR] Anchor rotation mode={cfg.xr.anchor_rotation_mode.name}", flush=True)
            realign_button = None if args.xr_realign_button == "none" else args.xr_realign_button
            realign_key = None if args.xr_realign_key in (None, "", "none") else args.xr_realign_key
            display = XRDisplay(cfg.xr, scene_height_m=args.xr_scene_height,
                                view_right_m=args.xr_view_right, view_back_m=args.xr_view_back,
                                realign_button=realign_button, realign_key=realign_key)
            stack.callback(display.close)
            print(f"[SONIC-XR] Scene height correction={args.xr_scene_height:+.3f} m "
                  "(viewpoint only)", flush=True)
            print(f"[SONIC-XR] View offset right={args.xr_view_right:+.3f} m "
                  f"back={args.xr_view_back:+.3f} m (viewpoint only, turns with robot)", flush=True)
            print(f"[SONIC-XR] Realign view button={args.xr_realign_button.upper()} "
                  "(press alone, release: view faces robot heading, offset restored)", flush=True)
            if realign_key is not None:
                print(f"[SONIC-XR] Realign view key='{display.realign_key}' in this terminal "
                      f"({'on' if display.realign_key else 'off: stdin is not a TTY'})", flush=True)
        # Kit installs its own handlers during startup; register ours afterward.
        signal.signal(signal.SIGTERM, stop)
        signal.signal(signal.SIGINT, stop)
        sim_time = 0.0
        if not args.view_only:
            adapter.publish_state(sim_time, request_command=False)
        transport = "DDS disabled (view only)" if args.view_only else "DDS domain 0 / lo"
        print(f"[SONIC-SIM] READY: {transport}; XR={args.xr}; no Teleop or policy subprocess", flush=True)
        apply_render_overrides("ready")
        print_render_settings("ready")
        frame_catchup_s = max(0.0, float(os.environ.get("SONIC_FRAME_CATCHUP_MS") or 0.0)) * 1e-3
        print(f"[SONIC-SIM] frame catch-up limit {frame_catchup_s * 1e3:.1f} ms", flush=True)
        # SONIC_MAIN_CPUS="5-9,15-19": pin only this (main simulation) thread; other threads keep theirs.
        main_cpus = os.environ.get("SONIC_MAIN_CPUS", "").strip()
        if main_cpus:
            cores = set()
            for part in main_cpus.split(","):
                first, _, last = part.partition("-")
                cores.update(range(int(first), int(last or first) + 1))
            os.sched_setaffinity(0, cores)
            print(f"[SONIC-SIM] main thread pinned to cores {sorted(os.sched_getaffinity(0))}", flush=True)
        deadline = time.monotonic()
        view_started = deadline
        frames = 0
        next_xr_report = 0.0
        physics_running = False
        play_requested = False
        completed_outcome = None
        completion_report_pending = False
        # Wall-clock seconds of running physics in the current episode (paused/frozen frames excluded).
        episode_wall_s = 0.0
        last_running_frame = None
        from ..sonic_isaac.startup_diagnostics import StartupDiagnostics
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
            from ..sonic_isaac.ground_contact import GROUND_HEIGHT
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
                        if requested and completed_outcome is not None:
                            raise RuntimeError("Wait for the episode to finish saving and resetting")
                        if not requested or not play_requested:
                            adapter.bridge.clear_commands()
                            adapter.reset()
                            if startup is not None:
                                startup.reset()
                        play_requested = requested
                        if not requested:
                            physics_running = False
                            if smpl_subscriber is not None:
                                smpl_subscriber.reset()
                        print(f"[SONIC-SIM] GUI {command.upper()}: "
                              + ("waiting for fresh policy inference" if requested else "physics frozen"), flush=True)
                        control.reply()
                        continue
                    if command in {"resetting", "ready", "failed"}:
                        if command != "ready":
                            play_requested = False
                            physics_running = False
                            if smpl_subscriber is not None:
                                smpl_subscriber.reset()
                            adapter.bridge.clear_commands()
                            if startup is not None:
                                startup.reset()
                        reset_status = {
                            "resetting": "Resetting...\nPreparing the policy again.",
                            "ready": "Reset done. Ready to Play",
                            "failed": "Save or reset failed\nCheck the terminal log.",
                        }[command]
                        if completed_outcome is not None:
                            label = "Success" if completed_outcome == "success" else "Time limit"
                            if command == "resetting":
                                reset_status = f"{label}\nSaving and resetting..."
                            elif command == "ready":
                                completed_outcome = None
                                # T1 manager re-arms Play after an automatic reset (SONIC_AUTO_PLAY_AFTER_COMPLETION).
                                reset_status = (f"{label}: episode saved\nNext episode starting"
                                                if os.environ.get("SONIC_AUTO_PLAY_AFTER_COMPLETION", "0").strip() == "1"
                                                else f"{label}: episode saved\nPress Play for a new episode")
                        elif command == "ready" and video is not None and getattr(video, "last_saved_frames", 0):
                            reset_status = (f"Episode saved ({video.last_saved_frames} frames)\n"
                                            "Press Play for a new episode")
                        control.reply()
                        continue
                    if command != "reset":
                        raise ValueError(f"Unsupported simulator command: {command}")
                    play_requested = False
                    physics_running = False
                    completion_report_pending = False
                    if video is not None:
                        smpl_subscriber.reset()
                        print("[SONIC-VIDEO] Reset: 이번 에피소드 저장 시작", flush=True)
                        saved_path, output_dir = video.reset(export_mp4=args.export_mp4)
                        saved_frames = getattr(video, "last_saved_frames", 0)
                        if saved_frames:
                            print(f"[SONIC-VIDEO] ===== 저장 완료 ===== {saved_frames}프레임, "
                                  f"sim {getattr(video, 'last_saved_sim_s', 0.0):.1f}초 -> {saved_path}", flush=True)
                            if not video.cameras:
                                print("[SONIC-VIDEO] (카메라 없이 state만 저장됨. 영상은 replay_render로 생성)", flush=True)
                            else:
                                print(f"[SONIC-VIDEO] MP4: {output_dir}", flush=True)
                        else:
                            print("[SONIC-VIDEO] 새로 저장할 프레임 없음 (이미 저장됐거나 Play 후 녹화된 프레임 없음)", flush=True)
                    reset_scene(env, adapter, startup)
                    # The GSR drill task is reset in reset_scene(); a second reset would draw T0 again.
                    if task_success is not None and task_success is not getattr(env, "drill_task", None):
                        task_success.reset()
                    if display is not None:
                        display.reset()
                    sim_time = 0.0
                    episode_wall_s = 0.0
                    last_running_frame = None
                    physics_running = False
                    diagnostics.reset()
                    print("[SONIC-SIM] RESET: scene and commands cleared; waiting for Play and new policy inference", flush=True)
                    control.reply()
                except Exception as exc:
                    control.reply(error=str(exc))
            if completion_report_pending:
                completion_report_pending = not report_episode_completion(episode_completions, completed_outcome)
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
                    print("[SONIC-SIM] PHYSICS_RUNNING: SONIC policy inference and DDS command ready; "
                          "physics will keep running", flush=True)
                    apply_render_overrides("physics_running")
                    print_render_settings("physics_running")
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
                               state_seq=state_seq, command_frame=command_frame, action_out=recorded_action)
            sim_time = step_frame(env, adapter, cfg.sim.dt, round(ratio), sim_time, **step_kwargs)
            adapter.perf = None
            if foot_diag is not None and physics_running:
                from ..sonic_isaac.environment import to_numpy
                body_pose = to_numpy(robot_asset.data.body_link_pose_w)[0]
                for i in range(2):
                    forces = to_numpy(foot_sensors[i].data.net_forces_w)[0]
                    foot_diag["force"][i].append(float(np.linalg.norm(forces, axis=-1).sum()))
                    foot_diag["height"][i].append(float(body_pose[foot_ids[i], 2] - GROUND_HEIGHT))
                foot_diag["pelvis"].append(float(body_pose[pelvis_id, 2] - GROUND_HEIGHT))
            physics_ms = (time.monotonic() - physics_start) * 1e3
            if control_ready and video is not None:
                frame_monotonic_ns, frame_wall_ns = time.monotonic_ns(), time.time_ns()
                smpl_frame = smpl_subscriber.sample(now_ns=frame_monotonic_ns)
                robot_state = None if robot_state_sampler is None else robot_state_sampler.sample()
                scene_state = sample_scene_state(env)
            render_ms = image_get_ms = hdf5_write_ms = 0.0
            if not control_ready:
                last_running_frame = None
                from ..sonic_isaac.rendering import render_frozen_scene
                render_frozen_scene(env.sim)
            else:
                now = time.monotonic()
                if last_running_frame is not None:
                    episode_wall_s += now - last_running_frame
                last_running_frame = now
                render_start = time.monotonic()
                env.sim.render()
                render_ms = (time.monotonic() - render_start) * 1e3
                if video is not None:
                    video.capture(env, sim_time, action=recorded_action, robot_state=robot_state, scene_state=scene_state, smpl=smpl_frame,
                                  wall_time_ns=frame_wall_ns, monotonic_time_ns=frame_monotonic_ns)
                    image_get_ms, hdf5_write_ms = video.last_timing_ms
                    if task_success is not None and task_success.update(sim_time):
                        completed_outcome, reason = "success", success_reason
                    elif args.episode_timeout_wall_s is not None and episode_wall_s >= args.episode_timeout_wall_s:
                        completed_outcome, reason = "failure", "time_limit_wall"
                    elif args.episode_timeout_s is not None and sim_time + 1e-9 >= args.episode_timeout_s:
                        completed_outcome, reason = "failure", "time_limit"
                    if completed_outcome is not None:
                        print(f"[SONIC-VIDEO] Episode length: {episode_wall_s:.1f} wall-clock s, "
                              f"{sim_time:.3f} simulation s", flush=True)
                        episode_wall_s = 0.0
                        last_running_frame = None
                        play_requested = physics_running = False
                        smpl_subscriber.reset()
                        video.finish_episode(completed_outcome, reason)
                        completion_report_pending = True
                        label = (reason + ": success") if completed_outcome == "success" else "Time limit"
                        reset_status = f"{label}\nSaving and resetting..."
                        print(f"[SONIC-VIDEO] Episode {completed_outcome} ({reason}) at {sim_time:.3f}s: "
                              f"HDF5 finalized: {video.path}", flush=True)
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
                    print("[SONIC-PERF] stage p90/max ms: " + ", ".join(f"{key}={_np.percentile(values, 90):.1f}/{_np.max(values):.1f}" for key, values in perf_stage.items()), flush=True)
                    if args.cpu_mujoco:
                        try:
                            from .configuration import mujoco_sleep_status
                            _sleep = mujoco_sleep_status()
                            if _sleep:
                                print("[SONIC-PERF] " + _sleep, flush=True)
                        except Exception as _exc:  # diagnostic only
                            print(f"[SONIC-PERF] MuJoCo sleep status unavailable: {_exc}", flush=True)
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
                    if contact_stats is not None:
                        print(contact_stats.report(), flush=True)
                    if _ARMDIAG.ACTIVE is not None:
                        print(_ARMDIAG.ACTIVE.report(), flush=True)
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
                # Do not burst through old deadlines after a slow render: keep at most
                # SONIC_FRAME_CATCHUP_MS of lateness for the next frames to repay.
                deadline = max(deadline, time.monotonic() - frame_catchup_s)
        received = adapter.bridge.latest_receive_sequence()
        print(f"[SONIC-SIM] STOP: frames={frames}, simulation_seconds={sim_time:.3f}, "
              f"dds_body_commands={received}", flush=True)
        if video is not None and args.export_mp4:
            # Kit can terminate the process when the app is closed.
            video.close()
            print(f"[SONIC-VIDEO] MP4: {video.export_mp4()}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
