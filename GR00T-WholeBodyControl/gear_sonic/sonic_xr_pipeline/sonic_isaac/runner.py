"""Run the Demo scene with SONIC DDS commands and a single Kit XR session.

Simulation is advanced explicitly so PD is recomputed at every physics step.
The Dataset row stores pre/post state and every substep command, not merely the
last asynchronous DDS message received at the end of a control interval.
"""
from __future__ import annotations

from contextlib import ExitStack
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import queue
import signal
import sys
import threading
import time

import numpy as np

from .control import COMMANDS, ControlServer, HeadsetControlBridge
from .preflight import find_policy_binary
from .xr_display import HeadsetStatus
from .rendering import render_frozen_scene


def stack_samples(samples):
    """Stack dictionaries only when all physics substeps have the same schema."""
    first = samples[0]
    if isinstance(first, dict):
        keys = set(first)
        if any(set(s) != keys for s in samples):
            raise ValueError("Substep record fields changed")
        return {key: stack_samples([s[key] for s in samples]) for key in first}
    return np.stack([np.asarray(s) for s in samples])


def _sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _stdin_commands(inbox):
    for line in sys.stdin:
        command = line.strip().lower()
        if command:
            inbox.put(command)


def _poll_publication(publisher, sample):
    return publisher.convert_and_publish(
        sample["raw"], sample["valid"], sample["controllers"],
        sample["host_poll_ns"], source_frame_id=int(sample["frame_id"]),
    )


def sample_is_fresh(sample, now_ns, timeout_s):
    stamp = int(sample["host_poll_ns"])
    return stamp > 0 and 0 <= now_ns - stamp <= timeout_s * 1e9


def configure_current_frame_retargeting(isaac_teleop_cfg, execution_config_type=None):
    """Require exact-current-frame XR input for the slower SONIC control loop.

    IsaacTeleop otherwise resolves an unset config to pipelined mode. That is
    useful for fast application loops, but this simulator's policy, four
    physics substeps, rendering and lossless recording can take most of the
    250 ms input watchdog. Returning a previous completed XR frame then makes
    valid live tracking appear stale. Sync mode polls and returns the same
    request, so the watchdog measures the current DeviceIO result.
    """
    if execution_config_type is None:
        from isaacteleop.teleop_session_manager import RetargetingExecutionConfig
        execution_config_type = RetargetingExecutionConfig
    execution = execution_config_type(mode="sync")
    mode = getattr(execution, "mode", None)
    if getattr(mode, "value", mode) != "sync":
        raise RuntimeError("IsaacTeleop exact-current-frame retargeting was not configured")
    isaac_teleop_cfg.retargeting_execution = execution
    return execution


def build_sonic_input_pipeline():
    """Build the XR graph needed by SONIC without Demo's unused wrist IK.

    Direct SONIC control does not consume IsaacTeleop's 32-D Demo action.  It
    consumes the separately captured PICO full-body stream and applies DDS
    motor commands to the simulation.  Reusing the Demo action graph here
    would nevertheless run both ``Se3AbsRetargeter`` wrist nodes every frame.
    Those SDK nodes call ``Rotation.from_quat`` without first honoring the
    controller pose-valid bit, so a normal one-frame invalid controller pose
    (represented by a zero quaternion) tears down the whole XR session.

    Keep one ControllersSource in the action lineage because it supplies the
    raw controller buttons/axes archived by :class:`XRSource`.  The harmless
    four-value locomotion result only satisfies IsaacTeleopDevice's public
    ``action`` output contract; the runner never applies it to the robot.
    Full-body capture is added by ``XRSource.install_capture`` to this graph.
    """
    from isaacteleop.retargeters import (
        LocomotionRootCmdRetargeter,
        LocomotionRootCmdRetargeterConfig,
    )
    from isaacteleop.retargeting_engine.deviceio_source_nodes import ControllersSource
    from isaacteleop.retargeting_engine.interface import OutputCombiner

    controllers = ControllersSource(name="sonic_input_controllers")
    locomotion = LocomotionRootCmdRetargeter(
        LocomotionRootCmdRetargeterConfig(
            initial_hip_height=0.72,
            movement_scale=0.5,
            rotation_scale=0.35,
            dt=1.0 / 100.0,
        ),
        name="sonic_input_action",
    ).connect(
        {
            "controller_left": controllers.output(ControllersSource.LEFT),
            "controller_right": controllers.output(ControllersSource.RIGHT),
        }
    )
    return OutputCombiner({"action": locomotion.output("root_command")})


def configure_sonic_input_pipeline(isaac_teleop_cfg):
    """Select the capture/control-event graph used only by this SONIC runner."""
    isaac_teleop_cfg.pipeline_builder = build_sonic_input_pipeline
    return build_sonic_input_pipeline


def advance_startup(policy, publisher, *, requested, tracking_ok):
    """Warmup is not arming: only an explicit PLAY plus usable input can arm.

    A PLAY pressed during warmup/tracking acquisition remains pending. The
    caller clears the request on STOP/RESET or an active-input watchdog failure.
    Even CONTROL readiness is not permission to step: a fresh official DDS
    LowCmd is still required for every simulation control interval.
    """
    if not requested:
        return "waiting_start" if policy.ready.is_set() else "warming_policy"
    if not tracking_ok:
        return "waiting_tracking"
    if not policy.ready.is_set():
        return "warming_policy"
    if not publisher.armed:
        publisher.start()
    uses_planner = bool(getattr(publisher, "uses_planner", False))
    input_ready = (
        policy.planner_mode.is_set() and policy.pose_published.is_set()
        if uses_planner else
        policy.streaming.is_set() and policy.pose_published.is_set()
    )
    if not input_ready:
        return "waiting_stream"
    policy.send_start_key(planner=uses_planner)
    return "ready" if policy.controlling.is_set() else "waiting_control"


def run(args):

    ########################
    ### 1. Isaac Sim 시작 ###
    ########################

    repo = Path(args.repo_root).resolve()
    os.chdir(repo)
    from isaaclab.app import AppLauncher
    # This must be the first Isaac initialization; downstream modules import
    # scene/task code only after Kit has started.
    app = AppLauncher(headless=args.headless, xr=True, device=args.device,
                      enable_cameras=False, multi_gpu=not getattr(args, "single_gpu", False)).app
    with ExitStack() as stack:
        from .app_lifetime import AppLifetime
        stack.push(AppLifetime(app))
        from isaaclab_teleop import create_isaac_teleop_device, poll_control_events
        from .environment import build_environment, IsaacAdapter
        from .xr_source import XRSource
        from .smpl_stream import SonicPublisher, validate_body
        from .recording import EpisodeRecorder
        from .policy_process import PolicyProcess

        ############################
        ### 2. 환경·PICO·SMPL 연결 ###
        ############################

        env, cfg = build_environment(args)
        stack.callback(env.close)
        env.reset()
        configure_current_frame_retargeting(cfg.isaac_teleop)
        configure_sonic_input_pipeline(cfg.isaac_teleop)
        trace_enabled = bool(getattr(args, "trace_io", False))
        xr = XRSource(trace_inputs=True).install_capture() if trace_enabled else XRSource().install_capture()
        stack.callback(xr.close)
        # Enterprise full-body teleoperation must use SONIC's streamed SMPL
        # encoder (mode 2), so the PICO leg/pelvis pose sequence conditions the
        # policy.  planner_vr3pt observes only head/wrists and expects joystick
        # locomotion, which is a different interaction mode.  Demo faces +Y,
        # hence the +pi/2 heading correction.
        publisher = SonicPublisher(
            repo, target_fps=args.record_hz,
            control_mode="streamed", initial_heading=np.pi / 2,
        )
        stack.callback(publisher.close)
        adapter = IsaacAdapter(env, command_timeout=args.command_timeout,
                               contact_threshold_n=args.contact_threshold)
        stack.callback(adapter.close)
        control = ControlServer(args.control_socket)
        stack.callback(control.close)
        headset_control = HeadsetControlBridge()
        # Consume the public SDK control events below. Do not also register
        # legacy callbacks, which would dispatch the same remote event twice.
        teleop = create_isaac_teleop_device(
            cfg.isaac_teleop, sim_device=args.device, callbacks={},
            cloudxr_env_file=str(repo / "isaac-teleop-share/pico.env"),
            auto_launch_cloudxr=os.environ.get("SONIC_REUSE_CLOUDXR") != "1",
            mcap_record_path=args.mcap_record_path,
        )
        stack.enter_context(teleop)
        teleop.reset()

        ###############################
        ### 3. SONIC 정책·데이터셋 준비 ###
        ###############################

        dataset = args.dataset_file
        if dataset is None:
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            dataset = repo / "datasets" / f"sonic_isaac_{stamp}.hdf5"
        trace = None
        if trace_enabled:
            from .io_trace import IOTrace
            trace = IOTrace(Path(dataset).with_suffix(".io"), max_samples=300)
            stack.callback(trace.close)
            publisher.io_trace = trace
            trace.emit("simulation_mapping", adapter.metadata())
            print(f"[IO-TRACE] Enabled: {trace.directory} (diagnostics only; no control gates bypassed)", flush=True)
        binary = args.policy_binary or find_policy_binary(repo)
        policy = PolicyProcess(repo, binary, trace_directory=trace.directory if trace else None)
        stack.callback(policy.stop)
        # Prewarm while physics is frozen. This sends neither a human pose nor
        # the keyboard start key; INIT/WAIT outputs are never applied to Isaac.
        overlay_enabled = getattr(args, "xr_status_overlay", True)
        headset_status = HeadsetStatus(enabled=overlay_enabled)
        print(f"[SONIC-ISAAC] Custom XR status overlay={'enabled' if overlay_enabled else 'disabled'}; PICO Play/Stop and tracking unchanged.", flush=True)
        model_paths = ["policy/sonic_v1_1/model_encoder.onnx", "policy/sonic_v1_1/model_decoder.onnx",
                       "policy/sonic_v1_1/observation_config.yaml", "planner/target_vel/V2/planner_sonic.onnx"]
        metadata = {
            "task_prompt": args.task_prompt,
            "renderer_multi_gpu_requested": not getattr(args, "single_gpu", False),
            "xr_status_overlay": overlay_enabled,
            "isaac_teleop_retargeting_execution": "sync: exact current DeviceIO/OpenXR frame",
            "isaac_teleop_input_pipeline": "SONIC capture-only: controller buttons/axes + injected PICO full body; Demo wrist IK action is not evaluated",
            "frozen_render": "Kit/XR updates without repeated PhysX forward; reset and post-physics renders unchanged",
            "task": "Isaac-PickPlace-Demo-G1-Abs-v0 scene / SONIC direct effort control",
            "xr": xr.metadata(), "smpl": publisher.metadata(), "simulation": adapter.metadata(),
            "physics_hz": args.physics_hz, "record_hz": args.record_hz,
            "seed": args.seed,
            "contact_threshold_N": args.contact_threshold,
            "policy_command": policy.command,
            "models_sha256": {p: _sha256(repo / "gear_sonic_deploy" / p) for p in model_paths},
            "policy_source_frame_id": "unknown: DDS LowCmd does not echo originating PICO/SMPL frame ID",
            "policy_action": "DDS physical motor targets/gains/feedforward, NOT raw ONNX network action",
            "labels": "operator-provided episode outcome; unknown is not failure",
            "headset_controls": "CloudXR teleop_command START -> SONIC start; STOP -> pause; RESET -> scene reset. Terminal controls optional.",
            "synchronization": "Official asynchronous DDS: Isaac publishes LowState/IMU, waits for the next validated 50-Hz LowCmd, then copies that command over four 200-Hz physics substeps.",
            "timing": "host monotonic and simulation time are different clocks; XR capture time unavailable",
        }
        recorder = EpisodeRecorder(dataset, metadata=metadata, allocation_block=64)
        stack.callback(recorder.close)

        ####################################
        ### 4. 실행 상태 변수와 제어 기능 준비 ###
        ####################################

        inbox = queue.Queue()
        if sys.stdin.isatty():
            threading.Thread(target=_stdin_commands, args=(inbox,), daemon=True).start()
        stop_event = threading.Event()
        previous_handlers = {}
        for sig in (signal.SIGINT, signal.SIGTERM):
            previous_handlers[sig] = signal.signal(sig, lambda *_: stop_event.set())
            stack.callback(signal.signal, sig, previous_handlers[sig])

        latest = xr.empty_sample()
        smpl = publisher.empty_sample()
        last_packet = {"pose_sent": False, "pose_frame_index": np.int64(-1),
                       "source_frame_id": np.int64(-1), "source_timestamp_ns": np.int64(-1),
                       "send_monotonic_ns": np.int64(-1), "heading": np.float32(0),
                       "heading_increment": np.float32(0), "fps": np.float32(0),
                       "reference_timestamp_ns": np.int64(-1), "reference_frames_added": np.int64(0)}
        active = False
        start_requested = False
        publisher_started = False
        start_request_ns = 0
        sim_time = 0.0
        interval = 0
        previous_row_ns = None
        last_print = 0.0
        reset_epoch = 0
        phase = "warming_policy"
        pause_reason = None
        measured_fps = None
        last_timing = {}

        def status():
            now = time.monotonic_ns()
            usable, reason = validate_body(latest["raw"], latest["valid"])
            if usable and not sample_is_fresh(latest, now, args.xr_timeout):
                usable, reason = False, "stale_or_unknown_host_poll_time"
            return {"active": active, "starting": start_requested and not active,
                    "phase": "active" if active else phase, "pause_reason": pause_reason,
                    "recording": recorder.active_episode is not None,
                    "episode": recorder.active_episode, "rows": recorder.committed_frames,
                    "valid_joints": int(np.count_nonzero(latest["valid"])),
                    "controllers_available": {side: bool(value["available"]) for side, value in latest["controllers"].items()},
                    "tracking_usable": bool(usable), "tracking_reason": reason,
                    "xr_age_s": (now - int(latest["host_poll_ns"])) / 1e9 if latest["host_poll_ns"] > 0 else None,
                    "policy_alive": policy.started and policy.poll() is None, "dataset": str(dataset),
                    "policy_ready": policy.ready.is_set(),
            "policy_streaming": policy.streaming.is_set(),
                    "policy_planner_mode": policy.planner_mode.is_set(),
                    "policy_smpl_ready": policy.smpl_ready.is_set(),
                    "policy_sync": "exact_state_command_lockstep",
                    "teleop_input_mode": publisher.control_mode,
                    "sim_time": sim_time, "measured_fps": measured_fps,
                    "sim_to_wall_ratio": measured_fps / args.record_hz if measured_fps is not None else None,
                    "timing_ms": last_timing}

        def pause(*, rewarm=True, reason=None):
            nonlocal active, start_requested, publisher_started, phase, pause_reason
            was_armed = publisher_started or active or policy.controlling.is_set()
            active = start_requested = publisher_started = False
            publisher.stop()
            adapter.bridge.cancel_request()
            # A first SDK RESET must not repeatedly cancel an unarmed warmup.
            # Once armed, however, a fresh child is needed to discard history.
            if was_armed or not rewarm:
                policy.stop()
                if rewarm:
                    adapter.publish_state(sim_time)
                    policy.start()
            recorder.flush()
            phase = "paused"
            pause_reason = reason

        def report():
            nonlocal last_print
            state = status()
            if time.monotonic() - last_print >= 2:
                last_print = time.monotonic()
                print("[SONIC-ISAAC] " + json.dumps(state), flush=True)
            if active:
                recording_label = "RECORDING" if recorder.active_episode is not None else "NOT RECORDING"
                message = f"SONIC ACTIVE / {recording_label}\nPICO STOP: pause | RESET: reset scene"
            elif pause_reason:
                message = f"PAUSED: {pause_reason}\nPICO STOP then PLAY to retry"
            elif phase == "waiting_tracking":
                message = f"PLAY received; waiting for body tracking\n{state['tracking_reason']}\nCheck PICO body-tracking calibration"
            elif phase == "warming_policy":
                message = "SONIC warming up; robot is frozen\nPLAY can be pressed now and will be kept pending"
            elif phase in ("waiting_stream", "waiting_control"):
                message = "PLAY received; preparing SONIC control\nRobot remains frozen until a matched command arrives"
            elif not state["tracking_usable"]:
                message = f"SONIC READY / BODY INPUT NOT READY\n{state['tracking_reason']}\nPICO PLAY will wait for usable body tracking"
            else:
                message = "SONIC READY\nPICO PLAY: control + record | RESET: reset scene"
            headset_status.show(message)

        print(f"[SONIC-ISAAC] Dataset: {dataset}", flush=True)
        print("[SONIC-ISAAC] PICO controls: PLAY = SONIC + recording, STOP = pause, RESET = scene reset. No terminal start required.", flush=True)
        print("[SONIC-ISAAC] Optional terminal: start | pause | record | success | failure | reset | status | stop", flush=True)
        print("[SONIC-ISAAC] start = arm policy + new episode. success/failure = label and pause. reset = unlabelled end + scene reset.", flush=True)
        print("[SONIC-ISAAC] Physics remains frozen until start; contact forces are N, joint torques are N*m.", flush=True)
        print("[SONIC-ISAAC] IsaacTeleop retargeting=sync; stale-input checks use the current XR poll.", flush=True)
        print("[SONIC-ISAAC] Prewarming SONIC unarmed. Each Isaac 20-ms interval requires its exact SONIC command ACK.", flush=True)
        # Hashes, file setup and widgets can take longer than the controller's
        # state watchdog. Spawn only immediately before the heartbeat loop.
        print("[SONIC-ISAAC] Preparing SMPL/FK math (no input publishing or recording)...", flush=True)


        ###################################
        ### 5. SMPL과 SONIC 정책 사전 준비 ###
        ###################################

        publisher.converter.warmup()
        publisher.prepare()
        adapter.publish_state(sim_time)
        policy.start()

        with __import__("torch").inference_mode():

            ############################################
            ### 6. 메인 루프: PICO 입력과 Play/Stop 처리 ###
            ############################################

            while app.is_running() and not stop_event.is_set():
                loop_start_ns = time.monotonic_ns()
                sent_this_interval = False
                if policy.started and policy.poll() is not None:
                    raise RuntimeError(f"SONIC controller exited with status {policy.poll()}")
                # Reading input uses Kit's session and renders the custom world.
                teleop.advance()
                teleop_end_ns = time.monotonic_ns()
                received = xr.get_snapshot(teleop)
                if received is not None:
                    boundary = received.pop("io_boundary", None)
                    latest = received
                    if not sample_is_fresh(latest, time.monotonic_ns(), args.xr_timeout):
                        publisher.stop()
                    result = _poll_publication(publisher, latest)
                    if trace is not None:
                        trace.input_sample(latest, boundary, result, reset_epoch=reset_epoch, policy_generation=policy.generation)
                    smpl = result["smpl"]
                    if result["pose_sent"]:
                        sent_this_interval = True
                        last_packet = {key: result[key] for key in last_packet}
                        if start_requested:
                            policy.mark_pose_published()
                input_end_ns = time.monotonic_ns()
                now_ns = time.monotonic_ns()
                tracking_ok, _ = validate_body(latest["raw"], latest["valid"])
                tracking_ok = tracking_ok and sample_is_fresh(latest, now_ns, args.xr_timeout)

                commands = control.poll()
                for command in headset_control.commands(poll_control_events(teleop)):
                    print(f"[SONIC-ISAAC] PICO {command.upper()} received", flush=True)
                    commands.append((command, None))
                while not inbox.empty():
                    commands.append((inbox.get_nowait(), None))
                for command, address in commands:
                    error = None
                    if command not in COMMANDS:
                        error = "Unknown command"
                    elif command == "start":
                        if not start_requested:
                            start_requested = True
                            publisher_started = False
                            start_request_ns = now_ns
                            previous_row_ns = None
                            pause_reason = None
                    elif command == "pause":
                        pause()
                    elif command == "record":
                        if recorder.active_episode:
                            recorder.end_episode("unknown", "manual recording stop")
                        else:
                            recorder.start_episode({"task_prompt": args.task_prompt, "reset_epoch": reset_epoch})
                        previous_row_ns = None
                    elif command in ("success", "failure"):
                        if recorder.active_episode is None:
                            error = "No active episode to label"
                        else:
                            pause()
                            recorder.end_episode(command, "operator label")
                    elif command == "reset":
                        pause()
                        publisher.reset()
                        if recorder.active_episode:
                            recorder.end_episode("unknown", "operator reset")
                        env.reset()
                        adapter.reset()
                        teleop.reset()
                        reset_epoch += 1
                        latest = xr.empty_sample()
                        smpl = publisher.empty_sample()
                        tracking_ok = False
                        previous_row_ns = None
                    elif command == "stop":
                        stop_event.set()
                    reply = status()
                    if error:
                        reply["error"] = error
                    if address:
                        control.reply(address, reply)
                    else:
                        print("[SONIC-ISAAC] " + json.dumps(reply), flush=True)

                if publisher_started and (not tracking_ok or not publisher.armed):
                    pause(reason="XR invalid/stale")
                    print("[SONIC-ISAAC] XR invalid/stale: paused. Restore tracking, then PICO STOP -> PLAY.", flush=True)
                if active and not publisher.uses_planner and not policy.smpl_ready.is_set():
                    pause(reason="SONIC SMPL reference lost")
                    print("[SONIC-ISAAC] Applied SMPL reference lost: paused; physics frozen. PICO STOP -> Play to retry.", flush=True)
                state_seq = adapter.publish_state(sim_time)
                phase = advance_startup(policy, publisher, requested=start_requested, tracking_ok=tracking_ok)
                publisher_started = publisher.armed
                if start_requested and not active:
                    if now_ns - start_request_ns > args.startup_timeout * 1e9:
                        pause(reason="startup timed out")
                        print("[SONIC-ISAAC] Policy startup timed out; physics stays frozen. Check controller logs.", flush=True)
                report()
                startup_end_ns = time.monotonic_ns()
                if phase != "ready" or stop_event.is_set():
                    # reset() already forwards changed poses; active intervals
                    # render normally below. Idle frames must not repeat that
                    # PhysX/Fabric refresh while still pumping the XR/UI loop.
                    render_frozen_scene(env.sim)
                    time.sleep(0.002)
                    continue

                start_ns = time.monotonic_ns()
                # The untagged state above is a watchdog heartbeat during
                # startup.  Once CONTROL is ready, publish a distinct tagged
                # snapshot and accept only the command acknowledging that exact
                # snapshot.  Thus a slow Isaac frame cannot skip seven SONIC
                # policy/reference iterations.


                #########################################
                ### 7. SONIC 명령 수신 후 Isaac 물리 진행 ###
                #########################################

                state_seq = adapter.publish_state(sim_time, request_command=True)
                command_frame = adapter.bridge.wait_for_command(state_seq, args.command_timeout)
                command_ns = time.monotonic_ns()
                if trace is not None:
                    trace.command_reply(state_seq, policy.generation, command_frame)
                if command_frame is None:
                    adapter.bridge.cancel_request(state_seq)
                    pause(reason="no fresh SONIC LowCmd")
                    print("[SONIC-ISAAC] No exact SONIC command ACK: physics NOT advanced. PICO STOP -> PLAY to retry.", flush=True)
                    continue
                if stop_event.is_set():
                    break
                if not sample_is_fresh(latest, command_ns, args.xr_timeout):
                    pause(reason="XR expired while waiting for policy")
                    continue
                if not active:
                    active = True
                    if recorder.active_episode is None:
                        recorder.start_episode({"task_prompt": args.task_prompt, "reset_epoch": reset_epoch})
                    print("[SONIC-ISAAC] Fresh SONIC LowCmd received; simulation and recording started.", flush=True)
                pre_snapshot_start_ns = time.monotonic_ns()
                pre = adapter.snapshot_state()
                pre_snapshot_end_ns = time.monotonic_ns()
                physics_start_ns = time.monotonic_ns()
                if not sample_is_fresh(latest, physics_start_ns, args.xr_timeout):
                    pause(reason="XR expired before physics step")
                    continue
                if physics_start_ns - int(command_frame["received_monotonic_ns"]) > args.command_timeout * 1e9:
                    pause(reason="SONIC command expired before physics step")
                    continue
                applied_policy_generation = policy.generation
                adapter.trace_io = trace is not None and trace.wants_sequence("dds_to_simulation", applied_policy_generation, state_seq)
                substeps = []
                watchdog_tripped = False
                physics_dt = 1.0 / args.physics_hz
                physics_substeps = args.physics_hz // args.record_hz
                command_record = adapter.apply_implicit_command(
                    force_hold=not tracking_ok, expected_state_seq=state_seq,
                    command_frame=command_frame,
                )
                watchdog_tripped = command_record.get("body", {}).get("watchdog_hold", False)
                command_apply_ns = time.monotonic_ns()
                for substep_index in range(physics_substeps):
                    # PhysX evaluates the implicit drive at every substep; only
                    # the 50-Hz boundary needs a host-visible scene refresh.
                    adapter.robot.write_data_to_sim()
                    env.sim.step(render=False)
                    if substep_index + 1 == physics_substeps:
                        env.scene.update(physics_dt)
                    step_record = {**command_record,
                                   "host_apply_ns": np.int64(command_apply_ns),
                                   "sim_time_before": np.float64(sim_time)}
                    sim_time += physics_dt
                    substeps.append(step_record)
                physics_end_ns = time.monotonic_ns()
                adapter.publish_state(sim_time)
                env.sim.render()
                render_end_ns = time.monotonic_ns()
                post = adapter.snapshot_state()
                post_snapshot_end_ns = time.monotonic_ns()
                if trace is not None:
                    trace.simulation_step(request_seq=state_seq, policy_generation=applied_policy_generation,
                                          command_frame=command_frame, substeps=substeps, pre=pre, post=post,
                                          interval=interval, sim_time=sim_time)
                end_ns = time.monotonic_ns()
                if watchdog_tripped:
                    pause(reason="DDS body command expired")
                    print("[SONIC-ISAAC] Stale DDS body command: paused. PICO STOP -> PLAY to retry.", flush=True)
                measured_dt = (end_ns - previous_row_ns) * 1e-9 if previous_row_ns is not None else np.nan
                measured_fps = float(1 / measured_dt) if measured_dt > 0 else None
                if recorder.active_episode:
                    frame_build_start_ns = time.monotonic_ns()

                    #########################
                    ### 8. 데이터 기록과 종료 ###
                    #########################

                    frame = {
                        "time": {"interval_index": np.int64(interval), "reset_epoch": np.int64(reset_epoch),
                                 "wall_ns": np.int64(time.time_ns()), "step_start_ns": np.int64(start_ns),
                                 "step_end_ns": np.int64(end_ns), "sim_time_after": np.float64(sim_time),
                                 "sim_dt": np.float64(1.0 / args.record_hz),
                                 "policy_wait_s": np.float64((command_ns - start_ns) * 1e-9),
                                 "physics_apply_s": np.float64((physics_end_ns - physics_start_ns) * 1e-9),
                                 "publish_render_s": np.float64((render_end_ns - physics_end_ns) * 1e-9),
                                 "host_dt": np.float64(measured_dt),
                                 "measured_fps": np.float64(1 / measured_dt if measured_dt > 0 else np.nan)},
                        "pico": latest, "smpl": smpl,
                        "sonic": {**last_packet, "originating_policy_input_frame_id": np.int64(-1),
                                  "policy_generation": np.int64(applied_policy_generation),
                                  "published_state_seq": np.uint64(state_seq),
                                  "body_state_acknowledged": True,
                                  "sent_this_interval": bool(sent_this_interval),
                                  "originating_policy_input_frame_available": False,
                                  "raw_network_action_available": False},
                        "command_substeps": stack_samples([
                            {key: value for key, value in step.items() if key != "io_diagnostic"} for step in substeps
                        ]),
                        "pre": pre, "post": post,
                        "quality": {"tracking_valid": bool(tracking_ok),
                                    "source_age_s": np.float64((physics_start_ns - int(latest["host_poll_ns"])) * 1e-9),
                                    "control_active_after_step": bool(active)},
                    }
                    frame_build_end_ns = time.monotonic_ns()
                    recorder.append(frame)
                    record_end_ns = time.monotonic_ns()
                else:
                    frame_build_start_ns = post_snapshot_end_ns
                    frame_build_end_ns = post_snapshot_end_ns
                    record_end_ns = post_snapshot_end_ns
                last_timing = {
                    "xr": round((teleop_end_ns - loop_start_ns) * 1e-6, 2),
                    "input": round((input_end_ns - teleop_end_ns) * 1e-6, 2),
                    "control": round((startup_end_ns - input_end_ns) * 1e-6, 2),
                    "policy_wait": round((command_ns - start_ns) * 1e-6, 2),
                    "pre_snapshot": round((pre_snapshot_end_ns - pre_snapshot_start_ns) * 1e-6, 2),
                    "physics": round((physics_end_ns - physics_start_ns) * 1e-6, 2),
                    "publish_render": round((render_end_ns - physics_end_ns) * 1e-6, 2),
                    "post_snapshot": round((post_snapshot_end_ns - render_end_ns) * 1e-6, 2),
                    "frame_build": round((frame_build_end_ns - frame_build_start_ns) * 1e-6, 2),
                    "record": round((record_end_ns - frame_build_end_ns) * 1e-6, 2),
                    "total": round((record_end_ns - loop_start_ns) * 1e-6, 2),
                }
                previous_row_ns = end_ns
                interval += 1
                # Wall pacing never fabricates a simulation/source timestamp.
                time.sleep(max(0.0, 1 / args.record_hz - (time.monotonic_ns() - loop_start_ns) * 1e-9))
        pause(rewarm=False)
        if recorder.active_episode:
            recorder.end_episode("unknown", "operator stop or simulator shutdown")
        recorder.flush()
        print(f"[SONIC-ISAAC] Closed dataset: {dataset}", flush=True)
