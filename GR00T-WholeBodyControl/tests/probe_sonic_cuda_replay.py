"""Bounded replay of saved effort targets in the Demo simulator only.

By default no policy process or DDS networking. --cycle-unarmed-policy opts in
to loopback-only DDS and an unarmed policy restart; no policy commands are used.
Never writes the source HDF5. Optional XR
reuses the existing CloudXR service; incoming Play/Reset commands are ignored.
Per-phase CUDA fences locate asynchronous errors without changing production.
"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import signal
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--confirm-recorded-simulation-only", action="store_true", required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--xr", action="store_true")
    parser.add_argument("--single-gpu", action="store_true")
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--cycle-unarmed-policy", action="store_true",
                        help="Loopback DDS only; warm, stop/restart an unarmed policy after replay")
    parser.add_argument("--skip-policy-rewarm", action="store_true", help="Compare stop-only with stop/restart")
    parser.add_argument("--policy-stop-mode", choices=("normal", "keep-alive", "term", "kill"), default="normal")
    parser.add_argument("--keep-alive-delay", type=float, default=0.25)
    parser.add_argument("--post-forward", choices=("normal", "skip", "split"), default="normal",
                        help="Diagnostic only: isolate repeated kinematics/Fabric refresh after physics")
    parser.add_argument("--pause-safe-render", action="store_true",
                        help="Test the production frozen renderer, including pause/resume and reset")
    parser.add_argument("--no-phase-fences", action="store_true",
                        help="Keep asynchronous CUDA scheduling; OK then means submitted, not completed")
    parser.add_argument("--resets", type=int, default=0)
    parser.add_argument("--steps", type=int, default=8)
    args = parser.parse_args()
    if not 0 <= args.resets <= 5 or not 4 <= args.steps <= 40:
        parser.error("resets=0..5; steps=4..40")
    if not 0 <= args.keep_alive_delay <= 0.5:
        parser.error("keep-alive-delay=0..0.5 seconds")
    if args.overlay and not args.xr:
        parser.error("overlay requires xr")
    if args.pause_safe_render and args.post_forward != "normal":
        parser.error("production renderer test cannot combine with diagnostic forward overrides")
    if args.skip_policy_rewarm and not args.cycle_unarmed_policy:
        parser.error("skip-policy-rewarm requires cycle-unarmed-policy")
    if args.policy_stop_mode != "normal" and not (args.cycle_unarmed_policy and args.skip_policy_rewarm):
        parser.error("alternate stop mode requires cycle-unarmed-policy and skip-policy-rewarm")
    if args.xr and os.environ.get("SONIC_REUSE_CLOUDXR") != "1":
        parser.error("XR probe requires explicitly reused CloudXR")
    import h5py
    import numpy as np
    with h5py.File(args.dataset, "r") as archive:
        torques = archive["episodes/episode_000000/frames/command_substeps/articulation_effort_target"][0].copy()
        import json
        recorded_names = json.loads(archive.attrs["metadata_json"])["simulation"]["joint_names"]
    if torques.shape != (4, 43) or not np.isfinite(torques).all():
        raise ValueError("Expected four recorded, finite 43-joint effort targets")
    repo = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo))
    from isaaclab.app import AppLauncher
    app = AppLauncher(headless=True, xr=args.xr, device="cuda:0", enable_cameras=False,
                      multi_gpu=not args.single_gpu).app
    import torch
    from types import SimpleNamespace
    from gear_sonic.sonic_xr_pipeline.sonic_isaac.app_lifetime import AppLifetime
    from gear_sonic.sonic_xr_pipeline.sonic_isaac.environment import build_environment, IsaacAdapter
    from gear_sonic.sonic_xr_pipeline.sonic_isaac.dds_bridge import DDSBridge
    from gear_sonic.sonic_xr_pipeline.sonic_isaac.rendering import render_frozen_scene

    def phase(name, function):
        print(f"[CUDA-REPLAY] BEGIN {name}", flush=True)
        started = time.monotonic()
        value = function()
        if not args.no_phase_fences:
            for device in range(torch.cuda.device_count()):
                torch.cuda.synchronize(device)
        print(f"[CUDA-REPLAY] OK {name} elapsed_s={time.monotonic() - started:.4f}", flush=True)
        return value

    print(f"[CUDA-REPLAY] RECORDED SIMULATION ONLY xr={args.xr} overlay={args.overlay} resets={args.resets} phase_fences={not args.no_phase_fences} unarmed_policy_cycle={args.cycle_unarmed_policy}", flush=True)
    with ExitStack() as stack:
        stack.push(AppLifetime(app))
        env, cfg = phase("build_environment", lambda: build_environment(SimpleNamespace()))
        stack.callback(env.close)
        phase("initial_reset", env.reset)
        bridge = DDSBridge(connect=args.cycle_unarmed_policy)
        stack.callback(bridge.close)
        adapter = IsaacAdapter(env, bridge=bridge)
        idle_render = (lambda: render_frozen_scene(env.sim)) if args.pause_safe_render else env.sim.render
        if list(adapter.joint_names) != recorded_names:
            raise RuntimeError("Recorded articulation joint order differs; will not apply commands")
        if np.any(np.abs(torques) > adapter.effort_limits[None] + 1e-5):
            raise RuntimeError("Recorded torques exceed current simulator limits")
        teleop = display = None
        if args.xr:
            from isaaclab_teleop import create_isaac_teleop_device
            from gear_sonic.sonic_xr_pipeline.sonic_isaac.xr_source import XRSource
            source = XRSource().install_capture()
            stack.callback(source.close)
            teleop = create_isaac_teleop_device(
                cfg.isaac_teleop, sim_device="cuda:0", callbacks={},
                cloudxr_env_file=str(repo / "isaac-teleop-share/pico.env"), auto_launch_cloudxr=False)
            stack.enter_context(teleop)
            teleop.reset()
            if args.overlay:
                from gear_sonic.sonic_xr_pipeline.sonic_isaac.runner import HeadsetStatus
                display = HeadsetStatus()
                phase("overlay_before", lambda: display.show("RECORDED COMMAND CHECK - NOT LIVE TELEOP"))
            for i in range(12):
                phase(f"xr_warmup_{i}", teleop.advance)
                phase(f"render_warmup_{i}", idle_render)
        for i in range(args.resets):
            phase(f"reset_{i}", env.reset)
            if teleop is not None:
                phase(f"teleop_reset_{i}", teleop.reset)
        phase("snapshot_before", adapter.snapshot_state)
        policy = None
        if args.cycle_unarmed_policy:
            from gear_sonic.sonic_xr_pipeline.sonic_isaac.policy_process import PolicyProcess
            from gear_sonic.sonic_xr_pipeline.sonic_isaac.preflight import find_policy_binary
            policy = PolicyProcess(repo, find_policy_binary(repo))
            stack.callback(policy.stop)
            adapter.publish_state(0.)
            phase("unarmed_policy_start", policy.start)
            deadline = time.monotonic() + 60
            while not policy.ready.is_set():
                if policy.poll() is not None or time.monotonic() > deadline:
                    raise RuntimeError("Unarmed policy warmup failed/timed out")
                adapter.publish_state(0.)
                if teleop is not None:
                    teleop.advance()
                idle_render()
            if policy.controlling.is_set():
                raise RuntimeError("Probe must never arm policy")
            print("[CUDA-REPLAY] UNARMED POLICY READY", flush=True)
        for i in range(args.steps):
            if policy is not None:
                adapter.publish_state(i * cfg.sim.dt)
            if teleop is not None:
                phase(f"teleop_advance_{i}", teleop.advance)
            if i < len(torques):
                effort = torch.as_tensor(torques[i], dtype=torch.float32, device=env.device).unsqueeze(0)
                setter = getattr(adapter.robot, "set_joint_effort_target_index", None)
                phase(f"recorded_effort_{i}", lambda: setter(target=effort) if setter else adapter.robot.set_joint_effort_target(effort))
            else:
                phase(f"hold_effort_{i}", lambda: adapter.apply_command(force_hold=True))
            phase(f"write_scene_{i}", env.scene.write_data_to_sim)
            phase(f"physics_{i}", lambda: env.sim.step(render=False))
            phase(f"scene_update_{i}", lambda: env.scene.update(cfg.sim.dt))
            phase(f"snapshot_{i}", adapter.snapshot_state)
            if display is not None and i == 3:
                display.last_attempt = 0.
                phase("overlay_after_first_interval", lambda: display.show("RECORDED FIRST INTERVAL COMPLETE"))
            phase(f"render_{i}", env.sim.render)
            if args.pause_safe_render and i == 3:
                for idle in range(12):
                    if policy is not None:
                        adapter.publish_state(i * cfg.sim.dt)
                    if teleop is not None:
                        phase(f"mid_pause_xr_{idle}", teleop.advance)
                    phase(f"mid_pause_render_{idle}", idle_render)
                print("[CUDA-REPLAY] RESUMING RECORDED/HOLD PHYSICS after 12 idle renders", flush=True)
        if policy is not None:
            def controlled_stop():
                if policy.controlling.is_set():
                    raise RuntimeError("Probe must never arm policy")
                if args.policy_stop_mode == "keep-alive":
                    # Longer than the observed 114 ms normal stop; same rendering pause.
                    time.sleep(args.keep_alive_delay)
                    if policy.poll() is not None:
                        raise RuntimeError("Keep-alive control unexpectedly exited")
                    return
                if args.policy_stop_mode in ("term", "kill"):
                    child = policy.process
                    if child is None or child.poll() is not None:
                        raise RuntimeError("Expected owned, live policy child")
                    os.killpg(child.pid, signal.SIGTERM if args.policy_stop_mode == "term" else signal.SIGKILL)
                    print(f"[CUDA-REPLAY] policy_exit={child.wait(timeout=5)}", flush=True)
                policy.stop()
            phase(f"policy_transition_{args.policy_stop_mode}", controlled_stop)
            adapter.publish_state(args.steps * cfg.sim.dt)
            if not args.skip_policy_rewarm:
                phase("policy_rewarm", policy.start)
        if args.post_forward != "normal":
            original_forward_decision = env.sim._should_forward_before_visualizer_update
            env.sim._should_forward_before_visualizer_update = lambda: False
            stack.callback(setattr, env.sim, "_should_forward_before_visualizer_update", original_forward_decision)
            print(f"[CUDA-REPLAY] DIAGNOSTIC post-forward={args.post_forward}", flush=True)
        for i in range(12):
            if policy is not None:
                adapter.publish_state(args.steps * cfg.sim.dt)
            if teleop is not None:
                phase(f"after_rewarm_xr_{i}", teleop.advance)
            if args.post_forward == "split":
                phase(f"after_rewarm_forward_{i}", env.sim.forward)
            phase(f"after_rewarm_render_{i}", idle_render)
        print(f"[CUDA-REPLAY] POST_TRANSITION_PASS policy={policy is not None} mode={args.policy_stop_mode} renders=12", flush=True)
        if args.pause_safe_render:
            # Production reset owns pose writes + forward; the renderer must
            # have restored the SDK hook before this call.
            phase("post_physics_reset", env.reset)
            adapter.reset()
            if teleop is not None:
                phase("post_physics_teleop_reset", teleop.reset)
            for idle in range(12):
                if policy is not None and policy.process.poll() is None:
                    adapter.publish_state(0.)
                if teleop is not None:
                    phase(f"post_reset_xr_{idle}", teleop.advance)
                phase(f"post_reset_render_{idle}", idle_render)
            print("[CUDA-REPLAY] RESET_RENDER_PASS renders=12", flush=True)
        if policy is not None:
            phase("policy_final_stop", policy.stop)
        for device in range(torch.cuda.device_count()):
            torch.cuda.synchronize(device)
        print(f"[CUDA-REPLAY] PASS steps={args.steps} xr={args.xr} overlay={args.overlay} resets={args.resets} phase_fences={not args.no_phase_fences}", flush=True)


if __name__ == "__main__":
    main()
