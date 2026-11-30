"""Bounded, offline backend compatibility probe; never joins the live DDS bus."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("physx", "mjwarp", "mujoco_cpu"), default="mjwarp")
    parser.add_argument("--frames", type=int, default=5)
    parser.add_argument("--warmup-frames", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if not 1 <= args.frames <= 10000:
        parser.error("frames must be between 1 and 10000")
    if not 0 <= args.warmup_frames <= 10000 or not 1 <= args.repeats <= 100:
        parser.error("warmup-frames must be 0..10000; repeats must be 1..100")
    result = {"backend": args.backend, "dds": False, "xr": False, "recording": False}
    cpu_mujoco = args.backend == "mujoco_cpu"
    device = "cpu" if cpu_mujoco else "cuda:0"
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    try:
        from ..sonic_isaac.simulation_lock import acquire_simulator_lock
        with ExitStack() as stack:
            stack.callback(acquire_simulator_lock().close)
            from isaaclab.app import AppLauncher
            from ..sonic_isaac.app_lifetime import AppLifetime
            app = AppLauncher(headless=True, xr=False, device=device, enable_cameras=False).app
            stack.push(AppLifetime(app))
            def save_before_app_exit(exc_type, exc, tb):
                if exc is not None:
                    result.update(status="FAIL", error=repr(exc),
                                  traceback="".join(traceback.format_exception(exc_type, exc, tb)))
                output.write_text(json.dumps(result, indent=2) + "\n")
                return False
            stack.push(save_before_app_exit)
            import numpy as np
            import torch
            from ..sonic_isaac.environment import IsaacAdapter, to_numpy
            from ..sonic_isaac.standalone_sim import step_frame
            if args.backend != "physx":
                from .environment import build_environment
                from isaaclab_newton.physics.mjwarp_manager import NewtonMJWarpManager
                original_create = NewtonMJWarpManager._create_solver.__func__
                def inspect_model(cls, model, solver_cfg):
                    scales = model.shape_scale.numpy()
                    zero = np.flatnonzero(~np.any(scales > 0, axis=1))
                    result["zero_scale_shapes"] = [
                        {"index": int(i), "name": model.shape_label[i], "type": int(model.shape_type.numpy()[i]),
                         "scale": scales[i].tolist()} for i in zero]
                    print("MJWARP_ZERO_SCALE " + json.dumps(result["zero_scale_shapes"]), flush=True)
                    try:
                        return original_create(cls, model, solver_cfg)
                    except BaseException as error:
                        tb = error.__traceback__
                        while tb is not None:
                            if tb.tb_frame.f_code.co_name == "add_geoms":
                                index = tb.tb_frame.f_locals.get("shape")
                                if index is not None:
                                    result["failing_shape"] = {"index": int(index), "name": model.shape_label[index],
                                        "type": int(model.shape_type.numpy()[index]), "scale": scales[index].tolist()}
                                    print("MJWARP_FAILING_SHAPE " + json.dumps(result["failing_shape"]), flush=True)
                            tb = tb.tb_next
                        raise
                NewtonMJWarpManager._create_solver = classmethod(inspect_model)
            else:
                from ..sonic_isaac.environment import build_environment
            settings = SimpleNamespace(physics_hz=200, record_hz=50, device=device,
                                       seed=0, record=False, cpu_mujoco=cpu_mujoco)
            started = time.perf_counter()
            env, cfg = build_environment(settings)
            stack.callback(env.close)
            env.reset()
            result["construction_seconds"] = time.perf_counter() - started
            robot = env.scene["robot"]
            assert len(robot.joint_names) == 43, robot.joint_names
            assert len(robot.body_names) == 44, robot.body_names

            class MemoryBridge:
                commands = {}
                samples = []
                def safe_command(self, group, *_args, **_kwargs):
                    return {key: value.copy() for key, value in self.commands[group].items()}
                def reset_watchdog(self):
                    pass
                def close(self):
                    pass
                def publish_state(self, obs, **kwargs):
                    assert kwargs == {"request_command": False}, kwargs
                    self.samples.append({"time": obs["time"], "body_q": obs["body_q"].tolist(),
                                         "left_hand_q": obs["left_hand_q"].tolist(),
                                         "right_hand_q": obs["right_hand_q"].tolist()})
                    return len(self.samples)

            bridge = MemoryBridge()
            adapter = IsaacAdapter(env, bridge=bridge, require_contact_sensors=not cpu_mujoco)
            stack.callback(adapter.close)
            initial = to_numpy(robot.data.joint_pos)[0]
            for group, ids in adapter.indices.items():
                kp, kd = adapter.hold_gains[group]
                bridge.commands[group] = dict(q=initial[ids].copy(), dq=np.zeros(len(ids)), kp=kp.copy(),
                                              kd=kd.copy(), tau=np.zeros(len(ids)), enabled=np.ones(len(ids), dtype=bool))
            bridge.commands["left_hand"]["q"][2] += .05
            bridge.commands["right_hand"]["q"][2] -= .05
            manager = env.sim.physics_manager
            if isinstance(manager, str):
                from isaaclab.utils.string import string_to_callable
                manager = string_to_callable(str(manager))
            solver = getattr(manager, "_solver", None)
            solver_time_start = None
            if cpu_mujoco:
                assert solver.use_mujoco_cpu and str(manager.get_model().device) == "cpu"
                result["cpu_solver"] = dict(state_device=str(manager.get_model().device),
                    floor_z_m=cfg.scene.ground.init_state.pos[2],
                    floor="native plane aligned with the visible grid", contact_sensors=False)
            if args.backend == "mjwarp":
                from newton.solvers import SolverMuJoCo
                assert isinstance(solver, SolverMuJoCo), type(solver)
                assert solver.use_mujoco_cpu is False
                assert solver.mjw_model is not None and solver.mjw_data is not None
                result["gpu_solver"] = dict(type=f"{type(solver).__module__}.{type(solver).__name__}",
                    cpu=solver.use_mujoco_cpu, mjwarp_model=True, mjwarp_data=True,
                    internal_mujoco_contacts=solver._use_mujoco_contacts,
                    newton_collision_pipeline=bool(manager._needs_collision_pipeline),
                    cuda_graph=cfg.sim.physics.use_cuda_graph,
                    armature=manager.backend.model.joint_armature.numpy().tolist())
            result.update(physics_manager=f"{manager.__module__}.{manager.__name__}",
                          articulation_class=f"{type(robot).__module__}.{type(robot).__name__}",
                          sensor_classes={name: f"{type(sensor).__module__}.{type(sensor).__name__}"
                                          for name, sensor in env.scene.sensors.items()},
                          physics_dt=cfg.sim.dt, frame_substeps=4, joint_names=robot.joint_names,
                          body_names=robot.body_names,
                          scene_assets={name: getattr(getattr(asset.cfg, "spawn", None), "usd_path", None)
                                        for name, asset in env.scene.rigid_objects.items()},
                          initial_root_pose=to_numpy(robot.data.root_link_pose_w)[0].tolist())
            frame_ms = []
            reset_ms = []
            end_root_poses = []
            native_deltas = []
            warmup_start = time.perf_counter()
            warmup_time = 0.0
            for _ in range(args.warmup_frames):
                warmup_time = step_frame(env, adapter, cfg.sim.dt, 4, warmup_time,
                                         control_ready=True, play_requested=True)
            if not cpu_mujoco:
                torch.cuda.synchronize()
            result["warmup_seconds"] = time.perf_counter() - warmup_start
            bridge.samples.clear()
            total_sim_time = 0.0
            for repeat in range(args.repeats):
                if args.warmup_frames or repeat:
                    start = time.perf_counter()
                    env.reset()
                    adapter.reset()
                    if not cpu_mujoco:
                        torch.cuda.synchronize()
                    reset_ms.append((time.perf_counter() - start) * 1000)
                if solver is not None and args.backend == "mjwarp":
                    solver_time_start = solver.mjw_data.time.numpy().copy()
                elif cpu_mujoco:
                    solver_time_start = solver.mj_data.time
                offset = len(bridge.samples)
                sim_time = 0.0
                for _ in range(args.frames):
                    start = time.perf_counter()
                    sim_time = step_frame(env, adapter, cfg.sim.dt, 4, sim_time,
                                          control_ready=True, play_requested=True)
                    if not cpu_mujoco:
                        torch.cuda.synchronize()
                    frame_ms.append((time.perf_counter() - start) * 1000)
                np.testing.assert_allclose([s["time"] for s in bridge.samples[offset:]],
                                           np.arange(1, args.frames * 4 + 1) * .005, rtol=0, atol=1e-10)
                end_root_poses.append(to_numpy(robot.data.root_link_pose_w)[0].tolist())
                if solver_time_start is not None:
                    native_end = np.asarray(solver.mj_data.time) if cpu_mujoco else solver.mjw_data.time.numpy()
                    delta = native_end - solver_time_start
                    # MJWarp accumulates its clock in float32. Bound rounding
                    # error while still rejecting even one extra 5ms tick.
                    tolerance = min(cfg.sim.dt / 10, np.finfo(np.float32).eps
                                    * args.frames * 4 * max(1.0, float(np.abs(native_end).max())) * 2)
                    np.testing.assert_allclose(delta, sim_time, rtol=0, atol=max(1e-6, tolerance))
                    native_deltas.append(delta.tolist())
                total_sim_time += sim_time
            assert np.isfinite(to_numpy(robot.data.joint_pos)).all()
            assert np.isfinite(to_numpy(robot.data.root_link_pose_w)).all()
            if native_deltas:
                result["native_solver_time_advanced"] = native_deltas
            contacts = {name: to_numpy(sensor.data.net_forces_w).tolist()
                        for name, sensor in env.scene.sensors.items() if name.startswith("contact_")}
            if cpu_mujoco:
                from mujoco import mj_id2name, mjtObj
                result["native_final_contacts"] = [
                    [mj_id2name(solver.mj_model, mjtObj.mjOBJ_GEOM, int(geom)) for geom in contact.geom]
                    for contact in solver.mj_data.contact
                ]
            result.update(status="PASS", sim_seconds=total_sim_time, samples=bridge.samples, frame_ms=frame_ms,
                          repeats=args.repeats, frames_per_repeat=args.frames, warmup_frames=args.warmup_frames,
                          reset_ms_excluded=reset_ms, repeat_end_root_poses=end_root_poses,
                          timing=dict(frame_ms_mean=float(np.mean(frame_ms)), frame_ms_median=float(np.median(frame_ms)),
                              frame_ms_p95=float(np.percentile(frame_ms,95)), frame_ms_max=float(np.max(frame_ms)),
                              measured_seconds=sum(frame_ms)/1000,
                              sim_wall_ratio=total_sim_time/(sum(frame_ms)/1000)),
                          final_root_pose=to_numpy(robot.data.root_link_pose_w)[0].tolist(), contacts=contacts,
                          note="Full workcell, free base and gravity; open-loop hold, no policy. "
                               "Warmup and resets excluded when requested. Timings include production command/state "
                               "adapter + full scene physics and a completion fence per 4-step frame, but no XR/render/DDS. "
                               "Not a closed-loop SONIC balance or live teleoperation result.")
            print("MJWARP_PROBE " + json.dumps({key: result[key] for key in
                  ("backend", "status", "physics_manager", "sim_seconds", "construction_seconds", "timing")}), flush=True)
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        output.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
