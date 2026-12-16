"""Build the SONIC Part3 workcell for the Newton MuJoCo backends."""

import numpy as np

from ..sonic_isaac.environment import IsaacAdapter, _first, validate_sonic_body_effort_limits


def build_environment(args):
    """Instantiate the SONIC-specific specialization of the Demo scene."""
    from gear_sonic.isaac_utils.asset_behaviors import enable_asset_behavior_extensions
    enable_asset_behavior_extensions()
    from isaaclab.envs import ManagerBasedRLEnv
    from .configuration import MJWarpSonicDemoG1EnvCfg as SonicDemoG1EnvCfg

    physics_hz = float(getattr(args, "physics_hz", 200))
    record_hz = float(getattr(args, "record_hz", 50))
    if not np.isfinite([physics_hz, record_hz]).all() or min(physics_hz, record_hz) <= 0:
        raise ValueError("physics_hz and record_hz must be positive and finite")
    ratio = physics_hz / record_hz
    if not np.isclose(ratio, round(ratio)) or ratio < 1:
        raise ValueError("physics_hz must be an integer multiple of record_hz")

    cfg = SonicDemoG1EnvCfg(use_part3_layout=getattr(args, "scene", "part3") != "gsr")
    hand = getattr(args, "hand", "dex3")
    if hand == "inspire_ftp":
        from .inspire_hand import configure_inspire_ftp
        configure_inspire_ftp(cfg)
    elif hand != "dex3":
        raise ValueError(f"Unknown hand: {hand}")
    cpu_mujoco = getattr(args, "cpu_mujoco", False)
    if cpu_mujoco:
        from .configuration import configure_mujoco_cpu
        configure_mujoco_cpu(cfg)
    cfg.seed = int(getattr(args, "seed", 0))
    scene = getattr(args, "scene", "part3")
    if scene == "rt758":
        from .rt758_scene import DEFAULT_RT758_ROOT, configure_rt758
        configure_rt758(cfg, getattr(args, "rt758_root", DEFAULT_RT758_ROOT), cfg.seed)
    elif scene == "gsr":
        from .gsr_wall_drill.scene import configure
        configure(cfg)
        recorded_screw = getattr(args, "recorded_screw_root", None)
        if recorded_screw is not None:
            # replay_render: the wall planks are a static prim (not in scene_state). Recordings made before the
            # wall was moved have the screw root elsewhere; shift the planks by the same offset (screw-relative
            # layout unchanged) and start the screw there.
            recorded_screw = np.asarray(recorded_screw, dtype=float)
            delta = recorded_screw - np.asarray(cfg.scene.wall_screw.init_state.pos, dtype=float)
            cfg.scene.wall_fixture.init_state.pos = tuple(
                float(v) for v in np.asarray(cfg.scene.wall_fixture.init_state.pos, dtype=float) + delta)
            cfg.scene.wall_screw.init_state.pos = tuple(float(v) for v in recorded_screw)
            print(f"[GSR] replay: recorded screw root {np.round(recorded_screw, 4).tolist()} m; wall planks shifted "
                  f"{np.round(delta * 100, 2).tolist()} cm (x right, y forward, z up) to match", flush=True)
    elif scene != "part3":
        raise ValueError(f"Unknown scene: {scene}")
    cfg.sim.device = str(getattr(args, "device", "cuda:0"))
    cfg.isaac_teleop.sim_device = cfg.sim.device
    cfg.sim.dt = 1.0 / physics_hz
    cfg.decimation = int(round(ratio))
    cfg.sim.render_interval = cfg.decimation
    if getattr(args, "record", False):
        # Only the robot-view camera is needed for the dataset; the front/side
        # demo cameras are not created, so they are not rendered either.
        if getattr(args, "ego_cam", True):
            from gear_sonic.sonic_xr_pipeline.robot_dataset_capture import install_robot_dataset_camera
            install_robot_dataset_camera(cfg)
        else:
            print("[SONIC-VIDEO] robot-view (ego) camera disabled: not created, rendered or recorded", flush=True)
        side_size = getattr(args, "side_cam", None)
        if side_size:
            # Opt-in third-person side view (existing Demo pose); the front camera stays off.
            from gear_sonic.sonic_xr_pipeline.demo_cameras import install_demo_cameras
            install_demo_cameras(cfg)
            cfg.scene.demo_cam_front = None
            cfg.scene.demo_cam_side.width, cfg.scene.demo_cam_side.height = side_size
            if scene == "rt758":
                from .rt758_scene import side_camera_offset
                cfg.scene.demo_cam_side.offset = side_camera_offset()
            print(f"[SONIC-VIDEO] side camera enabled: {side_size[0]}x{side_size[1]}", flush=True)
    env = ManagerBasedRLEnv(cfg=cfg)
    from .configuration import require_mjwarp_backend, validate_imported_collisions
    manager = require_mjwarp_backend(env, cpu_mujoco=cpu_mujoco)
    if hand == "inspire_ftp":
        from .inspire_hand import validate_imported_inspire_collisions
        validate_imported_inspire_collisions(manager, cpu_mujoco=cpu_mujoco, scene=scene)
    else:
        validate_imported_collisions(manager, cpu_mujoco=cpu_mujoco)
    cpu_workers = getattr(args, "cpu_workers", 0)
    if cpu_workers:
        import mujoco

        mujoco.mju_threadpool(manager._solver.mj_data, cpu_workers)
        print(f"[SONIC-MJWARP] CPU MuJoCo worker threads={cpu_workers}", flush=True)
    robot = env.scene["robot"]
    limits = _first(robot.data, "joint_effort_limits", "joint_effort_limits_sim")
    validate_sonic_body_effort_limits(robot.joint_names, limits)
    print(
        "[SONIC-ISAAC] Official g1_model_12_dex effort limits; DDS targets and gains retained; "
        "SONIC baseline gains used only for watchdog holds",
        flush=True,
    )
    return env, cfg
