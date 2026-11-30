"""Export the SONIC RT758 scene (G1 + workbench + 10 blocks + floor/lights) for sharing.

Builds the same environment as standalone_sim (--scene rt758 --cpu-mujoco), resets it once
(initial layout, seed 0) and writes, into one folder that is then zipped:

  sonic_rt758_scene.usd   flattened USD stage (all references/payloads composed into one layer)
  sonic_rt758_mujoco.mjb  compiled native MuJoCo model actually simulated (after the SONIC
                          collision edits: Dex3 condim/torsional friction, palm/thumb filters),
                          incl. solver options; binary, MuJoCo-version specific
  sonic_rt758_mujoco.xml  same model as MJCF if MuJoCo can write it (best effort)
  usd_dependencies.json   external asset paths the flattened USD still references
  settings_not_in_usd.json values applied by SONIC code rather than stored in the USD

No physics step, no DDS, no XR. Run inside the container with T2 (sim) stopped:
    cd /workspace/wbc && source scripts/sonic_process_env.sh && python3 -u -m \
        gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.export_scene_usd --out exports/sonic_rt758_scene
"""

import argparse
import json
import os
import shutil
from pathlib import Path
from types import SimpleNamespace


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default="exports/sonic_rt758_scene", help="Output folder (zip written next to it)")
    parser.add_argument("--rt758-root", default="/root/workspace/RT758-RBY1-Assembly")
    parser.add_argument("--seed", type=int, default=0)
    return parser.parse_args(argv)


def _jsonable(value):
    try:
        json.dumps(value)
        return value
    except TypeError:
        return repr(value)


def main(argv=None):
    args = parse_args(argv)
    out = Path(args.out).resolve()
    if out.exists() or out.with_suffix(".zip").exists():
        raise FileExistsError(f"{out} or {out.with_suffix('.zip')} exists; choose another --out")
    out.mkdir(parents=True)

    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, xr=False, device="cpu", enable_cameras=False)
    from contextlib import ExitStack
    with ExitStack() as stack:
        from ..sonic_isaac.app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))

        # Capture the native MuJoCo model after SONIC's collision edits.
        from . import native_collisions
        captured = {}
        original_restore = native_collisions.restore_cpu_collision_data

        def capture_restore(mj_model):
            result = original_restore(mj_model)
            captured["mj_model"] = mj_model
            return result

        native_collisions.restore_cpu_collision_data = capture_restore

        from .environment import build_environment
        env_args = SimpleNamespace(
            physics_hz=200.0, record_hz=50.0, cpu_mujoco=True, device="cpu", seed=args.seed,
            scene="rt758", rt758_root=args.rt758_root, record=False, ego_cam=False, side_cam=None,
            cpu_workers=0,
        )
        env, cfg = build_environment(env_args)
        stack.callback(env.close)
        env.reset()
        native_collisions.restore_cpu_collision_data = original_restore

        # 1. Flattened USD stage.
        import omni.usd
        from pxr import UsdUtils
        stage = omni.usd.get_context().get_stage()
        usd_path = out / "sonic_rt758_scene.usd"
        stage.Flatten().Export(str(usd_path))
        print(f"[SONIC-EXPORT] USD: {usd_path} ({usd_path.stat().st_size / 1e6:.1f} MB)", flush=True)
        layers, assets, unresolved = UsdUtils.ComputeAllDependencies(str(usd_path))
        deps = {"layers": [l.identifier for l in layers], "assets": [str(a) for a in assets],
                "unresolved": [str(u) for u in unresolved]}
        (out / "usd_dependencies.json").write_text(json.dumps(deps, indent=2))
        print(f"[SONIC-EXPORT] USD external assets: {len(deps['assets'])}, unresolved: {len(deps['unresolved'])}",
              flush=True)

        # 2. Native MuJoCo model that is actually simulated.
        mj_model = captured.get("mj_model")
        if mj_model is None:
            print("[SONIC-EXPORT] WARNING: native MuJoCo model not captured; .mjb/.xml skipped", flush=True)
        else:
            import mujoco
            mjb = out / "sonic_rt758_mujoco.mjb"
            mujoco.mj_saveModel(mj_model, str(mjb), None)
            print(f"[SONIC-EXPORT] MuJoCo model: {mjb} (MuJoCo {mujoco.__version__})", flush=True)
            try:
                xml = out / "sonic_rt758_mujoco.xml"
                mujoco.mj_saveLastXML(str(xml), mj_model)
                print(f"[SONIC-EXPORT] MuJoCo MJCF: {xml}", flush=True)
            except Exception as exc:  # Newton builds from MjSpec; there may be no "last XML"
                print(f"[SONIC-EXPORT] MJCF not written ({exc}); use the .mjb", flush=True)

        # 3. Settings applied by code (read from the live config/modules, not retyped).
        from . import configuration, rt758_scene
        robot = cfg.scene.robot
        settings = {
            "physics": {"engine": "Newton -> native CPU MuJoCo", "dt_s": cfg.sim.dt, "decimation": cfg.decimation,
                        "mujoco_cone": configuration.MJ_CONE, "mujoco_impratio": configuration.MJ_IMPRATIO},
            "dex3_hand_condim": native_collisions.HAND_CONDIM,
            "robot_init_state": {"pos": list(robot.init_state.pos), "rot_xyzw": list(robot.init_state.rot),
                                 "joint_pos": dict(robot.init_state.joint_pos)},
            "robot_actuators": {name: {k: _jsonable(getattr(act, k, None)) for k in
                                       ("joint_names_expr", "stiffness", "damping", "armature", "effort_limit_sim",
                                        "velocity_limit_sim")}
                                for name, act in robot.actuators.items()},
            "rt758": {"table_z_m": rt758_scene.TABLE_Z, "table_drop_m": rt758_scene.TABLE_DROP_M,
                      "peg_base_height_m": rt758_scene.PEG_BASE_HEIGHT_M, "socket_height_m": rt758_scene.SOCKET_HEIGHT_M,
                      "block_mass_scale": rt758_scene.BLOCK_MASS_SCALE,
                      "friction_mujoco_mu": rt758_scene.DYNAMIC_FRICTION, "restitution": rt758_scene.RESTITUTION,
                      "contact_offset_m": rt758_scene.CONTACT_OFFSET_M, "rest_offset_m": rt758_scene.REST_OFFSET_M,
                      "layout_seed": args.seed, "layout_note": "blocks are re-randomized on every Reset (event rt758_layout)"},
            "env_overrides": {k: os.environ[k] for k in sorted(os.environ) if k.startswith("SONIC_")},
        }
        (out / "settings_not_in_usd.json").write_text(json.dumps(settings, indent=2, default=repr))

        # Zip before leaving the ExitStack: SimulationApp.close may terminate Python.
        archive = shutil.make_archive(str(out), "zip", root_dir=out.parent, base_dir=out.name)
        os.chmod(archive, 0o644)
        for path in [out, *out.rglob("*")]:
            os.chmod(path, 0o755 if path.is_dir() else 0o644)
        print(f"[SONIC-EXPORT] ZIP: {archive} ({Path(archive).stat().st_size / 1e6:.1f} MB)", flush=True)


if __name__ == "__main__":
    main()
