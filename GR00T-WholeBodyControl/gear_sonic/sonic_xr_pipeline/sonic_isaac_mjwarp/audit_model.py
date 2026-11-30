"""Offline audit of the compiled MuJoCo model and solver settings; never joins DDS or XR.

Builds the same Part3 workcell as standalone_sim (headless, no cameras), then reports
every physics-performance setting from the instantiated solver, plus contact,
constraint, solver-iteration and host-copy counts over an open-loop hold.
"""

from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack
import json
from pathlib import Path
import time
import traceback
from types import SimpleNamespace


def _np(value):
    import numpy as np
    if value is None:
        return None
    if hasattr(value, "numpy"):
        value = value.numpy()
    return np.asarray(value)


def _scalar(value):
    arr = _np(value)
    if arr is None:
        return None
    flat = arr.reshape(-1)
    if flat.size == 0:
        return None
    uniq = sorted({x.item() for x in flat})
    return uniq[0] if len(uniq) == 1 else uniq


def _counts(values, digits=6):
    arr = _np(values)
    if arr is None:
        return None
    return {str(k): v for k, v in sorted(Counter(round(float(x), digits) for x in arr.reshape(-1)).items())}


def _enum_name(enum, value):
    try:
        return enum(int(value)).name
    except Exception:
        return value


def _option_report(opt, mujoco):
    fields = ("timestep", "integrator", "solver", "iterations", "ls_iterations", "tolerance", "ls_tolerance",
              "noslip_iterations", "noslip_tolerance", "ccd_iterations", "ccd_tolerance", "cone", "jacobian",
              "impratio", "o_margin", "sleep_tolerance", "enableflags", "disableflags",
              "run_collision_detection")
    out = {}
    for name in fields:
        if hasattr(opt, name):
            out[name] = _scalar(getattr(opt, name))
    enums = {"integrator": mujoco.mjtIntegrator, "solver": mujoco.mjtSolver,
             "cone": mujoco.mjtCone, "jacobian": mujoco.mjtJacobian}
    for name, enum in enums.items():
        if isinstance(out.get(name), (int, float)):
            out[name + "_name"] = _enum_name(enum, out[name])
    for key, enum in (("enableflags", mujoco.mjtEnableBit), ("disableflags", mujoco.mjtDisableBit)):
        value = out.get(key)
        if isinstance(value, (int, float)):
            out[key + "_set"] = [name for name, bit in enum.__members__.items()
                                 if not name.startswith("mjN") and int(value) & int(bit)]
    return out


def _cpu_model_report(m, mujoco):
    import numpy as np
    geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}" for i in range(m.ngeom)]
    body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(m.nbody)]
    mesh_geoms = [i for i in range(m.ngeom) if m.geom_type[i] == mujoco.mjtGeom.mjGEOM_MESH]
    hull_verts = []
    for i in mesh_geoms:
        mesh = int(m.geom_dataid[i])
        entry = {"geom": geom_names[i], "mesh_vert": int(m.mesh_vertnum[mesh])}
        try:
            adr = int(m.mesh_graphadr[mesh])
            if adr >= 0:
                entry["hull_vert"] = int(m.mesh_graph[adr])
        except Exception:
            pass
        hull_verts.append(entry)
    combos = Counter((int(t), int(a)) for t, a in zip(m.geom_contype, m.geom_conaffinity))
    part3_bodies = [i for i, name in enumerate(body_names) if "Object2" in name]
    robot_bodies = [i for i, name in enumerate(body_names) if "/Robot/" in name]
    return {
        "nq": int(m.nq), "nv": int(m.nv), "nbody": int(m.nbody), "ngeom": int(m.ngeom), "nmesh": int(m.nmesh),
        "geom_type_counts": {_enum_name(mujoco.mjtGeom, k): v for k, v in Counter(m.geom_type.tolist()).items()},
        "geom_margin_counts": _counts(m.geom_margin),
        "geom_gap_counts": _counts(m.geom_gap),
        "npair": int(m.npair), "nexclude": int(m.nexclude),
        "contype_conaffinity_counts": {f"{t}/{a}": v for (t, a), v in sorted(combos.items())},
        "colliding_geoms": int(np.count_nonzero((m.geom_contype != 0) | (m.geom_conaffinity != 0))),
        "mesh_hulls": hull_verts,
        "mesh_hull_vert_max": max((h.get("hull_vert", h["mesh_vert"]) for h in hull_verts), default=0),
        "body_order": {"part3_body_ids": part3_bodies,
                       "robot_body_id_range": [min(robot_bodies), max(robot_bodies)] if robot_bodies else None,
                       "first_bodies": body_names[:6]},
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mjwarp", "mujoco_cpu"), default="mjwarp")
    parser.add_argument("--frames", type=int, default=200, help="4-substep frames per pass (200 = 4 s sim)")
    parser.add_argument("--warmup-frames", type=int, default=20)
    parser.add_argument("--cpu-workers", type=int, default=0)
    parser.add_argument("--mujoco-contacts", action="store_true",
                        help="GPU only: audit with MuJoCo-Warp's own collision detection "
                             "(use_mujoco_contacts=True) instead of Newton's pipeline; production config is unchanged")
    parser.add_argument("--output", required=True)
    args = parser.parse_args(argv)
    if args.mujoco_contacts and args.backend != "mjwarp":
        parser.error("--mujoco-contacts applies to --backend mjwarp only (CPU already uses MuJoCo contacts)")
    cpu_mujoco = args.backend == "mujoco_cpu"
    device = "cpu" if cpu_mujoco else "cuda:0"
    # Resolve before Kit starts: the app changes the working directory.
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    print(f"AUDIT_OUTPUT {output}", flush=True)
    result = {"backend": args.backend, "dds": False, "xr": False, "recording": False}
    try:
        from ..sonic_isaac.simulation_lock import acquire_simulator_lock
        with ExitStack() as stack:
            stack.callback(acquire_simulator_lock().close)
            from isaaclab.app import AppLauncher
            from ..sonic_isaac.app_lifetime import AppLifetime
            app = AppLauncher(headless=True, xr=False, device=device, enable_cameras=False).app
            stack.push(AppLifetime(app))

            # SimulationApp.close may terminate the process, so save before it runs
            # (ExitStack unwinds LIFO: this callback runs before AppLifetime).
            def save_before_app_exit(exc_type, exc, tb):
                if exc is not None and result.get("status") != "PASS":
                    result.update(status="FAIL", error=repr(exc),
                                  traceback="".join(traceback.format_exception(exc_type, exc, tb)))
                output.write_text(json.dumps(result, indent=2, default=str) + "\n")
                print(f"AUDIT_SAVED {output}", flush=True)
                return False
            stack.push(save_before_app_exit)
            import mujoco
            import numpy as np
            import torch
            from ..sonic_isaac import environment as base_env
            from ..sonic_isaac.environment import IsaacAdapter, to_numpy
            from ..sonic_isaac.standalone_sim import step_frame
            from .environment import build_environment

            versions = {"mujoco": mujoco.__version__}
            for mod in ("mujoco_warp", "newton", "warp"):
                try:
                    versions[mod] = getattr(__import__(mod), "__version__", "unknown")
                except Exception as error:
                    versions[mod] = repr(error)
            result["versions"] = versions

            if args.mujoco_contacts:
                # Audit-only override: build_environment instantiates the cfg class by
                # name at call time, so wrap it here instead of editing configuration.py.
                from . import configuration as mjwarp_configuration
                original_cfg = mjwarp_configuration.MJWarpSonicDemoG1EnvCfg
                def cfg_with_mujoco_contacts():
                    cfg = original_cfg()
                    cfg.sim.physics.solver_cfg.use_mujoco_contacts = True
                    return cfg
                mjwarp_configuration.MJWarpSonicDemoG1EnvCfg = cfg_with_mujoco_contacts
                result["audit_override"] = "solver_cfg.use_mujoco_contacts=True (GPU)"
                print("AUDIT_OVERRIDE use_mujoco_contacts=True", flush=True)
            settings = SimpleNamespace(physics_hz=200, record_hz=50, device=device, seed=0, record=False,
                                       cpu_mujoco=cpu_mujoco, cpu_workers=args.cpu_workers)
            env, cfg = build_environment(settings)
            stack.callback(env.close)
            env.reset()
            manager = env.sim.physics_manager
            if isinstance(manager, str):
                from isaaclab.utils.string import string_to_callable
                manager = string_to_callable(str(manager))
            solver = manager._solver
            newton_model = manager.get_model()
            solver_cfg = cfg.sim.physics.solver_cfg

            result["config"] = {
                "sim_dt": cfg.sim.dt, "decimation": cfg.decimation,
                "num_substeps": cfg.sim.physics.num_substeps, "use_cuda_graph": cfg.sim.physics.use_cuda_graph,
                "solver_cfg": {k: v for k, v in solver_cfg.to_dict().items()
                               if isinstance(v, (int, float, str, bool, type(None)))},
                "default_shape_cfg": (cfg.sim.physics.default_shape_cfg.to_dict()
                                      if getattr(cfg.sim.physics, "default_shape_cfg", None) is not None else None),
                "collision_cfg": (cfg.sim.physics.collision_cfg.to_dict()
                                  if getattr(cfg.sim.physics, "collision_cfg", None) is not None else None),
                "cpu_workers": args.cpu_workers,
            }
            result["solver_runtime"] = {
                "use_mujoco_cpu": solver.use_mujoco_cpu,
                "use_mujoco_contacts": getattr(solver, "_use_mujoco_contacts", None),
                "newton_collision_pipeline": bool(getattr(manager, "_needs_collision_pipeline", False)),
            }
            result["newton_shapes"] = {
                name: _counts(getattr(newton_model, name))
                for name in ("shape_margin", "shape_gap", "shape_contact_margin", "shape_thickness")
                if getattr(newton_model, name, None) is not None
            }

            mj_model = getattr(solver, "mj_model", None)
            if mj_model is not None:
                result["mj_model_option"] = _option_report(mj_model.opt, mujoco)
                result["mj_model"] = _cpu_model_report(mj_model, mujoco)
            if not cpu_mujoco:
                mjw_model, mjw_data = solver.mjw_model, solver.mjw_data
                result["mjw_model_option"] = _option_report(mjw_model.opt, mujoco)
                result["mjw_model_runtime"] = {
                    "geom_margin_counts": _counts(getattr(mjw_model, "geom_margin", None)),
                    "geom_gap_counts": _counts(getattr(mjw_model, "geom_gap", None)),
                }
                result["mjw_capacity"] = {name: _scalar(getattr(mjw_data, name)) for name in
                                          ("naconmax", "nconmax", "njmax", "nccdmax", "naccdmax", "nworld")
                                          if hasattr(mjw_data, name)}

            # Part1_clean diagnostics: pose, velocity and per-hull clearance above the floor plane.
            mjm = solver.mj_model
            body_names_all = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_BODY, i) or "" for i in range(mjm.nbody)]
            geom_names_all = [mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, i) or "" for i in range(mjm.ngeom)]
            part1_body = next((i for i, n in enumerate(body_names_all) if n.endswith("Part1_clean")), None)
            floor_geom = next((i for i, n in enumerate(geom_names_all) if "MuJoCoFloorCollider" in n), None)
            result["part1"] = {"body_id": part1_body, "floor_geom": floor_geom, "snapshots": {}}

            def part1_snapshot(label):
                if part1_body is None:
                    return
                if cpu_mujoco:
                    d = solver.mj_data
                    xpos, xquat = np.asarray(d.xpos), np.asarray(d.xquat)
                    gpos, gmat = np.asarray(d.geom_xpos), np.asarray(d.geom_xmat).reshape(-1, 3, 3)
                    qvel = np.asarray(d.qvel)
                else:
                    d = solver.mjw_data
                    xpos = _np(d.xpos).reshape(-1, mjm.nbody, 3)[0]
                    xquat = _np(d.xquat).reshape(-1, mjm.nbody, 4)[0]
                    gpos = _np(d.geom_xpos).reshape(-1, mjm.ngeom, 3)[0]
                    gmat = _np(d.geom_xmat).reshape(-1, mjm.ngeom, 3, 3)[0]
                    qvel = _np(d.qvel).reshape(-1, mjm.nv)[0]
                floor_z = float(gpos[floor_geom][2]) if floor_geom is not None else 0.0
                clear = []
                for g in np.flatnonzero(mjm.geom_bodyid == part1_body):
                    if mjm.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
                        continue
                    mesh = int(mjm.geom_dataid[g])
                    adr, num = int(mjm.mesh_vertadr[mesh]), int(mjm.mesh_vertnum[mesh])
                    verts = np.asarray(mjm.mesh_vert[adr:adr + num], dtype=float)
                    world = gpos[g] + verts @ gmat[g].T
                    clear.append(float(world[:, 2].min()) - floor_z)
                clear = np.asarray(clear)
                dof = int(mjm.jnt_dofadr[mjm.body_jntadr[part1_body]]) if mjm.body_jntnum[part1_body] else None
                snap = {
                    "pos": xpos[part1_body].tolist(), "quat_wxyz": xquat[part1_body].tolist(),
                    "floor_z": floor_z, "n_hulls": int(clear.size),
                    "hulls_within_m": {f"{t:g}": int(np.count_nonzero(clear < t)) for t in (0.001, 0.005, 0.01, 0.02)},
                    "lowest_clearance_m": float(clear.min()) if clear.size else None,
                }
                if dof is not None:
                    snap["lin_vel"] = qvel[dof:dof + 3].tolist()
                    snap["ang_vel"] = qvel[dof + 3:dof + 6].tolist()
                result["part1"]["snapshots"][label] = snap
                print(f"AUDIT_PART1_POSE {label} " + json.dumps(snap), flush=True)

            # Authored USD state of Part1_clean (approximation, rigid body, mass, transform).
            try:
                from pxr import Usd, UsdGeom, UsdPhysics
                stage = env.sim.stage
                prim = next((p for p in stage.Traverse() if p.GetName() == "Part1_clean"), None)
                if prim is not None:
                    approx = Counter()
                    for p in Usd.PrimRange(prim):
                        if p.HasAPI(UsdPhysics.MeshCollisionAPI):
                            approx[str(UsdPhysics.MeshCollisionAPI(p).GetApproximationAttr().Get())] += 1
                    usd = {"path": str(prim.GetPath()),
                           "rigid_body": prim.HasAPI(UsdPhysics.RigidBodyAPI),
                           "rigid_body_enabled": (UsdPhysics.RigidBodyAPI(prim).GetRigidBodyEnabledAttr().Get()
                                                  if prim.HasAPI(UsdPhysics.RigidBodyAPI) else None),
                           "kinematic": (UsdPhysics.RigidBodyAPI(prim).GetKinematicEnabledAttr().Get()
                                         if prim.HasAPI(UsdPhysics.RigidBodyAPI) else None),
                           "mass": (UsdPhysics.MassAPI(prim).GetMassAttr().Get()
                                    if prim.HasAPI(UsdPhysics.MassAPI) else None),
                           "mesh_collision_approximation": dict(approx),
                           "world_translation": list(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(
                               Usd.TimeCode.Default()).ExtractTranslation())}
                    result["part1"]["usd"] = usd
                    print("AUDIT_PART1_USD " + json.dumps(usd, default=str), flush=True)
            except Exception as error:
                print(f"AUDIT_PART1_USD unavailable: {error!r}", flush=True)
            part1_snapshot("after_reset")

            # Hand/grasp parameters as compiled into the MuJoCo model (for comparison with the
            # official SONIC sim2sim scene_43dof.xml).
            try:
                O = mujoco.mjtObj
                name = lambda kind, i: mujoco.mj_id2name(mjm, kind, int(i)) or f"#{int(i)}"
                hand = {"opt": {"timestep": float(mjm.opt.timestep), "cone": int(mjm.opt.cone),
                                "impratio": float(mjm.opt.impratio), "noslip_iterations": int(mjm.opt.noslip_iterations),
                                "integrator": int(mjm.opt.integrator), "solver": int(mjm.opt.solver),
                                "iterations": int(mjm.opt.iterations), "o_margin": float(mjm.opt.o_margin),
                                "enableflags": int(mjm.opt.enableflags), "disableflags": int(mjm.opt.disableflags)},
                        "npair": int(mjm.npair), "nexclude": int(mjm.nexclude), "joints": {}, "actuators": {},
                        "hand_geoms": {}, "objects": {}}
                for j in range(mjm.njnt):
                    jn = name(O.mjOBJ_JOINT, j)
                    if "hand" not in jn:
                        continue
                    d0 = int(mjm.jnt_dofadr[j])
                    hand["joints"][jn] = {
                        "damping": float(mjm.dof_damping[d0]), "armature": float(mjm.dof_armature[d0]),
                        "frictionloss": float(mjm.dof_frictionloss[d0]), "stiffness": float(mjm.jnt_stiffness[j]),
                        "range": mjm.jnt_range[j].tolist(), "limited": int(mjm.jnt_limited[j]),
                        "actfrclimited": int(mjm.jnt_actfrclimited[j]), "actfrcrange": mjm.jnt_actfrcrange[j].tolist(),
                        "solref_limit": mjm.jnt_solref[j].tolist(), "solimp_limit": mjm.jnt_solimp[j].tolist()}
                for a in range(mjm.nu):
                    if int(mjm.actuator_trntype[a]) != int(mujoco.mjtTrn.mjTRN_JOINT):
                        continue
                    jn = name(O.mjOBJ_JOINT, mjm.actuator_trnid[a, 0])
                    if "hand" not in jn:
                        continue
                    hand["actuators"].setdefault(jn, []).append({
                        "name": name(O.mjOBJ_ACTUATOR, a), "dyntype": int(mjm.actuator_dyntype[a]),
                        "gaintype": int(mjm.actuator_gaintype[a]), "biastype": int(mjm.actuator_biastype[a]),
                        "gain": mjm.actuator_gainprm[a, :3].tolist(), "bias": mjm.actuator_biasprm[a, :3].tolist(),
                        "ctrllimited": int(mjm.actuator_ctrllimited[a]), "ctrlrange": mjm.actuator_ctrlrange[a].tolist(),
                        "forcelimited": int(mjm.actuator_forcelimited[a]), "forcerange": mjm.actuator_forcerange[a].tolist()})

                def geom_info(g):
                    return {"type": int(mjm.geom_type[g]), "friction": mjm.geom_friction[g].round(6).tolist(),
                            "condim": int(mjm.geom_condim[g]), "solref": mjm.geom_solref[g].round(6).tolist(),
                            "solimp": mjm.geom_solimp[g].round(6).tolist(), "margin": float(mjm.geom_margin[g]),
                            "gap": float(mjm.geom_gap[g]), "contype": int(mjm.geom_contype[g]),
                            "conaffinity": int(mjm.geom_conaffinity[g]), "priority": int(mjm.geom_priority[g]),
                            "solmix": float(mjm.geom_solmix[g])}

                def grouped(geoms):
                    groups = {}
                    for g in geoms:
                        info = geom_info(g)
                        if info["contype"] == 0 and info["conaffinity"] == 0:
                            continue
                        key = json.dumps(info, sort_keys=True)
                        groups.setdefault(key, {"params": info, "count": 0})["count"] += 1
                    return list(groups.values())

                robot_bodies = set()
                for b in range(mjm.nbody):
                    bn = name(O.mjOBJ_BODY, b)
                    if "hand" in bn or "wrist_yaw" in bn:
                        robot_bodies.add(b)
                        geoms = np.flatnonzero(mjm.geom_bodyid == b)
                        hand["hand_geoms"][bn] = {"mass": float(mjm.body_mass[b]), "collision": grouped(geoms)}
                for b in range(1, mjm.nbody):
                    if mjm.body_jntnum[b] == 0 or int(mjm.jnt_type[mjm.body_jntadr[b]]) != int(mujoco.mjtJoint.mjJNT_FREE):
                        continue
                    bn = name(O.mjOBJ_BODY, b)
                    if bn.endswith("pelvis"):
                        continue
                    hand["objects"][bn] = {"mass": float(mjm.body_mass[b]),
                                           "inertia": mjm.body_inertia[b].tolist(),
                                           "collision": grouped(np.flatnonzero(mjm.geom_bodyid == b))}
                result["hand_audit"] = hand
                print("AUDIT_HAND " + json.dumps(hand), flush=True)
            except Exception as error:
                print(f"AUDIT_HAND unavailable: {error!r}", flush=True)

            # Open-loop hold, same as probe.py: no policy, hands nudged.
            robot = env.scene["robot"]

            class MemoryBridge:
                commands = {}
                def safe_command(self, group, *_a, **_k):
                    return {key: value.copy() for key, value in self.commands[group].items()}
                def reset_watchdog(self):
                    pass
                def close(self):
                    pass
                def publish_state(self, obs, **kwargs):
                    return 0

            bridge = MemoryBridge()
            adapter = IsaacAdapter(env, bridge=bridge, require_contact_sensors=not cpu_mujoco)
            stack.callback(adapter.close)
            initial = to_numpy(robot.data.joint_pos)[0]
            for group, ids in adapter.indices.items():
                kp, kd = adapter.hold_gains[group]
                bridge.commands[group] = dict(q=initial[ids].copy(), dq=np.zeros(len(ids)), kp=kp.copy(),
                                              kd=kd.copy(), tau=np.zeros(len(ids)), enabled=np.ones(len(ids), dtype=bool))

            sync = torch.cuda.synchronize if not cpu_mujoco else (lambda: None)
            sim_time = 0.0
            for i in range(args.warmup_frames):
                sim_time = step_frame(env, adapter, cfg.sim.dt, 4, sim_time, control_ready=True, play_requested=True)
                if i in (0, 4):
                    sync()
                    part1_snapshot(f"after_frame_{i + 1}")
            sync()
            part1_snapshot("after_warmup")

            # Pass A: timing only, plus host-copy count (to_numpy calls) per frame.
            copies = {"n": 0}
            original_to_numpy = base_env.to_numpy
            def counting_to_numpy(value):
                copies["n"] += 1
                return original_to_numpy(value)
            base_env.to_numpy = counting_to_numpy
            frame_ms = []
            for _ in range(args.frames):
                start = time.perf_counter()
                sim_time = step_frame(env, adapter, cfg.sim.dt, 4, sim_time, control_ready=True, play_requested=True)
                sync()
                frame_ms.append((time.perf_counter() - start) * 1e3)
            base_env.to_numpy = original_to_numpy
            result["timing_pass"] = {
                "frames": args.frames, "frame_ms_median": float(np.median(frame_ms)),
                "frame_ms_p95": float(np.percentile(frame_ms, 95)), "frame_ms_max": float(np.max(frame_ms)),
                "host_copies_per_frame": copies["n"] / args.frames,
                "note": "No XR/render/DDS/policy; open-loop hold. Copies counted at sonic_isaac.environment.to_numpy.",
            }

            # Pass B: per-substep contact/constraint/solver-iteration counts.
            stats = {"ncon": [], "nefc": [], "solver_niter": []}
            original_step = env.sim.step
            def counted_step(*a, **k):
                out = original_step(*a, **k)
                if cpu_mujoco:
                    d = solver.mj_data
                    stats["ncon"].append(int(d.ncon))
                    stats["nefc"].append(int(d.nefc))
                    stats["solver_niter"].append(int(np.max(np.asarray(d.solver_niter))))
                else:
                    d = solver.mjw_data
                    for key, names in (("ncon", ("nacon", "ncon")), ("nefc", ("nefc",)),
                                       ("solver_niter", ("solver_niter",))):
                        for name in names:
                            if hasattr(d, name):
                                stats[key].append(int(np.max(_np(getattr(d, name)))))
                                break
                return out
            env.sim.step = counted_step
            for _ in range(args.frames):
                sim_time = step_frame(env, adapter, cfg.sim.dt, 4, sim_time, control_ready=True, play_requested=True)
            env.sim.step = original_step
            sync()
            part1_snapshot("end")
            result["count_pass"] = {
                key: ({"max": int(max(v)), "median": float(np.median(v)), "min": int(min(v)), "samples": len(v)}
                      if v else None)
                for key, v in stats.items()
            }
            if cpu_mujoco:
                d, m = solver.mj_data, solver.mj_model
                active = sum(1 for c in d.contact[: d.ncon] if c.efc_address >= 0)
                result["count_pass"]["final_contacts_active_vs_gap_only"] = {
                    "active": active, "gap_only_inactive": int(d.ncon) - active}
            else:
                try:
                    d = solver.mjw_data
                    n = int(np.max(_np(d.nacon)))
                    efc = _np(d.contact.efc_address)[:n]
                    if efc.ndim > 1:
                        efc = efc[:, 0]
                    active = int(np.count_nonzero(efc >= 0))
                    result["count_pass"]["final_contacts_active_vs_gap_only"] = {
                        "active": active, "gap_only_inactive": n - active}
                except Exception as error:
                    result["count_pass"]["final_contacts_active_vs_gap_only"] = f"unavailable: {error!r}"
            # Final-step contacts grouped by body pair (active = has constraint rows).
            try:
                m = solver.mj_model
                body_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or f"body{i}" for i in range(m.nbody)]
                short = lambda i: body_names[i].replace("_World_envs_env_0_", "")
                if cpu_mujoco:
                    d = solver.mj_data
                    geoms = np.array([c.geom for c in d.contact[: d.ncon]], dtype=int).reshape(-1, 2)
                    efc = np.array([c.efc_address for c in d.contact[: d.ncon]], dtype=int)
                else:
                    d = solver.mjw_data
                    n = int(np.max(_np(d.nacon)))
                    geoms = _np(d.contact.geom)[:n].astype(int).reshape(-1, 2)
                    efc = _np(d.contact.efc_address)[:n]
                    efc = efc[:, 0] if efc.ndim > 1 else efc
                dist = (np.array([c.dist for c in d.contact[: d.ncon]], dtype=float) if cpu_mujoco
                        else _np(d.contact.dist)[: len(geoms)].astype(float))
                geom_names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, i) or f"geom{i}" for i in range(m.ngeom)]
                # Geom-level detail for Part1_clean contacts (largest GPU/CPU difference).
                part1 = {"other_geom": Counter(), "part1_hulls": set(), "dist": [], "active": 0}
                for (g1, g2), e, dd in zip(geoms, efc, dist):
                    names = (short(int(m.geom_bodyid[g1])), short(int(m.geom_bodyid[g2])))
                    if "Kitchen_Part1_clean" in names:
                        own, other = (g1, g2) if names[0] == "Kitchen_Part1_clean" else (g2, g1)
                        part1["other_geom"][f"{geom_names[int(other)]} ({_enum_name(mujoco.mjtGeom, m.geom_type[int(other)])})"] += 1
                        part1["part1_hulls"].add(int(own))
                        part1["dist"].append(float(dd))
                        part1["active"] += int(e >= 0)
                if part1["dist"]:
                    result["count_pass"]["part1_clean_contacts"] = {
                        "total": len(part1["dist"]), "active": part1["active"],
                        "distinct_part1_hulls": len(part1["part1_hulls"]),
                        "contacts_per_hull_max": max(Counter(
                            int(g1 if short(int(m.geom_bodyid[g1])) == "Kitchen_Part1_clean" else g2)
                            for (g1, g2) in geoms
                            if "Kitchen_Part1_clean" in (short(int(m.geom_bodyid[g1])), short(int(m.geom_bodyid[g2])))
                        ).values()),
                        "other_geom": dict(part1["other_geom"].most_common(10)),
                        "dist_m": {"min": min(part1["dist"]), "median": float(np.median(part1["dist"])),
                                   "max": max(part1["dist"])},
                    }
                    print("AUDIT_PART1 " + json.dumps(result["count_pass"]["part1_clean_contacts"]), flush=True)
                pairs = Counter()
                for (g1, g2), e in zip(geoms, efc):
                    b1, b2 = sorted((short(int(m.geom_bodyid[g1])), short(int(m.geom_bodyid[g2]))))
                    pairs[(b1, b2, "active" if e >= 0 else "gap")] += 1
                result["count_pass"]["final_contacts_by_body_pair"] = [
                    {"bodies": [b1, b2], "kind": kind, "count": count}
                    for (b1, b2, kind), count in pairs.most_common()]
                print("AUDIT_PAIRS " + json.dumps(result["count_pass"]["final_contacts_by_body_pair"][:25]), flush=True)
            except Exception as error:
                result["count_pass"]["final_contacts_by_body_pair"] = f"unavailable: {error!r}"
                print(f"AUDIT_PAIRS unavailable: {error!r}", flush=True)
            result["count_pass"]["note"] = ("Standing open-loop hold without grasp; hand-Part3 contact is not "
                                            "exercised, so these are not worst-case counts.")
            result["status"] = "PASS"
            print("AUDIT_SUMMARY " + json.dumps({k: result.get(k) for k in
                  ("backend", "status", "timing_pass", "count_pass")}), flush=True)
    except BaseException as exc:
        result.update(status="FAIL", error=repr(exc), traceback=traceback.format_exc())
        raise
    finally:
        output.write_text(json.dumps(result, indent=2, default=str) + "\n")


if __name__ == "__main__":
    main()
