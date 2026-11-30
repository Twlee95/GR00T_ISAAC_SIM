"""Diagnostic-only detail timing for sim_step / write_sim / publish.

Opt-in (set SONIC_PERF_DETAIL=1 for diagnosis):
  - per-asset write_data_to_sim timing and per-field publish timing
  - one-time physics/collision configuration dump
  - every other 5 s report window, sim_step / write_sim / publish are each run
    under their own cProfile and the most expensive functions inside each part
    are printed (ms per frame). The windows in between are unprofiled, so their
    SONIC-PERF totals stay clean.
"""

from __future__ import annotations

import cProfile
import io
import os
import pstats
import time

ENABLED = os.environ.get("SONIC_PERF_DETAIL", "0") not in ("", "0")

# Filled by the per-asset write timers, drained by step_frame() each frame.
ASSET_TIMES: dict[str, float] = {}


def _sync(device):
    if str(device).startswith("cuda"):
        import torch
        torch.cuda.synchronize()


def install_write_timers(env):
    """Time each asset's write_data_to_sim() inside env.scene.write_data_to_sim()."""
    installed = []
    for group in ("articulations", "rigid_objects", "rigid_object_collections", "deformable_objects",
                  "surface_grippers"):
        try:
            assets = dict(getattr(env.scene, group, None) or {})
        except Exception:
            continue
        for name, asset in assets.items():
            original = getattr(asset, "write_data_to_sim", None)
            if original is None:
                continue
            key = f"w_{name}"

            def timed(*args, _orig=original, _key=key, **kwargs):
                t0 = time.monotonic()
                out = _orig(*args, **kwargs)
                t1 = time.monotonic()
                _sync(env.device)
                t2 = time.monotonic()
                ASSET_TIMES[_key] = ASSET_TIMES.get(_key, 0.0) + (t2 - t0) * 1e3
                ASSET_TIMES[_key + "_wait"] = ASSET_TIMES.get(_key + "_wait", 0.0) + (t2 - t1) * 1e3
                return out

            asset.write_data_to_sim = timed
            installed.append(f"{group}.{name}")
    print(f"[SONIC-DETAIL] write_data_to_sim timers on: {installed}", flush=True)


def drain_asset_times(timings):
    for key, value in ASSET_TIMES.items():
        timings[key] = timings.get(key, 0.0) + value
    ASSET_TIMES.clear()


def describe_physics(env, cfg):
    """One-time dump of the settings that drive PhysX step cost."""
    def out(text):
        print("[SONIC-DETAIL] " + text, flush=True)

    out(f"sim.dt={cfg.sim.dt} device={cfg.sim.device} decimation={cfg.decimation} "
        f"render_interval={cfg.sim.render_interval}")
    out(f"cfg.sim.physx={getattr(cfg.sim, 'physx', None)}")
    for group in ("articulations", "rigid_objects"):
        for name, asset in dict(getattr(env.scene, group, None) or {}).items():
            spawn = getattr(asset.cfg, "spawn", None)
            out(f"{group}.{name}: num_bodies={getattr(asset, 'num_bodies', None)} "
                f"num_joints={getattr(asset, 'num_joints', None)} spawn={type(spawn).__name__} "
                f"path={getattr(spawn, 'asset_path', None) or getattr(spawn, 'usd_path', None)} "
                f"activate_contact_sensors={getattr(spawn, 'activate_contact_sensors', None)}")
            for attr in ("articulation_props", "rigid_props", "collision_props", "mass_props"):
                value = getattr(spawn, attr, None)
                if value is not None:
                    out(f"    {attr}={value}")
    for name, sensor in dict(env.scene.sensors).items():
        scfg = sensor.cfg
        out(f"sensor {name}: {type(sensor).__name__} prim={getattr(scfg, 'prim_path', None)} "
            f"update_period={getattr(scfg, 'update_period', None)} history={getattr(scfg, 'history_length', None)} "
            f"filter={getattr(scfg, 'filter_prim_paths_expr', None)} track_air_time={getattr(scfg, 'track_air_time', None)}")
    try:
        import omni.usd
        from pxr import UsdGeom, UsdPhysics
        stage = omni.usd.get_context().get_stage()
        colliders, rigid, contact_report, by_approx = 0, 0, 0, {}
        tris_by_approx = {}
        for prim in stage.Traverse():
            schemas = prim.GetAppliedSchemas()
            if "PhysxContactReportAPI" in schemas:
                contact_report += 1
            if prim.HasAPI(UsdPhysics.RigidBodyAPI):
                rigid += 1
            if prim.HasAPI(UsdPhysics.ArticulationRootAPI) or "PhysxArticulationAPI" in schemas:
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if a.GetName().startswith("physxArticulation:")}
                out(f"articulation root {prim.GetPath()}: {attrs}")
            if prim.HasAPI(UsdPhysics.CollisionAPI):
                enabled = UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get()
                if enabled is False:
                    continue
                colliders += 1
                approx = None
                if prim.HasAPI(UsdPhysics.MeshCollisionAPI):
                    approx = UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get()
                key = f"{prim.GetTypeName()}/{approx}"
                by_approx[key] = by_approx.get(key, 0) + 1
                if prim.IsA(UsdGeom.Mesh):
                    counts = UsdGeom.Mesh(prim).GetFaceVertexCountsAttr().Get() or []
                    tris_by_approx[key] = tris_by_approx.get(key, 0) + int(sum(max(c - 2, 0) for c in counts))
            if prim.GetTypeName() == "PhysicsScene":
                attrs = {a.GetName(): a.Get() for a in prim.GetAttributes()
                         if a.GetName().startswith(("physxScene:", "physics:"))}
                out(f"PhysicsScene {prim.GetPath()}: {attrs}")
        out(f"USD: enabled colliders={colliders} rigid bodies={rigid} contact-report prims={contact_report}")
        out(f"USD: colliders by type/approximation={by_approx}")
        out(f"USD: source-mesh triangles by type/approximation={tris_by_approx}")
    except Exception as exc:  # diagnostic only
        out(f"USD scan failed: {exc!r}")
    describe_friction(env)


def describe_friction(env):
    """Friction actually used for robot feet and the floor (USD binding + PhysX runtime)."""
    def out(text):
        print("[SONIC-FRICTION] " + text, flush=True)

    # 1) USD: which physics material each collider resolves to, and its combine mode.
    try:
        import omni.usd
        from pxr import UsdPhysics, UsdShade
        stage = omni.usd.get_context().get_stage()
        default_path = None
        for prim in stage.Traverse():
            if prim.GetTypeName() == "PhysicsScene":
                rel = prim.GetRelationship("material:binding:physics")
                if rel and rel.GetTargets():
                    default_path = str(rel.GetTargets()[0])
        out(f"PhysicsScene default material: {default_path}")

        def material_info(mat_prim):
            if not mat_prim:
                return "None (PhysX scene default)"
            names = ("physics:staticFriction", "physics:dynamicFriction", "physics:restitution",
                     "physxMaterial:frictionCombineMode", "physxMaterial:restitutionCombineMode")
            vals = {n.split(":")[-1]: (mat_prim.GetAttribute(n).Get() if mat_prim.GetAttribute(n) else None)
                    for n in names}
            return f"{mat_prim.GetPath()} {vals}"

        if default_path:
            out("  default -> " + material_info(stage.GetPrimAtPath(default_path)))
        for prim in stage.Traverse():
            if not prim.HasAPI(UsdPhysics.CollisionAPI):
                continue
            path = str(prim.GetPath())
            if not ("ankle_roll_link" in path or "/Ground" in path or "ground" in path.lower()):
                continue
            mat, _ = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial("physics")
            out(f"collider {path}: {material_info(mat.GetPrim() if mat else None)}")
    except Exception as exc:  # diagnostic only
        out(f"USD material scan failed: {exc!r}")

    # 2) PhysX runtime: per-shape (static, dynamic, restitution) the solver actually holds.
    try:
        import numpy as np
        import torch
        import warp as wp
        robot = env.scene["robot"]
        mats = robot.root_view.get_material_properties()
        mats = wp.to_torch(mats) if not isinstance(mats, torch.Tensor) else mats
        mats = mats.detach().cpu().numpy().reshape(-1, 3)
        out(f"robot PhysX shapes={len(mats)} static[min,max]=[{mats[:, 0].min():.3f},{mats[:, 0].max():.3f}] "
            f"dynamic[min,max]=[{mats[:, 1].min():.3f},{mats[:, 1].max():.3f}] "
            f"restitution[min,max]=[{mats[:, 2].min():.3f},{mats[:, 2].max():.3f}]")
        uniq = np.unique(np.round(mats, 4), axis=0)
        out(f"robot PhysX unique (static, dynamic, restitution): {uniq.tolist()}")
    except Exception as exc:  # diagnostic only
        out(f"PhysX material read failed: {exc!r}")


class PartProfiler:
    """Separate cProfile per part, active only in alternate report windows."""

    PARTS = ("write_sim", "sim_step", "publish")

    def __init__(self):
        self.active = False
        self.profiles = {}
        self.frames = 0

    def run(self, part, fn, *args, **kwargs):
        if not (ENABLED and self.active):
            return fn(*args, **kwargs)
        profile = self.profiles.get(part)
        if profile is None:
            profile = self.profiles[part] = cProfile.Profile()
        profile.enable()
        try:
            return fn(*args, **kwargs)
        finally:
            profile.disable()

    def count_frame(self):
        if ENABLED and self.active:
            self.frames += 1

    @staticmethod
    def _where(key):
        filename, line, func = key
        if filename == "~":  # builtin / C function
            return func
        parts = filename.replace("\\", "/").split("/")
        return f"{'/'.join(parts[-3:])}:{line}({func})"

    def end_window(self, top=12):
        """Print the breakdown of a profiled window, then toggle profiling."""
        if not ENABLED:
            return
        if self.active and self.frames:
            frames = self.frames
            for part in self.PARTS:
                profile = self.profiles.get(part)
                if profile is None:
                    continue
                profile.create_stats()
                rows = sorted(profile.stats.items(), key=lambda item: -item[1][2])[:top]
                print(f"[SONIC-DETAIL] {part} top {top} by own time (ms/frame, profiled window, {frames} frames):",
                      flush=True)
                for key, (_, ncalls, tottime, cumtime, _) in rows:
                    print(f"[SONIC-DETAIL]   own={tottime / frames * 1e3:7.3f} cum={cumtime / frames * 1e3:7.3f} "
                          f"calls/frame={ncalls / frames:6.1f}  {self._where(key)}", flush=True)
        self.profiles = {}
        self.frames = 0
        self.active = not self.active
        if self.active:
            print("[SONIC-DETAIL] next window is profiled (its SONIC-PERF totals include cProfile overhead)",
                  flush=True)


PARTS = PartProfiler()
