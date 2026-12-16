"""Opt-in live contact/constraint counters (SONIC_CONTACT_STATS=1).

Wraps env.sim.step once and records, after every physics substep, the number of
contacts, constraint rows and solver iterations reported by the MuJoCo backend,
plus Newton's own rigid-contact count when that buffer exists. Reading the GPU
counters synchronizes CUDA once per substep, so this is a diagnostic only and is
completely inactive unless the environment variable is set.

CPU MuJoCo only, additionally (same switch):
  * at install (after DrillTask / contact trim): the native MuJoCo model actually simulated is
    saved to logs/contact_model_<UTC>.mjb, and a collision summary is printed: colliding geoms
    per asset and type, convex-mesh vertex counts, and the number of geom pairs MuJoCo may test
    (mask + parent/weld/exclude filters, native_collisions._contact_candidates);
  * per report window: the body pairs in contact, as average contacts per substep (top 20).
"""

from __future__ import annotations

import collections
import os
import time
from pathlib import Path

import numpy as np

ENABLED = os.environ.get("SONIC_CONTACT_STATS", "0") not in ("", "0")
TOP_PAIRS = 20


def _int_max(value):
    if value is None:
        return None
    if hasattr(value, "numpy"):
        value = value.numpy()
    return int(np.max(np.asarray(value)))


def _short(name):
    """USD-path body/geom name -> '<asset>/<last>' (e.g. Robot/right_wrist_yaw_link)."""
    if "/" not in name and "_env_0_" in name:  # native MuJoCo body names: USD path with '/' -> '_'
        rest = name.split("_env_0_", 1)[1]
        asset, _, last = rest.partition("_")
        return f"{asset}/{last}" if last else asset
    parts = [p for p in name.replace("\\", "/").split("/") if p]
    if "env_0" in parts:
        parts = parts[parts.index("env_0") + 1:]
    return "/".join(parts[:1] + parts[-1:]) if len(parts) > 1 else (parts[0] if parts else name)


def _asset(name):
    return _short(name).split("/")[0]


def describe_model(model):
    """Save the simulated native model and print its collision summary (diagnostic only)."""
    import mujoco
    from .native_collisions import _contact_candidates, _pair_allowed

    logs = Path(os.environ.get("SONIC_CONTACT_MODEL_DIR", "/workspace/wbc/logs"))
    try:
        logs.mkdir(parents=True, exist_ok=True)
        path = logs / f"contact_model_{time.strftime('%Y%m%dT%H%M%S', time.gmtime())}.mjb"
        mujoco.mj_saveModel(model, str(path), None)
        os.chmod(path, 0o644)
        print(f"[SONIC-CONTACT] native MuJoCo model saved: {path} (MuJoCo {mujoco.__version__})", flush=True)
    except Exception as exc:  # diagnostic only
        print(f"[SONIC-CONTACT] model save failed: {exc}", flush=True)
    names = [mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, g) or "" for g in range(model.ngeom)]
    colliding = [g for g in range(model.ngeom) if model.geom_contype[g] or model.geom_conaffinity[g]]
    per_asset = collections.defaultdict(collections.Counter)
    for g in colliding:
        per_asset[_asset(names[g])][mujoco.mjtGeom(model.geom_type[g]).name.replace("mjGEOM_", "")] += 1
    for asset, types in sorted(per_asset.items()):
        print(f"[SONIC-CONTACT] colliding geoms {asset}: {sum(types.values())} {dict(types)}", flush=True)
    meshes = [(int(model.mesh_vertnum[model.geom_dataid[g]]), names[g]) for g in colliding
              if model.geom_type[g] == mujoco.mjtGeom.mjGEOM_MESH]
    if meshes:
        verts = np.array([v for v, _ in meshes])
        top = ", ".join(f"{_short(n)}={v}" for v, n in sorted(meshes, reverse=True)[:8])
        print(f"[SONIC-CONTACT] colliding meshes: {len(meshes)}, vertices max {verts.max()} median "
              f"{int(np.median(verts))}; largest: {top}", flush=True)
    everything = np.arange(model.ngeom)
    possible = _pair_allowed(model.geom_contype, model.geom_conaffinity, everything) & _contact_candidates(model)
    possible = np.triu(possible, 1)
    pairs = collections.Counter()
    for a, b in zip(*np.nonzero(possible)):
        pairs[tuple(sorted((_asset(names[a]), _asset(names[b]))))] += 1
    print(f"[SONIC-CONTACT] geom pairs MuJoCo may test: {int(possible.sum())} "
          + str(dict(pairs.most_common())), flush=True)


class ContactStats:
    def __init__(self, env):
        self.env = env
        manager = env.sim.physics_manager
        if isinstance(manager, str):
            from isaaclab.utils.string import string_to_callable
            manager = string_to_callable(str(manager))
        self.manager = manager
        self.solver = manager._solver
        self.cpu = bool(self.solver.use_mujoco_cpu)
        self.window = {"ncon": [], "nefc": [], "solver_niter": [], "newton_contacts": []}
        self.peak = {key: 0 for key in self.window}
        self.pairs = collections.Counter()
        self.substeps = 0
        self._original_step = env.sim.step
        env.sim.step = self._step
        self._newton_contacts = None
        for name in ("_contacts", "contacts"):
            contacts = getattr(manager, name, None)
            if contacts is not None and not callable(contacts) and hasattr(contacts, "rigid_contact_count"):
                self._newton_contacts = contacts
                break
        if self.cpu:
            capacity = {"nconmax": "n/a (CPU grows dynamically)", "njmax": "n/a (CPU grows dynamically)"}
            import mujoco
            model = self.solver.mj_model
            self._body = [_short(mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, b) or str(b))
                          for b in range(model.nbody)]
            self._geom_body = np.asarray(model.geom_bodyid)
            describe_model(model)
        else:
            data = self.solver.mjw_data
            capacity = {name: _int_max(getattr(data, name)) for name in ("naconmax", "njmax") if hasattr(data, name)}
        print("[SONIC-CONTACT] enabled: backend=" + ("CPU MuJoCo" if self.cpu else "GPU MuJoCo-Warp")
              + f"; use_mujoco_contacts={getattr(self.solver, '_use_mujoco_contacts', None)}"
              + f"; newton_collision_pipeline={bool(getattr(manager, '_needs_collision_pipeline', False))}"
              + f"; newton_contact_buffer={'found' if self._newton_contacts is not None else 'none'}"
              + f"; capacity={capacity}", flush=True)

    def _step(self, *args, **kwargs):
        out = self._original_step(*args, **kwargs)
        if self.cpu:
            data = self.solver.mj_data
            values = {"ncon": int(data.ncon), "nefc": int(data.nefc),
                      "solver_niter": _int_max(data.solver_niter)}
            if data.ncon:
                geoms = np.asarray(data.contact.geom[:data.ncon])
                bodies = self._geom_body[geoms]
                for a, b in bodies:
                    self.pairs[tuple(sorted((self._body[a], self._body[b])))] += 1
            self.substeps += 1
        else:
            data = self.solver.mjw_data
            values = {"ncon": _int_max(getattr(data, "nacon", None)), "nefc": _int_max(getattr(data, "nefc", None)),
                      "solver_niter": _int_max(getattr(data, "solver_niter", None))}
        if self._newton_contacts is not None:
            values["newton_contacts"] = _int_max(self._newton_contacts.rigid_contact_count)
        for key, value in values.items():
            if value is not None:
                self.window[key].append(value)
                self.peak[key] = max(self.peak[key], value)
        return out

    def report(self):
        parts = []
        for key, values in self.window.items():
            if values:
                parts.append(f"{key} max={max(values)} median={int(np.median(values))} (session peak {self.peak[key]})")
        for key in self.window:
            self.window[key] = []
        line = "[SONIC-CONTACT] per-substep " + ("; ".join(parts) if parts else "no samples")
        if self.pairs and self.substeps:
            top = ", ".join(f"{a} <-> {b}: {n / self.substeps:.1f}" for (a, b), n in self.pairs.most_common(TOP_PAIRS))
            line += f"\n[SONIC-CONTACT] body pairs, contacts per substep ({self.substeps} substeps): {top}"
        self.pairs.clear()
        self.substeps = 0
        return line


def install(env):
    return ContactStats(env) if ENABLED else None
