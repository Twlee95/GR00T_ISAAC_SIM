"""Opt-in live contact/constraint counters (SONIC_CONTACT_STATS=1).

Wraps env.sim.step once and records, after every physics substep, the number of
contacts, constraint rows and solver iterations reported by the MuJoCo backend,
plus Newton's own rigid-contact count when that buffer exists. Reading the GPU
counters synchronizes CUDA once per substep, so this is a diagnostic only and is
completely inactive unless the environment variable is set.
"""

from __future__ import annotations

import os

import numpy as np

ENABLED = os.environ.get("SONIC_CONTACT_STATS", "0") not in ("", "0")


def _int_max(value):
    if value is None:
        return None
    if hasattr(value, "numpy"):
        value = value.numpy()
    return int(np.max(np.asarray(value)))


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
        return "[SONIC-CONTACT] per-substep " + ("; ".join(parts) if parts else "no samples")


def install(env):
    return ContactStats(env) if ENABLED else None
