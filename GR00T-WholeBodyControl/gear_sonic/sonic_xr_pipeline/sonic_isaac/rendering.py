"""Pump Kit/XR while physics is frozen, without repeating PhysX forward.

The installed Isaac Lab Kit visualizer requests forward() on every render.
Repeating that refresh after the last physics/render pair reproduces CUDA 700.
Only the frozen-scene render call suppresses it; normal physics rendering and
env.reset() retain their transform updates. This does not advance simulation.
"""
from __future__ import annotations


def recording_kit_args(*, xr, record):
    """Select one RTX device before startup for XR plus camera recording.

    The XR experience allows 16 rendering GPUs. With multiple physical GPUs,
    some tiled camera products stay black. Changing this setting after Kit
    startup is too late; it must be supplied to AppLauncher as a Kit argument.
    This does not change the policy or physics CUDA device.
    """
    return "--/renderer/multiGpu/maxGpuCount=1" if xr and record else ""


def render_frozen_scene(sim):
    """Render already-synchronized poses while continuing UI and XR updates.

    Call only after env.reset() (which writes poses and calls sim.forward()) or
    the normal post-physics render. New direct pose writes must be synchronized
    before using this function. The override is instance-local and scoped to
    this main-thread render call, never persisted into reset/physics/cleanup.
    """
    name = "_should_forward_before_visualizer_update"
    if not callable(getattr(sim, name, None)):
        raise RuntimeError("Installed Isaac Lab lacks the frozen-render forward hook")
    missing = object()
    previous_instance_value = vars(sim).get(name, missing)
    setattr(sim, name, lambda: False)
    try:
        return sim.render()
    finally:
        if previous_instance_value is missing:
            delattr(sim, name)
        else:
            setattr(sim, name, previous_instance_value)
