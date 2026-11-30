"""Explicit opt-in Demo scene/adapter smoke: no XR, policy, or DDS networking."""

from __future__ import annotations

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
import sys


def _shapes(value):
    import numpy as np
    if isinstance(value, dict):
        return {key: _shapes(item) for key, item in value.items()}
    array = np.asarray(value)
    return {"shape": list(array.shape), "dtype": str(array.dtype), "finite": bool(np.isfinite(array).all())}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--physics-hz", type=float, default=200)
    parser.add_argument("--record-hz", type=float, default=50)
    parser.add_argument("--command-timeout", type=float, default=0.25)
    parser.add_argument("--contact-threshold", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    sys.path.insert(0, str(args.repo_root.resolve()))
    from isaaclab.app import AppLauncher
    launcher = AppLauncher(headless=True, xr=False, device=args.device, enable_cameras=False)
    with ExitStack() as stack:
        from .app_lifetime import AppLifetime
        stack.push(AppLifetime(launcher.app))
        from .dds_bridge import DDSBridge
        from .environment import IsaacAdapter, build_environment, to_numpy
        env, cfg = build_environment(args)
        stack.callback(env.close)
        env.reset()
        bridge = DDSBridge(connect=False)
        stack.callback(bridge.close)
        adapter = IsaacAdapter(env, bridge=bridge, command_timeout=args.command_timeout,
                               contact_threshold_n=args.contact_threshold)
        initial = adapter.snapshot_state()
        if not {"object2", "object3"}.issubset(initial["objects"]):
            raise RuntimeError("Demo Part3 object2/object3 did not load")
        print("[SCENE-SMOKE] INITIAL " + json.dumps({
            "metadata": adapter.metadata(),
            "state_shapes": _shapes(initial),
            "native_root_quaternion": to_numpy(adapter.robot.data.root_link_pose_w)[0, 3:].tolist(),
            "canonical_root_quaternion_wxyz": initial["robot"]["root_quaternion_wxyz"].tolist(),
        }), flush=True)
        for _ in range(4):
            command = adapter.apply_command(force_hold=True)
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(cfg.sim.dt)
        final = adapter.snapshot_state()
        print("[SCENE-SMOKE] PASS " + json.dumps({
            "physics_steps": 4, "network_dds": False, "xr": False, "policy": False,
            "state_shapes": _shapes(final), "command_shapes": _shapes(command),
            "canonical_root_quaternion_wxyz": final["robot"]["root_quaternion_wxyz"].tolist(),
        }), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
