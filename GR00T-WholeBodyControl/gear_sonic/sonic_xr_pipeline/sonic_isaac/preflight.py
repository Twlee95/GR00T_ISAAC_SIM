"""Read-only prerequisites; does not start CloudXR, Kit, or a controller."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
import subprocess
import sys


def find_policy_binary(repo):
    deploy = Path(repo) / "gear_sonic_deploy"
    candidates = [deploy / "target" / "release" / "g1_deploy_onnx_ref",
                  deploy / "build" / "g1_deploy_onnx_ref",
                  deploy / "build" / "bin" / "g1_deploy_onnx_ref"]
    if (deploy / "build").exists():
        candidates += list((deploy / "build").rglob("g1_deploy_onnx_ref"))
    return next((p for p in candidates if p.is_file() and os.access(p, os.X_OK)), None)


def check(repo, policy_binary=None):
    repo = Path(repo)
    checks = []
    for module in ("torch", "numpy", "scipy", "h5py", "zmq", "isaacteleop",
                   "isaaclab", "isaaclab_teleop", "unitree_sdk2py", "cyclonedds"):
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        checks.append({"item": f"Python: {module}", "ok": found})
    if all(c["ok"] for c in checks if c["item"] in ("Python: unitree_sdk2py", "Python: cyclonedds")):
        try:
            imported = subprocess.run(
                [sys.executable, "-c", "from unitree_sdk2py.core.channel import ChannelFactoryInitialize; import cyclonedds"],
                capture_output=True, text=True, timeout=15,
            )
            checks.append({"item": "Python DDS shared-library import (no networking)",
                           "ok": imported.returncode == 0, "detail": imported.stderr[-1500:]})
        except subprocess.TimeoutExpired:
            checks.append({"item": "Python DDS shared-library import (no networking)",
                           "ok": False, "detail": "import timed out"})
    files = [
        "gear_sonic/data/human/human_joints_info.pkl",
        "gear_sonic_deploy/policy/sonic_v1_1/model_encoder.onnx",
        "gear_sonic_deploy/policy/sonic_v1_1/model_decoder.onnx",
        "gear_sonic_deploy/policy/sonic_v1_1/observation_config.yaml",
        "gear_sonic_deploy/planner/target_vel/V2/planner_sonic.onnx",
        "isaac-teleop-share/pico.env",
    ]
    for relative in files:
        path = repo / relative
        ok = path.is_file() and path.stat().st_size > 0
        if ok:
            with path.open("rb") as stream:
                ok = not stream.read(80).startswith(b"version https://git-lfs.github.com/spec/")
        checks.append({"item": relative, "ok": ok})
    reference = repo / "gear_sonic_deploy/reference/example"
    checks.append({"item": "reference/example motion CSVs", "ok": reference.is_dir() and any(reference.rglob("*.csv"))})
    binary = Path(policy_binary) if policy_binary else find_policy_binary(repo)
    binary_ok = binary is not None and binary.is_file() and os.access(binary, os.X_OK)
    checks.append({"item": "built g1_deploy_onnx_ref", "ok": binary_ok,
                   "path": str(binary) if binary else None})
    if binary_ok:
        # No DDS/controller execution in preflight. The official asynchronous
        # LowState/LowCmd interface is used; no private C++ lockstep marker is
        # required.
        result = subprocess.run(["ldd", str(binary)], capture_output=True, text=True)
        checks.append({"item": "policy shared libraries", "ok": result.returncode == 0 and "not found" not in result.stdout,
                       "missing": [s.strip() for s in result.stdout.splitlines() if "not found" in s]})
    return {"ready": all(c["ok"] for c in checks), "checks": checks,
            "execution": "Isaac Sim + official SONIC C++ via DDS domain 0 on lo (simulation only)",
            "notes": ["Device capture timestamps are unavailable in the current live tracker API.",
                      "Preflight does not verify headset tracking, scene assets, or physical fidelity."]}
