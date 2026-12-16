"""DGX Spark (aarch64) variant of verify-ga.py: same release identities, no GPU needed.

Differences from verify-ga.py:
  - onnxruntime-gpu is not installed (no linux aarch64 wheel for 1.26.0), so the
    onnxruntime-gpu version and CUDAExecutionProvider checks are dropped. The
    SONIC policy runs through the C++ ONNX Runtime/TensorRT path, not Python ORT.
  - Machine is asserted to be aarch64.
"""
import importlib.metadata as metadata
import json
import pathlib
import platform
import subprocess
import sys

assert sys.version_info[:2] == (3, 12), sys.version
assert platform.machine() == "aarch64", platform.machine()
expected = {
    "isaacsim": "6.2.0.0",
    "isaacteleop": "1.4.145",
    "torch": "2.11.0+cu130",
    "torchvision": "0.26.0+cu130",
    "newton": "1.6.1",
    "warp-lang": "1.17.0",
    "rsl-rl-lib": "5.5.1",
    "numpy": "2.3.1",
    "huggingface-hub": "1.16.1",
    "datasets": "5.0.1",
}
for name, version in expected.items():
    actual = metadata.version(name)
    assert actual == version, (name, actual, version)
    print(f"{name}={actual}", flush=True)

repo = pathlib.Path("/opt/IsaacLab")
assert (repo / "VERSION").read_text().strip() == "3.0.0"
commit = subprocess.check_output(["git", "-C", str(repo), "rev-parse", "HEAD"], text=True).strip()
assert commit == "e3f7d9ff1f5d7f8280de3ece9000b7117f66bcf4", commit
print(f"IsaacLab=v3.0.0 GA ({commit})", flush=True)
for name in ("isaaclab", "isaaclab-teleop", "cyclonedds", "unitree-sdk2py",
             "mujoco", "mujoco-warp", "nlopt", "dex-retargeting", "pin"):
    print(f"{name}={metadata.version(name)}", flush=True)
print(json.dumps({"python": subprocess.check_output(["python3", "--version"], text=True).strip(),
                  "machine": platform.machine()}))

# Metadata checks alone miss incompatible transitive dependencies.
import cv2
import datasets
import imageio_ffmpeg
import mujoco
import nlopt
import numba
import pinocchio
import transformers
from dex_retargeting.retargeting_config import RetargetingConfig

print("runtime imports: cv2, datasets, mujoco, nlopt, numba, pinocchio, transformers, "
      "dex_retargeting passed", flush=True)
ffmpeg_version = subprocess.check_output(
    [imageio_ffmpeg.get_ffmpeg_exe(), "-version"], text=True
).splitlines()[0]
print(f"MP4 encoder executable: {ffmpeg_version}", flush=True)
