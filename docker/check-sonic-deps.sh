#!/usr/bin/env bash
set -euo pipefail

for tool in just cmake clang g++ nvcc git; do
    command -v "$tool"
done
test -f /usr/include/x86_64-linux-gnu/NvInfer.h
test -f /usr/include/x86_64-linux-gnu/NvOnnxParser.h
test -f /opt/onnxruntime/include/onnxruntime_cxx_api.h
test -f /opt/onnxruntime/lib/libonnxruntime.so.1.16.3
test -f "$CYCLONEDDS_HOME/lib/libddsc.so"
test -f "$CYCLONEDDS_HOME/include/dds/dds.h"
python - <<'PY'
import ctypes
import importlib.metadata as metadata

for library in ("libnvinfer.so.10", "libnvonnxparser.so.10", "libonnxruntime.so.1.16.3", "libddsc.so"):
    ctypes.CDLL(library)
for package in ("isaacsim", "torch", "isaacteleop", "cyclonedds", "unitree_sdk2py", "scipy", "msgpack", "PyYAML"):
    print(f"{package}: {metadata.version(package)}")
from unitree_sdk2py.core.channel import ChannelFactoryInitialize
print("SONIC dependency check passed; no DDS participant or simulator started.")
PY
