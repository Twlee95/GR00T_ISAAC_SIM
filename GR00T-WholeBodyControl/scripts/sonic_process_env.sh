#!/usr/bin/env bash
# Sourced by the three independent SONIC entry points.
set -euo pipefail
sonic_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -f /.dockerenv ]]; then
    sonic_container="${SONIC_CONTAINER:-teleop}"
    if [[ "$(docker inspect --format '{{.State.Running}}' "$sonic_container")" != true ]]; then
        echo "Container $sonic_container must be running." >&2
        exit 1
    fi
    sonic_tty=(-i)
    if [[ -t 0 && -t 1 ]]; then sonic_tty=(-it); fi
    exec docker exec "${sonic_tty[@]}" "$sonic_container" bash "/workspace/wbc/$(basename -- "$0")" "$@"
fi
cd "$sonic_repo"
export PYTHONPATH="$sonic_repo${PYTHONPATH:+:$PYTHONPATH}"
export TensorRT_ROOT="${TensorRT_ROOT:-/usr}"
export CUDAToolkit_ROOT="${CUDAToolkit_ROOT:-/usr/local/cuda-12.8}"
export onnxruntime_ROOT="${onnxruntime_ROOT:-/opt/onnxruntime}"
export CYCLONEDDS_HOME="${CYCLONEDDS_HOME:-/opt/sonic-isaac-deps/cyclonedds-unitree}"
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:$onnxruntime_ROOT/lib:$CUDAToolkit_ROOT/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
