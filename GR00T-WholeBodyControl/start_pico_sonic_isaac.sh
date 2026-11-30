#!/usr/bin/env bash
set -euo pipefail

# GR00T-WholeBodyControl을 Project Root
sonic_repo="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"

# 현재 위치가 Docker 바깥인지 확인
if [[ ! -f /.dockerenv ]]; then
    # 도커 바깥이면
    sonic_container="${SONIC_CONTAINER:-teleop}"
    if [[ "$(docker inspect --format '{{.State.Running}}' "$sonic_container")" != true ]]; then
        echo "Container $sonic_container is stopped. Start it with: docker start $sonic_container" >&2
        exit 1
    fi
    sonic_tty=(-i)
    if [[ -t 0 && -t 1 ]]; then sonic_tty=(-it); fi
    exec docker exec "${sonic_tty[@]}" "$sonic_container" \
        bash /workspace/wbc/start_pico_sonic_isaac.sh "$@"
fi

cd "$sonic_repo"
export PYTHONPATH="$sonic_repo${PYTHONPATH:+:$PYTHONPATH}"
export CYCLONEDDS_HOME=/opt/sonic-isaac-deps/cyclonedds-unitree
export LD_LIBRARY_PATH="$CYCLONEDDS_HOME/lib:/opt/onnxruntime/lib:/usr/local/cuda-12.8/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"

# Reuse the already running CloudXR runtime when the operator started it.
# Otherwise the Isaac Teleop lifecycle owns the runtime launched by this run.
if [[ -s /root/.cloudxr/run/cloudxr.env ]] && pgrep -f '[i]saacteleop.cloudxr' >/dev/null; then
    source /root/.cloudxr/run/cloudxr.env
    export XDG_RUNTIME_DIR=/root/.cloudxr/run
    export SONIC_REUSE_CLOUDXR=1
fi

exec python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac.cli "$@"
