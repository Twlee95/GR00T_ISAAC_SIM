#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"
for arg in "$@"; do
    if [[ "$arg" == --xr ]]; then
        python3 -c 'from gear_sonic.sonic_xr_pipeline.sonic_isaac.cloudxr_health import health; from gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_teleop import require_gateway; require_gateway(health())'
        if [[ ! -s /root/.cloudxr/run/cloudxr.env ]]; then
            echo "CloudXR environment is missing. Start PICO Teleop first." >&2
            exit 1
        fi
        source /root/.cloudxr/run/cloudxr.env
        export XDG_RUNTIME_DIR=/root/.cloudxr/run
        export ISAACLAB_CXR_SKIP_AUTOLAUNCH=1
        break
    fi
done
exec python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim "$@"
