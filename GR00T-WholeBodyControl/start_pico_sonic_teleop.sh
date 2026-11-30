#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"
if [[ "${1:-}" != --help && "${1:-}" != -h ]]; then
    export ISAAC_TELEOP_CLOUDXR_ENV_CONFIG="${ISAAC_TELEOP_CLOUDXR_ENV_CONFIG:-/share/pico.env}"
    if [[ ! -s "$ISAAC_TELEOP_CLOUDXR_ENV_CONFIG" ]]; then
        echo "Missing CloudXR profile: $ISAAC_TELEOP_CLOUDXR_ENV_CONFIG" >&2
        exit 1
    fi
    if [[ -s /root/.cloudxr/run/cloudxr.env ]] && pgrep -f '[i]saacteleop.cloudxr' >/dev/null; then
        source /root/.cloudxr/run/cloudxr.env
        export XDG_RUNTIME_DIR=/root/.cloudxr/run
        export SKIP_CXR_LAUNCH=1
        export SONIC_REUSE_CLOUDXR=1
    fi
fi
exec python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_teleop "$@"
