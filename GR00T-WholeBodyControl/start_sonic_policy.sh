#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"
exec python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac.policy_session "$@"
