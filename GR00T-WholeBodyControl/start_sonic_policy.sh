#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"
# --scene gsr: drill task. Adds the right-arm damping scales unless --motor-kd-scale is given
# (the controller multiplies repeated scales, so they must not be added twice).
sonic_args=()
sonic_gsr=0
while (($#)); do
    case "$1" in
        --scene) if [[ "${2:-}" != gsr ]]; then echo "T3 supports only --scene gsr" >&2; exit 1; fi; sonic_gsr=1; shift 2 ;;
        --scene=gsr) sonic_gsr=1; shift ;;
        *) sonic_args+=("$1"); shift ;;
    esac
done
if [[ "$sonic_gsr" == 1 && " ${sonic_args[*]-} " != *" --motor-kd-scale "* ]]; then
    for scale in 22=1.33 23=1.28 24=1.55 25=1.52 26=1.61 27=1.75 28=1.89; do
        sonic_args+=(--motor-kd-scale "$scale")
    done
fi
echo "[SONIC-POLICY] args: ${sonic_args[*]-}"
# DGX Spark (aarch64) only: CPU cores for this terminal. SONIC_T3_CPUS= (empty) turns it off.
sonic_cpus=()
if [[ "$(uname -m)" == aarch64 && -n "${SONIC_T3_CPUS-0-4}" ]]; then
    sonic_cpus=(taskset -c "${SONIC_T3_CPUS-0-4}")
fi
exec "${sonic_cpus[@]}" python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac.policy_session ${sonic_args[@]+"${sonic_args[@]}"}
