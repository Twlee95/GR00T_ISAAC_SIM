#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"
# Measured render/physics settings (logs/sim_init_pose2.log, 38.1 Hz): RTX multi-GPU 0,1,
# async rendering. Defaults here so a plain launch uses them;
# set SONIC_RENDER_MULTI_GPU=0 / SONIC_REPLICATOR_ASYNC=0 or pass --cpu-workers N to override.
export SONIC_RENDER_MULTI_GPU="${SONIC_RENDER_MULTI_GPU:-1}"
export SONIC_REPLICATOR_ASYNC="${SONIC_REPLICATOR_ASYNC:-1}"
# Default run setup (user choice 2026-11-30): XR resolution 0.5, RTX Minimal (mode 3),
# ambient light 1.0, CPU MuJoCo 1 worker thread. Pass -e VAR=... to override; set
# SONIC_RT_RENDERMODE= (empty) to go back to the Real-Time 2.0 renderer.
export SONIC_XR_RES_SCALE="${SONIC_XR_RES_SCALE-0.5}"
export SONIC_RT_RENDERMODE="${SONIC_RT_RENDERMODE-MinimalRendering}"
export SONIC_RT_MINIMAL_MODE="${SONIC_RT_MINIMAL_MODE-3}"
export SONIC_RT_AMBIENT="${SONIC_RT_AMBIENT-1.0}"
# Lowest render cost reachable in RTX Real-Time 2.0 (standalone_sim.render_overrides):
# retrace 0.1, Opacity Micro-Map on, specular+transmission bounces 1 (UI minimum; RT2 has no
# reflection switch). SONIC_RENDER_TUNE=0 restores the defaults (retrace 2.0, bounces 3).
export SONIC_RENDER_TUNE="${SONIC_RENDER_TUNE:-1}"
sonic_args=("$@")
if [[ " $* " == *" --cpu-mujoco "* && " $* " != *" --cpu-workers"* ]]; then
    sonic_args+=(--cpu-workers 1)
fi
echo "[SONIC-START] SONIC_RENDER_MULTI_GPU=$SONIC_RENDER_MULTI_GPU SONIC_REPLICATOR_ASYNC=$SONIC_REPLICATOR_ASYNC SONIC_RENDER_TUNE=$SONIC_RENDER_TUNE SONIC_XR_RES_SCALE=$SONIC_XR_RES_SCALE SONIC_RT_RENDERMODE=$SONIC_RT_RENDERMODE SONIC_RT_MINIMAL_MODE=$SONIC_RT_MINIMAL_MODE SONIC_RT_AMBIENT=$SONIC_RT_AMBIENT args: ${sonic_args[*]}"
for arg in "$@"; do
    if [[ "$arg" == --xr ]]; then
        python3 -c 'from gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_teleop import wait_for_gateway; wait_for_gateway()'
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
exec python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.standalone_sim "${sonic_args[@]}"
