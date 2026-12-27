#!/usr/bin/env bash
source "$(dirname -- "${BASH_SOURCE[0]}")/scripts/sonic_process_env.sh"

sonic_gsr=0
if [[ " $* " == *" --scene gsr "* || " $* " == *" --scene=gsr "* ]]; then sonic_gsr=1; fi
# DGX Spark (aarch64) speed defaults.
if [[ "$(uname -m)" == aarch64 ]]; then
    export SONIC_FRAME_CATCHUP_MS="${SONIC_FRAME_CATCHUP_MS-10}"
    export SONIC_DDS_PROCESS="${SONIC_DDS_PROCESS-1}"
    export SONIC_DDS_STATE_MIN="${SONIC_DDS_STATE_MIN-1}"
    export SONIC_RT_EXTRA="${SONIC_RT_EXTRA-/app/omni.usd/asyncHandshake=true,/renderer/raytracingMotion/enableHydraEngineMasking=false,/renderer/raytracingMotion/enabledForHydraEngines=}"
    export SONIC_RT_AMBIENT="${SONIC_RT_AMBIENT-10}"
    export SONIC_MAIN_CPUS="${SONIC_MAIN_CPUS-5-9,15-19}"  # main simulation thread (P-cores)
fi
# Drill task (--scene gsr) defaults. Flags typed on the command line come later and win.
if [[ "$sonic_gsr" == 1 ]]; then
    export SONIC_RT758_ROBOT_FORWARD_M="${SONIC_RT758_ROBOT_FORWARD_M--0.13}"
    export SONIC_RT758_ROBOT_RIGHT_M="${SONIC_RT758_ROBOT_RIGHT_M--0.025}"
    export SONIC_GSR_CONTACT_TRIM="${SONIC_GSR_CONTACT_TRIM-1}"
    export SONIC_GSR_BIT_MU="${SONIC_GSR_BIT_MU-0.16}"
    # Per-episode randomization; set a variable empty to turn that one off.
    export SONIC_GSR_THREAD_NM_LEVELS="${SONIC_GSR_THREAD_NM_LEVELS-2.4,3.2,4.0,4.8}"
    export SONIC_GSR_START_TURN_DEG="${SONIC_GSR_START_TURN_DEG-0,360}"
    export SONIC_GSR_SCREW_GRID_M="${SONIC_GSR_SCREW_GRID_M-0.04}"
    if [[ " $* " != *" --hand"* || " $* " == *" --hand inspire_ftp "* || " $* " == *" --hand=inspire_ftp "* ]]; then
        export SONIC_DDS_BODY_CMD_ONLY="${SONIC_DDS_BODY_CMD_ONLY-1}"  # Inspire hand only
    fi
    set -- --cpu-mujoco --hand inspire_ftp --no-ego-cam --xr-view-right=0.25 --xr-view-back=0.5 "$@"
    echo "[SONIC-DRILL] robot forward=$SONIC_RT758_ROBOT_FORWARD_M right=$SONIC_RT758_ROBOT_RIGHT_M bit_mu=$SONIC_GSR_BIT_MU contact_trim=$SONIC_GSR_CONTACT_TRIM T0=${SONIC_GSR_THREAD_NM_LEVELS:-off} start_turn=${SONIC_GSR_START_TURN_DEG:-off} screw_grid=${SONIC_GSR_SCREW_GRID_M:-off}"
fi
echo "[SONIC-SPEED] catchup_ms=${SONIC_FRAME_CATCHUP_MS:-off} dds_process=${SONIC_DDS_PROCESS:-off} dds_state_min=${SONIC_DDS_STATE_MIN:-off} body_cmd_only=${SONIC_DDS_BODY_CMD_ONLY:-off} main_cpus=${SONIC_MAIN_CPUS:-off}"
# Measured render/physics settings (logs/sim_init_pose2.log, 38.1 Hz): RTX multi-GPU 0,1,
# async rendering. Defaults here so a plain launch uses them;
# set SONIC_RENDER_MULTI_GPU=0 / SONIC_REPLICATOR_ASYNC=0 or pass --cpu-workers N to override.
export SONIC_RENDER_MULTI_GPU="${SONIC_RENDER_MULTI_GPU:-1}"
export SONIC_REPLICATOR_ASYNC="${SONIC_REPLICATOR_ASYNC:-1}"
# Default run setup: XR resolution 1.0, RTX Minimal (mode 3),
# ambient light 1.0, CPU MuJoCo 1 worker thread. Pass -e VAR=... to override; set
# SONIC_RT_RENDERMODE= (empty) to go back to the Real-Time 2.0 renderer.
export SONIC_XR_RES_SCALE="${SONIC_XR_RES_SCALE-1.0}"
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
# DGX Spark (aarch64) only: CPU cores for this terminal. SONIC_T2_CPUS= (empty) turns it off.
sonic_cpus=()
if [[ "$(uname -m)" == aarch64 && -n "${SONIC_T2_CPUS-5-19}" ]]; then
    sonic_cpus=(taskset -c "${SONIC_T2_CPUS-5-19}")
fi
exec "${sonic_cpus[@]}" python3 -u -m gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.standalone_sim "${sonic_args[@]}"
