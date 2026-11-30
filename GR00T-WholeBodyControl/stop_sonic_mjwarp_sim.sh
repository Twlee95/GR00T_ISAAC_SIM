#!/usr/bin/env bash
set -euo pipefail

if [[ $# -gt 1 || ( $# -eq 1 && "$1" != --dry-run ) ]]; then
    echo "Usage: bash stop_sonic_mjwarp_sim.sh [--dry-run]" >&2
    exit 2
fi

if [[ ! -f /.dockerenv ]]; then
    container="${SONIC_CONTAINER:-teleop}"
    if [[ "$(docker inspect --format '{{.State.Running}}' "$container")" != true ]]; then
        echo "Container $container is not running; nothing to stop."
        exit 0
    fi
    exec docker exec "$container" bash /workspace/wbc/stop_sonic_mjwarp_sim.sh "$@"
fi

# Match the module token, not Teleop, policy, or the CloudXR runtime.
pattern='(^|[[:space:]])-m[[:space:]]+gear_sonic[.]sonic_xr_pipeline[.]sonic_isaac_mjwarp[.]standalone_sim([[:space:]]|$)'
mapfile -t pids < <(pgrep -f "$pattern" || true)
if [[ ${#pids[@]} -eq 0 ]]; then
    echo "No SONIC Isaac simulation is running."
    exit 0
fi
echo "SONIC Isaac simulation PID(s): ${pids[*]}"
if [[ "${1:-}" == --dry-run ]]; then
    exit 0
fi

kill -TERM "${pids[@]}" 2>/dev/null || true
for attempt in {1..10}; do
    remaining=()
    for pid in "${pids[@]}"; do
        # Recheck the identity before escalation; ignore exited/zombie processes.
        if ps -p "$pid" -o args= | grep -Eq "$pattern" &&
           [[ "$(ps -p "$pid" -o stat=)" != Z* ]]; then
            remaining+=("$pid")
        fi
    done
    if [[ ${#remaining[@]} -eq 0 ]]; then
        echo "SONIC Isaac simulation stopped."
        exit 0
    fi
    sleep 0.5
done
echo "No response after 5 seconds; force stopping PID(s): ${remaining[*]}"
for pid in "${remaining[@]}"; do
    if ps -p "$pid" -o args= | grep -Eq "$pattern"; then
        kill -KILL "$pid" 2>/dev/null || true
    fi
done
