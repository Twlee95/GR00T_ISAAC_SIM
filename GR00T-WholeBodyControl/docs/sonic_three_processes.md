# Independent PICO / SONIC / Isaac Sim processes

The SONIC Teleop robot model under `gear_sonic/data/robot_model` is restored
from NVIDIA's official repository, commit
`b042411fae38ee4d1af9aac82a37a1f8d14d6dd0`. Its 65 mesh files were verified
against the official Git LFS SHA-256 pointers. Keep this runtime package in
Git; the `data/` dataset exclusion has a narrow exception for it. Teleop keeps
the official SONIC import path, not the DecoupledWBC model import.

All three entry points enter the existing `teleop` container from the host.
They do not start each other. No image rebuild is required for that container.
The standalone simulator refuses duplicate launches before GPU startup. Reuse
the running simulator; do not rerun its start command in another terminal.
Detailed cProfile/GPU-synchronizing measurements are off during normal control;
set `SONIC_PERF_DETAIL=1` inside the container only for a diagnostic run.
The SONIC-only scene config selects
`/root/workspace/saved_usd/env1_fastphys.usd` (host:
`~/workspace/saved_usd/env1_fastphys.usd`), where the furniture removal was
actually saved. `env1_fastphys_recovered.usd` is the full recovery copy and
still contains the kitchen. Startup prints the loaded scene path. A trimmed
scene without `model_kitchen` uses its remaining `model_floor` visually and
the existing independent flat trimesh physically. The shared IK config is unchanged.
Run from the repository root, in three terminals, in this order:

```bash
# Terminal 1: Isaac Sim, DDS state/commands, no OpenXR session
bash start_sonic_isaac_sim.sh

# Terminal 2: existing deploy.sh, build + C++ SONIC preparation; control waits for Play
bash start_sonic_policy.sh

# Terminal 3: PICO input, independent OpenXR session and ZMQ manager
bash start_pico_sonic_teleop.sh
```

The simulator defaults to headless. Add `--no-headless` for a desktop window
when the container has a working display. For a bounded simulator check use
`bash start_sonic_isaac_sim.sh --duration 2` without the other processes.

```text
PICO / CloudXR / OpenXR -- ZMQ :5556 --> deploy.sh / SONIC policy
                           <-- ZMQ :5557 feedback --
                                       |
                              Unitree SDK DDS domain 0, lo
                                       |
                              independent Isaac Sim
```

`--output-type zmq` selects policy feedback to Teleop, not the robot motor
transport. Motors always use DDS `rt/lowcmd`; Isaac returns `rt/lowstate`
and `rt/secondary_imu`. No ROS2 bridge is used. No simulator lockstep ACK
is enabled. The physics timestep is 5 ms. On every asynchronous physics step,
Isaac reads the latest DDS command, applies it, advances and refreshes the scene,
then publishes the new robot state. SONIC inference remains at 50 Hz. Rendering
and recording remain grouped at 50 Hz (`--state-hz` is the legacy name for that
outer-frame setting). These rates describe simulation time; wall-clock throughput
depends on physics, data transfer and rendering cost. Initially physics is frozen while DDS state
continues to be published. An acknowledged GUI Play request is required first;
old policy output or controller button combinations cannot authorize a new
simulator session. Play is relayed after the first fresh reference packet.
Physics then waits for two advancing C++
`g1_debug` samples (published after successful policy inference in CONTROL)
and a fresh enabled DDS body command received after the first feedback sample.
INIT's standing commands and `robot_config` alone cannot start physics.
The simulator passively reads existing ZMQ feedback for this startup check;
motor commands are still DDS. GUI Stop and Reset revoke Play and freeze
physics, without disconnecting the headset. A fresh Play is required to resume.
This gate does not implement a balance controller. `--duration` counts wall-clock seconds,
including the initial command wait.
Changing the policy's feedback endpoint/topic requires matching simulator
`--policy-feedback-endpoint` / `--policy-feedback-topic` options.

The MuJoCo-Warp launcher uses the Part3 workcell by default. The floor is at
`z=0`, the 1.5 kg Part3 body starts above the workcell table, and G1 faces it
from 0.50 m away. The lid is omitted. Start it with
`bash start_sonic_mjwarp_sim.sh --xr --no-record`. The CPU MuJoCo backend uses
the same workcell.

CloudXR uses `/share/pico.env` by default. Override with the environment
variable `ISAAC_TELEOP_CLOUDXR_ENV_CONFIG`. Keep the PICO device profile and
full-body tracking setup in that existing configuration. A running CloudXR
runtime is reused; otherwise the input client launches it. Only Teleop owns
an input OpenXR session. To display the Part3 scene, start Teleop first (it
owns CloudXR), then start the simulator with `--xr`, then the policy. Kit owns
the graphics OpenXR session; input still comes from the independent Teleop
process. No Isaac Teleop input graph or policy subprocess runs in the simulator.

The PhysX launcher raises the apparent scene by 15 cm by default. The
MuJoCo-Warp launcher uses a zero display offset. Both use a copy of the XR
anchor configuration. `--xr-scene-height 0.30` raises the scene by 30 cm from
the original view, while `--xr-scene-height 0` restores the original view.
This changes only the display anchor; physical scene coordinates and the
independent PICO input calibration do not change. Restart the simulator to
load a different value.

```bash
# Display test only: frozen physics, no DDS topics, no live policy commands
bash start_sonic_isaac_sim.sh --xr --view-only
# Actual simulator: replace the previous non-XR simulator, never run both
bash start_sonic_isaac_sim.sh --xr
```

`[SONIC-XR] session_active=true` confirms Kit created its graphics session;
it does not by itself prove the operator can see the scene. Confirm Part3
and its lid visually before enabling control. `headless` can remain enabled
for headset rendering. Do not run a view-only scene and the control simulator
at the same time when testing the headset view.

The simulator logs `WAIT_CONTROL` and publishes state without advancing
physics, including while deploy runs INIT and reports `Init Done`.
Use the existing CloudXR GUI **Play** button to request policy start
(default full-body POSE mode). The manager fills a fresh pose buffer and sends
the first pose packet before requesting policy start. The independent input client's DeviceIO session reads
the same `teleop_command` opaque channel UUID as Isaac Lab's GUI control
pipeline. No controller button combination is required for Isaac Teleop input.
Play remains pending through deploy startup (start is republished at 2 Hz
while the manager is active). GUI Stop sends the existing SONIC stop command
without shutting down Teleop/CloudXR; deploy exits under its existing stop
semantics. GUI Reset now stops the old policy process group, resets the scene,
clears DDS command snapshots and startup feedback, clears Teleop pose history
and calibration, and prepares a fresh policy in the same policy terminal.
Press Play again after Reset completes. CloudXR/OpenXR stays connected.
`start_sonic_policy.sh` owns this foreground policy lifecycle; simulator and
Teleop remain independent. Reset uses acknowledged loopback control endpoints
`:5560` (policy) and `:5561` (simulator), not the motor DDS topics. A failed reset
leaves Teleop OFF and reports the error instead of automatically starting.
Restart all three entry points once to load this reset implementation.
`Init Done` is initialization, not actual policy control. Expect Teleop
`GUI PLAY received` and `OFF -> POSE`, deploy `STREAMED MOTION` and `transitioning to CONTROL`,
then simulator `PHYSICS_RUNNING`. There is no automatic physics pause after
this initial start.

WebXR gateway checks (do not launch Isaac or the policy):

```bash
bash start_pico_sonic_teleop.sh --check
# Only if runtime 49100 is alive and TLS proxy 48322 is missing:
bash start_pico_sonic_teleop.sh --repair-cloudxr-proxy
```

The check exits nonzero if the profile or gateway is missing. Normal startup
checks runtime + TLS before reuse, and again after an SDK-owned runtime launch.
Proxy repair preserves the existing certificate, refuses unhealthy occupied
ports, and runs in the foreground. Keep that repair terminal open. Startup and
`--check` print the current route IP and the version-matched WebXR client under
`https://nvidia.github.io/IsaacCapture/client/` with `serverIP` and `port` filled
in. The 1.4 wheel's old `IsaacTeleop/client/v1.4.145/` link returns 404.
`https://<server-ip>:48322/` is the certificate-approval page, not the WebXR UI.
Accept that certificate on the headset, return to the WebXR client and press
Connect, then Play once tracking is available. A changed DHCP IP needs fresh
certificate approval for that IP. Gateway health alone does not prove headset
tracking. While waiting for the headset, DeviceIO retries every two seconds.

Stop each terminal with Ctrl+C. Stop the policy first. The simulator handles
SIGINT/SIGTERM and closes its DDS channels and scene. The old combined
`start_pico_sonic_isaac.sh` / `runner.py` remain unchanged and are not used here.
Do not run the combined path or another simulator alongside these processes
on the same DDS domain or ZMQ ports. These defaults are for simulation only.
