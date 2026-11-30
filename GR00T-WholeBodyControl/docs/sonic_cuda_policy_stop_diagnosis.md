# CUDA 700: repeated post-physics forward reproduction (2026-09-21)

The initial policy-stop hypothesis below was **not supported by matched controls**.
Policy termination is not required. See the follow-up controls and revised conclusion.

## Live evidence

The two supplied attachments are identical. The run used CUDA_LAUNCH_BLOCKING=1,
--trace-io and --no-xr-status-overlay. It explicitly reported overlay=disabled.
Dataset: datasets/sonic_isaac_20260921T054304_473329Z.hdf5.
The first traced inference read a streamed SMPL reference in encoder mode 2.
Two frames were committed (simulation time 0.04 s), then XR invalid/stale caused
pause. The first CUDA errors followed the pause, during Fabric/RTX rendering.
The final teleop.advance DLPack exception is not sufficient to locate the source.
Removing the custom overlay did not prevent the failure.

## Isolated tests

Extended tests/probe_sonic_cuda_replay.py with an opt-in --cycle-unarmed-policy
and --skip-policy-rewarm. These tests use only DDS loopback, never arm SONIC,
ignore PICO Play/Reset events, and only replay saved torques into simulation.
The source HDF5 is opened read-only. CUDA fences follow each test operation.

- Earlier replay without a policy process: physics/XR/render passed.
- 05:45:29 UTC, kit_20260921_054529.log: 5 resets and 8 physics steps passed;
  policy stop and restart passed their fences; second render after restart
  failed with CUDA 700. XR advance immediately before it passed its fence.
- 05:46:42 UTC, kit_20260921_054642.log: same test, but **no restart**;
  policy stop completed in 0.1139 s and its fence passed; first render passed;
  second render after stop failed with CUDA 700. No SONIC inference was needed.

Kit logs are in the container under
/opt/venv/lib/python3.12/site-packages/isaacsim/kit/logs/Kit/IsaacLab/3.0/.

## Follow-up controls

All times below are UTC, with the same dataset, 5 resets, 8 physics steps,
XR enabled, custom overlay disabled, and per-phase CUDA synchronization unless noted.
Only the standalone diagnostic probe was changed; no production lifecycle fix was applied.

| Kit log timestamp | Change | Result |
| --- | --- | --- |
| 055110 | Keep warmed, unarmed policy alive; delay rendering 250 ms | CUDA 700 at second post-physics render despite policy remaining alive |
| 055210 | No policy process and no DDS networking; add the previously missing post-physics render loop | CUDA 700 at first post-physics render |
| 055231 | No XR and no policy | Passed, but headless render calls took effectively zero time; not a matched RTX-rendering control |
| 055313 | Attempted resume-guard instrumentation | Inconclusive: diagnostic setup failed before replay; no CUDA conclusion |
| 055354 | No policy; separate `sim.forward()` from subsequent rendering | CUDA synchronization failed immediately after first post-physics `forward()`, before actual render |
| 055424 | No policy; skip repeated forward calls only after physics has stopped | All 12 XR advances and real renders passed, exit 0 |
| 055513 | Warm and stop unarmed policy normally; skip only post-physics repeated forward | Policy stop took 0.1137 s; all 12 XR advances/renders passed, exit 0 |

The installed `PhysxManager.wait_for_playing()` already returns if the timeline
is playing. Inspection does NOT support the hypothesis that it detaches/reattaches
Fabric every physics step. The failed 055313 diagnostic was removed.

The probe's `--post-forward skip` temporarily overrides the forward-decision
method only inside its own simulator process, after the normal physics/render
sequence. It is an isolation experiment, not a generally safe rendering fix:
real scene resets/pose writes require transform refreshes.

## Revised interpretation and limits

The earlier tests confounded policy termination with switching from physics +
render to repeated render-only calls. The matched no-policy test now reproduces
the fault too. A CUDA fence isolates the failure to the repeated post-physics
`SimulationContext.forward()` path (PhysX articulation kinematics/Fabric update).
Skipping that path while continuing XR and actual rendering passed a bounded test.
It also passed with normal policy termination included, further separating the
render/forward condition from child-process termination.
This does not yet distinguish the kinematic update from Fabric internals, nor
prove premature GPU-resource destruction or a driver-level root cause.
These diagnostic results alone did not establish a complete production fix.
Do not remove stale-input protection or declare a successful short replay to
be proof of stable end-to-end teleoperation.

CloudXR runtime and TLS proxy were preserved; diagnostic apps/children exited.

## Scoped mitigation implemented after authorization

`sonic_isaac/rendering.py::render_frozen_scene` scopes an instance-only override
of `_should_forward_before_visualizer_update` to a single idle render call,
restoring the exact prior instance/class lookup even if rendering raises.
Kit app/XR/UI updates still run. Unsupported SDK hooks raise an explicit error.
Runner uses this only for warmup/waiting/paused frames. Active post-physics
rendering remains normal, and `env.reset()` retains its pose writes and forward.
The installed SDK and the old `start_pico_demo.sh` workflow are unchanged.
No input validation, policy start gating, watchdog, or recording is bypassed.

- `kit_20260921_060017.log`: production helper, XR + custom overlay,
  5 initial resets, 8 replay/hold physics steps, 12 mid-run idle renders then
  physics resume, normal unarmed policy termination (0.1144 s), 12 post-stop
  renders, an actual scene reset, then 12 post-reset renders: PASS, exit 0.
- `kit_20260921_060111.log`: helper with XR + overlay, 40 physics steps,
  pause/resume/reset sequence, no policy process, no per-phase CUDA fences and
  CUDA_LAUNCH_BLOCKING unset: PASS, exit 0 (final CUDA synchronization retained).
- Unit suite: 79 passed, 3 subtests passed. Includes frozen render restoration
  on normal return/exception, preservation of instance overrides and unrelated
  simulator instances, continued frame pumping with no physics step, and
  unsupported-hook failure. Python compilation and diff whitespace checks passed.

This is a bounded simulation regression, not validation of live PICO-driven
SONIC motion quality or long-duration collection. Live Play/Stop/Reset remains
to be checked with the operator; earlier balance/control-quality issues are
separate from the reproduced paused-render CUDA failure.

## Live stale-input diagnosis and exact-frame change

The 06:02 live run reached SMPL encoder mode 2, received a matched SON1 command,
applied it exactly to all four physics substeps, and changed measured joint
positions. It then paused after two recorded frames without a CUDA error.
The returned IsaacTeleop frame ages were 44.3 ms then 226.2 ms; source age at
physics application was 75.0 ms then 245.0 ms against a 250 ms watchdog.
Policy wait was 10--16 ms, four physics substeps 71--73 ms, and rendering
17--19 ms. An isolated write benchmark of the same recording schema measured
55.6 ms for first-frame dataset creation and 12.9 ms for the second append.
Immediately after the pause, live 24/24 tracking continued at roughly 20--40 ms
age. This identifies the old result returned by IsaacTeleop's default pipelined
mode, amplified by the slower first recorded loop, rather than PICO loss.

The custom SONIC runner now explicitly selects `RetargetingExecutionConfig`
mode `sync`, the SDK-supported exact-current-frame path. This change is scoped
to `start_pico_sonic_isaac.sh`; the official SDK default and old demo launcher
are unchanged. The 250 ms validity gate remains unchanged.

Live idle verification after the change (`kit_20260921_061509.log`, trace
`sonic_isaac_20260921T061524_297584Z.io`) started the real OpenXR/DeviceIO
session and warmed SONIC to `Init Done`. Across 39 sampled XR results, returned
frame age was 4.26--7.69 ms (median 4.88 ms), versus the prior 226.2 ms stale
return. Tracking stayed 24/24 and usable through `waiting_start`; no policy was
armed and the validation app exited normally. A headset Play test is still
required for sustained active control and recording behavior.
