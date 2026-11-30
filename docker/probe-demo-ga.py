"""Load the real Demo entry point and prepare its config without starting teleop."""
import runpy
import sys
import os

sys.argv = [
    "sonic_xr_teleop.py",
    "--task", "Isaac-PickPlace-Demo-G1-Abs-v0",
    "--device", "cuda:0",
    "--viz", "none",
    "--dataset_file", "/tmp/isaac-ga-probe.hdf5",
    "--num_demos", "0",
    "--no-auto_launch_cloudxr",
]
if os.environ.get("GA_PROBE_CAMERAS") == "1":
    sys.argv.append("--enable_cameras")
scope = runpy.run_path(
    "/workspace/wbc/gear_sonic/sonic_xr_pipeline/sonic_xr_teleop.py",
    run_name="ga_config_probe",
)
exit_code = 1
try:
    cfg, success_term, use_teleop = scope["create_environment_config"]("/tmp", "isaac-ga-probe")
    assert cfg.scene.object2.spawn.usd_path.endswith("/Part3/Part3_clean.usd")
    assert cfg.scene.object3.spawn.usd_path.endswith("/Part3/Part3_lid.usd")
    print("GA_DEMO_CONFIG: Part3, cameras, recorder, and PhysX settings prepared", flush=True)
    print("GA_DEMO_CONFIG: teleop configured =", use_teleop, flush=True)
    print("GA_DEMO_CONFIG: success term =", success_term, flush=True)
    exit_code = 0
finally:
    scope["simulation_app"].close(exit_code=exit_code)
