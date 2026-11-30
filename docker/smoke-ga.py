"""Exercise GPU, Kit, Lab and Teleop imports without controlling a robot."""
import importlib
import inspect
import traceback

import torch

assert torch.cuda.is_available(), "CUDA is unavailable"
x = torch.arange(16, device="cuda:0", dtype=torch.float32)
assert (x * x).sum().item() == 1240
torch.cuda.synchronize()
print("GA_CHECK CUDA:", torch.__version__, torch.cuda.get_device_name(0), flush=True)

from isaaclab.app import AppLauncher

app = AppLauncher(headless=True, enable_cameras=False).app
exit_code = 1
try:
    from isaaclab.sim import SimulationCfg, SimulationContext
    from isaacteleop.cloudxr import CloudXRLauncher
    from isaacteleop.schema import BodyJoint
    from isaacteleop.retargeting_engine.deviceio_source_nodes import FullBodySource
    from isaaclab_teleop import create_isaac_teleop_device, poll_control_events

    print("GA_CHECK Teleop API:", inspect.signature(create_isaac_teleop_device), flush=True)
    assert int(BodyJoint.NUM_JOINTS) == 24
    source = FullBodySource(name="ga_body_input_check")
    print("GA_CHECK FullBodySource: 24-joint tracker constructed", flush=True)
    sim = SimulationContext(SimulationCfg(device="cuda:0", dt=1.0 / 60.0))
    sim.reset()
    for _ in range(5):
        sim.step()
    print("GA_CHECK Kit + Lab PhysX: 5 steps passed", flush=True)
    print("GA_CHECK CloudXR + FullBodySource + Lab Teleop imports: passed", flush=True)

    # Report the project's task configuration separately from core installation.
    # Importing a config does not start recording, inference, or a DDS participant.
    try:
        module = importlib.import_module("gear_sonic.sonic_xr_pipeline.official_task.demo_g1_env_cfg")
        cfg = module.DemoG1EnvCfg()
        print("GA_CHECK Part3 config:", cfg.scene.object2.spawn.usd_path, flush=True)
    except Exception as exc:
        print("GA_PROJECT_COMPAT:", type(exc).__name__, str(exc), flush=True)
        traceback.print_exc()
    exit_code = 0
finally:
    app.close(exit_code=exit_code)
