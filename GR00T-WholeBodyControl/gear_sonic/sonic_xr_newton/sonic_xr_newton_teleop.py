# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause
"""
Script to record demonstrations with Isaac Lab environments using human teleoperation.

This script allows users to record demonstrations operated by human teleoperation for a specified task.
The recorded demonstrations are stored as episodes in a hdf5 file. Users can specify the task, teleoperation
device, dataset directory, and environment stepping rate through command-line arguments.

This script supports two teleoperation stacks:
1. Native Isaac Lab teleop stack (via teleop_devices in env_cfg)
2. IsaacTeleop-based stack (via isaac_teleop in env_cfg)

The script automatically detects which stack to use based on the environment config.

required arguments:
    --task                    Name of the task.

optional arguments:
    -h, --help                Show this help message and exit
    --teleop_device           Legacy teleop device name. When omitted, IsaacTeleop is used if
                              configured, otherwise keyboard. When set, forces the legacy path.
    --dataset_file            File path to export recorded demos. (default: "./datasets/dataset.hdf5")
    --step_hz                 Environment stepping rate in Hz. (default: 30)
    --num_demos               Number of demonstrations to record. (default: 0)
    --num_success_steps       Number of continuous steps with task success for concluding a demo as successful.
                              (default: 10)
"""

"""Launch Isaac Sim Simulator first."""

# Standard library imports
import argparse
import contextlib

# Isaac Lab AppLauncher
from isaaclab.app import AppLauncher
from isaaclab.utils.string import list_intersection, string_to_callable

# add argparse arguments
parser = argparse.ArgumentParser(description="Record demonstrations for Isaac Lab environments.")
parser.add_argument("--task", type=str, required=True, help="Name of the task.")
parser.add_argument(
    "--teleop_device",
    type=str,
    default=None,
    help=(
        "Legacy teleop device name. When omitted, the IsaacTeleop pipeline is used if configured in the env,"
        " otherwise keyboard is used as fallback. When explicitly provided, the script uses the legacy"
        " teleop_devices path and looks up this name in env_cfg.teleop_devices.devices."
    ),
)
parser.add_argument(
    "--dataset_file", type=str, default="./datasets/dataset.hdf5", help="File path to export recorded demos."
)
parser.add_argument("--step_hz", type=int, default=30, help="Environment stepping rate in Hz.")
parser.add_argument(
    "--num_demos", type=int, default=0, help="Number of demonstrations to record. Set to 0 for infinite."
)
parser.add_argument(
    "--num_success_steps",
    type=int,
    default=10,
    help="Number of continuous steps with task success for concluding a demo as successful. Default is 10.",
)
parser.add_argument(
    "--cloudxr_env",
    type=str,
    default="cloudxrjs",
    help=(
        "Path to a CloudXR .env file, or a shorthand: 'cloudxrjs' (Quest/Pico, default) or 'avp' (Apple Vision Pro)."
        " Set to 'none' to disable CloudXR auto-launch entirely."
    ),
)
parser.add_argument(
    "--auto_launch_cloudxr",
    action=argparse.BooleanOptionalAction,
    default=True,
    help="Auto-launch the CloudXR runtime when --cloudxr_env is set. Use --no-auto_launch_cloudxr to disable.",
)
parser.add_argument(
    "--mcap_record_path",
    type=str,
    default=None,
    help=(
        "Debug-only: write the live IsaacTeleop session to this MCAP file (one continuous file for the whole run)."
        " Intended for pairing with teleop_replay_agent.py in CI -- NOT a data-generation format. MCAPs produced"
        " here lack per-episode segmentation, world-frame anchor state, env reset state, and have no public Python"
        " decoder. For data-gen workflows use the HDF5 dataset path (default). Ignored when the IsaacTeleop stack"
        " is not in use."
    ),
)

parser.add_argument("--external_callback", default=None, help="Fully qualified path to an externally defined callback.")
# append AppLauncher cli args
AppLauncher.add_app_launcher_args(parser)
# parse the arguments
args_cli, remaining_args = parser.parse_known_args()

# Validate required arguments
if args_cli.task is None:
    parser.error("--task is required")

app_launcher_args = vars(args_cli)

# launch the simulator
app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

from gear_sonic.isaac_utils.asset_behaviors import enable_asset_behavior_extensions
enable_asset_behavior_extensions()



from gear_sonic.sonic_xr_newton.newton14_cubric_compat_patch import (
    install as install_newton14_cubric_compat,
)

install_newton14_cubric_compat()

from gear_sonic.sonic_xr_newton.newton14_independent_xr_anchor_patch import (
    install as install_newton14_independent_anchor,
)

install_newton14_independent_anchor()

from gear_sonic.sonic_xr_newton.newton14_xr_anchor_patch import (
    install as install_newton14_xr_anchor,
)

install_newton14_xr_anchor()

# Call an external callback if requested.
remaining_args_env_registration = None
if args_cli.external_callback:
    external_callback_function = string_to_callable(args_cli.external_callback, separator=".")
    remaining_args_env_registration = external_callback_function()

# Remaining arguments are forwarded to the SONIC runner.

"""Rest everything follows."""


# Third-party imports
import logging
import os
import time
from collections.abc import Callable

import gymnasium as gym
import torch

import omni.ui as ui

from isaaclab.devices import Se3Keyboard, Se3KeyboardCfg, Se3SpaceMouse, Se3SpaceMouseCfg
from isaaclab.devices.openxr import remove_camera_configs
from isaaclab.devices.teleop_device_factory import create_teleop_device
from isaaclab.envs import DirectRLEnvCfg, ManagerBasedRLEnvCfg
from isaaclab.envs.mdp.recorders.recorders_cfg import ActionStateRecorderManagerCfg

import gear_sonic.sonic_xr_newton.official_task_newton

from gear_sonic.sonic_xr_pipeline.robot_dataset_capture import (
    RobotDatasetRecorderManagerCfg,
    install_robot_dataset_camera,
)
from isaaclab.envs.ui import EmptyWindow
from isaaclab.managers import DatasetExportMode

import isaaclab_mimic.envs  # noqa: F401
from isaaclab_mimic.ui.instruction_display import InstructionDisplay, show_subtask_instructions

import isaaclab_tasks  # noqa: F401
from isaaclab_tasks.utils.parse_cfg import parse_env_cfg

logger = logging.getLogger(__name__)

_CLOUDXR_ENV_SHORTHANDS: dict[str, str] = {}


def _resolve_cloudxr_env(value: str | None) -> str | None:
    """Resolve ``--cloudxr_env`` shorthands to absolute ``.env`` file paths.

    Accepts ``"cloudxrjs"`` (Quest/Pico), ``"avp"`` (Apple Vision Pro),
    ``"none"`` / ``None`` (disable), or an arbitrary file path.
    """
    if value is None or value.strip() == "" or value.lower() == "none":
        return None
    if not _CLOUDXR_ENV_SHORTHANDS:
        from isaaclab_teleop import CLOUDXR_AVP_ENV, CLOUDXR_JS_ENV

        _CLOUDXR_ENV_SHORTHANDS["cloudxrjs"] = CLOUDXR_JS_ENV
        _CLOUDXR_ENV_SHORTHANDS["avp"] = CLOUDXR_AVP_ENV
    return _CLOUDXR_ENV_SHORTHANDS.get(value.lower(), value)


class RateLimiter:
    """Convenience class for enforcing rates in loops."""

    def __init__(self, hz: int):
        """Initialize a RateLimiter with specified frequency.

        Args:
            hz: Frequency to enforce in Hertz.
        """
        self.hz = hz
        self.last_time = time.time()
        self.sleep_duration = 1.0 / hz
        self.render_period = min(0.033, self.sleep_duration)

    def sleep(self, env: gym.Env):
        """Attempt to sleep at the specified rate in hz.

        Args:
            env: Environment to render during sleep periods.
        """
        next_wakeup_time = self.last_time + self.sleep_duration
        while time.time() < next_wakeup_time:
            time.sleep(self.render_period)
            env.sim.render()

        self.last_time = self.last_time + self.sleep_duration

        # detect time jumping forwards (e.g. loop is too slow)
        if self.last_time < time.time():
            while self.last_time < time.time():
                self.last_time += self.sleep_duration


def setup_output_directories() -> tuple[str, str]:
    """Set up output directories for saving demonstrations.

    Creates the output directory if it doesn't exist and extracts the file name
    from the dataset file path.

    Returns:
        tuple[str, str]: A tuple containing:
            - output_dir: The directory path where the dataset will be saved
            - output_file_name: The filename (without extension) for the dataset
    """
    # get directory path and file name (without extension) from cli arguments
    output_dir = os.path.dirname(args_cli.dataset_file)
    output_file_name = os.path.splitext(os.path.basename(args_cli.dataset_file))[0]

    # create directory if it does not exist
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        print(f"Created output directory: {output_dir}")

    return output_dir, output_file_name


def create_environment_config(
    output_dir: str, output_file_name: str
) -> tuple[ManagerBasedRLEnvCfg | DirectRLEnvCfg, object | None, bool]:
    """Create and configure the environment configuration.

    Parses the environment configuration and makes necessary adjustments for demo recording.
    Extracts the success termination function and configures the recorder manager.

    Args:
        output_dir: Directory where recorded demonstrations will be saved
        output_file_name: Name of the file to store the demonstrations

    Returns:
        tuple[isaaclab_tasks.utils.parse_cfg.EnvCfg, Optional[object], bool]: A tuple containing:
            - env_cfg: The configured environment configuration
            - success_term: The success termination object or None if not available
            - use_isaac_teleop: Whether IsaacTeleop stack should be used

    Raises:
        Exception: If parsing the environment configuration fails
    """
    # parse configuration
    try:
        env_cfg = parse_env_cfg(args_cli.task, device=args_cli.device, num_envs=1)
        env_cfg.env_name = args_cli.task.split(":")[-1]
    except Exception as e:
        logger.error(f"Failed to parse environment configuration: {e}")
        exit(1)

    # When --teleop_device is explicitly provided, use the legacy teleop_devices path
    # even if isaac_teleop is configured. Otherwise prefer isaac_teleop when available.
    teleop_device_explicitly_set = args_cli.teleop_device is not None
    use_isaac_teleop = (
        not teleop_device_explicitly_set and hasattr(env_cfg, "isaac_teleop") and env_cfg.isaac_teleop is not None
    )

    # extract success checking function to invoke in the main loop
    success_term = None
    if hasattr(env_cfg.terminations, "success"):
        success_term = env_cfg.terminations.success
        env_cfg.terminations.success = None
    else:
        logger.warning(
            "No success termination term was found in the environment."
            " Will not be able to mark recorded demos as successful."
        )

    if use_isaac_teleop or args_cli.xr:
        # If cameras are not enabled and XR is enabled, remove camera configs
        if not args_cli.enable_cameras:
            env_cfg = remove_camera_configs(env_cfg)
        from gear_sonic.isaac_utils.rendering import configure_rtx_antialiasing
        configure_rtx_antialiasing(env_cfg)

    # modify configuration such that the environment runs indefinitely until
    # the goal is reached or other termination conditions are met
    env_cfg.terminations.time_out = None
    env_cfg.observations.policy.concatenate_terms = False

    install_robot_dataset_camera(env_cfg)
    env_cfg.recorders: RobotDatasetRecorderManagerCfg = RobotDatasetRecorderManagerCfg()
    env_cfg.recorders.dataset_export_dir_path = output_dir
    env_cfg.recorders.dataset_filename = output_file_name
    env_cfg.recorders.dataset_export_mode = DatasetExportMode.EXPORT_ALL

    return env_cfg, success_term, use_isaac_teleop


def create_environment(env_cfg: ManagerBasedRLEnvCfg | DirectRLEnvCfg) -> gym.Env:
    """Create the environment from the configuration.

    Args:
        env_cfg: The environment configuration object that defines the environment properties.
            This should be an instance of EnvCfg created by parse_env_cfg().

    Returns:
        gym.Env: A Gymnasium environment instance for the specified task.

    Raises:
        Exception: If environment creation fails for any reason.
    """
    try:
        env = gym.make(args_cli.task, cfg=env_cfg).unwrapped
        return env
    except Exception as e:
        logger.error(f"Failed to create environment: {e}")
        exit(1)


def _create_builtin_device(device_name: str) -> object | None:
    """Create a built-in teleop device by name, or return None if unrecognized."""
    name = device_name.lower()
    if name == "keyboard":
        return Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.2, rot_sensitivity=0.5))
    elif name == "spacemouse":
        return Se3SpaceMouse(Se3SpaceMouseCfg(pos_sensitivity=0.2, rot_sensitivity=0.5))
    return None


def setup_teleop_device(callbacks: dict[str, Callable], use_isaac_teleop: bool = False) -> object:
    """Set up the teleoperation device based on configuration.

    Attempts to create a teleoperation device based on the environment configuration.
    Falls back to default devices if the specified device is not found in the configuration.

    Args:
        callbacks: Dictionary mapping callback keys to functions that will be
                   attached to the teleop device
        use_isaac_teleop: Whether to use IsaacTeleop stack instead of native stack

    Returns:
        object: The configured teleoperation device interface

    Raises:
        Exception: If teleop device creation fails
    """
    teleop_device_explicitly_set = args_cli.teleop_device is not None
    teleop_interface = None
    try:
        if use_isaac_teleop:
            from isaaclab_teleop import create_isaac_teleop_device

            teleop_interface = create_isaac_teleop_device(
                env_cfg.isaac_teleop,
                sim_device=args_cli.device,
                callbacks=callbacks,
                cloudxr_env_file=_resolve_cloudxr_env(args_cli.cloudxr_env),
                auto_launch_cloudxr=args_cli.auto_launch_cloudxr,
                mcap_record_path=args_cli.mcap_record_path,
            )
            if args_cli.mcap_record_path is not None:
                logger.info("Recording live IsaacTeleop session to MCAP (debug-only): %s", args_cli.mcap_record_path)

        elif teleop_device_explicitly_set:
            device_name = args_cli.teleop_device
            if hasattr(env_cfg, "teleop_devices") and device_name in env_cfg.teleop_devices.devices:
                teleop_interface = create_teleop_device(device_name, env_cfg.teleop_devices.devices, callbacks)
            else:
                teleop_interface = _create_builtin_device(device_name)
                if teleop_interface is None:
                    logger.error(
                        f"--teleop_device={device_name} was passed but no matching entry exists in"
                        " env_cfg.teleop_devices and it is not a built-in device name. Either remove"
                        " --teleop_device to use the IsaacTeleop pipeline, or add a"
                        f" '{device_name}' entry under teleop_devices in the environment config."
                        " Built-in devices: keyboard, spacemouse."
                    )
                    exit(1)
                for key, callback in callbacks.items():
                    teleop_interface.add_callback(key, callback)
        else:
            # No --teleop_device and no isaac_teleop: fall back to keyboard
            teleop_interface = Se3Keyboard(Se3KeyboardCfg(pos_sensitivity=0.2, rot_sensitivity=0.5))
            for key, callback in callbacks.items():
                teleop_interface.add_callback(key, callback)
    except Exception as e:
        logger.error(f"Failed to create teleop device: {e}")
        exit(1)

    if teleop_interface is None:
        logger.error("Failed to create teleop interface")
        exit(1)

    return teleop_interface


def setup_ui(label_text: str, env: gym.Env) -> InstructionDisplay:
    """Set up the user interface elements.

    Creates instruction display and UI window with labels for showing information
    to the user during demonstration recording.

    Args:
        label_text: Text to display showing current recording status
        env: The environment instance for which UI is being created

    Returns:
        InstructionDisplay: The configured instruction display object
    """
    instruction_display = InstructionDisplay(args_cli.xr)
    if not args_cli.xr:
        window = EmptyWindow(env, "Instruction")
        with window.ui_window_elements["main_vstack"]:
            demo_label = ui.Label(label_text)
            subtask_label = ui.Label("")
            instruction_display.set_labels(subtask_label, demo_label)

    return instruction_display


def process_success_condition(env: gym.Env, success_term: object | None, success_step_count: int) -> tuple[int, bool]:
    """Process the success condition for the current step.

    Checks if the environment has met the success condition for the required
    number of consecutive steps. Marks the episode as successful if criteria are met.

    Args:
        env: The environment instance to check
        success_term: The success termination object or None if not available
        success_step_count: Current count of consecutive successful steps

    Returns:
        tuple[int, bool]: A tuple containing:
            - updated success_step_count: The updated count of consecutive successful steps
            - success_reset_needed: Boolean indicating if reset is needed due to success
    """
    if success_term is None:
        return success_step_count, False

    if bool(success_term.func(env, **success_term.params)[0]):
        success_step_count += 1
        if success_step_count >= args_cli.num_success_steps:
            env.recorder_manager.record_pre_reset([0], force_export_or_skip=False)
            env.recorder_manager.set_success_to_episodes(
                [0], torch.tensor([[True]], dtype=torch.bool, device=env.device)
            )
            env.recorder_manager.export_episodes([0])
            print("Success condition met! Recording completed.")
            return success_step_count, True
    else:
        success_step_count = 0

    return success_step_count, False


def handle_reset(
    env: gym.Env,
    success_step_count: int,
    instruction_display: InstructionDisplay,
    label_text: str,
    teleop_interface: object | None = None,
) -> int:
    """Handle resetting the environment.

    Resets the environment, recorder manager, teleop device, and related
    state variables.  Updates the instruction display with current status.

    Args:
        env: The environment instance to reset.
        success_step_count: Current count of consecutive successful steps.
        instruction_display: The display object to update.
        label_text: Text to display showing current recording status.
        teleop_interface: Optional teleop device to reset (resets XR anchor
            and retargeter cross-step state).

    Returns:
        Reset success step count (0).
    """
    print("Resetting environment...")
    env.sim.reset()

    # env.reset() 내부의 record_pre_reset이 에피소드를 export한 뒤
    # RecorderManager 버퍼를 초기화한다.
    env.reset()

    manager = env.recorder_manager
    handler = getattr(manager, "_dataset_file_handler", None)
    if handler is not None:
        handler.flush()

    successful = manager.exported_successful_episode_count
    failed = manager.exported_failed_episode_count
    total = successful + failed

    from pathlib import Path as _Path
    dataset_path = _Path(args_cli.dataset_file).resolve()
    size = dataset_path.stat().st_size if dataset_path.exists() else 0

    print(
        f"[DATASET] reset export complete: episodes={total} "
        f"successful={successful} other={failed} "
        f"bytes={size}",
        flush=True,
    )
    if teleop_interface is not None and hasattr(teleop_interface, "reset"):
        teleop_interface.reset()
    success_step_count = 0
    instruction_display.show_demo(label_text)
    return success_step_count


def run_simulation_loop(
    env: gym.Env,
    teleop_interface: object | None,
    success_term: object | None,
    rate_limiter: RateLimiter | None,
    use_isaac_teleop: bool = False,
) -> int:
    """Run the main simulation loop for collecting demonstrations.

    Sets up callback functions for teleop device, initializes the UI,
    and runs the main loop that processes user inputs and environment steps.
    Records demonstrations when success conditions are met.

    Args:
        env: The environment instance
        teleop_interface: Optional teleop interface (will be created if None)
        success_term: The success termination object or None if not available
        rate_limiter: Optional rate limiter to control simulation speed
        use_isaac_teleop: Whether to use IsaacTeleop stack

    Returns:
        int: Number of successful demonstrations recorded
    """
    current_recorded_demo_count = 0
    success_step_count = 0
    should_reset_recording_instance = False
    # For IsaacTeleop or XR, default to inactive until START is triggered
    running_recording_instance = not (args_cli.xr or use_isaac_teleop)

    # Callback closures for the teleop device
    def reset_recording_instance():
        nonlocal should_reset_recording_instance
        should_reset_recording_instance = True
        print("Recording instance reset requested")

    def start_recording_instance():
        nonlocal running_recording_instance
        running_recording_instance = True
        print("Recording started")

    def stop_recording_instance():
        nonlocal running_recording_instance
        running_recording_instance = False
        print("Recording paused")

    # Set up teleoperation callbacks.  For IsaacTeleop the primary control
    # path is poll_control_events(); these callbacks are bridged automatically
    # and also serve native (keyboard / spacemouse) devices.
    teleoperation_callbacks = {
        "R": reset_recording_instance,
        "START": start_recording_instance,
        "STOP": stop_recording_instance,
        "RESET": reset_recording_instance,
    }

    teleop_interface = setup_teleop_device(teleoperation_callbacks, use_isaac_teleop)

    label_text = f"Recorded {current_recorded_demo_count} successful demonstrations."
    instruction_display = setup_ui(label_text, env)

    def inner_loop():
        """Inner loop function with access to nonlocal variables."""
        nonlocal current_recorded_demo_count, success_step_count, should_reset_recording_instance
        nonlocal running_recording_instance, label_text

        # Reset before starting
        env.sim.reset()
        env.reset()
        teleop_interface.reset()

        subtasks = {}
        stack_name = "IsaacTeleop" if use_isaac_teleop else "native"
        print(f"{stack_name} recording started.")

        if use_isaac_teleop:
            from isaaclab_teleop import poll_control_events

        with contextlib.suppress(KeyboardInterrupt), torch.inference_mode():
            while simulation_app.is_running():
                # Get teleop command (may be None while waiting for session start)
                action = teleop_interface.advance()

                if use_isaac_teleop:
                    ctrl = poll_control_events(teleop_interface)
                    if ctrl.is_active is not None:
                        running_recording_instance = ctrl.is_active
                    if ctrl.should_reset:
                        should_reset_recording_instance = True

                if action is None:
                    env.sim.render()
                    continue
                # Expand to batch dimension
                actions = action.repeat(env.num_envs, 1)

                # Perform action on environment
                if running_recording_instance:
                    # Compute actions based on environment
                    obv = env.step(actions)
                    if subtasks is not None and "obv" in locals():
                        if subtasks == {}:
                            subtasks = obv[0].get("subtask_terms")
                        elif subtasks:
                            show_subtask_instructions(instruction_display, subtasks, obv, env.cfg)
                else:
                    env.sim.render()

                # Check for success condition
                success_step_count_new, success_reset_needed = process_success_condition(
                    env, success_term, success_step_count
                )
                success_step_count = success_step_count_new
                if success_reset_needed:
                    should_reset_recording_instance = True

                # Update demo count if it has changed
                if env.recorder_manager.exported_successful_episode_count > current_recorded_demo_count:
                    current_recorded_demo_count = env.recorder_manager.exported_successful_episode_count
                    label_text = f"Recorded {current_recorded_demo_count} successful demonstrations."
                    print(label_text)

                # Check if we've reached the desired number of demos
                if (
                    args_cli.num_demos > 0
                    and env.recorder_manager.exported_successful_episode_count >= args_cli.num_demos
                ):
                    label_text = f"All {current_recorded_demo_count} demonstrations recorded.\nExiting the app."
                    instruction_display.show_demo(label_text)
                    print(label_text)
                    target_time = time.time() + 0.8
                    while time.time() < target_time:
                        if rate_limiter:
                            rate_limiter.sleep(env)
                        else:
                            env.sim.render()
                    break

                # Handle reset if requested
                if should_reset_recording_instance:
                    success_step_count = handle_reset(
                        env, success_step_count, instruction_display, label_text, teleop_interface
                    )
                    should_reset_recording_instance = False

                # Check if simulation is stopped
                if env.sim.is_stopped():
                    break

                # Rate limiting
                if rate_limiter:
                    rate_limiter.sleep(env)

    # Run the loop with or without context manager based on stack
    if use_isaac_teleop:
        with teleop_interface:
            inner_loop()
    else:
        inner_loop()

    return current_recorded_demo_count


def main() -> None:
    """Collect demonstrations from the environment using teleop interfaces.

    Main function that orchestrates the entire process:
    1. Sets up rate limiting based on configuration
    2. Creates output directories for saving demonstrations
    3. Configures the environment
    4. Runs the simulation loop to collect demonstrations
    5. Cleans up resources when done

    Raises:
        Exception: Propagates exceptions from any of the called functions
    """
    # Set up output directories
    output_dir, output_file_name = setup_output_directories()

    # Create and configure environment
    global env_cfg  # Make env_cfg available to setup_teleop_device
    env_cfg, success_term, use_isaac_teleop = create_environment_config(output_dir, output_file_name)

    # if handtracking or IsaacTeleop is selected, rate limiting is achieved via OpenXR
    if args_cli.xr or use_isaac_teleop:
        rate_limiter = None
        from isaaclab.ui.xr_widgets import TeleopVisualizationManager, XRVisualization

        # Assign the teleop visualization manager to the visualization system
        XRVisualization.assign_manager(TeleopVisualizationManager)
    else:
        rate_limiter = RateLimiter(args_cli.step_hz)

    # Create environment
    env = create_environment(env_cfg)

    # Newton 최종 모델의 body, shape, contact pair를 확인한다.
    try:
        from collections import Counter
        from isaaclab_newton.assets.articulation.articulation_data import (
            SimulationManager,
        )

        model = SimulationManager.get_model()

        def host(array):
            if array is None:
                return None
            try:
                return array.numpy()
            except Exception:
                return None

        masses = host(model.body_mass)
        inv_masses = host(model.body_inv_mass)
        body_flags = host(model.body_flags)
        shape_body = host(model.shape_body)
        shape_flags = host(model.shape_flags)
        shape_groups = host(model.shape_collision_group)
        shape_types = host(model.shape_type)
        contact_pairs = host(model.shape_contact_pairs)

        state = SimulationManager.get_state_0()
        body_q = host(state.body_q)
        shape_xform = host(model.shape_transform)
        shape_scale = host(model.shape_scale)

        for body_id in (46, 47):
            print(
                "[NEWTON-COLLIDER-POSE] "
                f"body={body_id} pose={body_q[body_id].tolist()}",
                flush=True,
            )

        for shape_id in (
            64, 65, 66, 67, 68,
            90, 91, 92, 93, 94,
            95, 96, 97, 98, 99, 100,
        ):
            print(
                "[NEWTON-COLLIDER-POSE] "
                f"shape={shape_id} "
                f"body={int(shape_body[shape_id])} "
                f"local={shape_xform[shape_id].tolist()} "
                f"scale={shape_scale[shape_id].tolist()}",
                flush=True,
            )

        print(
            "[NEWTON-COLLISION-DETAIL] "
            f"bodies={model.body_count} "
            f"shapes={model.shape_count} "
            f"shape_contact_pair_count="
            f"{model.shape_contact_pair_count}",
            flush=True,
        )

        print("[NEWTON-COLLISION-DETAIL] bodies:", flush=True)
        for body_id in range(model.body_count):
            shapes = model.body_shapes.get(body_id, [])
            mass = None if masses is None else float(masses[body_id])
            inv_mass = (
                None
                if inv_masses is None
                else float(inv_masses[body_id])
            )
            flags = (
                None
                if body_flags is None
                else int(body_flags[body_id])
            )
            label = (
                model.body_label[body_id]
                if body_id < len(model.body_label)
                else ""
            )

            print(
                f"  body={body_id} "
                f"label={label!r} "
                f"mass={mass} inv_mass={inv_mass} "
                f"flags={flags} shapes={list(shapes)}",
                flush=True,
            )

        print(
            "[NEWTON-COLLISION-DETAIL] "
            "world/static shapes:",
            flush=True,
        )
        for shape_id in range(model.shape_count):
            body_id = (
                None
                if shape_body is None
                else int(shape_body[shape_id])
            )

            is_static = (
                body_id == -1
                or (
                    body_id is not None
                    and body_id >= 0
                    and masses is not None
                    and float(masses[body_id]) == 0.0
                )
            )

            if not (is_static or body_id in (46, 47)):
                continue

            label = (
                model.shape_label[shape_id]
                if shape_id < len(model.shape_label)
                else ""
            )
            flags = (
                None
                if shape_flags is None
                else int(shape_flags[shape_id])
            )
            group = (
                None
                if shape_groups is None
                else int(shape_groups[shape_id])
            )
            shape_type = (
                None
                if shape_types is None
                else int(shape_types[shape_id])
            )

            print(
                f"  shape={shape_id} body={body_id} "
                f"label={label!r} type={shape_type} "
                f"flags={flags} group={group}",
                flush=True,
            )

        body_pair_counts = Counter()

        if contact_pairs is not None and shape_body is not None:
            for shape_a, shape_b in contact_pairs:
                body_a = int(shape_body[int(shape_a)])
                body_b = int(shape_body[int(shape_b)])
                pair = tuple(sorted((body_a, body_b)))
                body_pair_counts[pair] += 1

        print(
            "[NEWTON-COLLISION-DETAIL] "
            "contact body pairs involving world/static:",
            flush=True,
        )

        for (body_a, body_b), count in sorted(
            body_pair_counts.items()
        ):
            static_a = (
                body_a == -1
                or (
                    body_a >= 0
                    and masses is not None
                    and float(masses[body_a]) == 0.0
                )
            )
            static_b = (
                body_b == -1
                or (
                    body_b >= 0
                    and masses is not None
                    and float(masses[body_b]) == 0.0
                )
            )

            if (
                static_a
                or static_b
                or body_a in (46, 47)
                or body_b in (46, 47)
            ):
                print(
                    f"  bodies=({body_a}, {body_b}) "
                    f"shape_pairs={count}",
                    flush=True,
                )

    except Exception as exc:
        print(
            f"[NEWTON-COLLISION-DETAIL] failed: {exc!r}",
            flush=True,
        )

    # Run simulation loop and always flush/close the HDF5 recorder.
    current_recorded_demo_count = 0
    try:
        current_recorded_demo_count = run_simulation_loop(
            env,
            None,
            success_term,
            rate_limiter,
            use_isaac_teleop,
        )
    except KeyboardInterrupt:
        print("[INFO]: Recording interrupted; flushing dataset...", flush=True)
    finally:
        env.close()

    print(
        f"Recording session completed with "
        f"{current_recorded_demo_count} successful demonstrations"
    )
    print(f"Demonstrations saved to: {args_cli.dataset_file}")


if __name__ == "__main__":
    main()
    simulation_app.update()
    simulation_app.close()
