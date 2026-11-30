"""Host-only contracts for the isolated MJWarp trial; never initialize Kit/DDS."""

import argparse
import ast
from copy import deepcopy
import hashlib
import importlib
import json
from pathlib import Path
import subprocess
import types
import unittest
from unittest.mock import Mock, call, patch

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
TRIAL = ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac_mjwarp"
BASELINE = ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac"
SNAPSHOT = Path("/home/user1/Documents/ChatGPT/taewon/sonic-mjwarp-test-20261105/baseline_sha256.json")
RUNNER = "gear_sonic.sonic_xr_pipeline.sonic_isaac_mjwarp.standalone_sim"
PERF = "gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail"


def runner():
    # Only stdlib/numpy imports are at this module's top level. SDK entry is main().
    return importlib.import_module(RUNNER)


def selected_definitions(path, names, namespace):
    """Execute actual selected definitions against lightweight SDK contracts."""
    tree = ast.parse(path.read_text(), filename=str(path))
    chosen = [node for node in tree.body if isinstance(node, (ast.ClassDef, ast.FunctionDef)) and node.name in names]
    if {node.name for node in chosen} != set(names):
        raise AssertionError(f"Missing requested definitions in {path}")
    exec(compile(ast.Module(body=chosen, type_ignores=[]), str(path), "exec"), namespace)
    return namespace


class CapturedConfig:
    def __init__(self, **kwargs):
        self.__dict__.update(kwargs)


class TrialSteppingTest(unittest.TestCase):
    def setUp(self):
        self.module = runner()
        self.calls = Mock()
        self.env = types.SimpleNamespace(scene=self.calls.scene, sim=self.calls.sim, device="cuda:0")
        self.parts = types.SimpleNamespace(
            run=lambda _name, function, *args, **kwargs: function(*args, **kwargs), count_frame=Mock())
        self.perf_enabled = patch(PERF + ".ENABLED", False)
        self.perf_parts = patch(PERF + ".PARTS", self.parts)
        self.perf_enabled.start()
        self.perf_parts.start()
        self.addCleanup(self.perf_enabled.stop)
        self.addCleanup(self.perf_parts.stop)

    def test_async_four_step_order_matches_production_and_uses_fresh_commands(self):
        state = types.SimpleNamespace(pending=1, applied=0, measured=0)
        measurements = []

        def apply():
            state.applied = state.pending
            return {}

        def update(_dt):
            state.measured += state.applied

        def publish(timestamp, *, request_command):
            self.assertFalse(request_command)
            measurements.append((timestamp, state.measured))
            state.pending += 1

        self.calls.adapter.apply_implicit_command.side_effect = apply
        self.calls.scene.update.side_effect = update
        self.calls.adapter.publish_state.side_effect = publish
        with patch(RUNNER + "._gpu_sync") as gpu_sync:
            end = self.module.step_frame(self.env, self.calls.adapter, .005, 4, 0., play_requested=True)
        expected = []
        for tick in range(1, 5):
            expected.extend([call.adapter.apply_implicit_command(), call.scene.write_data_to_sim(),
                             call.sim.step(render=False), call.scene.update(.005),
                             call.adapter.publish_state(tick * .005, request_command=False)])
        self.assertEqual(self.calls.mock_calls, expected)
        self.assertEqual(measurements, [(.005, 1), (.010, 3), (.015, 6), (.020, 10)])
        self.assertEqual(end, .020)
        gpu_sync.assert_not_called()
        self.parts.count_frame.assert_not_called()

    def test_play_pause_view_and_tagged_sequence_matches_preserved_production(self):
        production = importlib.import_module("gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim")
        results = []
        for step in (production.step_frame, self.module.step_frame):
            calls = Mock()
            calls.adapter.apply_implicit_command.return_value = {}
            env = types.SimpleNamespace(scene=calls.scene, sim=calls.sim)
            sim_time = 1.
            checkpoints = []
            for options in ({"control_ready": True},
                            {"play_requested": True, "control_ready": False},
                            {"play_requested": True},
                            {"play_requested": False},
                            {"view_only": True, "play_requested": True},
                            {"play_requested": True, "state_seq": 4, "command_frame": {"ack_state_seq": 4}}):
                sim_time = step(env, calls.adapter, .005, 4, sim_time, **options)
                checkpoints.append(sim_time)
            results.append((checkpoints, calls.mock_calls))
        self.assertEqual(*results)

    def test_explicit_play_and_fresh_policy_are_both_required(self):
        for play, ready in ((False, False), (False, True), (True, False)):
            with self.subTest(play=play, ready=ready):
                self.calls.reset_mock()
                end = self.module.step_frame(self.env, self.calls.adapter, .005, 4, 3.,
                                             play_requested=play, control_ready=ready)
                self.assertEqual(end, 3.)
                self.assertEqual(self.calls.mock_calls,
                                 [call.adapter.publish_state(3., request_command=False)])

    def test_view_only_has_no_command_state_or_physics_io(self):
        end = self.module.step_frame(self.env, self.calls.adapter, .005, 4, 3.,
                                    view_only=True, play_requested=True, control_ready=True)
        self.assertEqual(end, 3.)
        self.assertEqual(self.calls.mock_calls, [])

    def test_recording_uses_target_from_last_physics_substep(self):
        targets = [np.full(43, tick, dtype=np.float32) for tick in range(4)]
        self.calls.adapter.apply_implicit_command.side_effect = [
            {"articulation_position_target": target, "articulation_velocity_target": target + 10,
             "articulation_feedforward_torque": target + 20} for target in targets]
        recorded = {}
        self.module.step_frame(self.env, self.calls.adapter, .005, 4, 0., play_requested=True,
                               action_out=recorded)
        np.testing.assert_array_equal(recorded["joint_pos"], targets[-1])
        np.testing.assert_array_equal(recorded["joint_vel"], targets[-1] + 10)
        np.testing.assert_array_equal(recorded["feedforward_torque"], targets[-1] + 20)

    def test_opt_in_lockstep_holds_one_tagged_command_without_async_state(self):
        self.calls.adapter.apply_implicit_command.return_value = {"body": {"watchdog_hold": False}}
        command = {"ack_state_seq": 17}
        end = self.module.step_frame(self.env, self.calls.adapter, .005, 4, 0., play_requested=True,
                                    state_seq=17, command_frame=command)
        self.assertEqual(end, .020)
        self.calls.adapter.apply_implicit_command.assert_called_once_with(expected_state_seq=17,
                                                                        command_frame=command)
        self.calls.adapter.publish_state.assert_not_called()
        self.assertEqual(self.calls.sim.step.call_count, 4)
        self.assertEqual(self.calls.scene.update.call_count, 4)

    def test_default_cli_is_200hz_four_step_async(self):
        class CapturedArguments(Exception):
            pass

        captured = {}
        original = argparse.ArgumentParser.parse_args

        def stop_after_parse(parser, *args, **kwargs):
            captured["args"] = original(parser, *args, **kwargs)
            raise CapturedArguments

        # Stop before acquiring a simulator lease or importing the SDK.
        with patch.object(argparse.ArgumentParser, "parse_args", stop_after_parse):
            with self.assertRaises(CapturedArguments):
                self.module.main([])
        args = captured["args"]
        self.assertEqual(args.physics_hz, 200)
        self.assertEqual(args.physics_hz / args.record_hz, 4)
        self.assertFalse(args.sim_lockstep)
        self.assertFalse(args.view_only)
        self.assertEqual(args.xr_scene_height, 0.0)


class TrialConfigurationTest(unittest.TestCase):
    def configuration(self):
        base_material = object()
        base_actuators = object()

        class BaseConfig:
            def __post_init__(self):
                self.sim = types.SimpleNamespace(dt=.005, device="cuda:0", physics="original_physx")
                self.decimation = 4
                self.scene = types.SimpleNamespace(robot=types.SimpleNamespace(
                    spawn=types.SimpleNamespace(usd_dir="production_cache", usd_file_name="production.usd"),
                    actuators=base_actuators), material=base_material,
                    kitchen=types.SimpleNamespace(spawn=types.SimpleNamespace(func=object())),
                    object=object(), object2=types.SimpleNamespace(
                        spawn=types.SimpleNamespace(mass_props=types.SimpleNamespace(mass=3.0))),
                    object3=object())

        namespace = selected_definitions(TRIAL / "configuration.py",
            {"MJWarpSonicDemoG1EnvCfg", "require_mjwarp_backend"},
            {"Path": Path, "configclass": lambda cls: cls, "NewtonCfg": CapturedConfig,
             "MJWarpSolverCfg": CapturedConfig, "SonicDemoG1EnvCfg": BaseConfig,
             "spawn_mjwarp_training_robot": object(), "configure_part3_workcell": Mock()})
        return namespace, base_material, base_actuators

    def test_configuration_changes_backend_and_cache_but_retains_control_scene(self):
        namespace, material, actuators = self.configuration()
        cfg = namespace["MJWarpSonicDemoG1EnvCfg"]()
        cfg.__post_init__()
        self.assertEqual(cfg.sim.dt, .005)
        self.assertEqual(cfg.decimation, 4)
        self.assertIs(cfg.scene.material, material)
        self.assertIs(cfg.scene.robot.actuators, actuators)
        self.assertFalse(cfg.sim.physics.solver_cfg.use_mujoco_cpu)
        self.assertFalse(cfg.sim.physics.solver_cfg.use_mujoco_contacts)
        self.assertTrue(cfg.sim.physics.use_cuda_graph)
        self.assertEqual(cfg.sim.physics.num_substeps, 1)
        self.assertEqual(cfg.scene.robot.spawn.usd_dir, "/tmp/sonic-mjwarp-trial/robot")
        self.assertEqual(cfg.scene.robot.spawn.usd_file_name, "main_teleop_mjwarp.usd")
        self.assertIs(cfg.scene.robot.spawn.func, namespace["spawn_mjwarp_training_robot"])
        namespace["configure_part3_workcell"].assert_called_once_with(cfg)
        self.assertIsNone(cfg.scene.object)
        self.assertEqual(cfg.scene.object2.spawn.mass_props.mass, 1.5)
        self.assertIsNone(cfg.scene.object3)

    def workcell(self, errors=(), *, open_ok=True, export_ok=True):
        """Run the loader with USD contracts but no SDK, disk writes or scene spawn."""
        source = Mock(name="source_stage")
        source.GetCompositionErrors.return_value = list(errors)
        layer = source.GetRootLayer.return_value
        for original in (source, layer):
            original.Save.side_effect = AssertionError("Source USD must never be saved")
            original.Export.side_effect = AssertionError("Source USD must never be exported")
        flattened = source.Flatten.return_value
        composed = Mock(name="composed_trial_stage")
        composed.GetRootLayer.return_value.Export.return_value = export_ok
        spawned = object()
        spawn = Mock(return_value=spawned)
        opened = iter([source if open_ok else None, composed])
        usd = types.SimpleNamespace(Stage=types.SimpleNamespace(Open=Mock(side_effect=lambda _path: next(opened))))
        pxr = types.ModuleType("pxr")
        pxr.Usd = usd
        bake = Mock()
        created_paths = []

        class TrialPath:
            def __init__(self, value):
                self.value = value
                self.parent = types.SimpleNamespace(mkdir=Mock())
                created_paths.append(self)

            def __str__(self):
                return self.value

        namespace = selected_definitions(TRIAL / "configuration.py", {"spawn_mjwarp_workcell"},
            {"Path": TrialPath, "deepcopy": deepcopy, "spawn_visual_kitchen_floor": spawn,
             "bake_reflected_meshes": bake})
        cfg = types.SimpleNamespace(usd_path="/root/workspace/saved_usd/env1_fastphys.usd",
                                    settings={"materials": ["original"], "collision_enabled": True})
        return types.SimpleNamespace(load=namespace["spawn_mjwarp_workcell"], source=source, layer=layer,
            flattened=flattened, composed=composed, bake=bake, spawn=spawn, spawned=spawned,
            pxr=pxr, cfg=cfg, paths=created_paths, usd=usd)

    def assert_source_untouched(self, case):
        for original in (case.source, case.layer):
            original.Save.assert_not_called()
            original.Export.assert_not_called()
        self.assertEqual(case.cfg.usd_path, "/root/workspace/saved_usd/env1_fastphys.usd")
        self.assertEqual(case.cfg.settings, {"materials": ["original"], "collision_enabled": True})

    def test_composed_trial_copy_preserves_source_and_only_changes_copied_asset_path(self):
        known = "Could not open asset @/root/workspace/saved_usd/pt3.usd@ for payload on /World/pt3_01"
        for errors in ([], [known]):
            with self.subTest(errors=errors):
                case = self.workcell(errors)
                with patch.dict("sys.modules", {"pxr": case.pxr}):
                    result = case.load("/World/Kitchen", case.cfg, (1, 2, 3), (1, 0, 0, 0), copy_from_source=True)
                self.assertIs(result, case.spawned)
                self.assertEqual(case.usd.Stage.Open.call_args_list,
                                 [call(case.cfg.usd_path), call(case.flattened)])
                case.bake.assert_called_once_with(case.composed)
                case.composed.GetRootLayer.return_value.Export.assert_called_once_with(
                    "/tmp/sonic-mjwarp-trial/workcell_composed.usd")
                self.assertEqual(len(case.paths), 1)
                case.paths[0].parent.mkdir.assert_called_once_with(parents=True, exist_ok=True)
                copied = case.spawn.call_args.args[1]
                self.assertIsNot(copied, case.cfg)
                self.assertEqual(copied.usd_path, "/tmp/sonic-mjwarp-trial/workcell_composed.usd")
                self.assertNotEqual(copied.usd_path, case.cfg.usd_path)
                self.assertEqual(copied.settings, case.cfg.settings)
                self.assertIsNot(copied.settings, case.cfg.settings)
                case.spawn.assert_called_once_with("/World/Kitchen", copied, (1, 2, 3), (1, 0, 0, 0), copy_from_source=True)
                self.assert_source_untouched(case)

    def test_unknown_composition_errors_fail_before_export_or_spawn(self):
        known = "Could not open asset @/root/workspace/saved_usd/pt3.usd@ for payload on /World/pt3_01"
        for error in ("Could not open asset @Part3_clean.usd@ on /World/task_object",
                      "Could not open asset @/different/pt3.usd@ on /World/pt3_01",
                      "Cycle detected in reference to pt3.usd on /World/pt3_01",
                      "Could not open asset @pt3.usd@ on /World/another_prim"):
            with self.subTest(error=error):
                case = self.workcell([known, error])
                with patch.dict("sys.modules", {"pxr": case.pxr}):
                    with self.assertRaisesRegex(RuntimeError, "Unexpected USD errors"):
                        case.load("/World/Kitchen", case.cfg)
                case.source.Flatten.assert_not_called()
                case.bake.assert_not_called()
                case.spawn.assert_not_called()
                self.assertEqual(case.paths, [])
                self.assert_source_untouched(case)

    def test_unreadable_source_or_failed_trial_export_never_spawns(self):
        for options, error in (({"open_ok": False}, "Cannot open the original workcell"),
                               ({"export_ok": False}, "Could not export")):
            with self.subTest(options=options):
                case = self.workcell(**options)
                with patch.dict("sys.modules", {"pxr": case.pxr}):
                    with self.assertRaisesRegex(RuntimeError, error):
                        case.load("/World/Kitchen", case.cfg)
                case.spawn.assert_not_called()
                self.assert_source_untouched(case)

    def test_reflection_geometry_validation_failure_cannot_export_or_spawn(self):
        case = self.workcell()
        case.bake.side_effect = RuntimeError("Reflected mesh world geometry changed")
        with patch.dict("sys.modules", {"pxr": case.pxr}):
            with self.assertRaisesRegex(RuntimeError, "world geometry changed"):
                case.load("/World/Kitchen", case.cfg)
        case.composed.GetRootLayer.return_value.Export.assert_not_called()
        case.spawn.assert_not_called()
        self.assert_source_untouched(case)

    def test_backend_guard_requires_gpu_mjwarp_and_one_internal_step(self):
        namespace, _, _ = self.configuration()

        class Manager:
            set_decimation = Mock()

        class DerivedManager(Manager):
            pass

        class LazyManager(str):
            def __getattr__(self, _name):
                raise AssertionError("The lazy manager string must be publicly resolved before use")

        def environment(manager, *, cpu=False):
            physics = types.SimpleNamespace(solver_cfg=types.SimpleNamespace(use_mujoco_cpu=cpu))
            return types.SimpleNamespace(sim=types.SimpleNamespace(
                physics_manager=manager, cfg=types.SimpleNamespace(physics=physics)))

        fake = types.ModuleType("isaaclab_newton.physics.mjwarp_manager")
        fake.NewtonMJWarpManager = Manager
        strings = types.ModuleType("isaaclab.utils.string")
        strings.string_to_callable = Mock(side_effect={"lazy:gpu": Manager, "lazy:other": object}.__getitem__)
        with patch.dict("sys.modules", {fake.__name__: fake, strings.__name__: strings}):
            for manager, expected in ((Manager, Manager), (DerivedManager, DerivedManager),
                                      (LazyManager("lazy:gpu"), Manager)):
                with self.subTest(manager=manager):
                    Manager.set_decimation.reset_mock()
                    self.assertIs(namespace["require_mjwarp_backend"](environment(manager)), expected)
                    Manager.set_decimation.assert_called_once_with(1)
            strings.string_to_callable.assert_called_once_with("lazy:gpu")
            for invalid, cpu in ((object, False), (object(), False), (Manager(), False),
                                 (Manager, True), (LazyManager("lazy:gpu"), True),
                                 (LazyManager("lazy:other"), False)):
                with self.subTest(invalid=invalid, cpu=cpu):
                    Manager.set_decimation.reset_mock()
                    with self.assertRaises(RuntimeError):
                        namespace["require_mjwarp_backend"](environment(invalid, cpu=cpu))
                    Manager.set_decimation.assert_not_called()


class TrialIsolationTest(unittest.TestCase):
    def test_all_trial_modules_compile_and_launcher_has_valid_shell_syntax(self):
        for source in sorted(TRIAL.glob("*.py")):
            with self.subTest(source=source.name):
                compile(source.read_text(), str(source), "exec")
        launcher = ROOT / "start_sonic_mjwarp_sim.sh"
        subprocess.run(["bash", "-n", str(launcher)], check=True, capture_output=True, text=True)
        self.assertIn("-m " + RUNNER, launcher.read_text())

    def test_existing_production_code_scene_and_policy_match_snapshot(self):
        # Session-specific audit snapshot; no SDK or policy weights are executed.
        if not SNAPSHOT.exists():
            self.skipTest("The separate-trial preservation snapshot is not available on this machine")
        baseline = json.loads(SNAPSHOT.read_text())
        self.assertTrue(baseline)
        for filename, expected in baseline.items():
            with self.subTest(path=filename):
                digest = hashlib.sha256()
                with Path(filename).open("rb") as stream:
                    for block in iter(lambda: stream.read(1024 * 1024), b""):
                        digest.update(block)
                self.assertEqual(digest.hexdigest(), expected)


if __name__ == "__main__":
    unittest.main()
