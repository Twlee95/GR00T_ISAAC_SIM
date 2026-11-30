import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim import main, step_frame


class StandaloneSimTest(unittest.TestCase):
    def test_normal_teleop_never_forces_gpu_timing_synchronization(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim, device="cuda:0")
        with patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail.ENABLED", False), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim._gpu_sync") as sync:
            timings = {}
            step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True, timings=timings)
            sync.assert_not_called()
            self.assertEqual(timings, {})

    def test_detailed_measurement_synchronizes_each_stage_when_enabled(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim, device="cuda:0")
        with patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail.ENABLED", True), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim._gpu_sync") as sync:
            timings = {}
            step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True, timings=timings)
            self.assertEqual(sync.call_count, 20)
            self.assertIn("sim_step", timings)
            self.assertIn("publish", timings)

    def test_detailed_timings_sum_four_command_reads_and_four_publications(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim, device="cuda:0")
        clock = iter(index * 0.001 for index in range(1000))
        parts = SimpleNamespace(run=lambda name, function, *args, **kwargs: function(*args, **kwargs),
                                count_frame=Mock())
        with patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail.ENABLED", True), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail.PARTS", parts), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.perf_detail.drain_asset_times"), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim._gpu_sync"), \
             patch("gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim.time.monotonic",
                   side_effect=lambda: next(clock)):
            timings = {}
            step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True, timings=timings)
        self.assertAlmostEqual(timings["apply_cmd"], 8.0)
        self.assertAlmostEqual(timings["publish"], 8.0)
        parts.count_frame.assert_called_once_with()

    def test_async_frame_reads_command_and_publishes_at_each_physics_step(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        end = step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True)
        self.assertAlmostEqual(end, 0.02)
        from unittest.mock import call
        expected = []
        for substep in range(1, 5):
            expected.extend([call.adapter.apply_implicit_command(), call.scene.write_data_to_sim(),
                             call.sim.step(render=False), call.scene.update(0.005),
                             call.adapter.publish_state(substep * 0.005, request_command=False)])
        self.assertEqual(calls.mock_calls, expected)

    def test_async_publishes_fresh_measurement_after_each_physics_step(self):
        measured = SimpleNamespace(position=0.0, time=0.0)
        published = []
        calls = Mock()

        def update(dt):
            measured.position += 0.25
            measured.time += dt

        def publish(sim_time, *, request_command):
            self.assertFalse(request_command)
            published.append((sim_time, measured.time, measured.position))

        calls.scene.update.side_effect = update
        calls.adapter.publish_state.side_effect = publish
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        end = step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True)
        self.assertEqual(published, [(0.005, 0.005, 0.25), (0.010, 0.010, 0.50),
                                     (0.015, 0.015, 0.75), (0.020, 0.020, 1.00)])
        self.assertEqual(end, 0.020)
        self.assertEqual(calls.adapter.apply_implicit_command.call_count, 4)
        self.assertEqual(calls.scene.write_data_to_sim.call_count, 4)
        self.assertEqual(calls.sim.step.call_count, 4)
        self.assertEqual(calls.scene.update.call_count, 4)

    def test_async_new_dds_command_is_used_on_the_next_physics_substep(self):
        state = SimpleNamespace(pending_target=1.0, applied_target=None, position=0.0)
        applied, published = [], []
        calls = Mock()

        def apply():
            state.applied_target = state.pending_target
            applied.append(state.applied_target)
            return {}

        def update(dt):
            state.position += state.applied_target

        def publish(sim_time, *, request_command):
            self.assertFalse(request_command)
            published.append((sim_time, state.position))
            # Model a DDS callback completing between the current step and next.
            state.pending_target += 1.0

        calls.adapter.apply_implicit_command.side_effect = apply
        calls.scene.update.side_effect = update
        calls.adapter.publish_state.side_effect = publish
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True)
        self.assertEqual(applied, [1.0, 2.0, 3.0, 4.0])
        self.assertEqual(published, [(0.005, 1.0), (0.010, 3.0), (0.015, 6.0), (0.020, 10.0)])

    def test_lockstep_keeps_tagged_request_boundary_without_async_publications(self):
        calls = Mock()
        calls.adapter.apply_implicit_command.return_value = {"body": {"watchdog_hold": False}}
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        acknowledged_command = {"ack_state_seq": 123}
        end = step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True,
                         state_seq=123, command_frame=acknowledged_command)
        self.assertEqual(end, 0.02)
        calls.adapter.apply_implicit_command.assert_called_once_with(
            expected_state_seq=123, command_frame=acknowledged_command)
        calls.adapter.publish_state.assert_not_called()
        self.assertEqual(calls.scene.update.call_count, 4)

    def test_invalid_rates_fail_before_importing_isaac(self):
        for argv in (["--physics-hz", "nan"], ["--state-hz", "0"],
                     ["--physics-hz", "200", "--state-hz", "60"]):
            with self.assertRaises(SystemExit) as exc:
                main(argv)
            self.assertEqual(exc.exception.code, 2)

    def test_view_only_does_not_publish_dds_or_apply_live_commands(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        end = step_frame(env, calls.adapter, 0.005, 4, 0.0, view_only=True)
        self.assertEqual(end, 0.0)
        self.assertEqual(calls.mock_calls, [])

    def test_waiting_for_policy_publishes_state_without_advancing_physics(self):
        from unittest.mock import call
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        end = step_frame(env, calls.adapter, 0.005, 4, 1.0, play_requested=True, control_ready=False)
        self.assertEqual(end, 1.0)
        self.assertEqual(calls.mock_calls, [call.adapter.publish_state(1.0, request_command=False)])

    def test_running_old_policy_cannot_move_robot_without_new_gui_play(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        # Even a ready policy and enabled commands cannot authorize physics.
        end = step_frame(env, calls.adapter, 0.005, 4, 3.0, control_ready=True)
        self.assertEqual(end, 3.0)
        calls.adapter.apply_implicit_command.assert_not_called()
        calls.sim.step.assert_not_called()
        calls.scene.write_data_to_sim.assert_not_called()
        calls.adapter.publish_state.assert_called_once_with(3.0, request_command=False)

    def test_pause_freezes_physics_even_after_previous_control(self):
        calls = Mock()
        env = SimpleNamespace(scene=calls.scene, sim=calls.sim)
        t = step_frame(env, calls.adapter, 0.005, 4, 0.0, play_requested=True)
        calls.reset_mock()
        self.assertEqual(step_frame(env, calls.adapter, 0.005, 4, t,
                                    play_requested=False, control_ready=True), t)
        calls.sim.step.assert_not_called()
        calls.adapter.apply_implicit_command.assert_not_called()


if __name__ == "__main__":
    unittest.main()
