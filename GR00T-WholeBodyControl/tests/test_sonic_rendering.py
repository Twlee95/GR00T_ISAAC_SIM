"""Paused XR rendering must not change stepping, reset, or global SDK state."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac.rendering import recording_kit_args, render_frozen_scene


class Simulation:
    def __init__(self):
        self.forwards = self.frames = self.physics_steps = 0
        self.fail = False

    def _should_forward_before_visualizer_update(self):
        return True

    def render(self):
        if self._should_forward_before_visualizer_update():
            self.forwards += 1
        self.frames += 1
        if self.fail:
            raise ValueError("render failed")
        return self.frames


class FrozenRenderingTests(unittest.TestCase):
    def test_xr_recording_limits_render_devices_at_startup(self):
        self.assertEqual(recording_kit_args(xr=True, record=True),
                         "--/renderer/multiGpu/maxGpuCount=1")
        for xr, record in ((False, True), (True, False), (False, False)):
            self.assertEqual(recording_kit_args(xr=xr, record=record), "")

    def test_pause_keeps_frames_and_resume_restores_forward(self):
        sim = Simulation()
        sim.render()  # normal post-physics refresh
        for _ in range(12):
            render_frozen_scene(sim)
        self.assertEqual((sim.frames, sim.forwards, sim.physics_steps), (13, 1, 0))
        self.assertNotIn("_should_forward_before_visualizer_update", vars(sim))
        sim.render()  # normal post-resume refresh
        self.assertEqual(sim.forwards, 2)

    def test_exception_restores_hook(self):
        sim = Simulation()
        sim.fail = True
        with self.assertRaisesRegex(ValueError, "render failed"):
            render_frozen_scene(sim)
        self.assertTrue(sim._should_forward_before_visualizer_update())
        self.assertNotIn("_should_forward_before_visualizer_update", vars(sim))

    def test_existing_instance_override_and_other_sim_are_preserved(self):
        sim, other = Simulation(), Simulation()
        original = lambda: True
        sim._should_forward_before_visualizer_update = original
        self.assertEqual(render_frozen_scene(sim), 1)
        self.assertIs(sim._should_forward_before_visualizer_update, original)
        other.render()
        self.assertEqual(other.forwards, 1)

    def test_unsupported_sdk_fails_explicitly(self):
        with self.assertRaisesRegex(RuntimeError, "forward hook"):
            render_frozen_scene(object())


if __name__ == "__main__":
    unittest.main()
