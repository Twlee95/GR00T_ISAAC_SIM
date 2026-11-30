"""XR view-height configuration checks without Kit, a headset, or physics."""

import importlib.util
from pathlib import Path
import sys
from types import ModuleType, SimpleNamespace
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sonic_xr_view_height", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/xr_display.py"
)
display_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(display_module)


class XRViewHeightTests(unittest.TestCase):
    def config(self):
        return SimpleNamespace(
            anchor_pos=[0.2, -0.3, -0.95],
            anchor_prim_path="/World/envs/env_0/Robot/pelvis",
            fixed_anchor_height=True,
            anchor_rot=(0.0, 0.0, 0.0, 1.0),
            nested=SimpleNamespace(values=[1, 2]),
        )

    def test_positive_scene_height_lowers_eye_and_raises_scene_without_mutating_input(self):
        cfg = self.config()
        adjusted = display_module.with_scene_height(cfg, 0.15)
        self.assertIsNot(adjusted, cfg)
        self.assertEqual(cfg.anchor_pos, [0.2, -0.3, -0.95])
        self.assertAlmostEqual(adjusted.anchor_pos[2], -1.10)
        self.assertEqual(adjusted.anchor_pos[:2], (0.2, -0.3))
        self.assertEqual(adjusted.anchor_prim_path, cfg.anchor_prim_path)
        self.assertEqual(adjusted.fixed_anchor_height, cfg.fixed_anchor_height)
        self.assertEqual(adjusted.anchor_rot, cfg.anchor_rot)
        # SDK semantics: eye_world_z = pelvis_initial_z + anchor_z + tracked_eye_z.
        pelvis_z, tracked_eye_z, object_z = 0.809445, 1.7, 0.85
        before = object_z - (pelvis_z + cfg.anchor_pos[2] + tracked_eye_z)
        after = object_z - (pelvis_z + adjusted.anchor_pos[2] + tracked_eye_z)
        self.assertAlmostEqual(after - before, 0.15)

    def test_zero_and_negative_offsets_keep_independent_configs(self):
        cfg = self.config()
        zero = display_module.with_scene_height(cfg, 0)
        self.assertEqual(zero.anchor_pos, tuple(cfg.anchor_pos))
        zero.nested.values.append(3)
        self.assertEqual(cfg.nested.values, [1, 2])
        lowered_scene = display_module.with_scene_height(cfg, -0.20)
        self.assertAlmostEqual(lowered_scene.anchor_pos[2], -0.75)
        self.assertEqual(cfg.anchor_pos, [0.2, -0.3, -0.95])

    def test_nonfinite_or_invalid_height_is_rejected(self):
        for value in (float("nan"), float("inf"), -float("inf"), None, "invalid"):
            with self.subTest(height=value), self.assertRaisesRegex(ValueError, "finite numbers"):
                display_module.with_scene_height(self.config(), value)
        for coords in ((0, 0), (0, 0, 0, 0), (0, float("nan"), 0), (0, 0, float("inf"))):
            cfg = self.config()
            cfg.anchor_pos = coords
            with self.subTest(anchor=coords), self.assertRaisesRegex(ValueError, "finite numbers"):
                display_module.with_scene_height(cfg, 0.15)

    def test_display_passes_only_adjusted_copy_to_sdk_and_reports_effective_height(self):
        names = ("carb", "carb.settings", "isaaclab_teleop", "isaaclab_teleop.xr_anchor_manager",
                 "omni", "omni.kit", "omni.kit.xr", "omni.kit.xr.system", "omni.kit.xr.system.openxr")
        modules = {name: ModuleType(name) for name in names}
        for name, module in modules.items():
            module.__path__ = []
            if "." in name:
                parent, leaf = name.rsplit(".", 1)
                setattr(modules[parent], leaf, module)
        settings = {"/xr/profile/ar/enabled": False}
        modules["carb.settings"].get_settings = lambda: SimpleNamespace(
            get=settings.get, set=settings.__setitem__
        )
        captured = []

        class Anchor:
            def __init__(self, cfg):
                captured.append(cfg)
                self.xr_core = object()
                self.anchor_headset_path = cfg.anchor_prim_path + "/XRAnchor"

            def reset(self):
                pass

            def cleanup(self):
                pass

        modules["isaaclab_teleop.xr_anchor_manager"].XrAnchorManager = Anchor
        modules["omni.kit.xr.system.openxr"].get_instance_handle = lambda: 1
        modules["omni.kit.xr.system.openxr"].get_session_handle = lambda: 1
        cfg = self.config()
        with patch.dict(sys.modules, modules):
            display = display_module.XRDisplay(cfg)
            try:
                self.assertIsNot(captured[0], cfg)
                self.assertAlmostEqual(captured[0].anchor_pos[2], -1.10)
                height = display.status()["view_height"]
                self.assertEqual(height["baseline_anchor_pos"], (0.2, -0.3, -0.95))
                self.assertEqual(height["effective_anchor_pos"], captured[0].anchor_pos)
                self.assertEqual(height["scene_height_m"], 0.15)
                self.assertEqual(cfg.anchor_pos, [0.2, -0.3, -0.95])
            finally:
                display.close()


if __name__ == "__main__":
    unittest.main()
