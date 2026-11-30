"""Check scene selection without launching Isaac, DDS, CloudXR or a policy."""

import ast
from pathlib import Path
import unittest


ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "gear_sonic/sonic_xr_pipeline/official_task"


class SonicSceneSelectionTests(unittest.TestCase):
    def test_sonic_selects_saved_furniture_removal_instead_of_recovery_copy(self):
        tree = ast.parse((CONFIG / "sonic_demo_g1_env_cfg.py").read_text())
        cls = next(node for node in tree.body
                   if isinstance(node, ast.ClassDef) and node.name == "SonicDemoG1EnvCfg")
        post_init = next(node for node in cls.body
                         if isinstance(node, ast.FunctionDef) and node.name == "__post_init__")
        overrides = [node for node in ast.walk(post_init) if isinstance(node, ast.Assign)
                     and any(ast.unparse(target) == "self.scene.kitchen.spawn.usd_path"
                             for target in node.targets)]
        self.assertEqual(len(overrides), 1)
        self.assertEqual(ast.literal_eval(overrides[0].value),
                         "/root/workspace/saved_usd/env1_fastphys.usd")

    def test_legacy_shared_scene_still_selects_original_usd(self):
        source = (CONFIG / "locomanipulation_g1_env_cfg.py").read_text()
        self.assertIn('usd_path="/root/workspace/saved_usd/env1_fastphys.usd"', source)
        self.assertNotIn("env1_fastphys_recovered.usd", source)

    def test_async_remains_default(self):
        tree = ast.parse((ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/standalone_sim.py").read_text())
        flags = [node for node in ast.walk(tree) if isinstance(node, ast.Call)
                 and isinstance(node.func, ast.Attribute) and node.func.attr == "add_argument"
                 and node.args and isinstance(node.args[0], ast.Constant)
                 and node.args[0].value == "--sim-lockstep"]
        self.assertEqual(len(flags), 1)
        keywords = {kw.arg: ast.literal_eval(kw.value) for kw in flags[0].keywords}
        self.assertEqual(keywords["action"], "store_true")
        self.assertFalse(keywords.get("default", False))


if __name__ == "__main__":
    unittest.main()
