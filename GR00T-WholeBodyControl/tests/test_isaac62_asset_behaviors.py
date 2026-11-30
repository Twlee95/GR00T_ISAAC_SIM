"""Exercise migrated asset callbacks without loading a scene or starting physics."""

import ast
import math
import os
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np


SCRIPTS = (
    "Articulated_objects/household_items/trash_can/trash_can_press_4f_002_T1/resource/trashcan_control.py",
    "Articulated_objects/major_appliances/refrigerator/fridge_4/resource/refrigherator_control.py",
    "Articulated_objects/small_appliances/oven/Collected_model_oven03/resource/oven_control.py",
    "Articulated_objects/small_furniture/table/table_2/resource/table_control.py",
    "Interactive_scene/kitchen/interactive_objects/script/fridge_control_for_0.py",
    "Interactive_scene/kitchen_with_parlor/oven/resource/script/fridge_control.py",
    "Interactive_scene/kitchen_with_parlor/oven/resource/script/oven_control.py",
)


class AssetBehaviorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        candidates = [Path(os.environ.get("SONIC_ARTVIP_ROOT", "/root/workspace/artvip_scenes")),
                      Path(__file__).resolve().parents[3] / "artvip_scenes"]
        cls.root = next((p for p in candidates if (p / SCRIPTS[0]).is_file()), None)
        if cls.root is None:
            raise unittest.SkipTest("ArtVIP asset scripts are not mounted")

    def behavior(self, relative):
        instances = []

        class Articulation:
            def __init__(self, path):
                self.path = path
                self.handles_initialized = False
                self.actions = []
                instances.append(self)

            def initialize(self):
                self.handles_initialized = True

            def get_dof_index(self, name):
                return ["button", "door"].index(name)

            def get_joint_positions(self, joint_indices):
                return np.array([-0.002, -0.1])[joint_indices]

            def apply_action(self, action):
                self.actions.append(action)

        class Context:
            def __new__(cls, *args, **kwargs):
                raise AssertionError("Asset must not create or retime the simulation context")

            @staticmethod
            def instance():
                return "app-owned-context"

        path = self.root / relative
        tree = ast.parse(path.read_text())
        classes = [n for n in tree.body if isinstance(n, ast.ClassDef)
                   and any(isinstance(b, ast.Name) and b.id == "BehaviorScript" for b in n.bases)]
        self.assertEqual(len(classes), 1)
        scope = dict(BehaviorScript=object, Articulation=Articulation,
                     ArticulationAction=lambda **kwargs: SimpleNamespace(**kwargs),
                     SimulationContext=Context, root_articulation_prim="/World/Test",
                     joint_names=["button", "door"], carb=SimpleNamespace(log_warn=Mock()), math=math)
        exec(compile(ast.Module(body=classes, type_ignores=[]), str(path), "exec"), scope)
        behavior = scope[classes[0].name]()
        behavior.art = None
        return behavior, instances

    def test_all_seven_behaviors_reinitialize_and_reuse_app_context(self):
        for relative in SCRIPTS:
            with self.subTest(script=relative):
                behavior, instances = self.behavior(relative)
                behavior.on_play()
                self.assertEqual(behavior.simulation_context, "app-owned-context")
                behavior.apply_behavior = Mock()
                behavior.on_update(0.0, 0.005)
                behavior.on_update(0.005, 0.005)
                self.assertEqual(len(instances), 1)
                self.assertEqual(behavior.joint_indices, [0, 1])
                self.assertEqual(behavior.apply_behavior.call_count, 2)
                instances[0].handles_initialized = False
                behavior.on_update(0.01, 0.005)
                self.assertEqual(len(instances), 2)
                behavior.on_play()
                self.assertIsNone(behavior.art)
                behavior.on_update(0.0, 0.005)
                self.assertEqual(len(instances), 3)

    def test_oven_keeps_radian_targets_and_single_joint_action_shape(self):
        behavior, instances = self.behavior(SCRIPTS[-1])
        behavior.door_locked = True
        behavior.on_update(0.0, 0.005)
        action, = instances[0].actions
        self.assertEqual(action.joint_indices, [1])
        np.testing.assert_allclose(action.joint_positions, [math.radians(-50)])

    def test_not_ready_physics_does_not_look_up_joints_or_apply_actions(self):
        behavior, instances = self.behavior(SCRIPTS[-1])
        articulation = behavior.active_art.__globals__["Articulation"]
        original_initialize = articulation.initialize
        articulation.initialize = lambda self: None
        behavior.apply_behavior = Mock()
        behavior.on_update(0.0, 0.005)
        self.assertIsNone(behavior.art)
        behavior.apply_behavior.assert_not_called()
        articulation.initialize = original_initialize
        behavior.on_update(0.005, 0.005)
        self.assertEqual(len(instances), 2)
        behavior.apply_behavior.assert_called_once()

