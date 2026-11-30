"""Check the official robot asset and simulator-independent DDS contract."""

import hashlib
import importlib.util
import json
from pathlib import Path
import unittest
import xml.etree.ElementTree as ET


ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "gear_sonic/data/assets"
URDF = ASSETS / "robot_description/urdf/g1/main.urdf"
spec = importlib.util.spec_from_file_location(
    "training_robot_dds", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/dds_bridge.py"
)
dds = importlib.util.module_from_spec(spec)
spec.loader.exec_module(dds)


class TrainingRobotTests(unittest.TestCase):
    def test_hand_internal_filters_are_shape_only_and_remap_with_robot_reference(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("Run in the Isaac container to test USD collision filters")
        spec = importlib.util.spec_from_file_location(
            "training_robot_filters", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/training_robot.py"
        )
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/DifferentRobotRoot")
        stage.SetDefaultPrim(root.GetPrim())
        expected = []
        colliders = []
        for side in ("left", "right"):
            wrist_path = f"/DifferentRobotRoot/{side}_wrist_yaw_link"
            thumb_path = f"/DifferentRobotRoot/{side}_hand_thumb_1_link"
            for path in (wrist_path, thumb_path):
                body = UsdGeom.Xform.Define(stage, path)
                UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            palm = wrist_path + f"/{side}_hand_palm_link_1"
            thumb = thumb_path + f"/{side}_hand_thumb_1_link_1"
            expected.append((palm, thumb))
            colliders.extend([palm, thumb, wrist_path + "/wrist_collision"])
        colliders.extend(["/DifferentRobotRoot/other_finger/collision", "/ExternalObject/collision"])
        for path in colliders:
            prim = UsdGeom.Mesh.Define(stage, path).GetPrim()
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        self.assertEqual(helper.filter_internal_hand_collisions(stage), expected)
        self.assertEqual(helper.filter_internal_hand_collisions(stage), expected)
        authored = [(str(prim.GetPath()), [str(path) for path in
                     UsdPhysics.FilteredPairsAPI(prim).GetFilteredPairsRel().GetTargets()])
                    for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.FilteredPairsAPI)]
        self.assertEqual(sorted(authored), sorted((palm, [thumb]) for palm, thumb in expected))
        for path in colliders:
            self.assertTrue(UsdPhysics.CollisionAPI(stage.GetPrimAtPath(path)).GetCollisionEnabledAttr().Get())
        # spawn_from_usd references the source robot into a scene namespace.
        composed = Usd.Stage.CreateInMemory()
        robot = UsdGeom.Xform.Define(composed, "/World/envs/env_0/Robot").GetPrim()
        robot.GetReferences().AddReference(stage.GetRootLayer().identifier, root.GetPath())
        for palm, thumb in expected:
            prefix = "/World/envs/env_0/Robot"
            palm = palm.replace("/DifferentRobotRoot", prefix)
            thumb = thumb.replace("/DifferentRobotRoot", prefix)
            rel = UsdPhysics.FilteredPairsAPI(composed.GetPrimAtPath(palm)).GetFilteredPairsRel()
            self.assertEqual([str(path) for path in rel.GetTargets()], [thumb])

    def test_teleop_structure_guard_rejects_fixed_or_partial_hands(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("Run in the Isaac container to test USD articulation")
        spec = importlib.util.spec_from_file_location(
            "training_robot_structure", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/training_robot.py"
        )
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        expected = dds.BODY_JOINT_NAMES + dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES
        stage = Usd.Stage.CreateInMemory()
        for index in range(44):
            body = UsdGeom.Xform.Define(stage, f"/Robot/link_{index}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
        for name in dds.BODY_JOINT_NAMES:
            UsdPhysics.RevoluteJoint.Define(stage, f"/Robot/joints/{name}")
        with self.assertRaisesRegex(RuntimeError, "got 29 movable joints, expected 43"):
            helper.validate_teleop_articulation(stage, expected)
        for name in dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES:
            UsdPhysics.RevoluteJoint.Define(stage, f"/Robot/joints/{name}")
        helper.validate_teleop_articulation(stage, expected)
        # A same-size articulation with a wrong hand joint must also fail.
        stage.RemovePrim("/Robot/joints/left_hand_thumb_0_joint")
        UsdPhysics.RevoluteJoint.Define(stage, "/Robot/joints/unknown_joint")
        with self.assertRaisesRegex(RuntimeError, "left_hand_thumb_0_joint"):
            helper.validate_teleop_articulation(stage, expected)

    def test_teleop_structure_guard_rejects_missing_rigid_body(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("Run in the Isaac container to test USD articulation")
        spec = importlib.util.spec_from_file_location(
            "training_robot_structure", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/training_robot.py"
        )
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        expected = dds.BODY_JOINT_NAMES + dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES
        stage = Usd.Stage.CreateInMemory()
        for index, name in enumerate(expected):
            body = UsdGeom.Xform.Define(stage, f"/Robot/link_{index}")
            UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
            UsdPhysics.RevoluteJoint.Define(stage, f"/Robot/joints/{name}")
        with self.assertRaisesRegex(RuntimeError, "got 43, expected 44"):
            helper.validate_teleop_articulation(stage, expected)

    def test_nested_links_become_siblings_without_changing_pose_or_joint(self):
        try:
            from pxr import Gf, Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("Run in the Isaac container to test USD hierarchy")
        spec = importlib.util.spec_from_file_location(
            "training_robot_hierarchy", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/training_robot.py"
        )
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Robot")
        stage.SetDefaultPrim(root.GetPrim())
        pelvis = UsdGeom.Xform.Define(stage, "/Robot/Geometry/pelvis")
        pelvis.AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.76))
        UsdPhysics.RigidBodyAPI.Apply(pelvis.GetPrim())
        hand = UsdGeom.Xform.Define(stage, "/Robot/Geometry/pelvis/left_hand_thumb_0_link")
        hand.AddTranslateOp().Set(Gf.Vec3d(0.2, 0, 0.1))
        UsdPhysics.RigidBodyAPI.Apply(hand.GetPrim())
        joint = UsdPhysics.RevoluteJoint.Define(stage, "/Robot/Joint")
        joint.CreateBody0Rel().SetTargets([pelvis.GetPath()])
        joint.CreateBody1Rel().SetTargets([hand.GetPath()])
        expected = UsdGeom.XformCache().GetLocalToWorldTransform(hand.GetPrim())
        result = helper.flatten_rigid_body_paths(stage)
        actual = result.GetPrimAtPath("/Robot/left_hand_thumb_0_link")
        self.assertEqual(UsdGeom.XformCache().GetLocalToWorldTransform(actual), expected)
        self.assertEqual(str(result.GetPrimAtPath("/Robot/Joint").GetRelationship("physics:body1").GetTargets()[0]),
                         "/Robot/left_hand_thumb_0_link")

    def test_official_asset_integrity(self):
        manifest = json.loads((ASSETS / "sonic_training_robot_manifest.json").read_text())
        for relative, digest in manifest["sha256"].items():
            self.assertEqual(hashlib.sha256((ASSETS / relative).read_bytes()).hexdigest(), digest)
        for mesh in ET.parse(URDF).getroot().iter("mesh"):
            self.assertTrue((ASSETS / mesh.attrib["filename"].removeprefix("package://")).is_file())

    def test_all_43_dds_joints_match(self):
        joints = [joint.attrib["name"] for joint in ET.parse(URDF.with_name("main_teleop.urdf")).getroot().findall("joint")
                  if joint.attrib["type"] != "fixed"]
        expected = dds.BODY_JOINT_NAMES + dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES
        self.assertEqual(len(joints), 43)
        self.assertEqual(set(joints), set(expected))
        self.assertEqual(len(dds.map_joint_names(joints, expected)), 43)

    def test_only_hand_joint_types_differ_from_training(self):
        original = ET.parse(URDF).getroot()
        teleop = ET.parse(URDF.with_name("main_teleop.urdf")).getroot()
        hand_names = set(dds.LEFT_HAND_JOINT_NAMES + dds.RIGHT_HAND_JOINT_NAMES)
        for joint in teleop.findall("joint"):
            if joint.attrib["name"] in hand_names:
                self.assertEqual(joint.attrib["type"], "revolute")
                joint.set("type", "fixed")
        self.assertEqual(ET.tostring(original), ET.tostring(teleop))

    def test_training_feet_have_seven_cylinders_before_capsule_conversion(self):
        robot = ET.parse(URDF).getroot()
        for side in ("left", "right"):
            foot = robot.find(f"link[@name='{side}_ankle_roll_link']")
            self.assertEqual(len(foot.findall("collision/geometry/cylinder")), 7)
            self.assertEqual(len(foot.findall("collision")), 7)

    def test_training_robot_is_wired_into_scene(self):
        source = (ROOT / "gear_sonic/sonic_xr_pipeline/official_task/sonic_demo_g1_env_cfg.py").read_text()
        self.assertIn("self.scene.robot = deepcopy(G1_CYLINDER_MODEL_12_DEX_CFG)", source)
        self.assertIn("self.scene.robot.prim_path = robot_prim_path", source)
        self.assertNotIn('for field in ("rigid_props", "articulation_props")', source)
        training = (ROOT / "gear_sonic/envs/manager_env/robots/g1.py").read_text()
        self.assertIn("replace_cylinders_with_capsules=True", training)

    def test_capsule_compatibility_preserves_transform_and_collision(self):
        try:
            from pxr import Gf, Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("Run in the Isaac container to test USD conversion")
        spec = importlib.util.spec_from_file_location(
            "training_robot_spawn", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/training_robot.py"
        )
        helper = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(helper)
        stage = Usd.Stage.CreateInMemory()
        collision = UsdGeom.Cylinder.Define(stage, "/Robot/left_ankle_roll_link/collision")
        collision.CreateHeightAttr(0.186)
        collision.CreateRadiusAttr(0.01)
        collision.AddTranslateOp().Set(Gf.Vec3d(0.039, 0, -0.025))
        UsdPhysics.CollisionAPI.Apply(collision.GetPrim())
        UsdGeom.Cylinder.Define(stage, "/Robot/visual")
        self.assertEqual(helper.convert_collision_cylinders(stage), [str(collision.GetPath())])
        capsule = UsdGeom.Capsule(stage.GetPrimAtPath(collision.GetPath()))
        self.assertEqual(capsule.GetHeightAttr().Get(), 0.186)
        self.assertEqual(capsule.GetRadiusAttr().Get(), 0.01)
        self.assertTrue(capsule.GetPrim().HasAPI(UsdPhysics.CollisionAPI))
        self.assertEqual(capsule.GetPrim().GetAttribute("xformOp:translate").Get(), Gf.Vec3d(0.039, 0, -0.025))
        self.assertEqual(stage.GetPrimAtPath("/Robot/visual").GetTypeName(), "Cylinder")
        self.assertEqual(helper.convert_collision_cylinders(stage), [])


if __name__ == "__main__":
    unittest.main()
