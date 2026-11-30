"""Floor-only collision changes, tested without starting a simulation."""

import importlib.util
from pathlib import Path
import unittest

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location(
    "sonic_ground_contact", ROOT / "gear_sonic/sonic_xr_pipeline/sonic_isaac/ground_contact.py"
)
ground = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ground)


class GroundContactTests(unittest.TestCase):
    def test_grid_material_keeps_physics_material_binding_separate(self):
        from pxr import Usd, UsdGeom, UsdPhysics, UsdShade
        stage = Usd.Stage.CreateInMemory()
        root, prim = ground.define_flat_trimesh(stage, "/Ground", (100, 100))
        bindings = UsdShade.MaterialBindingAPI(prim)
        visual, _ = bindings.ComputeBoundMaterial()
        self.assertEqual(str(visual.GetPath()), "/Ground/GridMaterial")
        surface = UsdShade.Shader(stage.GetPrimAtPath("/Ground/GridMaterial/Surface"))
        self.assertTrue(surface.GetInput("diffuseColor").HasConnectedSource())
        sampler = UsdShade.Shader(stage.GetPrimAtPath("/Ground/GridMaterial/Texture"))
        self.assertTrue(Path(sampler.GetInput("file").Get().path).is_file())
        self.assertEqual(UsdGeom.PrimvarsAPI(prim).GetPrimvar("st").Get()[2], (50, 50))
        physics = UsdShade.Material.Define(stage, "/Ground/physicsMaterial")
        UsdPhysics.MaterialAPI.Apply(physics.GetPrim()).CreateStaticFrictionAttr(1.0)
        bindings.Bind(physics, materialPurpose="physics")
        self.assertEqual(bindings.ComputeBoundMaterial()[0].GetPath(), visual.GetPath())
        self.assertEqual(bindings.ComputeBoundMaterial(materialPurpose="physics")[0].GetPath(), physics.GetPath())
        self.assertTrue(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())

    def test_trimesh_is_static_flat_and_faces_up(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("USD is available in the Isaac container")
        stage = Usd.Stage.CreateInMemory()
        root, prim = ground.define_flat_trimesh(
            stage, "/Ground", (100, 100), (0, 0, ground.GROUND_HEIGHT))
        mesh = UsdGeom.Mesh(prim)
        self.assertEqual(list(mesh.GetFaceVertexCountsAttr().Get()), [3, 3])
        self.assertEqual(list(mesh.GetFaceVertexIndicesAttr().Get()), [0, 1, 2, 0, 2, 3])
        points = mesh.GetPointsAttr().Get()
        self.assertTrue(all(p[2] == 0 for p in points))
        self.assertGreater(((points[1] - points[0]) ^ (points[2] - points[0]))[2], 0)
        self.assertAlmostEqual(UsdGeom.Xform(root).GetLocalTransformation()[3][2], ground.GROUND_HEIGHT)
        self.assertTrue(UsdPhysics.CollisionAPI(prim).GetCollisionEnabledAttr().Get())
        self.assertEqual(UsdPhysics.MeshCollisionAPI(prim).GetApproximationAttr().Get(), "none")
        self.assertFalse(root.HasAPI(UsdPhysics.RigidBodyAPI))
        self.assertEqual(mesh.ComputeVisibility(), UsdGeom.Tokens.inherited)

    def test_only_floor_collision_disabled_and_mesh_kept(self):
        try:
            from pxr import Usd, UsdGeom, UsdPhysics
        except ImportError:
            self.skipTest("USD is available in the Isaac container")
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Kitchen").GetPrim()
        floor = UsdGeom.Mesh.Define(stage, "/Kitchen/" + ground.KITCHEN_FLOOR_PATH).GetPrim()
        wall = UsdGeom.Mesh.Define(stage, "/Kitchen/wall").GetPrim()
        for prim in (floor, wall):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        ground.disable_kitchen_floor_collision(root)
        self.assertFalse(UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Get())
        self.assertTrue(UsdPhysics.CollisionAPI(wall).GetCollisionEnabledAttr().Get())
        self.assertEqual(floor.GetTypeName(), "Mesh")
        self.assertNotEqual(UsdGeom.Imageable(floor).GetVisibilityAttr().Get(), "invisible")

    def test_missing_floor_fails_instead_of_disabling_other_colliders(self):
        try:
            from pxr import Usd, UsdGeom
        except ImportError:
            self.skipTest("USD is available in the Isaac container")
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Kitchen").GetPrim()
        with self.assertRaisesRegex(RuntimeError, "Expected Kitchen floor"):
            ground.disable_kitchen_floor_collision(root)

    def test_removed_kitchen_uses_remaining_floor_without_changing_table(self):
        from pxr import Usd, UsdGeom, UsdPhysics
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Kitchen").GetPrim()
        floor = UsdGeom.Xform.Define(stage, "/Kitchen/model_floor").GetPrim()
        table = UsdGeom.Mesh.Define(stage, "/Kitchen/model_table_03").GetPrim()
        for prim in (floor, table):
            UsdPhysics.CollisionAPI.Apply(prim).CreateCollisionEnabledAttr(True)
        path = ground.disable_kitchen_floor_collision(root, allow_removed_kitchen=True)
        self.assertEqual(path, "/Kitchen/model_floor")
        self.assertFalse(UsdPhysics.CollisionAPI(floor).GetCollisionEnabledAttr().Get())
        self.assertTrue(UsdPhysics.CollisionAPI(table).GetCollisionEnabledAttr().Get())

    def test_scene_without_visual_floor_can_use_independent_ground(self):
        from pxr import Usd, UsdGeom
        stage = Usd.Stage.CreateInMemory()
        root = UsdGeom.Xform.Define(stage, "/Kitchen").GetPrim()
        self.assertIsNone(ground.disable_kitchen_floor_collision(root, allow_removed_kitchen=True))


if __name__ == "__main__":
    unittest.main()
