"""Path remapping is pure Python; no simulation, control or user assets needed."""

from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from repair_usd_asset_paths import local_path, prepare_layer, restore_empty_layer, rewrite_asset

try:
    from pxr import Sdf
except ImportError:
    Sdf = None


class AssetPathTests(unittest.TestCase):
    root = Path("/project/workspace")
    layer = root / "saved_usd/env1.usd"

    def test_legacy_path_and_duplicate_root(self):
        for prefix in ("../../isaac-sim/artvip_scenes/",
                       "../../isaac-sim/artvip_scenes/artvip_scenes/",
                       "/root/isaac-sim/artvip_scenes/"):
            self.assertEqual(rewrite_asset(prefix + "tables/model.usd", self.layer, self.root),
                             "../artvip_scenes/tables/model.usd")

    def test_legitimate_duplicate_directories_are_preserved(self):
        for path in ("../artvip_scenes/kitchen/kitchen/model.usd", "./usd/usd/model.usd",
                     "./item/potted_plant1/potted_plant1/model.usd"):
            self.assertEqual(rewrite_asset(path, self.layer, self.root), path)

    def test_legacy_rewrite_retains_real_kitchen_directory(self):
        self.assertEqual(rewrite_asset("../../isaac-sim/artvip_scenes/kitchen/kitchen/model.usd",
                                       self.layer, self.root),
                         "../artvip_scenes/kitchen/kitchen/model.usd")

    def test_existing_workspace_absolute_paths_become_relative(self):
        for path in ("/root/workspace/saved_usd/object.usd",
                     "/project/workspace/saved_usd/object.usd"):
            self.assertEqual(rewrite_asset(path, self.layer, self.root), "object.usd")

    def test_camera_copy_is_workspace_relative(self):
        value = "file:/home/taewon/isaacsim/kit/resources/models/camera/camera.usd"
        self.assertEqual(rewrite_asset(value, self.layer, self.root), "shared_assets/camera.usd")

    def test_verified_rock_textures_use_the_existing_backup_directory(self):
        layer = self.root / "saved_usd/rock/namaqualand_boulder_05_4k.usdc"
        value = "./textures/namaqualand_boulder_05_nor_gl_4k.exr"
        self.assertEqual(rewrite_asset(value, layer, self.root),
                         "exr_backup/namaqualand_boulder_05_nor_gl_4k.exr")
        # A similarly named texture in another asset must not be changed.
        self.assertEqual(rewrite_asset(value, self.layer, self.root), value)

    def test_unknown_missing_asset_is_not_replaced_with_another_object(self):
        self.assertEqual(rewrite_asset("./pt3.usd", self.layer, self.root), "./pt3.usd")

    def test_network_and_unrelated_paths_are_untouched(self):
        for value in ("https://server/isaac-sim/artvip_scenes/model.usd", "omniverse://host/model.usd",
                      "file://another-host/model.usd", "OmniPBR.mdl", ""):
            self.assertEqual(rewrite_asset(value, self.layer, self.root), value)

    def test_file_url_and_windows_slashes(self):
        self.assertEqual(local_path("file:///project/a%20b.usd"), "/project/a b.usd")
        self.assertEqual(local_path("..\\textures\\a.png"), "../textures/a.png")

    def test_cannot_escape_workspace(self):
        with self.assertRaises(ValueError):
            rewrite_asset("/root/workspace/../../etc/passwd", self.layer, self.root)

    def test_idempotent_and_same_layout_on_host_and_container(self):
        old = "../../isaac-sim/artvip_scenes/tables/model.usd"
        new = rewrite_asset(old, self.layer, self.root)
        self.assertEqual(rewrite_asset(new, self.layer, self.root), new)
        self.assertEqual((self.layer.parent / new).resolve(), self.root / "artvip_scenes/tables/model.usd")
        docker_root = Path("/root/workspace")
        self.assertEqual((docker_root / "saved_usd" / new).resolve(),
                         docker_root / "artvip_scenes/tables/model.usd")


@unittest.skipIf(Sdf is None, "Run with Isaac USD libraries for integration tests")
class UsdLayerPathTests(unittest.TestCase):
    def test_recovery_is_verified_and_copy_has_an_independent_inode(self):
        with tempfile.TemporaryDirectory() as temporary:
            parent = Path(temporary)
            workspace = parent / "workspace"
            folder = workspace / "saved_usd"
            folder.mkdir(parents=True)
            backup = parent / "incident"
            backup.mkdir()
            source = parent / "original.usd"
            layer = Sdf.Layer.CreateNew(str(source))
            prim = Sdf.CreatePrimInLayer(layer, "/World/model_kitchen")
            prim.payloadList.prependedItems = [Sdf.Payload(
                "../../isaac-sim/artvip_scenes/kitchen/kitchen/model.usd")]
            layer.Save()
            target = folder / "scene.usd"
            target.touch()
            report = restore_empty_layer(target, source, workspace, backup)
            recovered = Path(report["gui_copy"])
            self.assertGreater(target.stat().st_size, 0)
            self.assertNotEqual(target.stat().st_ino, recovered.stat().st_ino)
            restored = Sdf.Layer.FindOrOpen(str(target))
            self.assertEqual(restored.GetPrimAtPath("/World/model_kitchen").payloadList.prependedItems[0].assetPath,
                             "../artvip_scenes/kitchen/kitchen/model.usd")
            recovered.write_bytes(b"")
            self.assertGreater(target.stat().st_size, 0)

    def test_recovery_never_overwrites_nonempty_work(self):
        with tempfile.TemporaryDirectory() as temporary:
            workspace = Path(temporary)
            target = workspace / "nonempty.usd"
            target.write_bytes(b"keep this work")
            with self.assertRaisesRegex(ValueError, "nonempty"):
                restore_empty_layer(target, workspace / "missing-backup.usd", workspace, workspace)
            self.assertEqual(target.read_bytes(), b"keep this work")

    def test_all_list_ops_and_shader_assets_keep_non_path_fields(self):
        source = Sdf.Layer.CreateAnonymous("repair-test.usda")
        prim = Sdf.CreatePrimInLayer(source, "/World/mesh")
        old = "../../isaac-sim/artvip_scenes/tables/model.usd"
        deleted = "../../isaac-sim/artvip_scenes/tables/old.usd"
        prim.payloadList.prependedItems = [Sdf.Payload(old, "/Geometry", Sdf.LayerOffset(2, 3))]
        prim.payloadList.deletedItems = [Sdf.Payload(deleted)]
        prim.customData = {"keep": "unchanged"}
        shader = Sdf.AttributeSpec(prim, "shader:sourceAsset", Sdf.ValueTypeNames.Asset)
        shader.default = Sdf.AssetPath("../../isaac-sim/artvip_scenes/materials/Glass.mdl")
        clone, edits = prepare_layer(source, Path("/project/workspace/saved_usd/env1.usd"),
                                     Path("/project/workspace"))
        updated = clone.GetPrimAtPath("/World/mesh")
        active = updated.payloadList.prependedItems[0]
        self.assertEqual(active.assetPath, "../artvip_scenes/tables/model.usd")
        self.assertEqual(active.primPath, Sdf.Path("/Geometry"))
        self.assertEqual(active.layerOffset, Sdf.LayerOffset(2, 3))
        self.assertEqual(updated.payloadList.deletedItems[0].assetPath,
                         "../artvip_scenes/tables/old.usd")
        self.assertEqual(clone.GetAttributeAtPath("/World/mesh.shader:sourceAsset").default.path,
                         "../artvip_scenes/materials/Glass.mdl")
        self.assertEqual(dict(updated.customData), {"keep": "unchanged"})
        self.assertEqual(len(edits), 3)
        self.assertEqual(prim.payloadList.prependedItems[0].assetPath, old)


if __name__ == "__main__":
    unittest.main()
