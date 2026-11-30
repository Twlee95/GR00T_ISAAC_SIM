"""Use one visible physical floor, including scenes without a Kitchen floor."""

GROUND_HEIGHT = 0.04944496814423438
KITCHEN_FLOOR_PATH = "model_kitchen/body/floor/E_S_MM_100_5438671/P_7ac5103043f6fa8_01"


def define_flat_trimesh(stage, prim_path, size, translation=None, orientation=None):
    """Visible grid floor and static triangle collider at the same surface."""
    from pathlib import Path
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics, UsdShade

    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp().Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    if orientation is not None:
        x, y, z, w = orientation
        root.AddOrientOp().Set(Gf.Quatf(w, Gf.Vec3f(x, y, z)))
    x, y = size[0] / 2.0, size[1] / 2.0
    mesh = UsdGeom.Mesh.Define(stage, f"{prim_path}/CollisionMesh")
    mesh.CreatePointsAttr([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0)])
    mesh.CreateFaceVertexCountsAttr([3, 3])
    mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 0, 2, 3])
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr([(-x, -y, 0), (x, y, 0)])
    mesh.CreateVisibilityAttr(UsdGeom.Tokens.inherited)
    mesh.CreateDisplayColorAttr([(0.35, 0.35, 0.35)])
    # RTX needs a bound surface material: displayColor alone can render white.
    texture = Path(__file__).resolve().parents[3] / "assets/textures/sonic_floor_grid.png"
    if not texture.is_file():
        raise RuntimeError(f"Floor grid texture is missing: {texture}")
    uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar(
        "st", Sdf.ValueTypeNames.TexCoord2fArray, UsdGeom.Tokens.vertex)
    repeats_x, repeats_y = size[0] / 2.0, size[1] / 2.0
    uv.Set([(0, 0), (repeats_x, 0), (repeats_x, repeats_y), (0, repeats_y)])
    material = UsdShade.Material.Define(stage, f"{prim_path}/GridMaterial")
    surface = UsdShade.Shader.Define(stage, f"{prim_path}/GridMaterial/Surface")
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateOutput("surface", Sdf.ValueTypeNames.Token)
    surface.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(1.0)
    surface.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(0.0)
    surface.CreateInput("specularColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(0.0))
    surface.CreateInput("useSpecularWorkflow", Sdf.ValueTypeNames.Int).Set(1)
    reader = UsdShade.Shader.Define(stage, f"{prim_path}/GridMaterial/UV")
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateOutput("result", Sdf.ValueTypeNames.Float2)
    reader.CreateInput("varname", Sdf.ValueTypeNames.Token).Set("st")
    sampler = UsdShade.Shader.Define(stage, f"{prim_path}/GridMaterial/Texture")
    sampler.CreateIdAttr("UsdUVTexture")
    sampler.CreateOutput("rgb", Sdf.ValueTypeNames.Float3)
    sampler.CreateInput("file", Sdf.ValueTypeNames.Asset).Set(Sdf.AssetPath(str(texture)))
    sampler.CreateInput("sourceColorSpace", Sdf.ValueTypeNames.Token).Set("sRGB")
    for name in ("wrapS", "wrapT"):
        sampler.CreateInput(name, Sdf.ValueTypeNames.Token).Set("repeat")
    sampler.CreateInput("st", Sdf.ValueTypeNames.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    surface.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).ConnectToSource(sampler.ConnectableAPI(), "rgb")
    material.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
    UsdPhysics.CollisionAPI.Apply(mesh.GetPrim()).CreateCollisionEnabledAttr(True)
    # No convex approximation: PhysX cooks the authored triangles directly.
    UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("none")
    return root.GetPrim(), mesh.GetPrim()


def spawn_flat_trimesh(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.utils import bind_physics_material, get_current_stage

    stage = get_current_stage()
    if stage.GetPrimAtPath(prim_path).IsValid():
        raise RuntimeError(f"Ground collider already exists: {prim_path}")
    root, mesh = define_flat_trimesh(stage, prim_path, cfg.size, translation, orientation)
    if cfg.physics_material is not None:
        material_path = f"{prim_path}/physicsMaterial"
        cfg.physics_material.func(material_path, cfg.physics_material)
        bind_physics_material(str(mesh.GetPath()), material_path, stage=stage)
    print(f"[SONIC-ISAAC] Static flat trimesh floor: {cfg.size}; height={translation}", flush=True)
    return root


def disable_kitchen_floor_collision(root, *, allow_removed_kitchen=False):
    from pxr import UsdPhysics

    path = root.GetPath().AppendPath(KITCHEN_FLOOR_PATH)
    floor = root.GetStage().GetPrimAtPath(path)
    if not floor and allow_removed_kitchen:
        # Edited scenes may remove model_kitchen while retaining model_floor.
        # Its geometry stays visible; the independent flat trimesh is physical.
        path = root.GetPath().AppendPath("model_floor")
        floor = root.GetStage().GetPrimAtPath(path)
        if not floor:
            return None
    if not floor or not floor.HasAPI(UsdPhysics.CollisionAPI):
        raise RuntimeError(f"Expected Kitchen floor collider is missing: {path}")
    UsdPhysics.CollisionAPI(floor).CreateCollisionEnabledAttr(False)
    return str(path)


def spawn_visual_kitchen_floor(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd

    root = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    path = disable_kitchen_floor_collision(root, allow_removed_kitchen=True)
    print(f"[SONIC-ISAAC] Scene USD: {cfg.usd_path}", flush=True)
    if path:
        print(f"[SONIC-ISAAC] Kitchen floor visual only: {path}", flush=True)
    else:
        print("[SONIC-ISAAC] Kitchen floor removed; using the independent flat trimesh floor", flush=True)
    return root
