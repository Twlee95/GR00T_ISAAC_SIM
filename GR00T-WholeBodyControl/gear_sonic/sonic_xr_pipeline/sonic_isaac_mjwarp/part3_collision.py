"""Collision proxies fitted to Part3_clean_convex.usd in local millimeters."""

from pathlib import Path

import numpy as np


PART3_CAD_METERS_PER_UNIT = 0.001
PART3_HANDLE_RISE_M = 0.020
PART3_BASE_Z_MM = 5.0
# Grasp rod diameter in simulation meters (after the spawn scale). The CAD rod
# is 10 mm (radius 5 in CAD units), i.e. 11.5 mm at the task's 1.15 scale.
PART3_HANDLE_DIAMETER_M = 0.020
_CAD_HANDLE_RADIUS_MM = 5.0
_HANDLE_X_MM = 95.0
_HANDLE_Z_MM = -38.0
_BODY_TOP_Z_MM = -50.0
_REFERENCE_MASS_KG = 3.0
PART3_TOP_RISE_M = PART3_HANDLE_RISE_M * (
    (PART3_BASE_Z_MM - _BODY_TOP_Z_MM) / (PART3_BASE_Z_MM - _HANDLE_Z_MM)
)


def _add_raised_handles(root, meters_per_unit, physics_material):
    from pxr import Gf, UsdGeom, UsdPhysics, UsdShade

    stage = root.GetStage()
    path = root.GetPath()

    # The task places Part3 upside down in CAD coordinates: local −Z is up.
    rise = PART3_HANDLE_RISE_M / meters_per_unit
    handle_z = _HANDLE_Z_MM - rise
    radius = 0.5 * PART3_HANDLE_DIAMETER_M / meters_per_unit
    thicken = radius / _CAD_HANDLE_RADIUS_MM
    for name, sign, scope in (("HandleLeft", -1, "Body_00"), ("HandleRight", 1, "Body_01")):
        # Body_00/Body_01 hold only the rod (side + two caps), axis along Y
        # through (x, z) = (sign*95, -38) in CAD units. Thicken it about that
        # axis, then raise it with the tabs.
        axis = Gf.Vec3d(sign * _HANDLE_X_MM, 0.0, _HANDLE_Z_MM)
        visual_faces = stage.GetPrimAtPath(path.AppendPath(f"Bodies/{scope}/Meshes")).GetChildren()
        for face in visual_faces:
            xform = UsdGeom.Xformable(face)
            xform.AddTranslateOp(opSuffix="sonic_handle_rise").Set(Gf.Vec3d(0, 0, -rise))
            xform.AddTranslateOp(opSuffix="sonic_handle_axis").Set(axis)
            xform.AddScaleOp(opSuffix="sonic_handle_thicken").Set(Gf.Vec3f(thicken, 1.0, thicken))
            xform.AddTranslateOp(opSuffix="sonic_handle_axis_inv").Set(-axis)

        # 130 mm CAD rod length; diameter PART3_HANDLE_DIAMETER_M in simulation.
        handle = UsdGeom.Cylinder.Define(stage, path.AppendChild(name))
        handle.CreateAxisAttr(UsdGeom.Tokens.y)
        handle.CreateRadiusAttr(radius)
        handle.CreateHeightAttr(130.0)
        handle.AddTranslateOp().Set(Gf.Vec3d(sign * _HANDLE_X_MM, 0.0, handle_z))
        handle.CreateVisibilityAttr(UsdGeom.Tokens.invisible)
        UsdPhysics.CollisionAPI.Apply(handle.GetPrim())
        UsdShade.MaterialBindingAPI.Apply(handle.GetPrim()).Bind(physics_material, materialPurpose="physics")


def _update_mass_properties(root, meters_per_unit, stretch, offset):
    from pxr import Gf, UsdPhysics

    # Approximate the reference assembly as stretched about the base. The
    # narrow rods translate with the tabs and retain their cross-sections.
    mass = UsdPhysics.MassAPI(root)
    mass_ratio = mass.GetMassAttr().Get() / _REFERENCE_MASS_KG
    original_axes = Gf.Quatd(0.70710516, Gf.Vec3d(0.0000129813, -0.70710838, 0.0000110806))
    rotation = np.asarray(Gf.Matrix3d(Gf.Rotation(original_axes)))
    inertia = rotation.T @ np.diag([0.00866639335, 0.00556814484, 0.00448579853]) @ rotation
    second_moment = 0.5 * np.trace(inertia) * np.eye(3) - inertia
    scale = np.array([1.0, 1.0, stretch]) * (meters_per_unit / PART3_CAD_METERS_PER_UNIT)
    second_moment *= mass_ratio * scale[:, None] * scale[None, :]
    moments, axes = np.linalg.eigh(np.trace(second_moment) * np.eye(3) - second_moment)
    axes[:, -1] *= np.linalg.det(axes)
    principal_axes = Gf.Matrix3d(*axes.T.ravel()).ExtractRotation().GetQuat()

    mass.CreateCenterOfMassAttr(Gf.Vec3f(0.000408243, 0.0000590468, -18.2856005 * stretch + offset))
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments))
    mass.CreatePrincipalAxesAttr(Gf.Quatf(principal_axes.GetReal(), Gf.Vec3f(principal_axes.GetImaginary())))


def spawn_part3(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Spawn Part3 with its body and collision compound stretched to the handles."""
    from isaaclab.sim.spawners.from_files import spawn_from_usd
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdShade

    root = spawn_from_usd(prim_path, cfg, translation, orientation, **kwargs)
    stage = root.GetStage()
    path = root.GetPath()
    handle_material = UsdShade.Material(stage.GetPrimAtPath(path.AppendChild("PhysMat")))
    if not handle_material:
        raise RuntimeError("Part3's handle physics material is missing")
    for prim in Usd.PrimRange(root):
        if prim.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.CollisionAPI(prim).CreateCollisionEnabledAttr(False)

    meters_per_unit = cfg.scale[0] if cfg.scale else PART3_CAD_METERS_PER_UNIT
    stretch = 1.0 + PART3_HANDLE_RISE_M / (meters_per_unit * (PART3_BASE_Z_MM - _HANDLE_Z_MM))
    offset = PART3_BASE_Z_MM * (1.0 - stretch)
    _update_mass_properties(root, meters_per_unit, stretch, offset)

    compound = UsdGeom.Xform.Define(stage, path.AppendChild("CompoundColliders"))
    collider_asset = Path(__file__).resolve().parents[3] / "assets" / "part3_compound_colliders.usda"
    if not collider_asset.is_file() or not compound.GetPrim().GetReferences().AddReference(str(collider_asset)):
        raise RuntimeError(f"Could not load the Part3 colliders from {collider_asset}")
    compound.CreateVisibilityAttr(UsdGeom.Tokens.invisible)

    visual_body = stage.GetPrimAtPath(path.AppendPath("Bodies/Body_02/Meshes/Merged"))
    for prim in (visual_body, compound.GetPrim()):
        xform = UsdGeom.Xformable(prim)
        xform.AddTranslateOp(opSuffix="sonic_body_stretch").Set(Gf.Vec3d(0, 0, offset))
        xform.AddScaleOp(opSuffix="sonic_body_stretch").Set(Gf.Vec3f(1, 1, stretch))

    _add_raised_handles(root, meters_per_unit, handle_material)
    return root
