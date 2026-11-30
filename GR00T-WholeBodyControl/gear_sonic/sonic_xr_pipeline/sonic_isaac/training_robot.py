"""Compatibility with the SONIC training importer's cylinder-to-capsule option."""


def convert_collision_cylinders(stage):
    from pxr import Usd, UsdGeom, UsdPhysics

    converted = []
    for prim in list(stage.Traverse()):
        if prim.IsA(UsdGeom.Cylinder) and prim.HasAPI(UsdPhysics.CollisionAPI):
            cylinder = UsdGeom.Cylinder(prim)
            height = cylinder.GetHeightAttr().Get()
            radius = cylinder.GetRadiusAttr().Get()
            axis = cylinder.GetAxisAttr().Get()
            capsule = UsdGeom.Capsule.Define(stage, prim.GetPath())
            capsule.CreateHeightAttr(height)
            capsule.CreateRadiusAttr(radius)
            capsule.CreateAxisAttr(axis)
            capsule.CreateExtentAttr(UsdGeom.Boundable.ComputeExtentFromPlugins(capsule, Usd.TimeCode.Default()))
            converted.append(str(prim.GetPath()))
    return converted


def flatten_rigid_body_paths(stage):
    """Keep link poses/joint targets while exposing sibling links to Isaac sensors."""
    from pxr import Usd, UsdGeom, UsdPhysics

    stage = Usd.Stage.Open(stage.Flatten())
    root = stage.GetDefaultPrim()
    cache = UsdGeom.XformCache()
    root_inverse = cache.GetLocalToWorldTransform(root).GetInverse()
    bodies = [(prim.GetPath(), prim.GetName(), cache.GetLocalToWorldTransform(prim) * root_inverse)
              for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    if len({name for _, name, _ in bodies}) != len(bodies):
        raise RuntimeError("Training robot has duplicate rigid body names")
    for old_path, name, transform in sorted(bodies, key=lambda body: str(body[0]).count("/"), reverse=True):
        target = root.GetPath().AppendChild(name)
        if old_path != target:
            editor = Usd.NamespaceEditor(stage)
            editor.MovePrimAtPath(old_path, target)
            if not editor.CanApplyEdits():
                raise RuntimeError(f"Cannot move training robot link: {old_path}")
            editor.ApplyEdits()
        xform = UsdGeom.Xformable(stage.GetPrimAtPath(target))
        xform.ClearXformOpOrder()
        xform.AddTransformOp(opSuffix="sonic_flatten").Set(transform)
    return stage


def validate_teleop_articulation(stage, expected_joint_names):
    """Reject a fixed-finger import before Isaac or DDS can silently omit hands."""
    from pxr import UsdPhysics

    expected = set(expected_joint_names)
    joints = [prim for prim in stage.Traverse() if prim.IsA(UsdPhysics.RevoluteJoint)]
    actual = {prim.GetName() for prim in joints}
    bodies = [prim for prim in stage.Traverse() if prim.HasAPI(UsdPhysics.RigidBodyAPI)]
    if actual != expected or len(joints) != len(expected):
        raise RuntimeError(
            "SONIC teleop joint mismatch: "
            f"missing={sorted(expected - actual)}, unexpected={sorted(actual - expected)}; "
            f"got {len(joints)} movable joints, expected {len(expected)}"
        )
    if len(bodies) != len(expected) + 1:
        raise RuntimeError(
            f"SONIC teleop rigid body mismatch: got {len(bodies)}, expected {len(expected) + 1}"
        )


def filter_internal_hand_collisions(stage):
    """Exclude only the palm/thumb-base assembly overlap on each hand."""
    from pxr import Usd, UsdPhysics

    root = stage.GetDefaultPrim().GetPath()
    pairs = []
    for side in ("left", "right"):
        wrist = stage.GetPrimAtPath(root.AppendChild(f"{side}_wrist_yaw_link"))
        thumb = stage.GetPrimAtPath(root.AppendChild(f"{side}_hand_thumb_1_link"))
        if (not wrist or not thumb or not wrist.HasAPI(UsdPhysics.RigidBodyAPI)
                or not thumb.HasAPI(UsdPhysics.RigidBodyAPI)):
            raise RuntimeError(f"Missing {side} hand rigid links for internal collision filtering")
        palms = [prim for prim in Usd.PrimRange(wrist)
                 if prim.HasAPI(UsdPhysics.CollisionAPI)
                 and prim.GetName().startswith(f"{side}_hand_palm_link")]
        thumbs = [prim for prim in Usd.PrimRange(thumb)
                  if prim.HasAPI(UsdPhysics.CollisionAPI)]
        if len(palms) != 1 or len(thumbs) != 1:
            raise RuntimeError(
                f"Unexpected {side} hand collision shapes: {len(palms)} palms, {len(thumbs)} thumb bases"
            )
        # The palm and thumb_1 collision hulls overlap inside the mechanical
        # assembly even at the open pose. They generate a large
        # internal contact force that prevents thumb return. Keep every other
        # self-contact, including other fingers, and all external contacts.
        filtered = UsdPhysics.FilteredPairsAPI.Apply(palms[0])
        filtered.CreateFilteredPairsRel().AddTarget(thumbs[0].GetPath())
        pairs.append((str(palms[0].GetPath()), str(thumbs[0].GetPath())))
    return pairs


def spawn_training_robot(prim_path, cfg, translation=None, orientation=None, **kwargs):
    from pxr import Usd
    from isaaclab.sim.converters import UrdfConverter
    from isaaclab.sim.spawners.from_files.from_files import spawn_from_usd
    from isaaclab.sim.spawners.from_files.from_files_cfg import UsdFileCfg
    from .dds_bridge import BODY_JOINT_NAMES, LEFT_HAND_JOINT_NAMES, RIGHT_HAND_JOINT_NAMES

    loader = UrdfConverter(cfg)
    stage = flatten_rigid_body_paths(Usd.Stage.Open(loader.usd_path))
    convert_collision_cylinders(stage)
    validate_teleop_articulation(stage, BODY_JOINT_NAMES + LEFT_HAND_JOINT_NAMES + RIGHT_HAND_JOINT_NAMES)
    filter_internal_hand_collisions(stage)
    for side in ("left", "right"):
        count = sum(1 for prim in stage.Traverse()
                    if prim.GetTypeName() == "Capsule"
                    and f"/{side}_ankle_roll_link/" in str(prim.GetPath()))
        if count != 7:
            raise RuntimeError(f"SONIC training foot collision mismatch: {side} has {count} capsules, expected 7")
    stage.GetRootLayer().Export(loader.usd_path)
    print("[SONIC-ISAAC] Training G1 teleop URDF: 43 movable joints (29 body + 14 Dex3), "
          "44 rigid bodies; 7 collision capsules per foot", flush=True)
    usd_cfg = UsdFileCfg(
        usd_path=loader.usd_path,
        rigid_props=cfg.rigid_props,
        articulation_props=cfg.articulation_props,
        collision_props=cfg.collision_props,
        activate_contact_sensors=cfg.activate_contact_sensors,
    )
    return spawn_from_usd(prim_path, usd_cfg, translation, orientation, **kwargs)
