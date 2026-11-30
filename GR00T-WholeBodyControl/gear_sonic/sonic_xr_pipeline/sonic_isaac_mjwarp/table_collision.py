"""Collision boxes fitted to the visible legs and apron of the Part3 table."""

from itertools import product

import numpy as np


# Lower the tabletop by this much (0.674 m -> 0.604 m above the floor) by
# shortening the table along its vertical axis about the table origin.
TABLE_LOWER_M = 0.07
_TABLE = "model_table_03"
_TABLETOP = "model_table_03/E_body_1/E_part2_3/P_643f8d87c8bfe86e"


def _tabletop_top(stage, root):
    from pxr import UsdGeom

    tabletop = UsdGeom.Mesh(stage.GetPrimAtPath(root.GetPath().AppendPath(_TABLETOP)))
    if not tabletop:
        raise RuntimeError(f"Expected the tabletop mesh at {root.GetPath().AppendPath(_TABLETOP)}")
    to_root, _ = UsdGeom.XformCache().ComputeRelativeTransform(tabletop.GetPrim(), root)
    return max(to_root.Transform(p)[2] for p in tabletop.GetPointsAttr().Get())


def lower_table(stage):
    """Scale the table's vertical axis so its top drops by TABLE_LOWER_M.

    Edits the stage's current edit target; callers that must not touch the
    source file edit a flattened copy or the session layer.
    """
    from pxr import Gf, UsdGeom

    root = stage.GetDefaultPrim()
    table = stage.GetPrimAtPath(root.GetPath().AppendChild(_TABLE))
    scale_ops = [op for op in UsdGeom.Xformable(table).GetOrderedXformOps()
                 if op.GetOpType() == UsdGeom.XformOp.TypeScale]
    if not table or len(scale_ops) != 1:
        raise RuntimeError(f"Expected one scale op on {root.GetPath().AppendChild(_TABLE)}")
    table_to_root, _ = UsdGeom.XformCache().ComputeRelativeTransform(table, root)
    origin = table_to_root.ExtractTranslation()[2]
    before = _tabletop_top(stage, root)
    factor = 1.0 - TABLE_LOWER_M / (before - origin)
    sx, sy, sz = scale_ops[0].Get()
    scale_ops[0].Set(Gf.Vec3f(sx, sy, sz * factor))
    after = _tabletop_top(stage, root)
    if abs((before - after) - TABLE_LOWER_M) > 1e-5:
        raise RuntimeError(f"Table lowering check failed: top {before:.5f} -> {after:.5f}")
    return {"top_before": before, "top_after": after, "z_scale": sz * factor}


def tabletop_height(workcell):
    """Read the tabletop in the workcell pose used to spawn the CPU scene."""
    from pxr import Gf, Usd, UsdGeom

    stage = Usd.Stage.Open(workcell.spawn.usd_path)
    # Same lowering as the spawned trial copy, on this stage's private session
    # layer so the shared in-memory source layer is never modified.
    stage.SetEditTarget(stage.GetSessionLayer())
    lower_table(stage)
    root = stage.GetDefaultPrim()
    tabletop_path = root.GetPath().AppendPath(_TABLETOP)
    tabletop = UsdGeom.Mesh(stage.GetPrimAtPath(tabletop_path))
    if not tabletop:
        raise RuntimeError(f"Expected the tabletop mesh at {tabletop_path}")

    cache = UsdGeom.XformCache()
    tabletop_to_root, _ = cache.ComputeRelativeTransform(tabletop.GetPrim(), root)
    root_scale = Gf.Transform(cache.GetLocalToWorldTransform(root)).GetScale()
    pose = Gf.Transform()
    pose.SetScale(Gf.Vec3d(*(workcell.spawn.scale or root_scale)))
    x, y, z, w = workcell.init_state.rot
    pose.SetRotation(Gf.Rotation(Gf.Quatd(w, Gf.Vec3d(x, y, z))))
    pose.SetTranslation(Gf.Vec3d(*workcell.init_state.pos))
    tabletop_to_world = tabletop_to_root * pose.GetMatrix()
    return max(tabletop_to_world.Transform(p)[2] for p in tabletop.GetPointsAttr().Get())


def replace_table_frame_collider(table):
    from pxr import Gf, UsdGeom, UsdPhysics

    stage = table.GetStage()
    frame_path = table.GetPath().AppendPath("E_body_1/E_part1_2/P_6d276fd2113aa06e")
    frame = UsdGeom.Mesh(stage.GetPrimAtPath(frame_path))
    collision = UsdPhysics.CollisionAPI(frame.GetPrim())
    if not frame or not collision:
        raise RuntimeError(f"Expected the table frame mesh collider at {frame_path}")

    to_table, _ = UsdGeom.XformCache().ComputeRelativeTransform(frame.GetPrim(), table)
    points = np.asarray([to_table.Transform(point) for point in frame.GetPointsAttr().Get()])
    lower, upper = points.min(axis=0), points.max(axis=0)
    center = (lower + upper) / 2.0
    parts = UsdGeom.Xform.Define(stage, table.GetPath().AppendChild("CpuFrameColliders"))
    parts.CreateVisibilityAttr(UsdGeom.Tokens.invisible)

    def add_box(name, low, high):
        box = UsdGeom.Cube.Define(stage, parts.GetPath().AppendChild(name))
        box.CreateSizeAttr(1.0)
        box.AddTranslateOp().Set(Gf.Vec3d(*((high + low) / 2.0)))
        box.AddScaleOp().Set(Gf.Vec3f(*(high - low)))
        UsdPhysics.CollisionAPI.Apply(box.GetPrim())

    # Fit each shaft below the apron. Extend its top into the rails.
    shafts = points[points[:, 2] < center[2]]
    for index, sides in enumerate(product((False, True), repeat=2)):
        leg = shafts[((shafts[:, :2] >= center[:2]) == sides).all(axis=1)]
        low, high = leg.min(axis=0), leg.max(axis=0)
        high[2] = upper[2]
        add_box(f"Leg_{index}", low, high)

    # Mid-span samples give each rail's cross-section away from its corner.
    for axis in (0, 1):
        across = 1 - axis
        middle = np.abs(points[:, axis] - center[axis]) < (upper[axis] - lower[axis]) / 4.0
        for side in (0, 1):
            rail = points[middle & ((points[:, across] >= center[across]) == side)]
            low, high = rail.min(axis=0), rail.max(axis=0)
            low[axis], high[axis] = lower[axis], upper[axis]
            add_box(f"Apron_{axis}_{side}", low, high)

    collision.CreateCollisionEnabledAttr(False)
