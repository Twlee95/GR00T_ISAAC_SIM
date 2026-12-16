"""RT758 RB-Y1 assembly workbench for the SONIC G1 MuJoCo simulator (``--scene rt758``).

The fixture, blocks and randomized layout follow the course repository
(github.com/yuri7579/RT758-RBY1-Assembly, ``sim/``):

* ``scene.py``  : tabletop, legs, zone outlines, collection bin, ArUco jig,
                  contact material and per-shape contact/rest offsets.
* ``layout.py`` : tabletop height, pickup zones, bin and the resting-pose sampler.
* ``rig.py``    : marker centers and marker side length.
* ``blocks/<shape>_<peg|socket>/part.urdf`` and STL files: block mass,
                  inertia, visual mesh and convex collision pieces.

Course coordinates are the RB-Y1 base frame (+X forward, +Y left, +Z up, m).
That frame is placed in the world rotated +90 deg about Z, so its +X matches
the SONIC G1 start heading (``DEMO_FORWARD_ROT_XYZW``, facing world +Y).
G1 stands at the RB-Y1 base origin of that frame; RB-Y1 itself is not used.
No module from the course repository is imported (its ``layout.py`` needs scipy).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import MISSING
from itertools import product
import json
from math import pi
import os
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np

from isaaclab.sim.spawners.spawner_cfg import RigidObjectSpawnerCfg, SpawnerCfg
from isaaclab.sim.utils import clone
from isaaclab.utils import configclass


DEFAULT_RT758_ROOT = "/root/workspace/RT758-RBY1-Assembly"

# --- course values (source file noted per constant) -------------------------
COURSE_TABLE_Z = 0.780                                              # layout.TABLE
# SONIC G1 modification: RB-Y1 shoulders (model.urdf arm_0, 1.370 m) sit ~0.30 m above
# G1's (~1.07 m); the whole workbench (top, legs, zones, bin, markers, parts) is lowered
# by 80 mm to a 0.700 m tabletop (user choice).
# SONIC_RT758_TABLE_DROP_MM=0 restores the course height.
TABLE_DROP_M = float(os.environ.get("SONIC_RT758_TABLE_DROP_MM", "80")) / 1000.0
TABLE_Z = COURSE_TABLE_Z - TABLE_DROP_M
PICKUP = {"peg": (0.280, 0.580, -0.370, -0.040),                    # layout.PICKUP
          "socket": (0.280, 0.580, 0.040, 0.370)}
BIN_CENTER = (0.705, 0.0)                                           # layout.BIN_CENTER
BIN_SIZE = (0.220, 0.360)                                           # layout.BIN_SIZE
TAG_SIDE = 0.056                                                    # rig.TAG_SIDE
# --- SONIC G1 modification: pick-and-place side table + place bin (not in the course) ----
# A second table of the same size (0.61 x 0.88 m top, same height and legs) stands directly
# beside the workbench on the robot's LEFT (course +Y; the G1 faces course +X). On it sits a
# copy of the course bin (same size BIN_SIZE, same 46 mm walls, same colour) as the place
# target. Course-frame metres. Off by default (user choice 2026-11-30: back to the single course
# workbench); SONIC_RT758_SIDE_TABLE=1 brings the side/corner tables and their bin back.
SIDE_TABLE_ENABLED = os.environ.get("SONIC_RT758_SIDE_TABLE", "0") != "0"
# The middle (in-line) side table between the workbench and the corner table is not created by
# default; the corner table and its bin keep their positions (they are defined from SIDE_TABLE_CENTER).
# SONIC_RT758_MIDDLE_TABLE=1 puts it back.
MIDDLE_TABLE_ENABLED = os.environ.get("SONIC_RT758_MIDDLE_TABLE", "0") == "1"
TABLE_CENTER_X, TABLE_SIZE_X, TABLE_SIZE_Y = 0.57, 0.61, 0.88       # Table/top above
SIDE_TABLE_CENTER = (TABLE_CENTER_X, TABLE_SIZE_Y)                  # edge to edge with the workbench (y 0.44..1.32)
# Corner table (L layout): a third table of the same size, turned 90 deg (0.88 m along course X,
# 0.61 m along Y), attached to the robot-side edge (x 0.265 m) of the side table at its left end,
# so the overall width stays that of the two tables (y -0.44..1.32 m). It runs back toward the
# robot (x 0.265 -> -0.615 m) over y 0.71..1.32 m. The place bin sits on it, 40 mm from its
# inner (robot-side, low-y) edge. SONIC_RT758_CORNER_TABLE=0 removes it and puts the bin back
# on the side table.
CORNER_TABLE_ENABLED = os.environ.get("SONIC_RT758_CORNER_TABLE", "1") != "0"
CORNER_TABLE_CENTER = (TABLE_CENTER_X - TABLE_SIZE_X / 2 - TABLE_SIZE_Y / 2,
                       SIDE_TABLE_CENTER[1] + TABLE_SIZE_Y / 2 - TABLE_SIZE_X / 2)   # (-0.175, 1.015)
# On the corner table the bin is turned 90 deg (360 mm along X, 220 mm along Y) so its long side
# runs along the table. SONIC_RT758_SIDE_BIN_ROT90=0 keeps the course orientation.
SIDE_BIN_ROT90 = CORNER_TABLE_ENABLED and os.environ.get("SONIC_RT758_SIDE_BIN_ROT90", "1") != "0"
SIDE_BIN_SIZE = (BIN_SIZE[1], BIN_SIZE[0]) if SIDE_BIN_ROT90 else BIN_SIZE
_SIDE_BIN_DEFAULT_MM = ((CORNER_TABLE_CENTER[0] * 1000.0,
                         (CORNER_TABLE_CENTER[1] - TABLE_SIZE_X / 2 + 0.040 + SIDE_BIN_SIZE[1] / 2) * 1000.0)
                        if CORNER_TABLE_ENABLED else (420.0, 850.0))
SIDE_BIN_CENTER = (float(os.environ.get("SONIC_RT758_SIDE_BIN_X_MM", str(_SIDE_BIN_DEFAULT_MM[0]))) / 1000.0,
                   float(os.environ.get("SONIC_RT758_SIDE_BIN_Y_MM", str(_SIDE_BIN_DEFAULT_MM[1]))) / 1000.0)
# The course bin on the front workbench (BIN_CENTER) is on by default (user choice 2026-11-30,
# single course workbench). SONIC_RT758_FRONT_BIN=0 removes it.
FRONT_BIN_ENABLED = os.environ.get("SONIC_RT758_FRONT_BIN", "1") == "1"
# The 8 ArUco markers (course camera calibration jig, visual only, no colliders) are created by
# default (user choice 2026-11-30, single course workbench). SONIC_RT758_ARUCO=0 removes them.
ARUCO_ENABLED = os.environ.get("SONIC_RT758_ARUCO", "1") == "1"
_MARK_Z = 0.782 - TABLE_DROP_M                                     # rig.MARKS z (0.782) lowered with the table
MARKS = {0: (0.33, -0.406, _MARK_Z), 1: (0.49, -0.406, _MARK_Z), 2: (0.68, -0.285, _MARK_Z),   # rig.MARKS
         3: (0.33, 0.406, _MARK_Z), 4: (0.49, 0.406, _MARK_Z), 5: (0.68, 0.285, _MARK_Z),
         6: (0.34, 0.0, _MARK_Z), 7: (0.50, 0.0, _MARK_Z)}
STATIC_FRICTION, COURSE_DYNAMIC_FRICTION, RESTITUTION = 0.65, 0.48, 0.02   # scene.build material
# MuJoCo has a single sliding friction coefficient and Newton takes it from dynamicFriction
# (newton import_usd.py: mu=material.dynamicFriction), so the course static 0.65 was dropped.
# SONIC choice: author the static value as the MuJoCo coefficient. SONIC_RT758_FRICTION=0.48 restores.
DYNAMIC_FRICTION = float(os.environ.get("SONIC_RT758_FRICTION", str(STATIC_FRICTION)))
CONTACT_OFFSET_M, REST_OFFSET_M = 0.00025, 0.0                      # scene.contact
HULL_VERTEX_LIMIT, HULL_MIN_THICKNESS_M = 128, 0.00005              # scene.workpiece

# --- SONIC G1 modification (not in the course) --------------------------------
# Peg base (blue body, part.urdf collision c00: 72 x 54 x 21 mm, z 0..21) is extended
# downward (-z) to this height so Dex3 has more to grasp; pin, tip and socket fit are
# unchanged. Mass/COM/inertia include the extension as solid course material
# (COURSE_DENSITY_KG_M3). Default 21 = course geometry (user choice 2026-11-30, was 54);
# SONIC_RT758_PEG_BASE_MM=54 brings the extended base back.
COURSE_PEG_BASE_HEIGHT_M = 0.021                                    # part.urdf c00 box z
PEG_BASE_HEIGHT_M = float(os.environ.get("SONIC_RT758_PEG_BASE_MM", "21")) / 1000.0
PEG_BASE_EXTENSION_M = max(0.0, PEG_BASE_HEIGHT_M - COURSE_PEG_BASE_HEIGHT_M)
# Socket (orange, 84 x 66 x 39 mm, floor box c00 z 0..6) is extended downward the same way to
# this total height; top face, bore depth and fit are unchanged. Its mass stays the URDF mass
# (then BLOCK_MASS_SCALE); only COM/inertia include the extension. Default 39 = course geometry
# (user choice 2026-11-30, was 54); SONIC_RT758_SOCKET_MM=54 brings the extension back.
COURSE_SOCKET_HEIGHT_M = 0.039                                      # _1_blocks.py sections z 0..39
SOCKET_HEIGHT_M = float(os.environ.get("SONIC_RT758_SOCKET_MM", "39")) / 1000.0
SOCKET_EXTENSION_M = max(0.0, SOCKET_HEIGHT_M - COURSE_SOCKET_HEIGHT_M)
COURSE_DENSITY_KG_M3 = 1180.0                                       # sim/_1_blocks.py DENSITY
# Mass/inertia multiplier for every block, peg (after the extension) and socket
# (SONIC choice, not a course value). Scaling mass and inertia together = uniform lower
# density; COM is unchanged.
BLOCK_MASS_SCALE = float(os.environ.get("SONIC_RT758_MASS_SCALE", "0.25"))

# --- placement in the SONIC world -------------------------------------------
FRAME_YAW_RAD = pi / 2                       # course +X -> world +Y (G1 start heading)
FRAME_ORIGIN = (0.0, 0.0, 0.0)               # world position of the RB-Y1 base origin
ROBOT_XY_IN_FRAME = (float(os.environ.get("SONIC_RT758_ROBOT_FORWARD_M", "0.0")), 0.0)  # G1 pelvis (+X forward)

PART_PREFIX = "RT758_"


# --- small rotation helpers (numpy only) ------------------------------------
def _rot(axis: str, angle: float) -> np.ndarray:
    c, s = np.cos(angle), np.sin(angle)
    if axis == "x":
        return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    if axis == "y":
        return np.array([[c, 0, s], [0, 1, 0], [-s, 0, c]])
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def quat_xyzw(matrix) -> tuple[float, float, float, float]:
    """Unit quaternion (x, y, z, w) of a rotation matrix, w >= 0."""
    m = np.asarray(matrix, dtype=float)
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = [(m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s, 0.25 * s]
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = [0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s, (m[2, 1] - m[1, 2]) / s]
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = [(m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s, (m[0, 2] - m[2, 0]) / s]
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = [(m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s, (m[1, 0] - m[0, 1]) / s]
    q = np.asarray(q)
    q /= np.linalg.norm(q)
    if q[3] < 0:
        q = -q
    return tuple(float(v) for v in q)


FRAME_ROT = _rot("z", FRAME_YAW_RAD)
FRAME_ROT_XYZW = quat_xyzw(FRAME_ROT)


def frame_to_world(position, rotation=None):
    """Course-frame pose -> world pose (position, 3x3 rotation)."""
    world_pos = FRAME_ROT @ np.asarray(position, dtype=float) + np.asarray(FRAME_ORIGIN)
    world_rot = FRAME_ROT @ (np.eye(3) if rotation is None else np.asarray(rotation, dtype=float))
    return world_pos, world_rot


# --- course block data ------------------------------------------------------
def blocks_dir(rt758_root) -> Path:
    path = Path(rt758_root) / "sim" / "blocks"
    if not path.is_dir():
        raise RuntimeError(f"RT758 blocks folder is missing: {path} (set --rt758-root to the cloned repository)")
    return path


def part_names(rt758_root) -> list[str]:
    """Same ordering as layout.PARTS."""
    names = sorted(path.parent.name for path in blocks_dir(rt758_root).glob("*/part.urdf"))
    if len(names) != 10:
        raise RuntimeError(f"Expected 10 RT758 blocks, found {len(names)}: {names}")
    return names


def _stl_triangles(path: Path) -> np.ndarray:
    data = path.read_bytes()
    count = int.from_bytes(data[80:84], "little")
    faces = np.dtype([("normal", "<f4", 3), ("vertices", "<f4", (3, 3)), ("attribute", "<u2")])
    return np.frombuffer(data, faces, count, offset=84)["vertices"]


def _base_extension(part_dir: Path) -> float:
    """Downward extension of the c00 base box: peg base or socket floor (SONIC modification)."""
    name = Path(part_dir).name
    if name.endswith("_peg"):
        return PEG_BASE_EXTENSION_M
    if name.endswith("_socket"):
        return SOCKET_EXTENSION_M
    return 0.0


def _urdf_inertial(link):
    """URDF mass [kg], centre of mass [m] and inertia about the centre of mass [kg m^2]."""
    body_mass = float(link.find("inertial/mass").get("value"))
    com = np.fromstring(link.find("inertial/origin").get("xyz"), sep=" ")
    term = link.find("inertial/inertia")
    inertia = np.array([[float(term.get("i" + "".join(sorted(a + b)))) for b in "xyz"] for a in "xyz"])
    return body_mass, com, inertia


def _part_inertial(link, part_dir: Path):
    """Block mass and inertia scaled by BLOCK_MASS_SCALE (uniform density change, COM unchanged)."""
    body_mass, com, inertia = _solid_inertial(link, part_dir)
    if Path(part_dir).name.endswith("_socket"):
        # Socket keeps its URDF mass: same COM, inertia scaled with the mass.
        keep = _urdf_inertial(link)[0] / body_mass
        body_mass, inertia = body_mass * keep, inertia * keep
    return body_mass * BLOCK_MASS_SCALE, com, inertia * BLOCK_MASS_SCALE


def _solid_inertial(link, part_dir: Path):
    """URDF inertial; for an extended peg or socket, add the solid base extension at the course density.

    The course computes mass/COM/inertia of the solid body mesh with DENSITY 1180 kg/m^3
    (sim/_1_blocks.py). The extension is a solid box with the c00 footprint, z -ext..0,
    combined with the URDF values by the parallel-axis theorem.
    """
    body_mass, com, inertia = _urdf_inertial(link)
    extension = _base_extension(part_dir)
    if extension <= 0.0:
        return body_mass, com, inertia
    base = link.find("collision[@name='c00']")
    bx, by, _ = map(float, base.find("geometry/box").get("size").split())
    cx, cy, _ = map(float, base.find("origin").get("xyz").split())
    box_mass = COURSE_DENSITY_KG_M3 * bx * by * extension
    box_com = np.array([cx, cy, -extension / 2])
    box_inertia = box_mass / 12.0 * np.diag([by**2 + extension**2, bx**2 + extension**2, bx**2 + by**2])
    total = body_mass + box_mass
    new_com = (body_mass * com + box_mass * box_com) / total

    def shifted(m, inertia_c, c):
        d = c - new_com
        return inertia_c + m * (np.dot(d, d) * np.eye(3) - np.outer(d, d))

    return total, new_com, shifted(body_mass, inertia, com) + shifted(box_mass, box_inertia, box_com)


def _body_corners(part_dir: Path) -> np.ndarray:
    """layout.body_corners: the 8 corners of the visual mesh's axis-aligned box.

    Peg and socket boxes include the downward base extension so parts rest on, not in, the table.
    """
    points = _stl_triangles(part_dir / "body.stl").reshape(-1, 3)
    lo, hi = points.min(axis=0), points.max(axis=0)
    lo = lo.copy()
    lo[2] -= _base_extension(part_dir)
    return np.array(list(product(*zip(lo, hi))))


def _fit_rotation(corners: np.ndarray, yaw: float, tilt: np.ndarray, step: np.ndarray):
    """Course yaw when the footprint fits its grid cell (always true for course parts).

    A taller peg base (SONIC modification) lying on its side can exceed a 150 x 110 mm
    cell at some yaws; then use the nearest multiple of 90 deg that fits. The rng call
    sequence is unchanged, so every other part keeps the course layout.
    """
    def bounds(angle):
        rotation = _rot("z", angle) @ tilt
        rotated = corners @ rotation.T
        return rotation, rotated.min(axis=0), rotated.max(axis=0)

    rotation, lo, hi = bounds(yaw)
    if np.all(hi[:2] - lo[:2] <= step - 0.002):
        return rotation, lo, hi
    base = np.round(yaw / (pi / 2)) * (pi / 2)
    for angle in sorted((base + k * pi / 2 for k in range(-2, 3)), key=lambda a: abs(a - yaw)):
        rotation, lo, hi = bounds(angle)
        if np.all(hi[:2] - lo[:2] <= step - 0.002):
            return rotation, lo, hi
    raise RuntimeError(f"RT758 part footprint {np.round((hi - lo)[:2] * 1000, 1)} mm does not fit the "
                       f"{np.round(step * 1000, 1)} mm pickup cell (reduce SONIC_RT758_PEG_BASE_MM / SONIC_RT758_SOCKET_MM)")


def sample_layout(rng: np.random.Generator, rt758_root) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """layout.layout(rng) reimplemented with numpy; the same rng calls in the same order.

    Returns course-frame (position, rotation matrix) per part.
    """
    names_all = part_names(rt758_root)
    root = blocks_dir(rt758_root)
    poses = {}
    for role, (xmin, xmax, ymin, ymax) in PICKUP.items():
        step = np.array([(xmax - xmin) / 2, (ymax - ymin) / 3])
        names = [name for name in names_all if name.endswith("_" + role)]
        for name, cell in zip(names, rng.permutation(6)):
            rest = rng.integers(3)  # upright, inverted, or any of the four sides
            tilt = np.eye(3)
            if rest == 1:
                tilt = _rot("x", pi)
            elif rest == 2:
                axis = rng.choice(["x", "y"])
                tilt = _rot(str(axis), np.deg2rad(rng.choice([-90, 90])))
            yaw = rng.uniform(-pi, pi)
            cell_min = np.array([xmin, ymin]) + step * [cell // 3, cell % 3]
            rotation, lo, hi = _fit_rotation(_body_corners(root / name), yaw, tilt, step)
            xy = rng.uniform(cell_min - lo[:2] + 0.001, cell_min + step - hi[:2] - 0.001)
            poses[name] = (np.array([*xy, TABLE_Z - lo[2] + 0.001]), rotation)
    return poses


# --- USD authoring ----------------------------------------------------------
def _set_root_pose(stage, prim_path, translation, orientation):
    from pxr import Gf, UsdGeom

    root = UsdGeom.Xform.Define(stage, prim_path)
    root.AddTranslateOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Vec3d(*(translation or (0.0, 0.0, 0.0))))
    if orientation is not None:
        x, y, z, w = orientation  # this Isaac Lab passes init_state.rot as xyzw
        root.AddOrientOp(UsdGeom.XformOp.PrecisionDouble).Set(Gf.Quatd(w, Gf.Vec3d(x, y, z)))
    return root


def _contact_material(stage, path):
    from pxr import UsdPhysics, UsdShade

    material = UsdShade.Material.Define(stage, path)
    api = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
    api.CreateStaticFrictionAttr(STATIC_FRICTION)
    api.CreateDynamicFrictionAttr(DYNAMIC_FRICTION)
    api.CreateRestitutionAttr(RESTITUTION)
    return material


def _collider(prim, material):
    """scene.contact: collision, 0.25 mm contact offset, 0 rest offset, contact material."""
    from pxr import Sdf, UsdPhysics, UsdShade

    UsdPhysics.CollisionAPI.Apply(prim)
    # Authored as plain attributes; Newton's PhysX schema resolver reads them by name.
    prim.CreateAttribute("physxCollision:contactOffset", Sdf.ValueTypeNames.Float).Set(CONTACT_OFFSET_M)
    prim.CreateAttribute("physxCollision:restOffset", Sdf.ValueTypeNames.Float).Set(REST_OFFSET_M)
    UsdShade.MaterialBindingAPI.Apply(prim).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")


def _cube(stage, path, center, size, color, material=None):
    from pxr import Gf, UsdGeom

    cube = UsdGeom.Cube.Define(stage, path)
    cube.CreateSizeAttr(1.0)
    cube.AddTranslateOp().Set(Gf.Vec3d(*map(float, center)))
    cube.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    cube.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if material is not None:
        _collider(cube.GetPrim(), material)
    return cube


def _bin(stage, path, center, material, size=BIN_SIZE):
    """Course bin (layout.BIN_SIZE, 6 mm floor/walls, 46 mm high) centred at course-frame (x, y).

    size=(dx, dy) is the footprint along course X/Y; pass BIN_SIZE reversed for a 90 deg turn.
    """
    x, y = center
    dx, dy = size
    for tag, pos, size in [
        ("floor", (x, y, TABLE_Z + 0.003), (dx, dy, 0.006)),
        ("near", (x - dx / 2 + 0.003, y, TABLE_Z + 0.023), (0.006, dy, 0.046)),
        ("far", (x + dx / 2 - 0.003, y, TABLE_Z + 0.023), (0.006, dy, 0.046)),
        ("left", (x, y + dy / 2 - 0.003, TABLE_Z + 0.023), (dx - 0.012, 0.006, 0.046)),
        ("right", (x, y - dy / 2 + 0.003, TABLE_Z + 0.023), (dx - 0.012, 0.006, 0.046)),
    ]:
        _cube(stage, f"{path}/{tag}", pos, size, (0.12, 0.30, 0.24), material)


def _mesh(stage, path, stl_path: Path):
    """scene.mesh_from_stl."""
    from pxr import UsdGeom

    tris = _stl_triangles(stl_path)
    points, indices = np.unique(tris.reshape(-1, 3), axis=0, return_inverse=True)
    mesh = UsdGeom.Mesh.Define(stage, path)
    mesh.CreatePointsAttr(points.tolist())
    mesh.CreateFaceVertexCountsAttr([3] * len(tris))
    mesh.CreateFaceVertexIndicesAttr(indices.reshape(-1).tolist())
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    mesh.CreateNormalsAttr(normals.tolist())
    mesh.SetNormalsInterpolation("uniform")
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateExtentAttr(UsdGeom.PointBased.ComputeExtent(points.tolist()))
    return mesh


@clone
def spawn_rt758_fixture(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """Static workbench: tabletop + legs + bin (colliders), zones + ArUco jig (visual only)."""
    from isaaclab.sim.utils import get_current_stage

    stage = get_current_stage()
    root = _set_root_pose(stage, prim_path, translation, orientation)
    material = _contact_material(stage, f"{prim_path}/Contact")
    _cube(stage, f"{prim_path}/Table/top", (0.57, 0, TABLE_Z - 0.022), (0.61, 0.88, 0.044), (0.36, 0.41, 0.43), material)
    for i, (x, y) in enumerate([(0.30, -0.39), (0.30, 0.39), (0.84, -0.39), (0.84, 0.39)]):
        leg = 0.73 - TABLE_DROP_M  # course leg 0.73 m, shortened by the drop
        _cube(stage, f"{prim_path}/Table/leg{i}", (x, y, leg / 2), (0.042, 0.042, leg), (0.19, 0.23, 0.24), material)
    if SIDE_TABLE_ENABLED:
        sx, sy = SIDE_TABLE_CENTER
        if MIDDLE_TABLE_ENABLED:
            _cube(stage, f"{prim_path}/SideTable/top", (sx, sy, TABLE_Z - 0.022), (TABLE_SIZE_X, TABLE_SIZE_Y, 0.044),
                  (0.36, 0.41, 0.43), material)
            for i, (x, y) in enumerate([(0.30, sy - 0.39), (0.30, sy + 0.39), (0.84, sy - 0.39), (0.84, sy + 0.39)]):
                leg = 0.73 - TABLE_DROP_M
                _cube(stage, f"{prim_path}/SideTable/leg{i}", (x, y, leg / 2), (0.042, 0.042, leg), (0.19, 0.23, 0.24), material)
        if CORNER_TABLE_ENABLED:
            cx, cy = CORNER_TABLE_CENTER
            _cube(stage, f"{prim_path}/CornerTable/top", (cx, cy, TABLE_Z - 0.022), (TABLE_SIZE_Y, TABLE_SIZE_X, 0.044),
                  (0.36, 0.41, 0.43), material)
            for i, (x, y) in enumerate([(cx - 0.39, cy - 0.27), (cx - 0.39, cy + 0.27), (cx + 0.39, cy - 0.27),
                                        (cx + 0.39, cy + 0.27)]):
                leg = 0.73 - TABLE_DROP_M
                _cube(stage, f"{prim_path}/CornerTable/leg{i}", (x, y, leg / 2), (0.042, 0.042, leg),
                      (0.19, 0.23, 0.24), material)
        _bin(stage, f"{prim_path}/SideBin", SIDE_BIN_CENTER, material, SIDE_BIN_SIZE)
    for role, (xmin, xmax, ymin, ymax) in PICKUP.items():
        cx, cy = (xmin + xmax) / 2, (ymin + ymax) / 2
        for tag, x, y, dx, dy in (("front", xmin, cy, 0.002, ymax - ymin), ("back", xmax, cy, 0.002, ymax - ymin),
                                  ("right", cx, ymin, xmax - xmin, 0.002), ("left", cx, ymax, xmax - xmin, 0.002)):
            _cube(stage, f"{prim_path}/Zones/{role}/{tag}", (x, y, TABLE_Z + 0.00012), (dx, dy, 0.0002), (0.78, 0.80, 0.81))
    if FRONT_BIN_ENABLED:
        _bin(stage, f"{prim_path}/Bin", BIN_CENTER, material)
    if ARUCO_ENABLED:
        tags = json.loads((Path(cfg.rt758_root) / "sim" / "markers.json").read_text())
        cell = TAG_SIDE / 6
        for i, (cx, cy, z) in MARKS.items():
            path = f"{prim_path}/Jig/id{i}"
            _cube(stage, path + "/white", (cx, cy, z - 0.00015), (TAG_SIDE + 0.012, TAG_SIDE + 0.012, 0.0002), (0.91, 0.91, 0.91))
            for row, bits in enumerate(tags[str(i)]):
                for col, white in enumerate(bits):
                    if not white:
                        _cube(stage, f"{path}/b{row}{col}", (cx + (col - 2.5) * cell, cy + (2.5 - row) * cell, z - 0.00005),
                              (cell, cell, 0.0001), (0.009, 0.009, 0.009))
    if SIDE_TABLE_ENABLED:
        print(f"[SONIC-RT758] Middle table {'on' if MIDDLE_TABLE_ENABLED else 'removed'} (centre {SIDE_TABLE_CENTER}); course bin copy "
              f"centre {SIDE_BIN_CENTER} size {SIDE_BIN_SIZE} (rot90 {SIDE_BIN_ROT90})", flush=True)
        if CORNER_TABLE_ENABLED:
            print(f"[SONIC-RT758] Corner table (L layout, turned 90 deg) centre "
                  f"({CORNER_TABLE_CENTER[0]:.3f}, {CORNER_TABLE_CENTER[1]:.3f}) top {TABLE_SIZE_Y} x {TABLE_SIZE_X} m; "
                  f"bin on it", flush=True)
    print(f"[SONIC-RT758] Workbench spawned at {prim_path}: tabletop z={TABLE_Z:.3f} m, front bin {'on' if FRONT_BIN_ENABLED else 'removed'}, ArUco markers {'on' if ARUCO_ENABLED else 'removed'} "
          f"(course frame yaw {np.rad2deg(FRAME_YAW_RAD):.0f} deg, origin {FRAME_ORIGIN})", flush=True)
    return root.GetPrim()


@clone
def spawn_rt758_part(prim_path, cfg, translation=None, orientation=None, **kwargs):
    """scene.workpiece for one block: rigid body, mass/inertia (URDF + base extension), visual mesh, convex colliders."""
    from isaaclab.sim.utils import get_current_stage
    from pxr import Gf, Sdf, UsdGeom, UsdPhysics

    stage = get_current_stage()
    folder = Path(cfg.part_dir)
    link = ET.parse(folder / "part.urdf").find("link")
    root = _set_root_pose(stage, prim_path, translation, orientation)
    prim = root.GetPrim()
    UsdPhysics.RigidBodyAPI.Apply(prim)
    mass = UsdPhysics.MassAPI.Apply(prim)
    body_mass, com, inertia = _part_inertial(link, folder)
    mass.CreateMassAttr(body_mass)
    mass.CreateCenterOfMassAttr(Gf.Vec3f(*com.tolist()))
    moments, axes = np.linalg.eigh(inertia)
    if np.linalg.det(axes) < 0:
        axes[:, 2] *= -1
    mass.CreateDiagonalInertiaAttr(Gf.Vec3f(*moments.tolist()))
    x, y, z, w = quat_xyzw(axes)
    mass.CreatePrincipalAxesAttr(Gf.Quatf(w, Gf.Vec3f(x, y, z)))

    material = _contact_material(stage, f"{prim_path}/Contact")
    visible = _mesh(stage, f"{prim_path}/body", folder / link.find("visual/geometry/mesh").get("filename"))
    rgba = link.find("visual/material/color").get("rgba").split()
    visible.CreateDisplayColorAttr([Gf.Vec3f(*map(float, rgba[:3]))])
    extension = _base_extension(folder)
    if extension > 0.0:
        # Visual block under the course base (z -extension..0), same footprint and color.
        base = link.find("collision[@name='c00']/geometry/box")
        bx, by, _ = map(float, base.get("size").split())
        _cube(stage, f"{prim_path}/base_extension", (0.0, 0.0, -extension / 2), (bx, by, extension),
              tuple(map(float, rgba[:3])))
    for collision in link.findall("collision"):
        subpath = f"{prim_path}/{collision.get('name')}"
        box = collision.find("geometry/box")
        if box is not None:
            center = list(map(float, collision.find("origin").get("xyz").split()))
            size = list(map(float, box.get("size").split()))
            if extension > 0.0 and collision.get("name") == "c00":
                # Course base box (peg z 0..0.021, socket floor z 0..0.006) -> -extension..top (one collider, no seam).
                center[2] -= extension / 2
                size[2] += extension
            _cube(stage, subpath, center, size, (0, 0, 0), material).CreateVisibilityAttr("invisible")
            continue
        mesh = _mesh(stage, subpath, folder / collision.find("geometry/mesh").get("filename"))
        _collider(mesh.GetPrim(), material)
        UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr("convexHull")
        mesh.GetPrim().CreateAttribute("physxConvexHullCollision:hullVertexLimit", Sdf.ValueTypeNames.Int).Set(HULL_VERTEX_LIMIT)
        mesh.GetPrim().CreateAttribute("physxConvexHullCollision:minThickness", Sdf.ValueTypeNames.Float).Set(HULL_MIN_THICKNESS_M)
        mesh.CreateVisibilityAttr("invisible")
    return prim


@configclass
class RT758FixtureCfg(SpawnerCfg):
    func: Callable = spawn_rt758_fixture
    rt758_root: str = MISSING


@configclass
class RT758PartCfg(RigidObjectSpawnerCfg):
    func: Callable = spawn_rt758_part
    part_dir: str = MISSING


# --- environment configuration ---------------------------------------------
def configure_rt758(cfg, rt758_root=DEFAULT_RT758_ROOT, seed=0):
    """Replace the Part3 workcell with the RT758 workbench; G1 and SONIC settings are unchanged."""
    from isaaclab.assets import AssetBaseCfg, RigidObjectCfg
    from isaaclab.managers import EventTermCfg

    from ..official_task.sonic_demo_g1_env_cfg import DEMO_FORWARD_ROT_XYZW

    names = part_names(rt758_root)
    if not np.allclose(cfg.scene.robot.init_state.rot, FRAME_ROT_XYZW, atol=1e-6) or \
            not np.allclose(DEMO_FORWARD_ROT_XYZW, FRAME_ROT_XYZW, atol=1e-6):
        raise RuntimeError("RT758 frame yaw must match the G1 start heading")

    # Part3 workcell, Part1 seat and Part3 are not created in this scene.
    for slot in ("kitchen", "object", "object2", "object3", "packing_table"):
        if hasattr(cfg.scene, slot):
            setattr(cfg.scene, slot, None)

    cfg.scene.rt758_fixture = AssetBaseCfg(
        prim_path="{ENV_REGEX_NS}/" + PART_PREFIX + "Fixture",
        init_state=AssetBaseCfg.InitialStateCfg(pos=FRAME_ORIGIN, rot=FRAME_ROT_XYZW),
        spawn=RT758FixtureCfg(rt758_root=str(rt758_root)),
    )
    poses = sample_layout(np.random.default_rng(seed), rt758_root)
    for name in names:
        position, rotation = frame_to_world(*poses[name])
        setattr(cfg.scene, PART_PREFIX.lower() + name, RigidObjectCfg(
            prim_path="{ENV_REGEX_NS}/" + PART_PREFIX + name,
            init_state=RigidObjectCfg.InitialStateCfg(pos=tuple(position.tolist()), rot=quat_xyzw(rotation)),
            spawn=RT758PartCfg(part_dir=str(blocks_dir(rt758_root) / name)),
        ))

    robot_pos, _ = frame_to_world((*ROBOT_XY_IN_FRAME, 0.0))
    robot_z = cfg.scene.robot.init_state.pos[2]
    cfg.scene.robot.init_state.pos = (float(robot_pos[0]), float(robot_pos[1]), robot_z)

    # Each reset (GUI Reset) draws a new layout, after the default reset to init_state.
    if getattr(cfg, "events", None) is None:
        raise RuntimeError("RT758 layout reset needs the environment's default event manager")
    cfg.events.rt758_layout = EventTermCfg(
        func=reset_rt758_layout, mode="reset", params={"rt758_root": str(rt758_root), "seed": int(seed) + 1},
    )
    print(f"[SONIC-RT758] Table lowered {TABLE_DROP_M * 1000:.0f} mm: tabletop {TABLE_Z:.3f} m "
          f"(course {COURSE_TABLE_Z:.3f} m)", flush=True)
    print(f"[SONIC-RT758] Peg base height {PEG_BASE_HEIGHT_M * 1000:.1f} mm "
          f"(course {COURSE_PEG_BASE_HEIGHT_M * 1000:.0f} mm; +{PEG_BASE_EXTENSION_M * 1000:.1f} mm downward, "
          f"mass/COM/inertia include it at {COURSE_DENSITY_KG_M3:.0f} kg/m^3; block mass x{BLOCK_MASS_SCALE:g}, peg and socket)", flush=True)
    print(f"[SONIC-RT758] Socket height {SOCKET_HEIGHT_M * 1000:.1f} mm "
          f"(course {COURSE_SOCKET_HEIGHT_M * 1000:.0f} mm; +{SOCKET_EXTENSION_M * 1000:.1f} mm downward, "
          f"URDF mass kept, COM/inertia include it; block mass x{BLOCK_MASS_SCALE:g})", flush=True)
    print(f"[SONIC-RT758] Scene: RT758 workbench, {len(names)} blocks (seed {seed}); "
          f"G1 at world ({robot_pos[0]:.3f}, {robot_pos[1]:.3f}) facing course +X; "
          f"tabletop {TABLE_Z:.3f} m; source {rt758_root}", flush=True)
    print(f"[SONIC-RT758] Contact friction mu={DYNAMIC_FRICTION:g} (MuJoCo single coefficient; "
          f"course static {STATIC_FRICTION:g} / dynamic {COURSE_DYNAMIC_FRICTION:g})", flush=True)
    return names


def reset_rt758_layout(env, env_ids, rt758_root, seed):
    """Event term: write a new layout.layout() sample to the ten blocks."""
    import torch

    from ..sonic_isaac.environment import detect_quaternion_order

    rng = env.__dict__.setdefault("_rt758_layout_rng", np.random.default_rng(seed))
    all_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.long)
    if env_ids is None or isinstance(env_ids, slice):  # this Isaac Lab passes slice(None) for "all envs"
        env_ids = all_ids if env_ids is None else all_ids[env_ids]
    env_ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    origins = env.scene.env_origins[env_ids].detach().cpu().numpy()
    poses = sample_layout(rng, rt758_root)
    for name, (position, rotation) in poses.items():
        asset = env.scene[PART_PREFIX.lower() + name]
        world_pos, world_rot = frame_to_world(position, rotation)
        x, y, z, w = quat_xyzw(world_rot)
        quat = (x, y, z, w) if detect_quaternion_order(asset.data) == "xyzw" else (w, x, y, z)
        pose = np.array([[*(world_pos + origin), *quat] for origin in origins], dtype=np.float32)
        pose_t = torch.as_tensor(pose, device=env.device)
        vel_t = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=env.device)
        if hasattr(asset, "write_root_pose_to_sim_index"):
            asset.write_root_pose_to_sim_index(root_pose=pose_t, env_ids=env_ids)
            asset.write_root_velocity_to_sim_index(root_velocity=vel_t, env_ids=env_ids)
        else:
            asset.write_root_pose_to_sim(pose_t, env_ids=env_ids)
            asset.write_root_velocity_to_sim(vel_t, env_ids=env_ids)
    print("[SONIC-RT758] Reset: new block layout", flush=True)


def side_camera_offset():
    """World-convention (forward +X, up +Z) pose for the optional side video camera."""
    from isaaclab.sensors import CameraCfg

    eye_frame = np.array([0.45, -1.30, 1.45 - TABLE_DROP_M])
    target_frame = np.array([0.45, 0.0, 0.80 - TABLE_DROP_M])
    eye, _ = frame_to_world(eye_frame)
    target, _ = frame_to_world(target_frame)
    forward = (target - eye) / np.linalg.norm(target - eye)
    left = np.cross([0.0, 0.0, 1.0], forward)
    left /= np.linalg.norm(left)
    up = np.cross(forward, left)
    return CameraCfg.OffsetCfg(pos=tuple(eye.tolist()), rot=quat_xyzw(np.column_stack((forward, left, up))),
                               convention="world")
