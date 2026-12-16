"""Build fixture_table.usdc from fixture.usdc: holster prims deactivated, a desk added (task frame, m).

Desk top height = holster Stand top (0.732 m, fixture.usdc /Asset/Stand). Parts copy /Asset/Stand's
collision schema, contactOffset 0.00015 / restOffset 0, and use the existing Pine material.
"""
import sys
from pxr import Sdf, Usd, Gf

src, dst = sys.argv[1:3]
NO_DESK = "--no-desk" in sys.argv[3:]  # fixture_bare.usdc: holster off, no desk
WALL_RAISE = -0.15  # m: wood planks + pilot hole 15 cm below the original, posts shortened to match (scene.WALL_RAISE_M)
TOP_Z = 0.832          # /Asset/Stand top (0.732) + 0.10 m
THICK = 0.03
X0, X1 = 0.15, 0.40    # wall planks start at x = 0.420
Y0, Y1 = -0.52, -0.22  # 0.10 m to the robot right of the first layout (-0.42..-0.12); screw at y = -0.10
LEG = 0.04
HOLSTER = ("Stand", "Lip0", "Lip1", "FrontUpright0", "NosePad0", "FrontUpright1", "NosePad1")

stage = Usd.Stage.Open(src)
layer = Sdf.Layer.CreateNew(dst)
layer.TransferContent(stage.GetRootLayer())
stage = Usd.Stage.Open(layer)
for name in HOLSTER:
    stage.GetPrimAtPath(f"/Asset/{name}").SetActive(False)

HOLE_HALF = 0.016  # m: square pilot hole 32 mm (M30 shank 30 mm + 1 mm per side), centre y -0.10, z 0.98


def set_box(name, lo, hi):
    """Collider cube <name>Collider and visual 8-point mesh <name> -> axis-aligned box [lo, hi]."""
    cube = stage.GetPrimAtPath(f"/Asset/{name}Collider")
    cube.GetAttribute("xformOp:translate").Set(Gf.Vec3d(*[(a + b) / 2 for a, b in zip(lo, hi)]))
    cube.GetAttribute("xformOp:scale").Set(Gf.Vec3f(*[b - a for a, b in zip(lo, hi)]))
    mesh = stage.GetPrimAtPath(f"/Asset/{name}")
    points = mesh.GetAttribute("points").Get()
    mid = [(min(p[i] for p in points) + max(p[i] for p in points)) / 2 for i in range(3)]
    mesh.GetAttribute("points").Set([Gf.Vec3f(*[(hi[i] if p[i] > mid[i] else lo[i]) for i in range(3)])
                                     for p in points])
    extent = mesh.GetAttribute("extent")
    if extent and extent.Get():
        extent.Set([Gf.Vec3f(*lo), Gf.Vec3f(*hi)])


def widen_hole(h, y=-0.10, z=0.98):
    """Original fixture: 6.4 mm hole between PlankSide0/1 (y) and PlankEdge0/1 (z), PilotBottom at x .450-.455."""
    x0, x1 = 0.420, 0.455
    set_box("PlankSide0", (x0, -0.380, 0.890), (x1, y - h, 1.070))
    set_box("PlankSide1", (x0, y + h, 0.890), (x1, 0.180, 1.070))
    set_box("PlankEdge0", (x0, y - h, 0.890), (x1, y + h, z - h))
    set_box("PlankEdge1", (x0, y - h, z + h), (x1, y + h, 1.070))
    set_box("PilotBottom", (0.450, y - h, z - h), (0.455, y + h, z + h))


def solid_plank():
    """Solid board, no pilot hole: the screw position changes per episode (scene / mechanics SCREW_GRID),
    so a fixed hole would sit beside the screw. The shank never collides (mechanics.ScrewResistance turns
    WallScrew shank contacts off). PlankSide0 covers the whole board; the other hole pieces are deactivated."""
    x0, x1 = 0.420, 0.455
    set_box("PlankSide0", (x0, -0.380, 0.890), (x1, 0.180, 1.070))
    for name in ("PlankSide1", "PlankEdge0", "PlankEdge1", "PilotBottom"):
        for suffix in ("", "Collider"):
            stage.GetPrimAtPath(f"/Asset/{name}{suffix}").SetActive(False)


widen_hole(HOLE_HALF)  # kept: same PlankSide0 prim layout as before, then overwritten below
solid_plank()


def raise_wall(dz):
    """Planks/edges/pilot move up by dz; posts keep their floor end and grow by dz (collider + visual)."""
    for prim in stage.GetPrimAtPath("/Asset").GetChildren():
        name = prim.GetName()
        if not name.startswith(("Plank", "Pilot")):
            continue
        post = name.startswith("PlankPost")
        if prim.GetTypeName() == "Cube":
            t = prim.GetAttribute("xformOp:translate").Get()
            prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d(t[0], t[1], t[2] + (dz / 2 if post else dz)))
            if post:
                sc = prim.GetAttribute("xformOp:scale").Get()
                prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(sc[0], sc[1], sc[2] + dz))
        else:
            points = prim.GetAttribute("points").Get()
            top = max(p[2] for p in points)
            prim.GetAttribute("points").Set([Gf.Vec3f(p[0], p[1], p[2] + (dz if (not post or p[2] >= top - 1e-6) else 0.0))
                                             for p in points])
            extent = prim.GetAttribute("extent")
            if extent and extent.Get():
                lo, hi = extent.Get()
                extent.Set([Gf.Vec3f(lo[0], lo[1], lo[2] + (0.0 if post else dz)), Gf.Vec3f(hi[0], hi[1], hi[2] + dz)])

raise_wall(WALL_RAISE)

def box(name, x0, x1, y0, y1, z0, z1):
    path = Sdf.Path(f"/Asset/{name}")
    Sdf.CopySpec(layer, Sdf.Path("/Asset/Stand"), layer, path)
    prim = stage.GetPrimAtPath(path)
    prim.SetActive(True)
    prim.GetAttribute("xformOp:translate").Set(Gf.Vec3d((x0 + x1) / 2, (y0 + y1) / 2, (z0 + z1) / 2))
    prim.GetAttribute("xformOp:scale").Set(Gf.Vec3f(x1 - x0, y1 - y0, z1 - z0))
    prim.GetRelationship("material:binding").SetTargets([Sdf.Path("/Asset/Looks/Pine")])
    prim.GetAttribute("primvars:displayColor").Set([Gf.Vec3f(0.55, 0.34, 0.16)])

if NO_DESK:
    layer.Save()
    print("wrote", dst, "(no desk)")
    raise SystemExit(0)
box("DeskTop", X0, X1, Y0, Y1, TOP_Z - THICK, TOP_Z)
for i, (x, y) in enumerate(((X0, Y0), (X0, Y1 - LEG), (X1 - LEG, Y0), (X1 - LEG, Y1 - LEG))):
    xa = x if x == X0 else x
    box(f"DeskLeg{i}", xa, xa + LEG, y if y == Y0 else y, (y if y == Y0 else y) + LEG, 0.0, TOP_Z - THICK)
layer.Save()
print("wrote", dst)
