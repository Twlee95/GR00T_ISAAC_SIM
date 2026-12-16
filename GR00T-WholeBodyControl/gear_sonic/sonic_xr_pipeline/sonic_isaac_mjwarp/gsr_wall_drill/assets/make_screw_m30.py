"""Build screw_m30.usdc and drill_m30.usdc from screw.usdc / drill.usdc (topology, materials, joints kept).

Screw head meshes are remapped point by point (same faces/subsets):
  rims : hex-socket corner points r = SOCKET_FLATS/sqrt(3) -> M30 socket, rim points r = 5 mm -> 22.5 mm,
         axial 0..3 mm -> 0..DEPTH (15.5 mm)
  floor: axial 3..6 -> DEPTH..HEAD_LENGTH (15.5..30 mm), r 5 -> 22.5 mm
  shank/thread (visual): radial x 5 (M6 -> M30), axial shifted so the shank starts under the 30 mm head
         (thread visual keeps the 1 mm helix spacing; the turn/insertion coupling uses PITCH 3.5 mm)
Joint: turn upper limit = TRAVEL / LEAD_PER_RAD (deg), newton:mimicCoef1 = 1 / LEAD_PER_RAD.
Head mass/COM: steel 7850 kg/m^3 over head cylinder - hex socket + shank.
Grid joints: offset_y / offset_z prismatic (+-mechanics.GRID_LIMIT) between base and the insertion joint.
Drill: hex_bit = mechanics.bit_sections() with the M30 FLATS and the R 1 mm tip fillet (points + triangles).
Usage: SONIC_GSR_SCREW=m30 python3 make_screw_m30.py <assets dir> <out dir>
"""
import math, os, sys, importlib.util
import numpy as np
from pxr import Sdf, Usd, Gf

assets, out = sys.argv[1:3]
here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(here))
os.environ.setdefault("SONIC_GSR_SCREW", "m30")
import mechanics as m  # noqa: E402
assert m.SCREW == "m30"

M6 = dict(socket=.00508, head_r=.005, depth=.003, head_len=.006, thread_r=.003)

def copy(src, dst):
    if os.path.exists(dst):
        os.remove(dst)
    source = Usd.Stage.Open(src)  # keep the stage alive while its root layer is copied
    layer = Sdf.Layer.CreateNew(dst)
    layer.TransferContent(source.GetRootLayer())
    return layer, Usd.Stage.Open(layer)

# ---- screw
layer, st = copy(os.path.join(assets, "screw.usdc"), os.path.join(out, "screw_m30.usdc"))
k_in = m.SOCKET_FLATS / M6["socket"]
k_out = (m.HEAD_DIAMETER / 2) / M6["head_r"]
k_thr = (m.THREAD_DIAMETER / 2) / M6["thread_r"]
def remap(name, fn):
    attr = st.GetPrimAtPath(f"/Asset/head/{name}").GetAttribute("points")
    attr.Set([Gf.Vec3f(*fn(np.array(p, dtype=float))) for p in attr.Get()])
def rim(p):
    r = math.hypot(p[1], p[2]); k = k_out if r > 0.0045 else k_in
    return (p[0] / M6["depth"] * m.DEPTH, p[1] * k, p[2] * k)
def floor(p):
    x = m.DEPTH + (p[0] - M6["depth"]) / (M6["head_len"] - M6["depth"]) * (m.HEAD_LENGTH - m.DEPTH)
    return (x, p[1] * k_out, p[2] * k_out)
def shank(p):
    return (p[0] - M6["head_len"] + m.HEAD_LENGTH, p[1] * k_thr, p[2] * k_thr)
for i in range(6):
    remap(f"rim{i}", rim)
remap("floor", floor); remap("shank", shank); remap("thread", shank)
turn = st.GetPrimAtPath("/Asset/turn")
turn.GetAttribute("physics:upperLimit").Set(float(math.degrees(m.TRAVEL / m.LEAD_PER_RAD)))
turn.GetAttribute("newton:mimicCoef1").Set(float(1.0 / m.LEAD_PER_RAD))
rho = 7850.0
v_head = math.pi * (m.HEAD_DIAMETER / 2) ** 2 * m.HEAD_LENGTH
v_sock = math.sqrt(3) / 2 * m.SOCKET_FLATS ** 2 * m.DEPTH
v_shank = math.pi * (m.THREAD_DIAMETER / 2) ** 2 * m.UNDER_HEAD_LENGTH
vol = v_head - v_sock + v_shank
com = (v_head * m.HEAD_LENGTH / 2 - v_sock * m.DEPTH / 2 + v_shank * (m.HEAD_LENGTH + m.UNDER_HEAD_LENGTH / 2)) / vol
head = st.GetPrimAtPath("/Asset/head")
head.GetAttribute("physics:mass").Set(float(rho * vol))
head.GetAttribute("physics:centerOfMass").Set(Gf.Vec3f(float(com), 0.0, 0.0))
# Screw position grid (mechanics.SCREW_GRID_M): two prismatic joints between base and carrier,
# offset_y (screw local Y = task Y, along the board) and offset_z (up), range +-GRID_LIMIT. Locked every
# physics step at the episode value by mechanics.ScrewResistance (MuJoCo joint range [v, v]).
# Chain: wall_mount(fixed) -> base -> offset_y -> slide_y -> offset_z -> slide_z -> insertion -> carrier -> turn -> head.
for name in ("slide_y", "slide_z"):
    Sdf.CopySpec(layer, Sdf.Path("/Asset/carrier"), layer, Sdf.Path(f"/Asset/{name}"))
for name, axis, b0, b1 in (("offset_y", "Y", "base", "slide_y"), ("offset_z", "Z", "slide_y", "slide_z")):
    Sdf.CopySpec(layer, Sdf.Path("/Asset/insertion"), layer, Sdf.Path(f"/Asset/{name}"))
    joint = st.GetPrimAtPath(f"/Asset/{name}")
    joint.GetAttribute("physics:axis").Set(axis)
    joint.GetAttribute("physics:lowerLimit").Set(-m.GRID_LIMIT)
    joint.GetAttribute("physics:upperLimit").Set(m.GRID_LIMIT)
    joint.CreateAttribute("newton:armature", Sdf.ValueTypeNames.Float).Set(m.GRID_ARMATURE)
    joint.GetRelationship("physics:body0").SetTargets([Sdf.Path(f"/Asset/{b0}")])
    joint.GetRelationship("physics:body1").SetTargets([Sdf.Path(f"/Asset/{b1}")])
st.GetPrimAtPath("/Asset/insertion").GetRelationship("physics:body0").SetTargets([Sdf.Path("/Asset/slide_z")])
layer.Save()
print(f"screw_m30.usdc: turn limit {math.degrees(m.TRAVEL / m.LEAD_PER_RAD):.1f} deg, mimic {1 / m.LEAD_PER_RAD:.3f}, "
      f"head mass {rho * vol:.3f} kg, COM x {com * 1000:.1f} mm, grid joints offset_y/offset_z +-{m.GRID_LIMIT * 1000:.0f} mm")

# ---- drill
layer, st = copy(os.path.join(assets, "drill.usdc"), os.path.join(out, "drill_m30.usdc"))
bit = st.GetPrimAtPath("/Asset/drill_spindle/hex_bit")
assert len(bit.GetAttribute("points").Get()) == 18  # original 3-section layout
sections = m.bit_sections(True)
counts, indices = m.hex_prism_triangles(len(sections))
bit.GetAttribute("points").Set([Gf.Vec3f(*map(float, p)) for p in np.vstack(sections)])
bit.GetAttribute("faceVertexCounts").Set(counts)
bit.GetAttribute("faceVertexIndices").Set(indices)
layer.Save()
print(f"drill_m30.usdc: hex_bit {m.FLATS * 1000:.2f} mm across flats, tip fillet R {m.BIT_TIP_FILLET * 1000:.1f} mm "
      f"({len(sections)} sections, tip face {(m.FLATS - 2 * m.BIT_TIP_FILLET) * 1000:.2f} mm)")
