"""Build main_teleop_inspire_ftp.urdf: SONIC main_teleop.urdf body + Unitree Inspire FTP hands.

Usage: python build_main_teleop_inspire_ftp.py MAIN_TELEOP_URDF UNITREE_FTP_URDF OUT_URDF ISAAC_URDF_UTILS_PY

Body (29 joints, links, inertia, foot collisions) is kept from main_teleop.urdf unchanged.
The Dex3 subtree under {side}_hand_palm_joint is removed. The Inspire FTP subtree under
{side}_base_joint is copied from unitree_ros g1_29dof_rev_1_0_with_inspire_hand_FTP.urdf
(same mount origin on {side}_wrist_yaw_link); mesh paths are rewritten to
package://robot_description/meshes/inspire_ftp/.

Fixed joints inside the hand subtrees are then pre-merged here with Isaac Sim 6.2.0's own
urdf_utils merge helpers (same visual/collision composition and _merge_inertial), but with the
gimbal-lock branch of _rotation_matrix_to_rpy corrected. Reason (checked by running
isaacsim-asset 6.2.0.0 urdf_utils.merge_fixed_joints on this URDF): for pitch = -pi/2 that
function returns roll = atan2(R01, R02), which is roll + pi; the left hand mount
(rpy "pi -pi/2 0") therefore came out rotated 180 deg about the hand axis (left base_link and
the whole left thumb chain), while the right mount (pitch +pi/2) was correct.
After pre-merging, the hand subtrees contain no fixed joints, so the importer's merge does not
touch them.
"""
import importlib.util
import math
import sys
import xml.etree.ElementTree as ET

import numpy as np

teleop_path, ftp_path, out_path, utils_path = sys.argv[1:5]
MESH_PREFIX = "package://robot_description/meshes/inspire_ftp/"

spec = importlib.util.spec_from_file_location("isaac_urdf_utils", utils_path)
uu = importlib.util.module_from_spec(spec)
spec.loader.exec_module(uu)


def rotation_matrix_to_rpy(R):
    """URDF rpy (R = Rz(yaw) Ry(pitch) Rx(roll)); gimbal lock handled for both pitch signs."""
    sy = -R[2, 0]
    if abs(sy) >= 1.0 - 1e-12:
        pitch = math.copysign(math.pi / 2, sy)
        roll = math.atan2(R[0, 1], R[0, 2]) if sy > 0 else math.atan2(-R[0, 1], -R[0, 2])
        return (roll, pitch, 0.0)
    return (math.atan2(R[2, 1], R[2, 2]), math.asin(float(np.clip(sy, -1.0, 1.0))), math.atan2(R[1, 0], R[0, 0]))


uu._rotation_matrix_to_rpy = rotation_matrix_to_rpy  # used by uu._set_origin / uu._compose_origin


def parse(p):
    return ET.parse(p, parser=ET.XMLParser(target=ET.TreeBuilder(insert_comments=True)))


def subtree(root, start_joint):
    joints = {j.get("name"): j for j in root.findall("joint")}
    by_parent = {}
    for j in joints.values():
        by_parent.setdefault(j.find("parent").get("link"), []).append(j)
    names_j, names_l = [start_joint], []
    stack = [joints[start_joint].find("child").get("link")]
    while stack:
        link = stack.pop()
        names_l.append(link)
        for j in by_parent.get(link, []):
            names_j.append(j.get("name"))
            stack.append(j.find("child").get("link"))
    return names_j, names_l


def premerge_fixed(root, joint_names):
    """uu.merge_fixed_joints loop, restricted to the given joints, parent-first order."""
    while True:
        fixed = [j for j in root.findall("joint") if j.get("type") == "fixed" and j.get("name") in joint_names]
        if not fixed:
            return
        joint = fixed[0]
        parent_name, child_name = joint.find("parent").get("link"), joint.find("child").get("link")
        T_joint = uu._parse_origin(joint.find("origin"))
        parent, child = uu._find_link(root, parent_name), uu._find_link(root, child_name)
        for tag in ("visual", "collision"):
            for element in child.findall(tag):
                uu._compose_origin(element, T_joint)
                parent.append(element)
        uu._merge_inertial(parent, child, T_joint)
        for other in root.findall("joint"):
            if other is not joint and other.find("parent") is not None and other.find("parent").get("link") == child_name:
                other.find("parent").set("link", parent_name)
                uu._set_origin(other, T_joint @ uu._parse_origin(other.find("origin")))
        root.remove(joint)
        root.remove(child)


tele = parse(teleop_path)
troot = tele.getroot()
ftp = parse(ftp_path).getroot()

for side in ("left", "right"):
    dj, dl = subtree(troot, f"{side}_hand_palm_joint")
    for el in list(troot):
        if (el.tag == "joint" and el.get("name") in dj) or (el.tag == "link" and el.get("name") in dl):
            troot.remove(el)
    ij, il = subtree(ftp, f"{side}_base_joint")
    assert ftp.find(f"joint[@name='{side}_base_joint']/parent").get("link") == f"{side}_wrist_yaw_link"
    existing = {e.get("name") for e in troot if e.tag in ("link", "joint")}
    for el in ftp:
        if el.tag in ("link", "joint") and el.get("name") in set(ij) | set(il):
            assert el.get("name") not in existing, el.get("name")
            for m in el.iter("mesh"):
                m.set("filename", MESH_PREFIX + m.get("filename").split("/")[-1])
            troot.append(el)
    fixed = [j for j in ij if ftp.find(f"joint[@name='{j}']").get("type") == "fixed"]
    premerge_fixed(troot, set(fixed))
    print(side, "removed Dex3:", len(dj), "joints", len(dl), "links; added Inspire:", len(ij), "joints",
          len(il), "links; pre-merged fixed joints:", len(fixed))

ET.indent(tele, space="  ")
tele.write(out_path, encoding="utf-8", xml_declaration=True)
