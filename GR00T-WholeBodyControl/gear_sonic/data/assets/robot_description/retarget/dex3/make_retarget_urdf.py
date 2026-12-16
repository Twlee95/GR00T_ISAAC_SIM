"""Hand-only Dex3-1 URDFs for dex-retargeting (one per side), kinematics only.

Source: unitreerobotics/xr_teleoperate assets/unitree_hand/unitree_dex3_{left,right}.urdf
(commit 7e5026e4732cf166bcd1210d7958a75575d5fc95). Unitree's own retarget URDFs: palm links and
the 7 finger joints are identical to gear_sonic main_teleop.urdf (origin/axis checked); the only
difference is thumb_1 range on one side (Unitree upper/lower 0.920 vs main_teleop 1.047 rad).
They add base_link (palm rotated), base_link_{thumb,index,middle} and {thumb,index,middle}_tip
fixed links used by unitree_dex3.yml.

Changes here: visual/collision elements removed (dex-retargeting uses kinematics only, so the STL
meshes are not needed). Everything else is copied unchanged.

Usage: python make_retarget_urdf.py <xr_teleoperate>/assets/unitree_hand <out_dir>
"""
import sys
import xml.etree.ElementTree as ET

src_dir, out_dir = sys.argv[1:3]
for side in ("left", "right"):
    tree = ET.parse(f"{src_dir}/unitree_dex3_{side}.urdf")
    root = tree.getroot()
    for link in root.findall("link"):
        for tag in ("visual", "collision"):
            for element in link.findall(tag):
                link.remove(element)
    ET.indent(tree, space="  ")
    tree.write(f"{out_dir}/dex3_{side}_retarget.urdf", encoding="utf-8", xml_declaration=True)
    print(side, [j.get("name") for j in root.findall("joint")])
