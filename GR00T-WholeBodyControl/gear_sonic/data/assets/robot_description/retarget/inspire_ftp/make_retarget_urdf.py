"""Hand-only Inspire FTP URDF for dex-retargeting (one per side).

Source: unitree_ros robots/g1_description/inspire_hand/FTP_{side}_hand.urdf.
- root = {side}_base_link (wrist_yaw link and base_joint removed); visual/collision removed
  (dex-retargeting uses kinematics only); force-sensor fixed links removed.
- thumb_4 <mimic> re-expressed on thumb_2 (0.8024 * 0.9487): dex-retargeting's
  MimicJointKinematicAdaptor requires every mimic source to be an optimized target joint.
- {side}_{finger}_tip fixed links added at the centre of the distal mesh's last 2 mm along the joint->farthest-vertex axis.
"""
import sys, xml.etree.ElementTree as ET
import numpy as np, trimesh

src_dir, out_dir = sys.argv[1:3]
TIPS = {"thumb": "thumb_4", "index": "index_2", "middle": "middle_2", "ring": "ring_2", "little": "little_2"}
for side in ("left", "right"):
    tree = ET.parse(f"{src_dir}/FTP_{side}_hand.urdf"); r = tree.getroot()
    meshes = {l.get("name"): l.find("visual/geometry/mesh").get("filename") for l in r.findall("link") if l.find("visual/geometry/mesh") is not None}
    drop = {f"{side}_wrist_yaw_link"} | {l.get("name") for l in r.findall("link") if "force_sensor" in l.get("name")}
    for j in list(r.findall("joint")):
        if j.find("child").get("link") in drop or j.find("parent").get("link") in drop:
            r.remove(j)
    for l in list(r.findall("link")):
        if l.get("name") in drop:
            r.remove(l); continue
        for tag in ("visual", "collision"):
            for e in l.findall(tag): l.remove(e)
    for j in r.findall("joint"):
        m = j.find("mimic")
        if j.get("name") == f"{side}_thumb_4_joint":
            assert m.get("joint") == f"{side}_thumb_3_joint"
            m.set("joint", f"{side}_thumb_2_joint"); m.set("multiplier", repr(0.8024 * 0.9487))
    for finger, link in TIPS.items():
        mesh = trimesh.load(f"{src_dir}/../meshes/{meshes[f'{side}_{link}'].split('/')[-1]}")
        v = np.asarray(mesh.vertices); far = v[np.argmax(np.linalg.norm(v, axis=1))]
        axis = far / np.linalg.norm(far); proj = v @ axis
        tip = v[proj >= proj.max() - 0.002].mean(axis=0)  # centre of the distal 2 mm cap
        ET.SubElement(r, "link", name=f"{side}_{finger}_tip")
        j = ET.SubElement(r, "joint", name=f"{side}_{finger}_tip_joint", type="fixed")
        ET.SubElement(j, "origin", xyz=" ".join(f"{x:.6f}" for x in tip), rpy="0 0 0")
        ET.SubElement(j, "parent", link=f"{side}_{link}"); ET.SubElement(j, "child", link=f"{side}_{finger}_tip")
        print(side, finger, "tip in", link, np.round(tip, 4))
    ET.indent(tree, space="  "); tree.write(f"{out_dir}/inspire_ftp_{side}_retarget.urdf", encoding="utf-8", xml_declaration=True)
