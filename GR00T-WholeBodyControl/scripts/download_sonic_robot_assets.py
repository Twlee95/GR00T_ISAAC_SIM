"""Fetch the unmodified official SONIC training URDF and its referenced meshes."""

import hashlib
import json
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET


REVISION = "b042411fae38ee4d1af9aac82a37a1f8d14d6dd0"
ROOT = Path(__file__).resolve().parents[1]
PREFIX = "gear_sonic/data/assets/"


def enable_teleop_hands(data):
    robot = ET.fromstring(data)
    names = {f"{side}_hand_{finger}_{index}_joint" for side in ("left", "right")
             for finger, count in (("thumb", 3), ("index", 2), ("middle", 2))
             for index in range(count)}
    found = set()
    for joint in robot.findall("joint"):
        if joint.attrib["name"] in names:
            if joint.attrib["type"] != "fixed" or joint.find("limit") is None:
                raise RuntimeError("Unexpected official hand joint definition")
            joint.set("type", "revolute")
            found.add(joint.attrib["name"])
    if found != names:
        raise RuntimeError("Official URDF is missing expected Dex3 joints")
    return ET.tostring(robot, encoding="utf-8", xml_declaration=True)


def download(relative):
    path = ROOT / PREFIX / relative
    url = f"https://raw.githubusercontent.com/NVlabs/GR00T-WholeBodyControl/{REVISION}/{PREFIX}{relative}"
    data = urllib.request.urlopen(url, timeout=120).read()
    if data.startswith(b"version https://git-lfs.github.com/spec/v1"):
        pointer = dict(line.split(" ", 1) for line in data.decode().splitlines())
        data = urllib.request.urlopen(
            f"https://media.githubusercontent.com/media/NVlabs/GR00T-WholeBodyControl/{REVISION}/{PREFIX}{relative}",
            timeout=120,
        ).read()
        if hashlib.sha256(data).hexdigest() != pointer["oid"].split(":")[1]:
            raise RuntimeError(f"Official mesh checksum mismatch: {relative}")
        if len(data) != int(pointer["size"]):
            raise RuntimeError(f"Official mesh size mismatch: {relative}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.exists() and path.read_bytes() != data:
        raise RuntimeError(f"Refusing to overwrite a different existing asset: {path}")
    if not path.exists():
        path.write_bytes(data)
    print(f"Verified {relative}: {len(data)} bytes", flush=True)
    return data


def main():
    urdf = "robot_description/urdf/g1/main.urdf"
    data = download(urdf)
    paths = {urdf: hashlib.sha256(data).hexdigest()}
    meshes = {mesh.attrib["filename"].removeprefix("package://")
              for mesh in ET.fromstring(data).iter("mesh")}
    for mesh in sorted(meshes):
        paths[mesh] = hashlib.sha256(download(mesh)).hexdigest()
    manifest = ROOT / PREFIX / "sonic_training_robot_manifest.json"
    manifest.write_text(json.dumps({"repository": "NVlabs/GR00T-WholeBodyControl",
                                    "revision": REVISION, "sha256": paths}, indent=2) + "\n")
    (ROOT / PREFIX / "robot_description/urdf/g1/main_teleop.urdf").write_bytes(
        enable_teleop_hands(data)
    )


if __name__ == "__main__":
    main()
