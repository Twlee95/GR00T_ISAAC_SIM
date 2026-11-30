"""Repair legacy workspace asset paths without changing scene/physics data.

Run with Isaac's USD Python libraries available. Dry-run is the default. A
separate, empty --backup-dir is required with --apply. No simulator is started.
"""

from __future__ import annotations

import argparse
from collections import deque
import glob
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
from urllib.parse import unquote, urlparse


CAMERA_SUFFIX = "/isaacsim/kit/resources/models/camera/camera.usd"

# Exact files confirmed in this workspace. Never infer a different object's
# identity from a similar filename (notably the missing pt3.usd).
VERIFIED_RELOCATIONS = {
    "saved_usd/rock/namaqualand_boulder_05_4k.usdc": {
        "./textures/namaqualand_boulder_05_nor_gl_4k.exr":
            "saved_usd/rock/exr_backup/namaqualand_boulder_05_nor_gl_4k.exr",
        "./textures/namaqualand_boulder_05_rough_4k.exr":
            "saved_usd/rock/exr_backup/namaqualand_boulder_05_rough_4k.exr",
    },
    "artvip_scenes/Interactive_scene/kitchen/07item/kitchenware005/model_kitchenware005.usd": {
        "../../../../../../Isaac Sim 4.5/isaac-sim-assets/Materials/2023_2_1/Base/Glass/Clear_Glass.mdl":
            "artvip_scenes/Interactive_scene/kitchen/door/Isaac Sim 4.5/isaac-sim-assets/Materials/2023_2_1/Base/Glass/Clear_Glass.mdl",
    },
}


def local_path(value: str) -> str | None:
    """Keep network and resolver-specific identifiers unchanged."""
    value = value.replace("\\", "/")
    if value.startswith("file:"):
        parsed = urlparse(value)
        return unquote(parsed.path) if parsed.netloc in ("", "localhost") else None
    if ":" in value:
        return None
    return value


def rewrite_asset(value: str, layer_path: Path, workspace: Path) -> str:
    raw = local_path(value)
    if not raw:
        return value
    target = None
    if layer_path.is_relative_to(workspace):
        relative_layer = layer_path.relative_to(workspace).as_posix()
        replacement = VERIFIED_RELOCATIONS.get(relative_layer, {}).get(raw)
        if replacement:
            return Path(os.path.relpath(workspace / replacement, layer_path.parent)).as_posix()
    marker = "isaac-sim/artvip_scenes/"
    if marker in raw:
        prefix, tail = raw.split(marker, 1)
        if prefix not in ("../../", "/root/", "/home/user1/"):
            return value
        # Collapse only the known broken root prefix, NOT kitchen/kitchen or
        # other repeated directory names that really exist in the source pack.
        while tail.startswith("artvip_scenes/"):
            tail = tail[len("artvip_scenes/"):]
        target = workspace / "artvip_scenes" / tail
    elif raw.startswith("/root/workspace/"):
        target = workspace / raw[len("/root/workspace/"):]
    elif raw.startswith(str(workspace) + "/"):
        target = Path(raw)
    elif raw.endswith(CAMERA_SUFFIX):
        target = workspace / "saved_usd/shared_assets/camera.usd"
    if target is None:
        return value
    target = target.resolve()
    if not target.is_relative_to(workspace):
        raise ValueError(f"Refusing path outside workspace: {value}")
    return Path(os.path.relpath(target, layer_path.parent)).as_posix()


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def prepare_layer(source, path: Path, workspace: Path):
    """Include shader assets and deleted/ordered list-op entries, not just arcs."""
    from pxr import Sdf, UsdUtils

    clone = Sdf.Layer.CreateAnonymous("asset-path-repair.usda")
    clone.TransferContent(source)
    edits = {}

    def rewrite(value):
        result = rewrite_asset(value, path, workspace)
        if result != value:
            edits[value] = result
        return result

    UsdUtils.ModifyAssetPaths(clone, rewrite, True)
    return clone, edits


def audit_dependencies(roots: list[Path]) -> dict:
    """Resolve local layers and textures statically; do not fetch network USDs."""
    from pxr import Sdf, UsdUtils

    pending = deque(roots)
    visited, missing, remote, mdl_modules = set(), [], set(), set()
    while pending:
        path = pending.popleft().resolve()
        if path in visited:
            continue
        visited.add(path)
        layer = Sdf.Layer.FindOrOpen(str(path))
        if layer is None:
            raise RuntimeError(f"Cannot read USD layer: {path}")
        references = set().union(*UsdUtils.ExtractExternalReferences(str(path)))
        for value in sorted(references):
            if not value:
                continue
            raw = local_path(value)
            if raw is None:
                remote.add(value)
                continue
            if "/" not in raw and raw.endswith(".mdl"):
                # Bare module names are resolved by Kit's MDL search paths,
                # not relative to the USD's directory (e.g. OmniPBR.mdl).
                mdl_modules.add(raw)
                continue
            resolved = (path.parent / raw).resolve()
            if "<UDIM>" in raw:
                exists = bool(glob.glob(str(resolved).replace("<UDIM>", "[0-9][0-9][0-9][0-9]")))
            else:
                exists = resolved.is_file()
            if not exists:
                missing.append({"layer": str(path), "asset": value, "resolved": str(resolved)})
            elif resolved.suffix.lower() in (".usd", ".usda", ".usdc"):
                pending.append(resolved)
    return {"local_layers": len(visited), "missing": missing, "remote": sorted(remote),
            "mdl_search_modules": sorted(mdl_modules)}


def restore_empty_layer(target: Path, source: Path, workspace: Path, backup: Path) -> dict:
    """Restore only an empty, damaged layer; never overwrite nonempty user work."""
    from pxr import Sdf

    target, source = target.resolve(), source.resolve()
    if not target.is_relative_to(workspace) or target.suffix != ".usd":
        raise ValueError("Recovery target must be a USD file inside the workspace")
    initial = target.stat()
    if initial.st_size != 0:
        raise ValueError("Recovery refuses to replace a nonempty file")
    recovered = target.with_name(target.stem + "_recovered" + target.suffix)
    if recovered.exists():
        raise ValueError(f"Recovery copy already exists: {recovered}")
    original = Sdf.Layer.FindOrOpen(str(source))
    if original is None:
        raise ValueError(f"Cannot read recovery backup: {source}")
    repaired, edits = prepare_layer(original, target, workspace)
    shutil.copy2(target, backup / "overwritten-empty.usd")
    fd, temporary = tempfile.mkstemp(prefix=".recover-usd-", suffix=".usd", dir=target.parent)
    os.close(fd)
    try:
        if not repaired.Export(temporary, args={"format": "usdc"}):
            raise RuntimeError("Could not export recovery layer")
        shutil.copymode(source, temporary)
        check = Sdf.Layer.FindOrOpen(temporary)
        if check is None or check.ExportToString() != repaired.ExportToString():
            raise RuntimeError("Exported recovery does not match the repaired backup")
        # A fresh name avoids stale GUI layer caches, and link() refuses to
        # overwrite a concurrently created copy. Both names have the same
        # directory anchor, so relative asset paths keep their meaning.
        os.link(temporary, recovered)
        current = target.stat()
        if (current.st_size, current.st_mtime_ns) != (0, initial.st_mtime_ns):
            raise RuntimeError("Recovery target changed; refusing replacement")
        os.replace(temporary, target)
        # Do not keep the two user files hard-linked: edits to either must
        # not truncate the other. Replace the recovery copy with its own inode.
        fd2, copy_temp = tempfile.mkstemp(prefix=".recovered-copy-", suffix=".usd", dir=target.parent)
        os.close(fd2)
        try:
            shutil.copy2(target, copy_temp)
            os.replace(copy_temp, recovered)
        finally:
            Path(copy_temp).unlink(missing_ok=True)
    finally:
        Path(temporary).unlink(missing_ok=True)
    report = {"restored": str(target), "gui_copy": str(recovered), "source": str(source),
              "size": target.stat().st_size, "sha256": digest(target), "edits": edits}
    (backup / "recovery-manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    from pxr import Sdf, UsdUtils

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", required=True, type=Path)
    parser.add_argument("--backup-dir", type=Path)
    parser.add_argument("--camera-source", type=Path)
    parser.add_argument("--restore-empty-from", type=Path)
    parser.add_argument("--restore-target", type=Path)
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    workspace = args.workspace.resolve()
    backup = args.backup_dir.resolve() if args.backup_dir else None
    if args.apply and (backup is None or not backup.is_dir() or any(backup.iterdir())):
        parser.error("--apply requires an existing empty --backup-dir")
    if args.restore_empty_from or args.restore_target:
        if not args.apply or not args.restore_empty_from or not args.restore_target:
            parser.error("Recovery requires --apply, --restore-empty-from and --restore-target")
        if backup.is_relative_to(workspace):
            parser.error("Backup directory must be outside the workspace")
        print(json.dumps(restore_empty_layer(args.restore_target, args.restore_empty_from,
                                            workspace, backup), indent=2))
        return
    roots = sorted(p for p in (workspace / "saved_usd").rglob("*")
                   if p.suffix.lower() in (".usd", ".usda", ".usdc"))
    roots = sorted(set(roots) | {workspace / relative for relative in VERIFIED_RELOCATIONS
                                if (workspace / relative).is_file()})
    camera_target = workspace / "saved_usd/shared_assets/camera.usd"
    plans = []
    for path in roots:
        source = Sdf.Layer.FindOrOpen(str(path))
        if source is None:
            raise RuntimeError(f"Cannot read USD layer: {path}")
        required = set().union(*UsdUtils.ExtractExternalReferences(str(path)))
        clone, edits = prepare_layer(source, path, workspace)
        if not edits:
            continue
        for old, new in edits.items():
            # Deleted/ordered list-op items are identifiers, not files that
            # need to exist. Rebase them too, preserving exclusion semantics.
            if old not in required:
                continue
            target = (path.parent / new).resolve()
            if target == camera_target and not target.exists():
                if args.camera_source is None or not args.camera_source.is_file():
                    raise RuntimeError("Missing --camera-source for portable camera copy")
                camera = Sdf.Layer.FindOrOpen(str(args.camera_source))
                if camera is None or camera.GetExternalReferences():
                    raise RuntimeError("Camera resource is not self-contained")
            elif not target.is_file():
                raise RuntimeError(f"Replacement asset does not exist: {target}")
        plans.append((path, clone, digest(path), edits))

    report = {"apply": args.apply, "workspace": str(workspace),
              "backup": str(backup) if backup else None,
              "files": [{"file": str(p), "sha256_before": sha, "edits": edits}
                        for p, _, sha, edits in plans]}
    if not args.apply:
        print(json.dumps(report, indent=2))
        return

    # Back up every original before performing any replacement. Keep backups
    # outside the source asset tree to avoid opening them under a new anchor.
    if backup.is_relative_to(workspace):
        raise RuntimeError("Backup directory must be outside the workspace")
    for path, _, sha, _ in plans:
        if digest(path) != sha:
            raise RuntimeError(f"File changed during planning; refusing overwrite: {path}")
        destination = backup / path.relative_to(workspace)
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, destination)
    report["created_assets"] = []
    if any((p.parent / new).resolve() == camera_target
           for p, _, _, edits in plans for new in edits.values()) and not camera_target.exists():
        camera_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.camera_source, camera_target)
        report["created_assets"].append(str(camera_target))

    for path, clone, sha, _ in plans:
        with path.open("rb") as stream:
            binary = stream.read(8) == b"PXR-USDC"
        fd, temporary = tempfile.mkstemp(prefix=".asset-path-repair-", suffix=path.suffix, dir=path.parent)
        os.close(fd)
        try:
            if not clone.Export(temporary, args={"format": "usdc" if binary else "usda"}):
                raise RuntimeError(f"Could not export repaired layer: {path}")
            shutil.copymode(path, temporary)
            if digest(path) != sha:
                raise RuntimeError(f"File changed before replacement: {path}")
            os.replace(temporary, path)
        finally:
            Path(temporary).unlink(missing_ok=True)
    report["dependency_audit"] = audit_dependencies([p for p, _, _, _ in plans])
    (backup / "manifest.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
