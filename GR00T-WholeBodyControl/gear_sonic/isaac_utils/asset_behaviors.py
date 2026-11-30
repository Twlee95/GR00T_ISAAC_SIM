"""Enable the Sim 6.2 compatibility APIs used by ArtVIP behavior scripts."""


def enable_asset_behavior_extensions():
    from pathlib import Path

    import isaacsim
    import omni.kit.app

    manager = omni.kit.app.get_app().get_extension_manager()
    # The full workstation app registers this folder. Lab's smaller Kit
    # experience does not, even though the same installed Sim ships it.
    compatibility = Path(isaacsim.__file__).resolve().parent / "extsDeprecated"
    if compatibility.is_dir():
        manager.add_path(str(compatibility))
    for extension in ("omni.behavior.scripting.core", "isaacsim.core.api", "isaacsim.core.prims"):
        if not manager.is_extension_enabled(extension):
            manager.set_extension_enabled_immediate(extension, True)
        if not manager.is_extension_enabled(extension):
            raise RuntimeError(f"Required asset behavior extension is unavailable: {extension}")
