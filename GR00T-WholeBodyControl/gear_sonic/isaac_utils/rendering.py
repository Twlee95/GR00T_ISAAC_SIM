"""RTX camera settings for Isaac Lab 3 without changing the physics backend."""


def configure_rtx_antialiasing(env_cfg, mode="DLSS"):
    from isaaclab.sensors import CameraCfg
    from isaaclab_physx.renderers import IsaacRtxRendererCfg
    from isaaclab_tasks.utils.presets import set_isaac_rtx_global_settings

    # Lab 3 owns rendering on cameras (possibly through renderer presets),
    # rather than the removed SimulationCfg.render field.
    for scene_cfg in vars(env_cfg.scene).values():
        if isinstance(scene_cfg, CameraCfg):
            if scene_cfg.renderer_cfg is None:
                scene_cfg.renderer_cfg = IsaacRtxRendererCfg()
            set_isaac_rtx_global_settings(scene_cfg.renderer_cfg, antialiasing_mode=mode)
