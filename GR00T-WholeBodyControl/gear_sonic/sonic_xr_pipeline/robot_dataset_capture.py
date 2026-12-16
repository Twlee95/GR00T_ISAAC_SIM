"""G1 robot-view RGB and joint-state dataset recording."""

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.recorders.recorders_cfg import (
    ActionStateRecorderManagerCfg,
)
from isaaclab.managers import RecorderTerm, RecorderTermCfg
from isaaclab.sensors import CameraCfg
from isaaclab.utils import configclass

# Real RealSense D435 RGB stream at 1920x1080 (full 16:9 sensor, datasheet RGB FOV 69.4 x 42.5 deg +/-3).
# Default intrinsics: measured D435 color 1920x1080 (Intel community "Intrinsics & Laser Power - Python":
# fx 1392.01, fy 1392.87 -> 69.2 x 42.4 deg). (640x480 would be a side-cropped 4:3 stream, 55.5 x 43.1 deg.)
# SONIC_EGO_RES="WxH" renders a smaller 16:9 image with the same FOV (fx, fy scaled by W/1920, H/1080).
# SONIC_EGO_FXFY="fx,fy" uses your own camera's "Color / 1920x1080" values (rs-enumerate-devices -c).
# Principal point stays centred.
D435_RGB_FULL = (1920, 1080)
D435_1920X1080_FX_FY = (1392.01, 1392.87)
EGO_HORIZONTAL_APERTURE = 20.955  # only focal/aperture ratios matter


def ego_camera_size():
    import os

    spec = os.environ.get("SONIC_EGO_RES", "").strip().lower()
    width, height = (int(v) for v in spec.split("x")) if spec else D435_RGB_FULL
    if width <= 0 or height <= 0 or width * D435_RGB_FULL[1] != height * D435_RGB_FULL[0]:
        raise ValueError("SONIC_EGO_RES must be a 16:9 size WxH, e.g. 1920x1080, 1280x720 or 640x360")
    return width, height


EGO_WIDTH, EGO_HEIGHT = ego_camera_size()


def ego_output_size():
    """Saved frame size. Default 640x480: the D435 4:3 colour stream (centre 4:3 of the 16:9 sensor image,
    then downscaled). SONIC_EGO_OUTPUT=native keeps the rendered 16:9 frame."""
    import os

    spec = os.environ.get("SONIC_EGO_OUTPUT", "640x480").strip().lower()
    if spec == "native":
        return None
    width, height = (int(v) for v in spec.split("x"))
    if width <= 0 or height <= 0 or width * EGO_HEIGHT > height * EGO_WIDTH:
        raise ValueError("SONIC_EGO_OUTPUT must be 'native' or WxH no wider than the rendered aspect, e.g. 640x480")
    return width, height


EGO_OUTPUT = ego_output_size()


def _area_resample(values, size, axis):
    """Exact area average of piecewise-constant pixels along one axis (fractional bins, no extra deps)."""
    import numpy as np

    length = values.shape[axis]
    shape = list(values.shape)
    shape[axis] = 1
    cumulative = np.concatenate([np.zeros(shape, np.float32), np.cumsum(values, axis=axis, dtype=np.float32)], axis=axis)
    edges = np.linspace(0.0, length, size + 1)
    lower = np.minimum(np.floor(edges).astype(int), length)
    upper = np.minimum(lower + 1, length)
    frac = edges - lower
    expand = [None] * values.ndim
    expand[axis] = slice(None)
    frac = frac[tuple(expand)]
    at_edges = (np.take(cumulative, lower, axis=axis) * (1.0 - frac)
                + np.take(cumulative, upper, axis=axis) * frac)
    return np.diff(at_edges, axis=axis) * (size / length)


def d435_stream_frame(image):
    """Rendered HxWx3 uint8 frame -> saved frame: centre crop to the output aspect (sides only), then
    area downscale (step 1 of the D435 pipeline: 1920x1080 -> centre 1440x1080 -> 640x480)."""
    import numpy as np

    if EGO_OUTPUT is None:
        return image
    out_w, out_h = EGO_OUTPUT
    height, width = image.shape[:2]
    crop_w = int(round(height * out_w / out_h))
    x0 = (width - crop_w) // 2
    cropped = image[:, x0:x0 + crop_w, :3].astype(np.float32)
    resized = _area_resample(_area_resample(cropped, out_h, 0), out_w, 1)
    return np.clip(np.rint(resized), 0, 255).astype(np.uint8)


def ego_camera_intrinsics():
    """(focal_length, horizontal_aperture, vertical_aperture, hfov_deg, vfov_deg) at EGO_WIDTH x EGO_HEIGHT."""
    import math
    import os

    spec = os.environ.get("SONIC_EGO_FXFY", "").strip()
    fx, fy = (float(v) for v in spec.split(",")) if spec else D435_1920X1080_FX_FY
    if not (math.isfinite(fx) and math.isfinite(fy) and fx > 0 and fy > 0):
        raise ValueError("SONIC_EGO_FXFY must be two positive 1920x1080 pixel focal lengths 'fx,fy'")
    fx *= EGO_WIDTH / D435_RGB_FULL[0]
    fy *= EGO_HEIGHT / D435_RGB_FULL[1]
    focal = fx * EGO_HORIZONTAL_APERTURE / EGO_WIDTH       # fx = W * focal / h_aperture
    vertical = focal * EGO_HEIGHT / fy                      # fy = H * focal / v_aperture
    hfov = math.degrees(2 * math.atan(EGO_WIDTH / (2 * fx)))
    vfov = math.degrees(2 * math.atan(EGO_HEIGHT / (2 * fy)))
    return focal, EGO_HORIZONTAL_APERTURE, vertical, hfov, vfov


class RobotDatasetRecorder(RecorderTerm):
    """Record synchronized robot RGB and G1 state after every environment step."""

    _probed = False

    def record_post_step(self):
        if not RobotDatasetRecorder._probed:
            RobotDatasetRecorder._probed = True
            try:
                import omni.usd
                from pxr import UsdGeom, Usd
                st = omni.usd.get_context().get_stage()
                for pa in ['/World/envs/env_0/Kitchen',
                           '/World/envs/env_0/Kitchen/model_table_04',
                           '/World/envs/env_0/Object',
                           '/World/envs/env_0/Robot']:
                    pr = st.GetPrimAtPath(pa)
                    if pr:
                        m = UsdGeom.Xformable(pr).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
                        t = m.ExtractTranslation()
                        q = m.ExtractRotationQuat()
                        i = q.GetImaginary()
                        print('[PROBE] %-20s pos=(%.3f, %.3f, %.3f) rot=(%.4f, %.4f, %.4f, %.4f)' % (
                            pa.split('/')[-1], t[0], t[1], t[2], q.GetReal(), i[0], i[1], i[2]), flush=True)
                    else:
                        print('[PROBE]', pa, 'NOT FOUND', flush=True)
            except Exception as e:
                print('[PROBE] error:', e, flush=True)
        camera = self._env.scene["robot_pov_cam"]
        robot = self._env.scene["robot"]

        out = {}
        for name in ("demo_cam_front", "demo_cam_side"):
            if name in self._env.scene.keys():
                out[name] = self._env.scene[name].data.output["rgb"].clone()
        return "obs/robot_learning", {
            **out,
            "rgb": camera.data.output["rgb"].clone(),
            "joint_pos": robot.data.joint_pos.clone(),
            "joint_vel": robot.data.joint_vel.clone(),
            "root_pose": robot.data.root_link_pose_w.clone(),
            "raw_action": self._env.action_manager.action.clone(),
        }


@configclass
class RobotDatasetRecorderManagerCfg(ActionStateRecorderManagerCfg):
    record_robot_dataset = RecorderTermCfg(
        class_type=RobotDatasetRecorder,
    )


def install_robot_dataset_camera(env_cfg):
    """Attach an RGB camera to the physical G1 D435 link."""

    training_urdf = bool(getattr(env_cfg.scene.robot.spawn, "asset_path", ""))
    focal, h_aperture, v_aperture, hfov, vfov = ego_camera_intrinsics()
    print(f"[SONIC-VIDEO] ego camera {EGO_WIDTH}x{EGO_HEIGHT}: focal {focal:.3f}, aperture "
          f"{h_aperture:.3f} x {v_aperture:.3f} -> FOV {hfov:.1f} x {vfov:.1f} deg (D435 RGB 1920x1080 FOV); saved frames: "
          f"{'native' if EGO_OUTPUT is None else '%dx%d centre 4:3 crop' % EGO_OUTPUT}", flush=True)
    env_cfg.scene.robot_pov_cam = CameraCfg(
        prim_path=(
            "{ENV_REGEX_NS}/Robot/torso_link/RobotLearningCamera" if training_urdf else
            "{ENV_REGEX_NS}/Robot/torso_link/d435_link/"
            "RobotLearningCamera"
        ),
        update_period=0.0,
        # D435 RGB 1920x1080 (16:9) by default, or a smaller 16:9 size with the same FOV (SONIC_EGO_RES).
        # GR00T N1.7 preprocessing letterboxes to square and resizes to 256. Was 640x480, before that 341x256.
        width=EGO_WIDTH,
        height=EGO_HEIGHT,
        data_types=["rgb"],
        spawn=sim_utils.PinholeCameraCfg(
            # D435 RGB 1920x1080 FOV (see ego_camera_intrinsics). Earlier: 640x480 with fx 608.8 (55.5 x 43.1 deg);
            # before that focal_length=15.13 square pixels on 640x480 (69.4 x 54.9 deg).
            focal_length=focal,
            horizontal_aperture=h_aperture,
            vertical_aperture=v_aperture,
            clipping_range=(0.1, 20.0),
        ),
        offset=CameraCfg.OffsetCfg(
            # D435 렌즈를 외장 앞으로 이동하고 G1 전방축(+X)에 정렬
            # The training URDF has no D435 link; use a virtual torso mount.
            # Training URDF: official Unitree g1_29dof_rev_1_0.urdf d435_joint on torso_link,
            # xyz=(0.0576235, 0.01753, 0.42987), rpy=(0, 0.8307767239493009, 0) -> 47.6 deg
            # pitched down. rot is (x, y, z, w) in the "world" convention (+X forward, +Z up).
            # Was pos=(0.12, 0.0, 0.4), rot=identity (level, straight ahead).
            pos=(0.0576235, 0.01753, 0.42987) if training_urdf else (0.0, 0.0, 0.0),
            rot=(0.0, 0.40354529635239006, 0.0, 0.9149596678498247) if training_urdf else
                (-0.4055798351764679, 0.40557971596717834, 0.5792279839515686, -0.5792279243469238),
            convention="world" if training_urdf else "opengl",
        ),
    )
