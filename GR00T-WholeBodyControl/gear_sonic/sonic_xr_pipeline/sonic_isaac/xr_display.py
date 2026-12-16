"""Kit XR rendering only; no DeviceIO input, ZMQ publisher, or policy."""

from copy import deepcopy
import math
import time


def with_scene_height(xr_cfg, scene_height_m):
    """Copy XR settings and raise the apparent scene by lowering its viewpoint.

    The SDK adds anchor_pos to the tracked eye pose in simulation coordinates.
    Decreasing its Z lowers the virtual eye, so a positive scene_height_m makes
    the scene appear higher. This copy belongs to the display only.
    """
    try:
        height = float(scene_height_m)
        x, y, z = (float(value) for value in xr_cfg.anchor_pos)
    except (TypeError, ValueError, OverflowError) as exc:
        raise ValueError("XR scene height and three anchor coordinates must be finite numbers") from exc
    if not all(math.isfinite(value) for value in (height, x, y, z, z - height)):
        raise ValueError("XR scene height and three anchor coordinates must be finite numbers")
    result = deepcopy(xr_cfg)
    result.anchor_pos = (x, y, z - height)
    return result


class HeadsetStatus:
    """Existing Isaac XR instruction widget with retry while XR starts."""

    def __init__(self, *, enabled=True):
        self.display = None
        if enabled:
            from isaaclab_mimic.ui.instruction_display import InstructionDisplay
            self.display = InstructionDisplay(xr=True)
        self.previous = None
        self.last_attempt = 0.0
        self.warned = False

    def show(self, message):
        if self.display is None:
            return
        if message == self.previous or time.monotonic() - self.last_attempt < 1:
            return
        self.last_attempt = time.monotonic()
        try:
            self.display.show_demo(message)
            self.previous = message
        except Exception as exc:
            if not self.warned:
                print(f"[SONIC-ISAAC] XR status widget not ready: {exc}", flush=True)
                self.warned = True


REALIGN_BUTTONS = {
    # Kit XR input device path and gesture name, as read by Isaac Lab's
    # isaaclab_teleop/deprecated/openxr/openxr_device.py (_query_controller).
    "a": ("/user/hand/right", "a"),
    "b": ("/user/hand/right", "b"),
    "x": ("/user/hand/left", "x"),
    "y": ("/user/hand/left", "y"),
}


def _wrap_pi(angle):
    return math.atan2(math.sin(angle), math.cos(angle))


def _yaw_of_xyzw(x, y, z, w):
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


class XRDisplay:
    def __init__(self, xr_cfg, *, scene_height_m=0.15, view_right_m=0.0, view_back_m=0.0,
                 realign_button=None, realign_key=None):
        self.xr_cfg = with_scene_height(xr_cfg, scene_height_m)
        self.scene_height_m = float(scene_height_m)
        self.baseline_anchor_pos = tuple(float(value) for value in xr_cfg.anchor_pos)
        self.height_anchor_pos = tuple(float(value) for value in self.xr_cfg.anchor_pos)
        try:
            self.view_offset_m = (float(view_right_m), float(view_back_m))
        except (TypeError, ValueError, OverflowError) as exc:
            raise ValueError("XR view offsets must be finite numbers") from exc
        if not all(math.isfinite(value) for value in self.view_offset_m):
            raise ValueError("XR view offsets must be finite numbers")
        if realign_button is not None and realign_button not in REALIGN_BUTTONS:
            raise ValueError(f"XR realign button must be one of {sorted(REALIGN_BUTTONS)}")
        self.realign_button = realign_button
        # Terminal key (hand tracking, no controller): pressing it in this process's terminal
        # (T2) runs the same realign as the button. gear_sonic/utils/teleop/key_clutch.py.
        self.realign_key = None
        self._realign_keys = None
        if realign_key is not None:
            from gear_sonic.utils.teleop.key_clutch import TerminalKeys

            key = str(realign_key).strip().lower()
            if len(key) != 1:
                raise ValueError(f"XR realign key must be one character, got {realign_key!r}")
            self._realign_keys = TerminalKeys({"realign": key})
            if self._realign_keys.active:
                self.realign_key = key

        import carb.settings
        from isaaclab_teleop.xr_anchor_manager import XrAnchorManager

        self.settings = carb.settings.get_settings()
        self.anchor = XrAnchorManager(self.xr_cfg)
        if self.anchor.xr_core is None:
            self.anchor.cleanup()
            raise RuntimeError("Kit XR extensions are unavailable; start AppLauncher with xr=True")
        # Same headless activation used by Isaac Lab's TeleopSessionLifecycle.
        self.previous_enabled = self.settings.get("/xr/profile/ar/enabled")
        self.settings.set("/xr/profile/ar/enabled", True)
        if any(self.view_offset_m) or self.realign_button is not None or self.realign_key is not None:
            self._install_view_offset()
        self.anchor.reset()

    def _install_view_offset(self):
        """Keep the viewpoint at a fixed right/back offset in the robot's own heading frame.

        isaaclab_teleop's XrAnchorSynchronizer adds ``anchor_pos`` to the prim
        position in world axes and re-reads ``anchor_pos`` and ``anchor_rot``
        from this config on every ``pre_sync_update``. The offset is rotated by
        the anchor prim's (pelvis) current yaw, read from Fabric exactly as the
        synchronizer reads its position. Robot body axes: +X forward, +Y left.

        Optional realign button (solo press, then release): turns the anchor
        about Z so the headset's current forward direction becomes the robot's
        heading, and shifts it so the headset sits at the same right/back
        offset in the robot's frame. Only the XR view changes; robot control
        is untouched.
        """
        import numpy as np

        sync = getattr(self.anchor, "_anchor_sync", None)
        if sync is None or not hasattr(sync, "get_world_transform"):
            raise RuntimeError("XR view offset needs isaaclab_teleop XrAnchorSynchronizer.get_world_transform")
        prim_path = self.xr_cfg.anchor_prim_path
        if prim_path is None:
            raise RuntimeError("XR view offset needs a dynamic anchor_prim_path (robot pelvis)")
        original_sync = sync.sync_headset_to_anchor
        right, back = self.view_offset_m
        body_offset = np.array([-back, -right], dtype=np.float64)
        base_x, base_y, base_z = self.height_anchor_pos
        self.robot_yaw_rad = None
        self._yaw_read_error = None
        # World-axis XY correction and extra anchor yaw set by the realign button.
        self.realign_xy = np.zeros(2, dtype=np.float64)
        self.realign_count = 0
        self.realign_last = None
        self._realign_error = None
        self._button_names_logged = False
        self._button_state = {"held": False, "spoiled": False}
        cfg_x, cfg_y, cfg_z, cfg_w = (float(v) for v in self.xr_cfg.anchor_rot)
        self.extra_yaw_rad = 0.0
        self._cfg_rot_xyzw = (cfg_x, cfg_y, cfg_z, cfg_w)

        def robot_pose():
            import usdrt
            from isaaclab.sim.utils.stage import get_current_stage_id
            from usdrt import Rt

            rt_stage = usdrt.Usd.Stage.Attach(get_current_stage_id())
            prim = rt_stage.GetPrimAtPath(prim_path) if rt_stage is not None else None
            matrix = Rt.Xformable(prim).GetFabricHierarchyWorldMatrixAttr().Get() if prim else None
            if matrix is None:
                return None
            quat = matrix.ExtractRotationQuat()
            x, y, z = quat.GetImaginary()
            pos = matrix.ExtractTranslation()
            return _yaw_of_xyzw(x, y, z, quat.GetReal()), (float(pos[0]), float(pos[1]))

        def rotate(yaw, vec):
            c, s = math.cos(yaw), math.sin(yaw)
            return np.array([c * vec[0] - s * vec[1], s * vec[0] + c * vec[1]], dtype=np.float64)

        def gesture(device, name, kind):
            if device is None or not device.has_input_gesture(name, kind):
                return None
            return float(device.get_input_gesture_value(name, kind))

        def realign_pressed():
            """Rising-to-falling solo press of the configured button.

            Every A/B/X/Y combo of the SONIC PICO manager (A+X, B+Y, A+B, X+Y,
            A+B+X+Y) and its data-collection chords (left grip + A/B) touch
            another button while held, which cancels the press.
            """
            xr_core = self.anchor.xr_core
            devices = {path: xr_core.get_input_device(path) for path in ("/user/hand/left", "/user/hand/right")}
            if not self._button_names_logged and all(devices.values()):
                names = {path: sorted(str(n) for n in (dev.get_input_names() or ())) for path, dev in devices.items()}
                print(f"[SONIC-XR] Realign button '{self.realign_button}' inputs: {names}", flush=True)
                self._button_names_logged = True
            values = {key: gesture(devices[path], name, "click") for key, (path, name) in REALIGN_BUTTONS.items()}
            target = values[self.realign_button]
            if target is None:
                if self._button_names_logged and not getattr(self, "_missing_warned", False):
                    path, name = REALIGN_BUTTONS[self.realign_button]
                    print(f"[SONIC-XR] WARNING: realign gesture '{name}/click' not found on {path}", flush=True)
                    self._missing_warned = True
                return False
            others = any((v or 0.0) > 0.5 for k, v in values.items() if k != self.realign_button)
            left_grip = (gesture(devices["/user/hand/left"], "squeeze", "value") or 0.0) > 0.5
            state = self._button_state
            if target > 0.5:
                if not state["held"]:
                    state["held"], state["spoiled"] = True, False
                if others or left_grip:
                    state["spoiled"] = True
                return False
            fired = state["held"] and not state["spoiled"] and not others
            state["held"] = state["spoiled"] = False
            return fired

        def head_pose():
            from pxr import Gf

            xr_core = self.anchor.xr_core
            device = xr_core.get_input_device("displayDevice") or xr_core.get_input_device("/user/head")
            if device is None:
                return None
            desc = device.get_virtual_world_pose_desc("")
            if desc is None:
                return None
            try:
                from omni.kit.xr.core import XRPoseValidityFlags
                need = XRPoseValidityFlags.POSITION_VALID | XRPoseValidityFlags.ORIENTATION_VALID
                if desc.validity_flags & need != need:
                    return None
            except ImportError:
                pass
            matrix = desc.pose_matrix
            # XR device poses use local +X right, +Y up, -Z forward
            # (isaaclab_teleop camera_feed_kit_scene_ui.py).
            forward = matrix.TransformDir(Gf.Vec3d(0.0, 0.0, -1.0))
            horizontal = math.hypot(forward[0], forward[1])
            pos = matrix.ExtractTranslation()
            return math.atan2(forward[1], forward[0]), horizontal, (float(pos[0]), float(pos[1]))

        def realign(robot_yaw, robot_xy):
            anchor_world = sync.get_world_transform()
            head = head_pose()
            if anchor_world is None or head is None:
                return "headset or anchor pose not available"
            head_yaw, horizontal, head_xy = head
            if horizontal < 0.3:
                return f"look straight ahead (forward horizontal component {horizontal:.2f} < 0.30)"
            anchor_xy = np.asarray(anchor_world[0][:2], dtype=np.float64)
            delta = _wrap_pi(robot_yaw - head_yaw)
            self.extra_yaw_rad = _wrap_pi(self.extra_yaw_rad + delta)
            # Head offset from the anchor in world axes, after the anchor turns by delta.
            head_from_anchor = rotate(delta, np.asarray(head_xy) - anchor_xy)
            # New anchor XY = target head XY - head_from_anchor, with
            # target head XY = pelvis XY + R(robot_yaw) body_offset and
            # anchor XY = pelvis XY + base XY + R(robot_yaw) body_offset + realign_xy.
            self.realign_xy = -head_from_anchor - np.array([base_x, base_y], dtype=np.float64)
            self.realign_count += 1
            self.realign_last = {"head_yaw_deg": round(math.degrees(head_yaw), 1),
                                 "robot_yaw_deg": round(math.degrees(robot_yaw), 1),
                                 "turn_deg": round(math.degrees(delta), 1),
                                 "xy_correction_m": [round(float(v), 3) for v in self.realign_xy]}
            print(f"[SONIC-XR] Realigned view to robot heading: {self.realign_last}", flush=True)
            return None

        def apply_anchor_rot():
            half = 0.5 * self.extra_yaw_rad
            qz = (0.0, 0.0, math.sin(half), math.cos(half))
            x2, y2, z2, w2 = self._cfg_rot_xyzw
            x1, y1, z1, w1 = qz
            # extra yaw (world Z) applied after the configured anchor rotation
            self.xr_cfg.anchor_rot = (
                w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
                w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
                w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
                w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            )

        def sync_with_view_offset():
            try:
                pose = robot_pose()
            except Exception as exc:  # keep the headset alive; report once in status()
                pose, self._yaw_read_error = None, repr(exc)
            if pose is not None:
                yaw, pelvis_xy = pose
                self.robot_yaw_rad = yaw
                if self.realign_button is not None or self.realign_key is not None:
                    try:
                        button_fired = self.realign_button is not None and realign_pressed()
                        key_fired = self.realign_key is not None and self._realign_keys.pop("realign")
                        if key_fired:
                            print(f"[SONIC-XR] Realign key '{self.realign_key}' pressed", flush=True)
                        if button_fired or key_fired:
                            self._realign_error = realign(yaw, pelvis_xy)
                            if self._realign_error:
                                print(f"[SONIC-XR] Realign skipped: {self._realign_error}", flush=True)
                    except Exception as exc:
                        self._realign_error = repr(exc)
                        print(f"[SONIC-XR] Realign failed: {exc!r}", flush=True)
                apply_anchor_rot()
                dx, dy = rotate(yaw, body_offset) + self.realign_xy
                self.xr_cfg.anchor_pos = (base_x + dx, base_y + dy, base_z)
            original_sync()

        # The manager's subscription calls ``_sync.sync_headset_to_anchor()``
        # by attribute lookup, so this instance attribute takes effect.
        sync.sync_headset_to_anchor = sync_with_view_offset

    def status(self):
        import omni.kit.xr.system.openxr as openxr

        return {"instance_active": bool(openxr.get_instance_handle()),
                "session_active": bool(openxr.get_session_handle()),
                "anchor": self.anchor.anchor_headset_path,
                "view_height": {"scene_height_m": self.scene_height_m,
                                "baseline_anchor_pos": self.baseline_anchor_pos,
                                "effective_anchor_pos": tuple(float(v) for v in self.xr_cfg.anchor_pos)},
                "view_offset_m": {"right": self.view_offset_m[0], "back": self.view_offset_m[1],
                                  "robot_yaw_deg": (None if getattr(self, "robot_yaw_rad", None) is None
                                                    else round(math.degrees(self.robot_yaw_rad), 1)),
                                  "yaw_read_error": getattr(self, "_yaw_read_error", None)},
                "realign": {"button": self.realign_button,
                            "key": self.realign_key,
                            "count": getattr(self, "realign_count", 0),
                            "extra_yaw_deg": round(math.degrees(getattr(self, "extra_yaw_rad", 0.0)), 1),
                            "last": getattr(self, "realign_last", None),
                            "error": getattr(self, "_realign_error", None)}}

    def reset(self):
        self.anchor.reset()

    def close(self):
        self.settings.set("/xr/profile/ar/enabled", bool(self.previous_enabled))
        self.anchor.cleanup()
