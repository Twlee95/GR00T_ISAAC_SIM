"""PICO/OpenXR hand tracking -> Inspire FTP (RH56DFTP) hand joints with dex-retargeting.

Enabled in T1 by ``start_pico_sonic_teleop.sh --inspire-retarget`` (sets SONIC_INSPIRE_RETARGET=1).
IsaacTeleopReader passes each DeviceIO poll's hand data to ``InspireHandRetargetPublisher.update``;
a worker thread retargets both hands and publishes the 6 actuated joint targets per hand on
ZMQ PUB ``tcp://*:5558`` (topic ``inspire_hand``, JSON). T2 (``--hand inspire_ftp``) subscribes.

Retargeting follows isaacteleop 1.4.145 DexHandRetargeter._compute_hand and Isaac Lab v3.0.0
UnitreeG1DexRetargeting (G1 Inspire): OpenXR 26 joints -> 21 keypoints (wrist, thumb
metacarpal..tip, other fingers proximal..tip), centred at the wrist, rotated into the wrist frame,
then into the robot hand base frame, then dex-retargeting DexPilot (scaling 1.2, low-pass 0.2).

OPENXR_TO_FTP_BASE (row vectors, p_base = p_wrist @ M): OpenXR hand joint frame is +Y out of the
back of the hand, -Z toward the fingertips, thumb on +X (left) / -X (right). The FTP base_link
frame (unitree_ros FTP_{side}_hand.urdf, checked by forward kinematics) has fingers along +z,
fingers curling toward +y (palm side) and the thumb on +x (left) / -x (right). Hence
X -> +x, Y -> -y, Z -> -z for both hands.
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

logger = logging.getLogger(__name__)

PORT = int(os.environ.get("SONIC_INSPIRE_PORT", "5558"))
TOPIC = b"inspire_hand"  # single-frame message: TOPIC + b" " + JSON (works with ZMQ_CONFLATE on the subscriber)
RATE_HZ = float(os.environ.get("SONIC_INSPIRE_RATE_HZ", "60"))
ASSET_DIR = Path(__file__).resolve().parents[2] / "data/assets/robot_description/retarget/inspire_ftp"

# OpenXR XR_HAND_JOINT indices: wrist 1, thumb 2-5, index 7-10, middle 12-15, ring 17-20, little 22-25.
OPENXR_TO_21 = [1, 2, 3, 4, 5, 7, 8, 9, 10, 12, 13, 14, 15, 17, 18, 19, 20, 22, 23, 24, 25]
OPENXR_TO_FTP_BASE = np.array([[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, -1.0]])
LEADERS = ("thumb_1", "thumb_2", "index_1", "middle_1", "ring_1", "little_1")
# --inspire-capture (SONIC_INSPIRE_CAPTURE=1): write raw OpenXR hand joints + retarget output for
# offline retarget analysis to <repo>/logs/inspire_capture_<UTC>.jsonl for CAPTURE_SECONDS, then stop.
CAPTURE_SECONDS = float(os.environ.get("SONIC_INSPIRE_CAPTURE_SECONDS", "60"))
# --inspire-finger-norm (SONIC_INSPIRE_FINGER_NORM=1): per-finger length normalisation of the DexPilot
# wrist->fingertip vectors (index/middle/ring/little). Each human vector is scaled so that the finger's
# straight length (|wrist->MCP| + its three bones, measured every frame from the tracked joints) maps to
# the robot's straight wrist->tip distance (URDF forward kinematics at q=0). Fingertip-to-fingertip
# vectors (pinch terms) and the thumb are unchanged. Without it, a long robot palm vs a scaled human hand
# leaves a flat objective and the warm-started optimiser can stay flexed after the hand opens.
FINGER_NORM = os.environ.get("SONIC_INSPIRE_FINGER_NORM", "0") not in ("", "0")


def hand_arrays(hand_data):
    """DeviceIO HandPoseT -> (positions (26,3), quaternions xyzw (26,4), valid (26,)) or None."""
    if hand_data is None:
        return None
    positions = np.zeros((26, 3))
    quaternions = np.zeros((26, 4))
    valid = np.zeros(26, dtype=bool)
    for i in range(26):
        joint = hand_data.joints.poses(i)
        p, o = joint.pose.position, joint.pose.orientation
        positions[i] = (p.x, p.y, p.z)
        quaternions[i] = (o.x, o.y, o.z, o.w)
        valid[i] = bool(joint.is_valid)
    return positions, quaternions, valid


def keypoints_in_base_frame(positions, quaternions):
    """21 keypoints, wrist-centred, in the FTP base_link frame (before dex-retargeting scaling)."""
    from scipy.spatial.transform import Rotation

    points = positions[OPENXR_TO_21] - positions[1]
    wrist_rotation = Rotation.from_quat(quaternions[1]).as_matrix()  # xyzw
    return points @ wrist_rotation @ OPENXR_TO_FTP_BASE


class InspireRetargeter:
    """Both hands; returns the 6 actuated FTP joints per hand in LEADERS order."""

    def __init__(self, asset_dir=ASSET_DIR):
        import tempfile

        import yaml
        from dex_retargeting.retargeting_config import RetargetingConfig

        self.hands, self.order, self.norm = {}, {}, {}
        for side in ("left", "right"):
            config_path = asset_dir / f"inspire_ftp_{side}_dexpilot.yml"
            config = yaml.safe_load(config_path.read_text())
            config["retargeting"]["urdf_path"] = str(asset_dir / f"inspire_ftp_{side}_retarget.urdf")
            fd, path = tempfile.mkstemp(suffix=".yml", prefix=f"inspire_{side}_")
            with os.fdopen(fd, "w") as f:
                yaml.safe_dump(config, f)
            retargeting = RetargetingConfig.load_from_file(path).build()
            names = list(retargeting.optimizer.robot.dof_joint_names)
            self.hands[side] = retargeting
            self.order[side] = np.array([names.index(f"{side}_{j}_joint") for j in LEADERS])
            if FINGER_NORM:
                self.norm[side] = self._finger_norm_rows(config["retargeting"], retargeting.optimizer)

    @staticmethod
    def _finger_norm_rows(cfg, optimizer):
        """[(reference row, keypoint tip index, robot straight wrist->tip length)] for index..little."""
        import pinocchio as pin

        model = pin.buildModelFromUrdf(cfg["urdf_path"])
        data = model.createData()
        pin.framesForwardKinematics(model, data, pin.neutral(model))
        links = [cfg["wrist_link_name"]] + list(cfg["finger_tip_link_names"])
        pos = [data.oMf[model.getFrameId(name)].translation.copy() for name in links]
        human = np.asarray(optimizer.target_link_human_indices)
        scaling = float(cfg.get("scaling_factor", 1.0))
        rows = []
        for row, (origin, task) in enumerate(zip(human[0], human[1])):
            if origin == 0 and task in (8, 12, 16, 20):
                rows.append((row, int(task), float(np.linalg.norm(pos[task // 4] - pos[0])) / scaling))
        if len(rows) != 4:
            raise RuntimeError(f"Inspire finger norm: expected 4 wrist->finger rows, got {rows}")
        print("[INSPIRE-RETARGET] finger norm on; robot straight wrist->tip (m) "
              + ", ".join(f"{links[t // 4]}={r * scaling:.4f}" for _, t, r in rows), flush=True)
        return rows

    def retarget(self, side, positions, quaternions):
        import torch

        retargeting = self.hands[side]
        keypoints = keypoints_in_base_frame(positions, quaternions)
        indices = retargeting.optimizer.target_link_human_indices
        if retargeting.optimizer.retargeting_type == "POSITION":
            reference = keypoints[indices, :]
        else:
            reference = keypoints[indices[1, :], :] - keypoints[indices[0, :], :]
            for row, tip, robot_length in self.norm.get(side, ()):
                mcp = tip - 3  # 21-keypoint layout: MCP(proximal), PIP, DIP, tip
                human_length = np.linalg.norm(keypoints[mcp]) + np.linalg.norm(
                    np.diff(keypoints[mcp:tip + 1], axis=0), axis=1).sum()
                if human_length > 1e-4:
                    reference[row] *= robot_length / human_length
        with torch.enable_grad(), torch.inference_mode(False):
            q = retargeting.retarget(reference)
        return np.asarray(q)[self.order[side]]


def make_dds_publisher():
    if os.environ.get("SONIC_INSPIRE_TRANSPORT", "zmq").strip().lower() == "zmq":
        return None
    from gear_sonic.utils.teleop import inspire_dds

    return inspire_dds.InspireDDSPublisher() if inspire_dds.enabled() else None


class InspireHandRetargetPublisher:
    """Latest-sample hand buffer + retarget/publish worker (keeps the DeviceIO poll thread light)."""

    def __init__(self, port=PORT, rate_hz=RATE_HZ):
        import zmq

        self._retargeter = InspireRetargeter()
        self._dds = make_dds_publisher()  # SONIC_INSPIRE_TRANSPORT=dds; None = ZMQ
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.setsockopt(zmq.SNDHWM, 2)
        if self._dds is None:
            self._socket.bind(f"tcp://*:{port}")
        self._period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._latest = {"left": None, "right": None}
        self._stamp = {"left": 0.0, "right": 0.0}
        self._stop = threading.Event()
        self._capture, self._capture_end = None, None
        if os.environ.get("SONIC_INSPIRE_CAPTURE", "0") not in ("", "0"):
            log_dir = Path(__file__).resolve().parents[3] / "logs"
            log_dir.mkdir(exist_ok=True)
            path = log_dir / time.strftime("inspire_capture_%Y%m%dT%H%M%SZ.jsonl", time.gmtime())
            self._capture = open(path, "w", buffering=1)
            print(f"[INSPIRE-CAPTURE] writing {path} for {CAPTURE_SECONDS:.0f} s after the first hand sample", flush=True)
        self._thread = threading.Thread(target=self._run, name="inspire-retarget", daemon=True)
        self._thread.start()
        logger.info("[InspireRetarget] dex-retargeting DexPilot, publishing %s on tcp://*:%d at %.0f Hz",
                    TOPIC.decode(), port, rate_hz)
        print(f"[INSPIRE-RETARGET] publishing {TOPIC.decode()} on tcp://*:{port} at {rate_hz:.0f} Hz", flush=True)

    def update(self, raw):
        """Called from the DeviceIO poll thread with IsaacTeleopClient._get_tracker_data()."""
        if not raw:
            return
        now = time.monotonic()
        for side in ("left", "right"):
            try:
                arrays = hand_arrays(raw.get(f"{side}_hand"))
            except Exception:  # noqa: BLE001 - malformed sample: drop it
                arrays = None
            if arrays is None:
                continue
            positions, quaternions, valid = arrays
            if not valid[OPENXR_TO_21].all():
                continue
            with self._lock:
                self._latest[side] = (positions, quaternions)
                self._stamp[side] = now

    def _run(self):
        last_report, count = time.monotonic(), 0
        while not self._stop.is_set():
            started = time.monotonic()
            with self._lock:
                samples = dict(self._latest)
                stamps = dict(self._stamp)
                self._latest = {"left": None, "right": None}
            message = {"t": time.time()}
            for side in ("left", "right"):
                sample = samples[side]
                if sample is None:
                    continue
                try:
                    q = self._retargeter.retarget(side, *sample)
                except Exception:  # noqa: BLE001
                    logger.exception("[InspireRetarget] %s retarget failed", side)
                    continue
                message[side] = [float(v) for v in q]
                message[side + "_age_s"] = started - stamps[side]
                if self._capture is not None:
                    self._write_capture(started, side, sample, message[side])
            if "left" in message or "right" in message:
                if self._dds is not None:
                    self._dds.send(message)
                else:
                    self._socket.send(TOPIC + b" " + json.dumps(message).encode())
                count += 1
            if started - last_report >= 5.0:
                print(f"[INSPIRE-RETARGET] {count / (started - last_report):.1f} msg/s; last "
                      + ", ".join(f"{s}={np.round(message[s], 2).tolist()}" for s in ("left", "right") if s in message),
                      flush=True)
                last_report, count = started, 0
            time.sleep(max(0.0, self._period - (time.monotonic() - started)))

    def _write_capture(self, now, side, sample, q):
        if self._capture_end is None:
            self._capture_end = now + CAPTURE_SECONDS
        if now > self._capture_end:
            self._capture.close()
            self._capture = None
            print("[INSPIRE-CAPTURE] done", flush=True)
            return
        positions, quaternions = sample
        self._capture.write(json.dumps({"t": now, "side": side, "pos": np.round(positions, 6).tolist(),
                                        "quat": np.round(quaternions, 6).tolist(), "q": q}) + "\n")

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._socket.close(linger=0)
        if self._dds is not None:
            self._dds.close()


# --- Controller input (SONIC_INSPIRE_INPUT=controller) -----------------------------------------------
# Same ZMQ message as the hand-tracking path, so T2 needs no change. Per hand (PICO controller of that side):
#   squeeze (side grip button) value 0..1 -> middle_1, ring_1, little_1 = value * upper limit
#   trigger (front button)      value 0..1 -> index_1 = value * upper limit
#   squeeze also closes the thumb: thumb_1 = squeeze * CONTROLLER_THUMB_1, thumb_2 = squeeze * CONTROLLER_THUMB_2
#   (full squeeze: thumb rotated onto the grip between middle and ring, bend pressing at the joint limit)
# Upper limits = retarget URDF / T2 LEADER_LIMITS (finger_1 1.4381, thumb_1 1.6581, thumb_2 0.5864 rad).
FINGER_UPPER = 1.4381
CONTROLLER_THUMB_1 = float(os.environ.get("SONIC_INSPIRE_CONTROLLER_THUMB1", "1.6581"))
CONTROLLER_THUMB_2 = float(os.environ.get("SONIC_INSPIRE_CONTROLLER_THUMB2", "0.5864"))


class InspireControllerPublisher:
    """PICO controller trigger/squeeze -> 6 Inspire leader joints per hand, ZMQ PUB (same topic/port)."""

    def __init__(self, port=PORT, rate_hz=RATE_HZ):
        import zmq

        self._dds = make_dds_publisher()  # SONIC_INSPIRE_TRANSPORT=dds; None = ZMQ
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.setsockopt(zmq.SNDHWM, 2)
        if self._dds is None:
            self._socket.bind(f"tcp://*:{port}")
        self._period = 1.0 / rate_hz
        self._next = 0.0
        self._last_report = time.monotonic()
        self._count = 0
        print(f"[INSPIRE-CONTROLLER] publishing {TOPIC.decode()} on tcp://*:{port} at <= {rate_hz:.0f} Hz: "
              f"squeeze -> middle/ring/little + thumb (thumb_1 {CONTROLLER_THUMB_1}, thumb_2 {CONTROLLER_THUMB_2} at full), "
              "trigger -> index", flush=True)

    @staticmethod
    def joints(trigger, squeeze):
        trigger = min(1.0, max(0.0, float(trigger)))
        squeeze = min(1.0, max(0.0, float(squeeze)))
        grip = squeeze * FINGER_UPPER
        return [squeeze * CONTROLLER_THUMB_1, squeeze * CONTROLLER_THUMB_2, trigger * FINGER_UPPER, grip, grip, grip]

    def update(self, raw):
        """Called from the DeviceIO poll thread with IsaacTeleopClient._get_tracker_data()."""
        from gear_sonic.utils.teleop.input_readers import _controller_inputs_to_dict_side

        now = time.monotonic()
        if not raw or now < self._next:
            return
        self._next = now + self._period
        message = {"t": time.time()}
        for side in ("left", "right"):
            inputs = _controller_inputs_to_dict_side(raw.get(f"{side}_controller"))
            if inputs is not None:
                message[side] = self.joints(inputs["trigger_value"], inputs["squeeze_value"])
        if "left" in message or "right" in message:
            if self._dds is not None:
                self._dds.send(message)
            else:
                self._socket.send(TOPIC + b" " + json.dumps(message).encode())
            self._count += 1
        if now - self._last_report >= 5.0:
            print(f"[INSPIRE-CONTROLLER] {self._count / (now - self._last_report):.1f} msg/s; last "
                  + ", ".join(f"{s}={np.round(message[s], 2).tolist()}" for s in ("left", "right") if s in message),
                  flush=True)
            self._last_report, self._count = now, 0

    def close(self):
        self._socket.close(linger=0)
        if self._dds is not None:
            self._dds.close()


def make_publisher():
    """SONIC_INSPIRE_RETARGET=1 -> publisher; SONIC_INSPIRE_INPUT selects controller (default) or hand tracking."""
    if os.environ.get("SONIC_INSPIRE_RETARGET", "0") in ("", "0"):
        return None
    source = os.environ.get("SONIC_INSPIRE_INPUT", "controller").strip().lower()
    if source == "controller":
        return InspireControllerPublisher()
    if source == "hand":
        return InspireHandRetargetPublisher()
    raise ValueError("SONIC_INSPIRE_INPUT must be controller or hand")
