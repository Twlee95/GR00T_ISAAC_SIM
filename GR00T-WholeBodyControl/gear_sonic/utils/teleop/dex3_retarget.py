"""PICO/OpenXR hand tracking -> Dex3-1 hand joints with dex-retargeting (T1, opt-in).

Enabled in T1 by ``start_pico_sonic_teleop.sh --dex3-retarget`` (sets SONIC_DEX3_RETARGET=1).
IsaacTeleopReader passes each DeviceIO poll's hand data to ``Dex3HandRetargetPublisher.update``;
a worker thread retargets both hands and publishes the 7 Dex3 joint targets per hand on ZMQ PUB
``tcp://*:5559`` (topic ``dex3_hand``, JSON). T2 (``--hand dex3 --dex3-retarget``) subscribes.
The real-robot path (gear_sonic_deploy dex3_hands.hpp) is not involved.

Retargeting follows Unitree's xr_teleoperate (commit 7e5026e) Dex3-1 hand-tracking path:
- televuer tv_wrapper.py: hand points are expressed in the wrist (arm) joint frame, then
  ``T_TO_UNITREE_HAND @ T_ROBOT_OPENXR`` is applied, i.e. unitree = (y, z, x) of the wrist-frame
  point. In row-vector form p_base = p_wrist @ WRIST_TO_DEX3_BASE below (same for both hands).
- robot_hand_unitree.py / unitree_dex3.yml: DexPilot on thumb/index/middle tips, scaling 1.0,
  low-pass 0.2 (configs in data/assets/robot_description/retarget/dex3/).
Keypoints: OpenXR 26 joints -> 21 points (inspire_retarget.OPENXR_TO_21), wrist-centred.
Output order per hand: DEX3_JOINTS (= dds_bridge LEFT/RIGHT_HAND_JOINT_NAMES suffix order).
"""

import json
import logging
import os
import threading
import time
from pathlib import Path

import numpy as np

from gear_sonic.utils.teleop.inspire_retarget import OPENXR_TO_21, hand_arrays

logger = logging.getLogger(__name__)

PORT = int(os.environ.get("SONIC_DEX3_PORT", "5559"))
TOPIC = b"dex3_hand"  # single-frame message: TOPIC + b" " + JSON (works with ZMQ_CONFLATE on the subscriber)
RATE_HZ = float(os.environ.get("SONIC_DEX3_RATE_HZ", "60"))
ASSET_DIR = Path(__file__).resolve().parents[2] / "data/assets/robot_description/retarget/dex3"

# T_TO_UNITREE_HAND[:3,:3] @ T_ROBOT_OPENXR[:3,:3] = [[0,1,0],[0,0,1],[1,0,0]] (televuer tv_wrapper.py);
# transposed for row vectors.
WRIST_TO_DEX3_BASE = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]])
# gear_sonic dds_bridge._HAND_SUFFIXES order (sim joint names are f"{side}_hand_{suffix}").
DEX3_JOINTS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")


def keypoints_in_dex3_base(positions, quaternions):
    """21 keypoints, wrist-centred, in the Dex3 retarget base_link frame."""
    from scipy.spatial.transform import Rotation

    points = positions[OPENXR_TO_21] - positions[1]
    wrist_rotation = Rotation.from_quat(quaternions[1]).as_matrix()  # xyzw
    return points @ wrist_rotation @ WRIST_TO_DEX3_BASE


class Dex3Retargeter:
    """Both hands; returns the 7 Dex3 joints per hand in DEX3_JOINTS order."""

    def __init__(self, asset_dir=ASSET_DIR):
        import tempfile

        import yaml
        from dex_retargeting.retargeting_config import RetargetingConfig

        self.hands, self.order = {}, {}
        for side in ("left", "right"):
            config = yaml.safe_load((asset_dir / f"dex3_{side}_dexpilot.yml").read_text())
            config["retargeting"]["urdf_path"] = str(asset_dir / f"dex3_{side}_retarget.urdf")
            fd, path = tempfile.mkstemp(suffix=".yml", prefix=f"dex3_{side}_")
            with os.fdopen(fd, "w") as f:
                yaml.safe_dump(config, f)
            retargeting = RetargetingConfig.load_from_file(path).build()
            names = list(retargeting.optimizer.robot.dof_joint_names)
            self.hands[side] = retargeting
            self.order[side] = np.array([names.index(f"{side}_hand_{j}_joint") for j in DEX3_JOINTS])

    def retarget(self, side, positions, quaternions):
        import torch

        retargeting = self.hands[side]
        keypoints = keypoints_in_dex3_base(positions, quaternions)
        indices = retargeting.optimizer.target_link_human_indices
        reference = keypoints[indices[1, :], :] - keypoints[indices[0, :], :]
        with torch.enable_grad(), torch.inference_mode(False):
            q = retargeting.retarget(reference)
        return np.asarray(q)[self.order[side]]


class Dex3HandRetargetPublisher:
    """Latest-sample hand buffer + retarget/publish worker (keeps the DeviceIO poll thread light)."""

    def __init__(self, port=PORT, rate_hz=RATE_HZ):
        import zmq

        self._retargeter = Dex3Retargeter()
        self._socket = zmq.Context.instance().socket(zmq.PUB)
        self._socket.setsockopt(zmq.SNDHWM, 2)
        self._socket.bind(f"tcp://*:{port}")
        self._period = 1.0 / rate_hz
        self._lock = threading.Lock()
        self._latest = {"left": None, "right": None}
        self._stamp = {"left": 0.0, "right": 0.0}
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, name="dex3-retarget", daemon=True)
        self._thread.start()
        print(f"[DEX3-RETARGET] publishing {TOPIC.decode()} on tcp://*:{port} at {rate_hz:.0f} Hz "
              f"(joints {', '.join(DEX3_JOINTS)})", flush=True)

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
        message = {}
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
                    logger.exception("[Dex3Retarget] %s retarget failed", side)
                    continue
                message[side] = [float(v) for v in q]
                message[side + "_age_s"] = started - stamps[side]
            if "left" in message or "right" in message:
                self._socket.send(TOPIC + b" " + json.dumps(message).encode())
                count += 1
            if started - last_report >= 5.0:
                print(f"[DEX3-RETARGET] {count / (started - last_report):.1f} msg/s; last "
                      + ", ".join(f"{s}={np.round(message[s], 2).tolist()}" for s in ("left", "right") if s in message),
                      flush=True)
                last_report, count = started, 0
            time.sleep(max(0.0, self._period - (time.monotonic() - started)))

    def close(self):
        self._stop.set()
        self._thread.join(timeout=1.0)
        self._socket.close(linger=0)


def make_publisher():
    """Return a publisher when SONIC_DEX3_RETARGET=1, else None (default T1 behaviour unchanged)."""
    if os.environ.get("SONIC_DEX3_RETARGET", "0") in ("", "0"):
        return None
    return Dex3HandRetargetPublisher()
