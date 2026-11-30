"""Left/right PICO tracking lag diagnostic (SONIC_TRACK_DIAG=1, T1 only, read-only).

For each side it compares, within the same DeviceIO poll:
  * the controller grip pose (OpenXR controller tracking), and
  * the body-tracked hand joint (XR_BD_body_tracking, SMPL joint 22 = left, 23 = right),
and reports every 5 s:
  * lag: time shift that best aligns body-hand speed to controller speed
    (positive = body-tracked hand trails the controller), with its correlation;
  * stale: share of polls where the body-hand position repeated exactly;
  * ctrl valid: share of polls with a valid controller grip pose;
  * speed: mean controller speed (lag needs movement to be meaningful).
Speeds are magnitudes, so the two poses need not share an origin or orientation.
"""

from __future__ import annotations

import collections
import os
import time

import numpy as np

ENABLED = os.environ.get("SONIC_TRACK_DIAG", "0") == "1"
WINDOW_S = 5.0
MAX_LAG_S = 0.30
MIN_SPEED = 0.05  # [m/s] mean controller speed needed to estimate lag
BODY_HAND = {"left": 22, "right": 23}


def _grip_position(snapshot):
    if snapshot is None:
        return None
    pose = getattr(snapshot, "grip_pose", None)
    if pose is None or not getattr(pose, "is_valid", False):
        return None
    p = pose.pose.position
    return np.array([p.x, p.y, p.z], dtype=np.float64)


class TrackDiag:
    def __init__(self):
        self.samples = {s: collections.deque() for s in BODY_HAND}
        self.next_report = time.monotonic() + WINDOW_S

    def observe(self, raw, body_poses):
        if raw is None:
            return
        t = raw.get("poll_started_ns", time.monotonic_ns()) * 1e-9
        for side, joint in BODY_HAND.items():
            ctrl = _grip_position(raw.get(side + "_controller"))
            body = None if body_poses is None else np.asarray(body_poses[joint, :3], dtype=np.float64)
            self.samples[side].append((t, ctrl, body))
        now = time.monotonic()
        if now >= self.next_report:
            self.next_report = now + WINDOW_S
            print("[TRACK-DIAG] " + " | ".join(self._summary(s) for s in BODY_HAND), flush=True)
            for queue in self.samples.values():
                queue.clear()

    def _summary(self, side):
        rows = list(self.samples[side])
        if len(rows) < 20:
            return f"{side}: too few polls ({len(rows)})"
        t = np.array([r[0] for r in rows])
        ctrl_ok = np.array([r[1] is not None for r in rows])
        body_ok = np.array([r[2] is not None for r in rows])
        body = np.array([r[2] if r[2] is not None else np.full(3, np.nan) for r in rows])
        ctrl = np.array([r[1] if r[1] is not None else np.full(3, np.nan) for r in rows])
        repeats = np.all(np.diff(body, axis=0) == 0.0, axis=1)
        stale = float(np.mean(repeats)) if repeats.size else 0.0
        dt = float(np.median(np.diff(t)))
        text = (f"{side}: polls {len(rows)} ({1.0 / dt:.0f} Hz), body stale {stale * 100:.0f}%, "
                f"ctrl valid {np.mean(ctrl_ok) * 100:.0f}%, body valid {np.mean(body_ok) * 100:.0f}%")
        if not (ctrl_ok.all() and body_ok.all()) or dt <= 0.0:
            return text + ", lag n/a (invalid samples)"
        v_ctrl = np.linalg.norm(np.diff(ctrl, axis=0), axis=1) / np.diff(t)
        v_body = np.linalg.norm(np.diff(body, axis=0), axis=1) / np.diff(t)
        speed = float(np.mean(v_ctrl))
        if speed < MIN_SPEED:
            return text + f", speed {speed:.2f} m/s, lag n/a (move the hand)"
        best_k, best_c = 0, -2.0
        kmax = int(MAX_LAG_S / dt)
        for k in range(-kmax, kmax + 1):  # k > 0: body trails controller by k polls
            a, b = (v_ctrl[: len(v_ctrl) - k], v_body[k:]) if k >= 0 else (v_ctrl[-k:], v_body[: len(v_body) + k])
            if a.std() > 0 and b.std() > 0:
                c = float(np.corrcoef(a, b)[0, 1])
                if c > best_c:
                    best_k, best_c = k, c
        return text + f", speed {speed:.2f} m/s, body lag {best_k * dt * 1000:.0f} ms (corr {best_c:.2f})"


ACTIVE = TrackDiag() if ENABLED else None
