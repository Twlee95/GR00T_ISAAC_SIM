"""Bounded, read-only diagnostics for the first second of physical control."""

import json
import time

import numpy as np

from .dds_bridge import BODY_JOINT_NAMES


def make_report(adapter, record, simulation_seconds, wall_seconds):
    robot = adapter.snapshot_state()["robot"]
    indices = adapter.indices["body"]
    command = record["body"]
    measured = np.asarray(robot["joint_position"])[indices]
    error = np.asarray(command["q"]) - measured
    worst = int(np.argmax(np.abs(error)))
    requested = np.asarray(command["requested_torque"])
    limits = adapter.effort_limits[indices]
    return {
        "simulation_seconds": round(simulation_seconds, 4),
        "wall_seconds": round(wall_seconds, 4),
        "root_height_m": float(robot["root_position_w"][2]),
        "root_quaternion_wxyz": np.asarray(robot["root_quaternion_wxyz"]).tolist(),
        "largest_joint_error": {"name": BODY_JOINT_NAMES[worst], "radians": float(error[worst])},
        "leg_measured_q": measured[:12].tolist(),
        "leg_target_q": np.asarray(command["q"])[:12].tolist(),
        "leg_kp": np.asarray(command["kp"])[:12].tolist(),
        "leg_kd": np.asarray(command["kd"])[:12].tolist(),
        "leg_requested_torque_nm": requested[:12].tolist(),
        "leg_applied_torque_nm": np.asarray(robot["joint_applied_torque"])[indices][:12].tolist(),
        "pd_estimate_over_limit": [BODY_JOINT_NAMES[i] for i in np.flatnonzero(np.abs(requested) > limits)],
    }


class StartupDiagnostics:
    def __init__(self):
        self.reset()

    def reset(self):
        self.next_sample = 0
        self.started_at = None

    def observe(self, adapter, record, simulation_seconds):
        thresholds = (0.0, 0.25, 0.5, 1.0)
        if self.next_sample >= len(thresholds) or simulation_seconds + 1e-9 < thresholds[self.next_sample]:
            return
        now = time.monotonic()
        if self.started_at is None:
            self.started_at = now
        report = make_report(adapter, record, simulation_seconds, now - self.started_at)
        print("[SONIC-STARTUP] " + json.dumps(report), flush=True)
        self.next_sample += 1
