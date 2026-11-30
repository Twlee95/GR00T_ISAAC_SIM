"""Opt-in left/right arm reach diagnostic (SONIC_ARM_DIAG=1). Inactive unless set.

Per report window (the same window as [SONIC-PERF]) prints, for each arm:
  * target - measured joint error (median / max |err|, rad) for shoulder pitch/roll/yaw,
    elbow and wrist roll/pitch/yaw, using the drive targets the simulator just received;
  * how often the PD torque estimate was over the joint effort limit (saturated, %);
  * which bodies the arm/hand links touched (MuJoCo contacts, counted per physics substep);
  * thumb_0 drive target the simulator received (first/last/min/max) and the measured angle;
  * absolute target / measured angle and joint position limit for shoulder pitch/roll/yaw, elbow.
This changes no target, gain or contact; it only reads them.
"""

from __future__ import annotations

from collections import Counter
import os

import numpy as np

ENABLED = os.environ.get("SONIC_ARM_DIAG", "0") not in ("", "0")
ACTIVE = None  # set by standalone_sim when enabled
ARM_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow", "wrist_roll", "wrist_pitch", "wrist_yaw")
ARM_BODY_KEYS = ("shoulder", "elbow", "wrist", "hand")
ABS_JOINTS = ("shoulder_pitch", "shoulder_roll", "shoulder_yaw", "elbow")


def _first(data, name):
    value = getattr(data, name)
    if hasattr(value, "detach"):
        value = value.detach().cpu().numpy()
    return np.asarray(value)[0]


def _short(name):
    return name.rsplit("/", 1)[-1]


class ArmDiag:
    def __init__(self, env, adapter):
        import mujoco

        self.mujoco = mujoco
        self.robot = adapter.robot
        names = list(self.robot.joint_names)
        self.joints = {side: {j: names.index(f"{side}_{j}_joint") for j in ARM_JOINTS}
                       for side in ("left", "right")}
        self.thumb0 = {side: names.index(f"{side}_hand_thumb_0_joint") for side in ("left", "right")}
        manager = env.sim.physics_manager
        if isinstance(manager, str):
            from isaaclab.utils.string import string_to_callable
            manager = string_to_callable(str(manager))
        self.solver = manager._solver
        m = self.solver.mj_model
        bodies = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) or str(i) for i in range(m.nbody)]
        self.body_short = [_short(b) for b in bodies]
        self.geom_body = np.asarray(m.geom_bodyid)
        self.body_side = []
        for b in self.body_short:
            low = b.lower()
            side = None
            if any(key in low for key in ARM_BODY_KEYS):
                side = "left" if low.startswith("left_") else ("right" if low.startswith("right_") else None)
            self.body_side.append(side)
        try:
            self.limits = np.asarray(_first(self.robot.data, "joint_pos_limits"), dtype=np.float64)
        except Exception:
            self.limits = np.full((len(names), 2), np.nan)
        self.reset()
        print("[SONIC-ARMDIAG] enabled: arm joint error / saturation / contacts per report window", flush=True)

    def reset(self):
        self.err = {s: {j: [] for j in ARM_JOINTS} for s in ("left", "right")}
        self.sat = {s: {j: 0 for j in ARM_JOINTS} for s in ("left", "right")}
        self.samples = 0
        self.contacts = {"left": Counter(), "right": Counter()}
        self.substeps = 0
        self.thumb = {s: {"target": [], "q": []} for s in ("left", "right")}
        self.abs = {s: {j: {"target": [], "q": []} for j in ABS_JOINTS} for s in ("left", "right")}

    def observe_command(self, record):
        target = np.asarray(record["articulation_position_target"], dtype=np.float64)
        requested = np.asarray(record["articulation_requested_torque"], dtype=np.float64)
        clipped = np.asarray(record["articulation_effort_target"], dtype=np.float64)
        q = _first(self.robot.data, "joint_pos")
        for side, joints in self.joints.items():
            for j, i in joints.items():
                self.err[side][j].append(float(target[i] - q[i]))
                if abs(requested[i] - clipped[i]) > 1e-6:
                    self.sat[side][j] += 1
        for side, joints in self.joints.items():
            for j in ABS_JOINTS:
                self.abs[side][j]["target"].append(float(target[joints[j]]))
                self.abs[side][j]["q"].append(float(q[joints[j]]))
        for side, i in self.thumb0.items():
            self.thumb[side]["target"].append(float(target[i]))
            self.thumb[side]["q"].append(float(q[i]))
        self.samples += 1

    def observe_contacts(self):
        d = self.solver.mj_data
        self.substeps += 1
        for k in range(int(d.ncon)):
            c = d.contact[k]
            b1, b2 = int(self.geom_body[c.geom1]), int(self.geom_body[c.geom2])
            for a, b in ((b1, b2), (b2, b1)):
                side = self.body_side[a]
                if side is not None:
                    self.contacts[side][(self.body_short[a], self.body_short[b])] += 1

    def report(self):
        lines = []
        for side in ("left", "right"):
            parts = []
            for j in ARM_JOINTS:
                e = np.asarray(self.err[side][j])
                if e.size:
                    sat = 100.0 * self.sat[side][j] / max(1, self.samples)
                    parts.append(f"{j} med={np.median(e):+.3f} max|{np.max(np.abs(e)):.3f}| sat={sat:.0f}%")
            lines.append(f"[SONIC-ARMDIAG] {side:5s} err(target-measured, rad): " + "; ".join(parts))
            top = self.contacts[side].most_common(6)
            touched = ", ".join(f"{a}<->{b} {100.0 * n / max(1, self.substeps):.0f}%" for (a, b), n in top)
            lines.append(f"[SONIC-ARMDIAG] {side:5s} contacts (share of substeps): " + (touched or "none"))
            parts = []
            for j in ABS_JOINTS:
                t_j, q_j = np.asarray(self.abs[side][j]["target"]), np.asarray(self.abs[side][j]["q"])
                if t_j.size:
                    lo, hi = self.limits[self.joints[side][j]]
                    parts.append(f"{j} target med={np.median(t_j):+.3f} [{t_j.min():+.3f},{t_j.max():+.3f}] "
                                 f"measured med={np.median(q_j):+.3f} limit [{lo:+.3f},{hi:+.3f}]")
            lines.append(f"[SONIC-ARMDIAG] {side:5s} abs (rad): " + "; ".join(parts))
            t, q = np.asarray(self.thumb[side]["target"]), np.asarray(self.thumb[side]["q"])
            if t.size:
                lines.append(f"[SONIC-ARMDIAG] {side:5s} thumb_0 sim drive target first={t[0]:+.3f} last={t[-1]:+.3f} "
                             f"min={t.min():+.3f} max={t.max():+.3f} | measured last={q[-1]:+.3f} "
                             f"(target-measured {t[-1] - q[-1]:+.3f}) rad")
        self.reset()
        return "\n".join(lines)


def install(env, adapter):
    return ArmDiag(env, adapter) if ENABLED else None
