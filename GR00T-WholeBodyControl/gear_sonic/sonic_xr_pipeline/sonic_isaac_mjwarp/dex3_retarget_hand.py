"""Dex3-1 fingers from hand-tracking retarget in the MuJoCo workcell (--hand dex3 --dex3-retarget).

Selected only by ``standalone_sim --dex3-retarget`` (with the default ``--hand dex3``); without it the
Dex3 path is unchanged. The real-robot path (gear_sonic_deploy dex3_hands.hpp) is not involved: the
override happens in T2 after the DDS hand command is received.

Source of targets: T1 ``--dex3-retarget`` (gear_sonic/utils/teleop/dex3_retarget.py) publishes 7 joints
per hand on ZMQ tcp://127.0.0.1:5559, topic ``dex3_hand``, in dds_bridge LEFT/RIGHT_HAND_JOINT_NAMES order.

Per physics step, for each hand group (left_hand / right_hand):
- fresh retarget sample (age <= RETARGET_TIMEOUT_S): the DDS command keeps its kp/kd (policy gains, or the
  SONIC hand hold gains when the watchdog holds) and q is replaced by the retarget target, dq = tau = 0,
  all 7 joints enabled;
- no fresh sample: the DDS command is used unchanged (default Dex3 behaviour).
Targets are clipped to the main_teleop.urdf Dex3 joint limits (DEX3_LIMITS).
"""

import os

import numpy as np

from ..sonic_isaac.environment import IsaacAdapter

SIDES = ("left", "right")
GROUP_SIDE = {"left_hand": "left", "right_hand": "right"}
DEX3_JOINTS = ("thumb_0", "thumb_1", "thumb_2", "index_0", "index_1", "middle_0", "middle_1")
# gear_sonic data/assets/robot_description/urdf/g1/main_teleop.urdf <limit lower upper> (rad), DEX3_JOINTS order.
DEX3_LIMITS = {
    "left": ((-1.04719755, 1.04719755), (-0.72431163, 1.04719755), (0.0, 1.74532925),
             (-1.57079632, 0.0), (-1.74532925, 0.0), (-1.57079632, 0.0), (-1.74532925, 0.0)),
    "right": ((-1.04719755, 1.04719755), (-1.04719755, 0.72431163), (-1.74532925, 0.0),
              (0.0, 1.57079632), (0.0, 1.74532925), (0.0, 1.57079632), (0.0, 1.74532925)),
}
RETARGET_ENDPOINT = os.environ.get("SONIC_DEX3_ENDPOINT", "tcp://127.0.0.1:5559")
RETARGET_TOPIC = b"dex3_hand"
RETARGET_TIMEOUT_S = float(os.environ.get("SONIC_DEX3_TIMEOUT_S", "0.3"))


class Dex3RetargetSubscriber:
    """Latest Dex3 joint targets from T1 (7 per hand), non-blocking."""

    def __init__(self, endpoint=RETARGET_ENDPOINT):
        import zmq

        self._socket = zmq.Context.instance().socket(zmq.SUB)
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.setsockopt(zmq.SUBSCRIBE, RETARGET_TOPIC)
        self._socket.connect(endpoint)
        self._zmq = zmq
        self.latest = {"left": None, "right": None}
        self.received_at = {"left": 0.0, "right": 0.0}
        self.active = {"left": False, "right": False}
        self._lower = {s: np.array([lo for lo, _ in DEX3_LIMITS[s]]) for s in SIDES}
        self._upper = {s: np.array([hi for _, hi in DEX3_LIMITS[s]]) for s in SIDES}
        print(f"[SONIC-DEX3-RT] hand retarget subscriber on {endpoint} (timeout {RETARGET_TIMEOUT_S}s; "
              "policy hand command without samples)", flush=True)

    def poll(self):
        import json
        import time

        try:
            while True:
                message = self._socket.recv(flags=self._zmq.NOBLOCK)
                payload = json.loads(message[len(RETARGET_TOPIC) + 1:])
                # Sender wall time (T1 and T2 run in the same container): stale queued samples stay stale.
                sent = float(payload.get("t", 0.0))
                for side in SIDES:
                    values = payload.get(side)
                    if values is not None and len(values) == len(DEX3_JOINTS):
                        self.latest[side] = np.clip(np.asarray(values, dtype=np.float64),
                                                    self._lower[side], self._upper[side])
                        self.received_at[side] = sent
        except self._zmq.Again:
            pass
        now = time.time()
        targets = {}
        for side in SIDES:
            fresh = self.latest[side] is not None and now - self.received_at[side] <= RETARGET_TIMEOUT_S
            if fresh != self.active[side]:
                print(f"[SONIC-DEX3-RT] {side} hand: "
                      f"{'following hand-tracking retarget' if fresh else 'no retarget samples, policy hand command'}",
                      flush=True)
                self.active[side] = fresh
            targets[side] = self.latest[side] if fresh else None
        return targets

    def close(self):
        self._socket.close(linger=0)


class _RetargetBridge:
    """DDSBridge proxy: hand-group safe_command q replaced by the latest fresh retarget target."""

    def __init__(self, bridge, subscriber):
        self._bridge = bridge
        self._subscriber = subscriber
        self._targets = {"left": None, "right": None}

    def refresh(self):
        self._targets = self._subscriber.poll()

    def safe_command(self, group, current_q, **kwargs):
        command = self._bridge.safe_command(group, current_q, **kwargs)
        side = GROUP_SIDE.get(group)
        if side is None:
            return command
        target = self._targets.get(side)
        command = dict(command)
        if target is None:
            command["dex3_source"] = "policy"
            return command
        size = len(DEX3_JOINTS)
        command.update(q=target.copy(), dq=np.zeros(size), tau=np.zeros(size),
                       enabled=np.ones(size, dtype=bool), dex3_source="retarget")
        return command

    def __getattr__(self, name):
        return getattr(self._bridge, name)


class Dex3RetargetIsaacAdapter(IsaacAdapter):
    """IsaacAdapter whose Dex3 finger targets follow the T1 hand-tracking retarget when available."""

    def __init__(self, env, command_timeout=0.25, *, bridge=None, **kwargs):
        super().__init__(env, command_timeout, bridge=bridge, **kwargs)
        if "left_hand" not in self.indices or "right_hand" not in self.indices:
            raise RuntimeError("--dex3-retarget requires the 43-joint G1 with movable Dex3 hands")
        self.dex3_retarget = Dex3RetargetSubscriber()
        self.bridge = _RetargetBridge(self.bridge, self.dex3_retarget)

    def close(self):
        self.dex3_retarget.close()
        super().close()

    def metadata(self):
        data = super().metadata()
        data["dex3_retarget"] = {
            "source": "T1 gear_sonic/utils/teleop/dex3_retarget.py (dex-retargeting DexPilot, Unitree xr_teleoperate config)",
            "endpoint": RETARGET_ENDPOINT, "timeout_s": RETARGET_TIMEOUT_S,
            "joint_order": list(DEX3_JOINTS), "limits": {s: [list(v) for v in DEX3_LIMITS[s]] for s in SIDES},
            "fallback": "policy DDS hand command when no fresh sample",
        }
        return data

    def apply_implicit_command(self, *args, **kwargs):
        self.bridge.refresh()
        return super().apply_implicit_command(*args, **kwargs)

    def apply_command(self, *args, **kwargs):
        self.bridge.refresh()
        return super().apply_command(*args, **kwargs)
