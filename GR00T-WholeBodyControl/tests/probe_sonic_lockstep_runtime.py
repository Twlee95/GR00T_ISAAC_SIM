"""Explicit, isolated SONIC request/ACK probe; never discovered as a unit test.

Run only with the Isaac runner and other DDS applications stopped::

    PYTHONPATH=gear_sonic/sonic_xr_pipeline:. python3 \
        tests/probe_sonic_lockstep_runtime.py --confirm-synthetic-loopback-only

This starts the real C++ model against synthetic state on DDS domain 0 / lo.
It does NOT start Isaac, CloudXR, a physics engine, or a physical robot. It
explicitly enters CONTROL only for the synthetic request/ACK checks below.
All commands are received by this probe, never applied to any articulation.
Ports 5556 and 5557 must be unused; do not run beside a live controller.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import msgpack
import numpy as np
import zmq

from sonic_isaac.dds_bridge import DDSBridge
from sonic_isaac.policy_process import PolicyProcess
from sonic_isaac.preflight import find_policy_binary
from sonic_isaac.smpl_stream import SmplConverter, SonicPublisher


def mock_observation():
    """Official default G1 angles, hardware order; canonical wxyz IMUs."""
    q = np.array([
        -.312, 0, 0, .669, -.363, 0,
        -.312, 0, 0, .669, -.363, 0,
        0, 0, 0, .2, .2, 0, .6, 0, 0, 0,
        .2, -.2, 0, .6, 0, 0, 0,
    ], dtype=np.float64)
    return {
        "body_q": q, "body_dq": np.zeros(29), "body_ddq": np.zeros(29),
        "body_tau_est": np.zeros(29),
        "floating_base_pose": np.array([0., 0., .75, 1., 0., 0., 0.]),
        "floating_base_vel_world": np.zeros(6),
        "floating_base_acc_body": np.array([0., 0., 9.81]),
        "base_ang_vel_body": np.zeros(3),
        "secondary_imu_quat": np.array([1., 0., 0., 0.]),
        "torso_ang_vel_body": np.zeros(3),
        "left_hand_q": np.zeros(7), "left_hand_dq": np.zeros(7),
        "right_hand_q": np.zeros(7), "right_hand_dq": np.zeros(7), "time": 0.,
    }


def mock_pico():
    """Synthetic neutral SMPL-order skeleton, Y-up, identity xyzw joints."""
    raw = np.zeros((24, 7), dtype=np.float32)
    raw[:, :3] = [
        [0, 1, 0], [-.1, .95, 0], [.1, .95, 0], [0, 1.12, 0],
        [-.1, .55, 0], [.1, .55, 0], [0, 1.28, 0],
        [-.1, .12, 0], [.1, .12, 0], [0, 1.42, 0],
        [-.1, .05, -.12], [.1, .05, -.12], [0, 1.55, 0],
        [-.12, 1.45, 0], [.12, 1.45, 0], [0, 1.72, 0],
        [-.23, 1.45, 0], [.23, 1.45, 0],
        [-.49, 1.45, 0], [.49, 1.45, 0],
        [-.72, 1.45, 0], [.72, 1.45, 0],
        [-.8, 1.45, 0], [.8, 1.45, 0],
    ]
    raw[:, 6] = 1
    return raw, np.ones(24, dtype=bool)


class CachedSyntheticConverter:
    """Test only: keep first FK/JIT work outside the 500 ms state watchdog."""
    def __init__(self, sample):
        self.sample = sample

    def convert(self, _raw, _valid):
        return {k: v.copy() if isinstance(v, np.ndarray) else v
                for k, v in self.sample.items()}


class Probe:
    def __init__(self, bridge, publisher, policy, debug, obs, raw, valid):
        self.bridge, self.publisher, self.policy, self.debug = bridge, publisher, policy, debug
        self.obs, self.raw, self.valid = obs, raw, valid
        self.pose_count = 0
        self.entries = []

    def tick(self, *, stream=False):
        if self.policy.poll() is not None:
            raise RuntimeError(f"SONIC child exited: {self.policy.poll()}")
        pending = self.bridge.pending_request_seq
        if pending is None:
            self.bridge.publish_state(self.obs)
        else:
            self.bridge.republish_state(pending)
        if stream:
            packet = self.publisher.convert_and_publish(
                self.raw, self.valid, {}, time.monotonic_ns(), self.pose_count,
            )
            self.pose_count += 1
            if packet["pose_sent"]:
                self.policy.mark_pose_published()
        self.drain_debug()

    def drain_debug(self):
        while True:
            try:
                packet = self.debug.recv(zmq.NOBLOCK)
            except zmq.Again:
                break
            if not packet.startswith(b"g1_debug"):
                raise AssertionError("Unexpected debug topic")
            entry = msgpack.unpackb(packet[len(b"g1_debug"):], raw=False)
            if "index" not in entry:
                raise AssertionError("Missing control-step debug index")
            self.entries.append(entry)

    def until(self, predicate, timeout_s, label, *, stream=False):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            self.tick(stream=stream)
            if predicate():
                return
            time.sleep(.01)
        raise TimeoutError(label)

    def request(self, ack_timeout_s):
        """Keep token pending for duplicate-heartbeat proof, then consume ACK."""
        offset = len(self.entries)
        seq = self.bridge.publish_state(self.obs, request_command=True)
        start = time.monotonic()

        def received():
            frame = self.bridge.snapshot()["body"]
            return (frame is not None and not frame["stale"] and frame["sync_available"]
                    and int(frame["ack_state_seq"]) == seq)

        self.until(received, ack_timeout_s, f"No matching ACK for {seq}", stream=True)
        ack_elapsed = time.monotonic() - start
        # Waiting here without consuming the bridge's latched ACK permits exact
        # cached-state heartbeats. At 50 Hz, 120 ms would expose repeated steps.
        deadline = time.monotonic() + .12
        while time.monotonic() < deadline:
            self.tick(stream=True)
            time.sleep(.01)
        self.drain_debug()
        rows = self.entries[offset:]
        indices = [int(row["index"]) for row in rows]
        if len(indices) != 1:
            raise AssertionError(f"One request must infer once; observed debug indices={indices}")
        frame = self.bridge.wait_for_command(seq, timeout_s=0)
        if frame is None or int(frame["ack_state_seq"]) != seq:
            raise AssertionError("Exact completed ACK was not consumable")
        if self.publisher.io_trace is not None:
            self.publisher.io_trace.command_reply(seq, self.policy.generation, frame)
        for key in ("q", "dq", "kp", "kd", "tau"):
            if frame[key].shape != (29,) or not np.isfinite(frame[key]).all():
                raise AssertionError(f"Invalid inferred {key}")
        # Debug output is converted back to hardware order by the official
        # output handler; this proves the policy used the requested snapshot.
        if not np.allclose(rows[0]["body_q"], self.obs["body_q"], atol=2e-6):
            raise AssertionError("Policy debug state differs from requested body_q")
        print(f"[LOCKSTEP-PROBE] ACK seq={seq} index={indices[0]} "
              f"latency_s={ack_elapsed:.4f}; duplicate heartbeats did not infer", flush=True)
        return indices[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--confirm-synthetic-loopback-only", action="store_true", required=True)
    parser.add_argument("--warmup-timeout", type=float, default=60.)
    parser.add_argument("--ack-timeout", type=float, default=.25)
    parser.add_argument("--policy-binary", type=Path)
    parser.add_argument("--trace-directory", type=Path)
    parser.add_argument("--requests", type=int, default=2, help="Bounded diagnostic state requests (2..100)")
    parser.add_argument("--stream-settle-seconds", type=float, default=0., help="Diagnostic-only streaming delay before CONTROL (0..5 s)")
    args = parser.parse_args()
    if not 0 < args.warmup_timeout <= 60 or not 0 < args.ack_timeout <= .25:
        parser.error("Warmup must be in (0,60] s and ACK wait in (0,.25] s")
    if not 2 <= args.requests <= 100 or not 0 <= args.stream_settle_seconds <= 5:
        parser.error("requests must be 2..100; stream-settle-seconds must be 0..5")
    repo = args.repo_root.resolve()
    binary = args.policy_binary or find_policy_binary(repo)
    if binary is None:
        raise FileNotFoundError("Built SONIC binary unavailable")
    print("[LOCKSTEP-PROBE] SYNTHETIC ONLY: DDS domain 0 / lo; no Isaac, "
          "no CloudXR, no physics, no physical robot. Stop all other DDS applications first.", flush=True)
    bridge = publisher = policy = debug = trace = None
    try:
        raw, valid = mock_pico()
        converter = CachedSyntheticConverter(SmplConverter(repo).convert(raw, valid))
        if not converter.sample["valid"]:
            raise AssertionError("Synthetic SMPL fixture rejected")
        publisher = SonicPublisher(repo, converter=converter)
        if args.trace_directory:
            from sonic_isaac.io_trace import IOTrace
            trace = IOTrace(args.trace_directory)
            trace.emit("probe_metadata", {"source": "SYNTHETIC fixture, NOT live PICO; no physics"})
            publisher.io_trace = trace
        # Warm all Python FK/hand/wire paths before starting the child's watchdog.
        publisher.start()
        old_stamp = time.monotonic_ns() - 1_000_000_000
        for index in range(8):
            publisher.convert_and_publish(raw, valid, {}, old_stamp + index * 20_000_000, index)
        publisher.reset()
        debug = zmq.Context.instance().socket(zmq.SUB)
        debug.setsockopt(zmq.LINGER, 0)
        debug.setsockopt(zmq.SUBSCRIBE, b"g1_debug")
        debug.connect("tcp://127.0.0.1:5557")
        bridge = DDSBridge(timeout_s=.5)
        policy = PolicyProcess(repo, binary, trace_directory=trace.directory if trace else None)
        policy.start()
        probe = Probe(bridge, publisher, policy, debug, mock_observation(), raw, valid)
        probe.until(lambda: policy.ready.is_set() and policy.lockstep.is_set(),
                    args.warmup_timeout, "Policy did not initialize unarmed within warmup limit")
        if policy.controlling.is_set() or probe.entries:
            raise AssertionError("Policy inferred before the probe requested CONTROL")
        print("[LOCKSTEP-PROBE] Ready, lockstep marker verified, still unarmed", flush=True)
        publisher.start()
        probe.until(lambda: policy.streaming.is_set() and policy.pose_published.is_set() and policy.smpl_ready.is_set(),
                    5., "Synthetic streamed input did not become ready", stream=True)
        settle_until = time.monotonic() + args.stream_settle_seconds
        while time.monotonic() < settle_until:
            probe.tick(stream=True)
            time.sleep(.01)
        policy.send_start_key()  # Explicit probe-only arm; no real state/physics.
        probe.until(policy.controlling.is_set, 5., "Synthetic CONTROL transition absent", stream=True)
        if probe.entries:
            raise AssertionError("Policy inferred before a state request")
        first_index = probe.request(args.ack_timeout)
        # Changing a mock joint is not simulation integration or robot motion.
        probe.obs["body_q"][0] += .01
        probe.obs["time"] = .02
        second_index = probe.request(args.ack_timeout)
        if second_index != first_index + 1:
            raise AssertionError(f"Expected one step increment: {first_index}->{second_index}")
        for i in range(2, args.requests):
            probe.obs["time"] = i * .02
            index = probe.request(args.ack_timeout)
            if index != first_index + i:
                raise AssertionError(f"Unexpected policy iteration index {index} at request {i}")
        if trace is not None:
            policy_rows = [json.loads(line) for line in (trace.directory / "policy-001.jsonl").read_text().splitlines()]
            python_rows = [json.loads(line) for line in trace.path.read_text().splitlines()]
            received = {row["request_seq"]: row["data"]["body_command"] for row in python_rows if row["stage"] == "dds_received"}
            checked = 0
            checked_sequences = set()
            modes = set()
            for row in policy_rows:
                if row["stage"] != "policy_iteration" or row["request_sequence"] not in received:
                    continue
                for key in ("q", "dq", "kp", "kd", "tau"):
                    np.testing.assert_allclose(row["body_motor"][key], received[row["request_sequence"]][key], atol=1e-6, rtol=0)
                if not row["decoder_raw_action_f32"] or not row["decoder_input_f32"]:
                    raise AssertionError("Missing actual policy input/output trace")
                modes.add(row.get("encoder_mode_used"))
                if (row.get("encoder_mode_used") != 2
                        or row.get("reference", {}).get("motion_label") != "streamed"
                        or not row.get("smpl_reference_reads")):
                    raise AssertionError("Policy inferred without actually reading streamed SMPL")
                checked += 1
                checked_sequences.add(row["request_sequence"])
            if not checked:
                raise AssertionError("No matching policy/DDS trace sequence")
            if min(received) not in checked_sequences:
                raise AssertionError("First inference SMPL trace was not verified")
            print(f"[LOCKSTEP-PROBE] IO TRACE PASS: {checked} exact request policy->DDS target comparisons; actual ONNX inputs/actions recorded", flush=True)
            print(f"[LOCKSTEP-PROBE] Applied SMPL verified: sampled modes={modes}, streamed reference and actual SMPL reads (including first inference)", flush=True)
        print(f"[LOCKSTEP-PROBE] PASS: {args.requests} requests, {args.requests} inferred commands, "
              "exact state echo, no duplicate inference, no physics executed", flush=True)
    finally:
        if publisher is not None:
            publisher.stop()
        if policy is not None:
            policy.stop()
        if bridge is not None:
            bridge.close()
        if debug is not None:
            debug.close()
        if publisher is not None:
            publisher.close()
        if trace is not None:
            trace.close()


if __name__ == "__main__":
    main()
