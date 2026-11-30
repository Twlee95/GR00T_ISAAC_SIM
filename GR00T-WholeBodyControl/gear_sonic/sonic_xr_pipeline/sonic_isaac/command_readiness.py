"""One-time physics startup after actual SONIC inference and a DDS command."""

import time


class ControlStartupGate:
    def __init__(self, timeout_s=0.25):
        self.started = False
        self.timeout_ns = int(timeout_s * 1e9)
        self.last_index = None
        self.last_feedback_ns = None
        self.first_feedback_ns = None
        self.samples = 0

    def observe(self, feedback, now_ns):
        if self.started or not isinstance(feedback, dict) or feedback.get("control_loop_type") != "cpp":
            return
        index = feedback.get("index")
        if type(index) is not int or index < 0 or index == self.last_index:
            return
        if (self.last_feedback_ns is None
                or not 0 <= now_ns - self.last_feedback_ns <= self.timeout_ns
                or index < self.last_index):
            self.samples = 0
            self.first_feedback_ns = now_ns
        self.samples += 1
        self.last_index = index
        self.last_feedback_ns = now_ns

    def update(self, body_command, now_ns):
        # This is a startup latch, not a running-physics watchdog.
        if self.started:
            return True
        if (self.samples < 2 or self.last_feedback_ns is None
                or not 0 <= now_ns - self.last_feedback_ns <= self.timeout_ns
                or body_command is None or body_command.get("stale", True)):
            return False
        enabled = body_command.get("enabled", ())
        stamp = body_command.get("received_monotonic_ns", 0)
        self.started = (len(enabled) == 29 and all(enabled)
                        and self.first_feedback_ns <= stamp <= now_ns
                        and now_ns - stamp <= self.timeout_ns)
        return self.started


class ControlStartupMonitor:
    """Passively read C++ g1_debug; INIT/config messages cannot open the gate."""

    def __init__(self, endpoint="tcp://127.0.0.1:5557", topic="g1_debug", timeout_s=0.25):
        import msgpack
        import zmq

        self._msgpack = msgpack
        self._zmq = zmq
        self._prefix = topic.encode("utf-8")
        self.gate = ControlStartupGate(timeout_s)
        self._context = zmq.Context()
        self._socket = self._context.socket(zmq.SUB)
        self._socket.setsockopt(zmq.LINGER, 0)
        # C++ sends one frame: topic prefix followed immediately by msgpack.
        self._socket.setsockopt(zmq.CONFLATE, 1)
        self._socket.setsockopt(zmq.SUBSCRIBE, self._prefix)
        try:
            self._socket.connect(endpoint)
        except Exception:
            self.close()
            raise

    def poll(self):
        try:
            frame = self._socket.recv(flags=self._zmq.NOBLOCK)
        except self._zmq.Again:
            return
        if not frame.startswith(self._prefix):
            return
        try:
            feedback = self._msgpack.unpackb(frame[len(self._prefix):], raw=False)
        except (ValueError, TypeError, self._msgpack.UnpackException):
            return
        # This feedback is published only after CreatePolicyCommand succeeds.
        self.gate.observe(feedback, time.monotonic_ns())

    def update(self, bridge):
        if self.gate.started:
            return True
        self.poll()
        now_ns = time.monotonic_ns()
        return self.gate.update(bridge.snapshot(now_ns)["body"], now_ns)

    def close(self):
        self._socket.close()
        self._context.term()

    def reset(self):
        """Drop old feedback and require new inference after an explicit reset."""
        while True:
            try:
                self._socket.recv(flags=self._zmq.NOBLOCK)
            except self._zmq.Again:
                break
        self.gate = ControlStartupGate(self.gate.timeout_ns * 1e-9)
