"""Acknowledged loopback reset commands between the independent processes."""

POLICY_ENDPOINT = "tcp://127.0.0.1:5560"
SIM_ENDPOINT = "tcp://127.0.0.1:5561"
EPISODE_COMPLETE_ENDPOINT = "tcp://127.0.0.1:5562"


def episode_completion_socket(context, *, receive, endpoint=EPISODE_COMPLETE_ENDPOINT):
    import zmq

    socket = context.socket(zmq.PULL if receive else zmq.PUSH)
    socket.setsockopt(zmq.LINGER, 0)
    try:
        if receive:
            socket.bind(endpoint)
        else:
            socket.setsockopt(zmq.IMMEDIATE, 1)
            socket.connect(endpoint)
    except Exception:
        socket.close()
        raise
    return socket


def report_episode_completion(socket, outcome):
    import zmq

    try:
        socket.send(outcome.encode("ascii"), flags=zmq.NOBLOCK)
    except zmq.Again:
        return False
    return True


def poll_episode_completion(socket):
    import zmq

    try:
        outcome = socket.recv(flags=zmq.NOBLOCK)
    except zmq.Again:
        return None
    return {b"success": "success", b"failure": "failure"}.get(outcome)


class SessionControlServer:
    def __init__(self, endpoint):
        import zmq
        self.zmq = zmq
        self.context = zmq.Context()
        self.socket = self.context.socket(zmq.REP)
        self.socket.setsockopt(zmq.LINGER, 0)
        try:
            self.socket.bind(endpoint)
        except Exception:
            self.close()
            raise

    def poll(self):
        try:
            request = self.socket.recv_json(flags=self.zmq.NOBLOCK)
        except self.zmq.Again:
            return None
        except ValueError:
            self.reply(error="Invalid session command")
            return None
        if not isinstance(request, dict) or request.get("command") not in {
                "reset", "prepare", "resetting", "ready", "failed", "play", "pause"}:
            self.reply(error="Unknown session command")
            return None
        return request["command"]

    def reply(self, *, error=None):
        self.socket.send_json({"ok": error is None, "error": error})

    def close(self):
        self.socket.close()
        self.context.term()


def session_command(endpoint, command, timeout_ms=15000):
    import zmq
    with zmq.Context() as context:
        with context.socket(zmq.REQ) as socket:
            socket.setsockopt(zmq.LINGER, 0)
            socket.setsockopt(zmq.SNDTIMEO, timeout_ms)
            socket.setsockopt(zmq.RCVTIMEO, timeout_ms)
            socket.connect(endpoint)
            try:
                socket.send_json({"command": command})
                result = socket.recv_json()
            except zmq.Again as exc:
                raise RuntimeError(f"Session command timed out: {endpoint} ({command})") from exc
            if not result.get("ok"):
                raise RuntimeError(result.get("error") or "Session command failed")


def reset_session(*, before_ready=None):
    # Wait for the old writer to exit before clearing simulator commands.
    session_command(SIM_ENDPOINT, "resetting")
    try:
        session_command(POLICY_ENDPOINT, "reset")
        session_command(SIM_ENDPOINT, "reset", timeout_ms=600000)
        session_command(POLICY_ENDPOINT, "prepare", timeout_ms=120000)
        if before_ready is not None:
            before_ready()
        session_command(SIM_ENDPOINT, "ready")
    except Exception:
        try:
            session_command(SIM_ENDPOINT, "failed", timeout_ms=3000)
        except Exception:
            pass
        raise


class SimulatorPlaybackRelay:
    """Only an explicit GUI Play can arm the simulator, after reference data."""

    def __init__(self, send=None):
        self.send = session_command if send is None else send
        self.pending = False
        self.armed = False

    def request_play(self):
        self.pending = True
        self.armed = False

    def pause(self):
        self.pending = self.armed = False
        self.send(SIM_ENDPOINT, "pause", timeout_ms=2000)

    def arm_when_ready(self, reference_ready):
        if self.pending and reference_ready:
            # Keep pending on failure; the caller must stay OFF, never start
            # the policy when the simulator did not acknowledge GUI intent.
            self.send(SIM_ENDPOINT, "play", timeout_ms=2000)
            self.pending = False
            self.armed = True
        return self.armed
