"""Foreground deployment owner; explicit Reset recreates the C++ policy."""

import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from .session_control import POLICY_ENDPOINT, SessionControlServer


class PolicySession:
    def __init__(self, extra_args=()):
        self.command = ["bash", "gear_sonic_deploy/deploy.sh", "sim", "--input-type",
                        "zmq_manager", "--output-type", "zmq", "--zmq-host", "127.0.0.1",
                        "--cp", "policy/sonic_v1_1/model",
                        "--obs-config", "policy/sonic_v1_1/observation_config.yaml",
                        *extra_args]
        self.process = None
        self._ready_directory = None
        self.ready_file = None

    def prepare(self, *, confirm=False, wait_ready=False, timeout=90):
        if self.process is not None and self.process.poll() is None:
            if wait_ready:
                self.wait_ready(timeout)
            return
        if self._ready_directory is not None:
            self._ready_directory.cleanup()
        self._ready_directory = tempfile.TemporaryDirectory(prefix="sonic-policy-ready-")
        self.ready_file = Path(self._ready_directory.name) / "ready"
        env = os.environ.copy()
        env["SONIC_SIM_READY_FILE"] = str(self.ready_file)
        if confirm:
            env["SONIC_SIM_AUTO_CONFIRM"] = "1"
        try:
            self.process = subprocess.Popen(self.command, env=env, start_new_session=True)
        except Exception:
            self._ready_directory.cleanup()
            self._ready_directory = None
            self.ready_file = None
            raise
        if wait_ready:
            self.wait_ready(timeout)

    def wait_ready(self, timeout):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if self.process.poll() is not None:
                raise RuntimeError("Policy exited before initialization completed")
            if self.ready_file.is_file():
                return
            time.sleep(0.05)
        raise RuntimeError("Policy initialization timed out; check policy and DDS state logs")

    def reset(self):
        process = self.process
        if process is None:
            if self._ready_directory is not None:
                self._ready_directory.cleanup()
                self._ready_directory = None
                self.ready_file = None
            return
        # deploy.sh -> just -> C++ all belong to this private process group.
        try:
            os.killpg(process.pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
        deadline = time.monotonic() + 5
        while time.monotonic() < deadline:
            process.poll()
            try:
                os.killpg(process.pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
        process.wait()
        self.process = None
        if self._ready_directory is not None:
            self._ready_directory.cleanup()
            self._ready_directory = None
            self.ready_file = None


def main(argv=None):
    stopped = False

    def stop(signum, frame):
        nonlocal stopped
        stopped = True

    server = SessionControlServer(POLICY_ENDPOINT)
    session = PolicySession(sys.argv[1:] if argv is None else argv)
    signal.signal(signal.SIGINT, stop)
    signal.signal(signal.SIGTERM, stop)
    try:
        # This owner always launches deploy.sh sim. Initialize without a second
        # terminal prompt; actual control still requires the explicit Play gate.
        session.prepare(confirm=True)
        while not stopped:
            command = server.poll()
            if command is not None:
                try:
                    if command == "reset":
                        session.reset()
                        print("[SONIC-SESSION] RESET: old policy stopped", flush=True)
                    elif command == "prepare":
                        session.prepare(confirm=True, wait_ready=True)
                        print("[SONIC-SESSION] READY: policy initialization complete; waiting for Play", flush=True)
                    else:
                        raise ValueError(f"Unsupported policy session command: {command}")
                    server.reply()
                except Exception as exc:
                    if command == "prepare":
                        session.reset()
                    server.reply(error=str(exc))
            time.sleep(0.02)
    finally:
        session.reset()
        server.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
