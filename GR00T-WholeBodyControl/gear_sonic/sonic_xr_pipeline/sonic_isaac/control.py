"""Small local command channel, also usable from a second docker exec terminal."""
from __future__ import annotations

import json
import os
import socket
import stat

COMMANDS = frozenset({"start", "pause", "record", "success", "failure", "reset", "stop", "status"})


class HeadsetControlBridge:
    """Translate SDK remote state changes once, without auto-resuming a watchdog pause.

    The PICO/CloudXR UI already sends START/STOP/RESET on teleop_command.
    STOP pauses SONIC; it must not close the application or disconnect XR.
    """

    def __init__(self):
        self.previous_active = None
        self.previous_reset = False

    def commands(self, events):
        active = events.is_active
        reset = bool(events.should_reset)
        result = []
        if reset and not self.previous_reset:
            result.append("reset")
            # Match the working Isaac Teleop demo: RESET rebuilds the scene but
            # does not clear an already-active PLAY state.  Queue a fresh start
            # after reset because this runner also recreates the SONIC child.
            if active is True:
                result.append("start")
        elif not reset and active is not None and active != self.previous_active:
            if active:
                result.append("start")
            elif self.previous_active is True:
                result.append("pause")
        if active is not None:
            self.previous_active = bool(active)
        self.previous_reset = reset
        return result


class ControlServer:
    def __init__(self, path: str):
        self.path = path
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM)
        # Never replace another run's control channel (or arbitrary file).
        self.sock.bind(path)
        os.chmod(path, 0o600)
        self.inode = os.lstat(path).st_ino
        self.sock.setblocking(False)

    def poll(self):
        result = []
        while True:
            try:
                data, address = self.sock.recvfrom(4096)
            except BlockingIOError:
                break
            try:
                command = data.decode("utf8").strip()
            except UnicodeDecodeError:
                self.reply(address, {"error": "invalid UTF-8 command"})
                continue
            if command in COMMANDS:
                result.append((command, address))
            elif address:
                self.reply(address, {"error": "unknown command"})
        return result

    def reply(self, address, message):
        if address:
            try:
                self.sock.sendto(json.dumps(message, allow_nan=False).encode(), address)
            except OSError:
                pass

    def close(self):
        self.sock.close()
        try:
            info = os.lstat(self.path)
            if stat.S_ISSOCK(info.st_mode) and info.st_ino == self.inode:
                os.unlink(self.path)
        except FileNotFoundError:
            pass


def send_command(path, command):
    import tempfile
    with tempfile.TemporaryDirectory(prefix="sonic-control-") as directory:
        with socket.socket(socket.AF_UNIX, socket.SOCK_DGRAM) as sock:
            sock.bind(os.path.join(directory, "reply.sock"))
            sock.settimeout(10.0)
            sock.sendto(command.encode(), path)
            return json.loads(sock.recv(65536))
