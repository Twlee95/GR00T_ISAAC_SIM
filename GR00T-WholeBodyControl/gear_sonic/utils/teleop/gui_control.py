"""Receive the existing CloudXR GUI command channel without an Isaac app."""

from collections import deque
import json
import threading
import uuid


# Same public channel identifier used by Isaac Lab's control_events module.
TELEOP_CONTROL_CHANNEL_UUID = uuid.uuid5(uuid.NAMESPACE_DNS, "teleop_command").bytes


def decode_gui_command(payload):
    try:
        text = bytes(payload).decode("utf-8")
    except (UnicodeDecodeError, TypeError, ValueError):
        return None
    try:
        message = json.loads(text)
    except json.JSONDecodeError:
        command = text
    else:
        if not isinstance(message, dict) or message.get("type") != "teleop_command":
            return None
        content = message.get("message")
        command = content.get("command") if isinstance(content, dict) else content
    if not isinstance(command, str):
        return None
    return {
        "start": "start", "start teleop": "start", "play": "start",
        "stop": "pause", "stop teleop": "pause", "pause": "pause",
        "reset": "reset", "reset teleop": "reset",
    }.get(command.strip().lower())


class GuiCommandInbox:
    """DeviceIO's reader thread produces commands; the ZMQ manager consumes."""

    def __init__(self):
        self._commands = deque()
        self._lock = threading.Lock()

    def receive(self, batch):
        commands = []
        for message in getattr(batch, "data", None) or ():
            command = decode_gui_command(getattr(message, "payload", None))
            if command is not None:
                commands.append(command)
        with self._lock:
            self._commands.extend(commands)

    def drain(self):
        with self._lock:
            commands = list(self._commands)
            self._commands.clear()
        return commands
