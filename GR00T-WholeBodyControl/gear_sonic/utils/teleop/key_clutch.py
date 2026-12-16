"""Terminal keys for the SONIC manager (T1 = start_pico_sonic_teleop.sh).

Hand-tracking teleop has no controller, so controller-only manager inputs are unreachable.
An operator at the T1 terminal presses keys instead:

* SONIC_CLUTCH_KEY (standalone_teleop.py --key-clutch, default 'r'): one press = one
  right-stick click -> POSE_PAUSE toggle (same `clutch_click` edge).
* SONIC_VR3PT_KEY (standalone_teleop.py --key-vr3pt, default 'v'): POSE <-> PLANNER_VR_3PT
  toggle (upper body follows the 3-point pose, lower body planner IDLE without sticks).

Each feature is enabled only when its env var is set; the default path is unchanged.
The terminal reaches the container as a TTY because scripts/sonic_process_env.sh runs
`docker exec -it` when the host terminal is interactive. One reader thread owns stdin.
"""

from __future__ import annotations

import atexit
import os
import select
import sys
import threading


class TerminalKeys:
    """Counts presses of the given keys on stdin in a daemon thread; `pop(key)` drains one key."""

    def __init__(self, keys: dict[str, str]):
        # keys: purpose -> single lowercase character, e.g. {"clutch": "r", "vr3pt": "v"}
        self.keys = dict(keys)
        self.active = False
        self._counts = {key: 0 for key in self.keys.values()}
        self._lock = threading.Lock()
        if not sys.stdin.isatty():
            print("[KEYS] stdin is not a TTY: terminal keys disabled", flush=True)
            return
        import termios
        import tty

        fd = sys.stdin.fileno()
        old = termios.tcgetattr(fd)
        atexit.register(termios.tcsetattr, fd, termios.TCSADRAIN, old)
        # cbreak clears ECHO and ICANON only; ISIG stays, so Ctrl+C still raises KeyboardInterrupt.
        tty.setcbreak(fd)
        self.active = True
        threading.Thread(target=self._run, args=(fd,), name="terminal_keys", daemon=True).start()
        for purpose, key in self.keys.items():
            print(f"[KEYS] {purpose}: press '{key}' in this terminal", flush=True)

    def _run(self, fd: int) -> None:
        while True:
            try:
                ready, _, _ = select.select([fd], [], [], 0.1)
                if not ready:
                    continue
                data = os.read(fd, 64)
            except (OSError, ValueError):
                return
            if not data:
                return
            text = data.decode(errors="ignore").lower()
            with self._lock:
                for key in self._counts:
                    self._counts[key] += text.count(key)

    def key(self, purpose: str) -> str | None:
        return self.keys.get(purpose)

    def pop(self, purpose: str) -> bool:
        """True once per press of the key for `purpose` (presses within one frame count as one)."""
        key = self.keys.get(purpose)
        if key is None or not self.active:
            return False
        with self._lock:
            hit = self._counts[key] > 0
            self._counts[key] = 0
        return hit


def _env_key(name: str) -> str | None:
    key = os.environ.get(name, "").strip().lower()
    if not key:
        return None
    if len(key) != 1:
        raise ValueError(f"{name} must be one character, got {key!r}")
    return key


def make_terminal_keys(clutch_allowed: bool = True) -> TerminalKeys | None:
    keys = {}
    clutch = _env_key("SONIC_CLUTCH_KEY") if clutch_allowed else None
    if clutch:
        keys["clutch"] = clutch
    vr3pt = _env_key("SONIC_VR3PT_KEY")
    if vr3pt:
        keys["vr3pt"] = vr3pt
    if not keys:
        return None
    if len(set(keys.values())) != len(keys):
        raise ValueError(f"terminal keys must differ: {keys}")
    return TerminalKeys(keys)
