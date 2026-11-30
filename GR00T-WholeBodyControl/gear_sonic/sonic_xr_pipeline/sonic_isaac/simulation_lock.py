"""One standalone simulator per DDS domain and graphics session."""

import fcntl
import os
from pathlib import Path


MODULE = "gear_sonic.sonic_xr_pipeline.sonic_isaac.standalone_sim"


def existing_simulators(proc_root=Path("/proc")):
    pids = []
    for entry in proc_root.iterdir():
        if not entry.name.isdigit() or int(entry.name) == os.getpid():
            continue
        try:
            args = (entry / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue  # Processes can exit between directory listing and read.
        if any(arg == b"-m" and args[i + 1:i + 2] == [MODULE.encode()]
               for i, arg in enumerate(args)):
            pids.append(int(entry.name))
    return pids


def acquire_simulator_lock(path=Path("/tmp/sonic-isaac-sim.lock")):
    # Python opens this non-inheritable, so telemetry/other children cannot
    # retain the lock after the simulator exits.
    lease = path.open("a+")
    try:
        try:
            fcntl.flock(lease.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise RuntimeError("A SONIC simulator is already running; use its terminal instead of starting another.") from None
        # Also detect an older running entry point that predates this lock.
        pids = existing_simulators()
        if pids:
            raise RuntimeError(f"SONIC simulator already running (PID {pids}); stop it before starting another.")
        return lease
    except BaseException:
        lease.close()
        raise
