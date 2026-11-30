import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from gear_sonic.sonic_xr_pipeline.sonic_isaac import simulation_lock as lock


class SimulationLockTests(unittest.TestCase):
    def test_competing_start_rejected_and_shutdown_releases_lock(self):
        with tempfile.TemporaryDirectory() as directory, \
             patch.object(lock, "existing_simulators", return_value=[]):
            path = Path(directory) / "sim.lock"
            with lock.acquire_simulator_lock(path) as first:
                self.assertFalse(os.get_inheritable(first.fileno()))
                with self.assertRaisesRegex(RuntimeError, "already running"):
                    lock.acquire_simulator_lock(path)
            with lock.acquire_simulator_lock(path):
                pass

    def test_older_simulator_without_lock_blocks_new_start(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "sim.lock"
            with patch.object(lock, "existing_simulators", return_value=[2489]):
                with self.assertRaisesRegex(RuntimeError, "2489"):
                    lock.acquire_simulator_lock(path)
            with patch.object(lock, "existing_simulators", return_value=[]):
                with lock.acquire_simulator_lock(path):
                    pass

    def test_only_exact_python_module_token_matches(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            for pid, args in ((100, ["python3", "-m", lock.MODULE]),
                              (101, ["python3", "-m", lock.MODULE + "_other"]),
                              (102, ["grep", lock.MODULE]),
                              (103, [])):
                (root / str(pid)).mkdir()
                (root / str(pid) / "cmdline").write_bytes(b"\0".join(s.encode() for s in args))
            with patch.object(lock.os, "getpid", return_value=999):
                self.assertEqual(lock.existing_simulators(root), [100])
            with patch.object(lock.os, "getpid", return_value=100):
                self.assertEqual(lock.existing_simulators(root), [])


if __name__ == "__main__":
    unittest.main()
