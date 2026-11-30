import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "gear_sonic/sonic_xr_pipeline"))
from sonic_isaac.cloudxr_health import validate_reuse, repair_proxy


def report(runtime, proxy, tls):
    return {"runtime_tcp_49100": runtime, "proxy_tcp_48322": proxy,
            "proxy_tls_48322": tls, "ready_for_browser": runtime and tls}


class HealthTests(unittest.TestCase):
    def test_reuse_requires_runtime_and_tls_not_just_process(self):
        with patch.dict(os.environ, {"SONIC_REUSE_CLOUDXR": "1"}):
            for state in (report(True, False, False), report(True, True, False), report(False, False, False)):
                with self.assertRaises(RuntimeError):
                    validate_reuse(state)
            validate_reuse(report(True, True, True))

    def test_new_runtime_allowed_only_without_existing_listeners(self):
        with patch.dict(os.environ, {"SONIC_REUSE_CLOUDXR": "0"}):
            validate_reuse(report(False, False, False))
            for state in (report(True, False, False), report(False, True, True), report(True, True, True)):
                with self.assertRaises(RuntimeError):
                    validate_reuse(state)


class RepairTests(unittest.IsolatedAsyncioTestCase):
    async def test_refuses_missing_backend_or_occupied_bad_proxy(self):
        for state in (report(False, False, False), report(True, True, False)):
            with patch("sonic_isaac.cloudxr_health.health", return_value=state):
                with self.assertRaises(RuntimeError):
                    await repair_proxy()

    async def test_healthy_proxy_is_not_restarted(self):
        with patch("sonic_isaac.cloudxr_health.health", return_value=report(True, True, True)):
            await repair_proxy()


if __name__ == "__main__":
    unittest.main()
