import os
import unittest
from unittest.mock import patch
from urllib.parse import parse_qs, urlsplit

from gear_sonic.sonic_xr_pipeline.sonic_isaac import standalone_teleop as entry


def report(runtime=False, tls=False):
    return {"runtime_tcp_49100": runtime, "proxy_tcp_48322": tls,
            "proxy_tls_48322": tls, "ready_for_browser": runtime and tls}


class TeleopEntryTests(unittest.TestCase):
    def test_client_matches_installed_version_and_current_route(self):
        with patch.dict(os.environ, {"TELEOP_STREAM_SERVER_IP": ""}), \
             patch.object(entry, "version", return_value="1.4.145"), \
             patch.object(entry.socket, "socket") as route:
            route.return_value.__enter__.return_value.getsockname.return_value = ("10.130.54.145", 0)
            connection = entry.browser_connection()
        url = urlsplit(connection["browser_url"])
        self.assertEqual(url.netloc, "nvidia.github.io")
        self.assertEqual(url.path, "/IsaacCapture/client/v1.4.145/")
        self.assertEqual(parse_qs(url.query), {"serverIP": ["10.130.54.145"], "port": ["48322"]})
        self.assertEqual(connection["certificate_url"], "https://10.130.54.145:48322/")
        self.assertNotEqual(connection["browser_url"], connection["certificate_url"])

    def test_explicit_reachable_server_address_overrides_route(self):
        with patch.dict(os.environ, {"TELEOP_STREAM_SERVER_IP": "163.152.23.96"}), \
             patch.object(entry, "version", return_value="1.4.146rc1"), \
             patch.object(entry.socket, "socket") as route:
            connection = entry.browser_connection()
        route.assert_not_called()
        self.assertEqual(connection["server_ip"], "163.152.23.96")
        self.assertIn("/release-1.4.x/?", connection["browser_url"])

    def test_missing_network_and_package_do_not_break_diagnostics(self):
        with patch.dict(os.environ, {"TELEOP_STREAM_SERVER_IP": ""}), \
             patch.object(entry, "version", side_effect=entry.PackageNotFoundError), \
             patch.object(entry.socket, "socket", side_effect=OSError):
            connection = entry.browser_connection()
        self.assertEqual(connection["server_ip"], "<server-ip>")
        self.assertTrue(connection["browser_url"].startswith("https://nvidia.github.io/IsaacCapture/client/?"))

    def test_gateway_rejects_runtime_without_tls(self):
        with self.assertRaisesRegex(RuntimeError, "start_pico_sonic_teleop.sh"):
            entry.require_gateway(report(True, False))
        entry.require_gateway(report(True, True))

    def test_check_reports_failure_without_launching_any_process(self):
        with patch.object(entry, "health", return_value=report()), \
             patch.object(entry.runpy, "run_module") as launch:
            self.assertEqual(entry.main(["--check"]), 1)
            launch.assert_not_called()

    def test_incomplete_reused_gateway_blocks_streamer(self):
        with patch.dict(os.environ, {"SONIC_REUSE_CLOUDXR": "1"}), \
             patch.object(entry, "health", return_value=report(True, False)), \
             patch.object(entry.runpy, "run_module") as launch:
            with self.assertRaisesRegex(RuntimeError, "start_pico_sonic_teleop.sh"):
                entry.main([])
            launch.assert_not_called()

    def test_clean_start_passes_manager_arguments_and_enables_post_launch_check(self):
        with patch.dict(os.environ, {"SONIC_REUSE_CLOUDXR": "0"}), \
             patch.object(entry, "health", return_value=report()), \
             patch.object(entry.sys, "argv", ["test"]), \
             patch.object(entry.runpy, "run_module") as launch:
            self.assertEqual(entry.main(["--target_fps", "50"]), 0)
            self.assertEqual(entry.sys.argv[1:], ["--manager", "--input-source", "isaac-teleop", "--target_fps", "50"])
            self.assertEqual(os.environ["SONIC_CHECK_WEBXR_GATEWAY"], "1")
            launch.assert_called_once()

    def test_proxy_startup_is_allowed_to_finish(self):
        with patch.object(entry, "health", side_effect=[report(True, False), report(True, True)]), \
             patch.object(entry.time, "sleep") as sleep:
            self.assertTrue(entry.wait_for_gateway()["ready_for_browser"])
            sleep.assert_called_once_with(0.25)

    def test_proxy_startup_timeout_fails(self):
        with patch.object(entry, "health", return_value=report(True, False)):
            with self.assertRaises(RuntimeError):
                entry.wait_for_gateway(timeout=0)
