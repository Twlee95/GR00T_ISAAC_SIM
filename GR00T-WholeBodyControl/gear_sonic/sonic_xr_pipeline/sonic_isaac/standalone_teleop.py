"""PICO input entry point with the existing WebXR gateway health checks."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
import re
import runpy
import socket
import sys
import time
from urllib.parse import urlencode

from .cloudxr_health import health, repair_proxy, validate_reuse

REPAIR_COMMAND = "bash start_pico_sonic_teleop.sh --repair-cloudxr-proxy"


def browser_connection():
    """Current route address and version-matched client, separate from TLS approval."""
    server_ip = os.environ.get("TELEOP_STREAM_SERVER_IP", "").strip()
    if not server_ip:
        try:
            # UDP connect only selects a route; no packet is sent.
            with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as route:
                route.connect(("192.0.2.1", 1))
                server_ip = route.getsockname()[0]
        except OSError:
            pass
    server_ip = server_ip or "<server-ip>"
    # The 1.4 wheel still advertises the old IsaacTeleop Pages origin (404).
    client = "https://nvidia.github.io/IsaacCapture/client/"
    try:
        installed = version("isaacteleop")
        if re.fullmatch(r"\d+\.\d+\.\d+", installed):
            client += f"v{installed}/"
        elif match := re.match(r"(\d+)\.(\d+)", installed):
            client += f"release-{match[1]}.{match[2]}.x/"
    except PackageNotFoundError:
        pass
    query = urlencode({"serverIP": server_ip, "port": 48322})
    # Patched client hosted by our CloudXR proxy (Play state sync after automatic resets).
    from gear_sonic.utils.teleop.isaac_teleop_client import host_xr_client
    if host_xr_client():
        client = f"https://{server_ip}:48322/client/"
    return {"server_ip": server_ip, "proxy_port": 48322,
            "browser_url": client + "?" + query,
            "certificate_url": f"https://{server_ip}:48322/"}


def print_browser_connection():
    connection = browser_connection()
    print(f"[PICO] Server: {connection['server_ip']} / port 48322", flush=True)
    print(f"[PICO] WebXR client: {connection['browser_url']}", flush=True)
    print(f"[PICO] TLS certificate approval: {connection['certificate_url']}", flush=True)
    print("[PICO] Accept the server certificate, return to the WebXR client, and press Connect. "
          "Play becomes usable after headset tracking arrives.", flush=True)


def require_gateway(report):
    if not report["ready_for_browser"]:
        raise RuntimeError(
            "CloudXR WebXR gateway is not ready: " + json.dumps(report) +
            "\nFor a missing TLS proxy with a live runtime: " + REPAIR_COMMAND
        )


def wait_for_gateway(timeout=10.0):
    # The SDK starts the TLS proxy thread just before its constructor returns.
    deadline = time.monotonic() + timeout
    while True:
        report = health()
        if report["ready_for_browser"]:
            return report
        if time.monotonic() >= deadline:
            require_gateway(report)
        time.sleep(0.25)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true")
    mode.add_argument("--repair-cloudxr-proxy", action="store_true")
    parser.add_argument("-h", "--help", action="store_true")
    args, remaining = parser.parse_known_args(argv)
    if args.help:
        parser.print_help()
        print("Other arguments are passed to pico_manager_thread_server.")
        return 0
    if args.repair_cloudxr_proxy:
        if remaining:
            parser.error("proxy repair does not accept streaming arguments")
        asyncio.run(repair_proxy())
        return 0
    profile = Path(os.environ.get("ISAAC_TELEOP_CLOUDXR_ENV_CONFIG", "/share/pico.env"))
    report = health()
    if args.check:
        if remaining:
            parser.error("--check does not accept streaming arguments")
        print(json.dumps({"profile_file": str(profile), "profile_exists": profile.is_file(),
                          "cloudxr": report, **browser_connection()},
                         indent=2), flush=True)
        return 0 if profile.is_file() and report["ready_for_browser"] else 1
    validate_reuse(report, repair_command=REPAIR_COMMAND)
    from gear_sonic.utils.teleop.isaac_teleop_client import host_xr_client
    if host_xr_client() and os.environ.get("SONIC_REUSE_CLOUDXR") == "1" \
            and " 200 " not in report.get("client_http_status", "") + " ":
        print("[PICO] WARNING: the reused CloudXR proxy does not serve /client/ "
              f"({report.get('client_http_status')}); stop CloudXR and start T1 again to host the patched "
              "client, or set SONIC_XR_HOST_CLIENT=0 for the GitHub Pages client.", flush=True)
    # Default: Inspire retarget + per-finger norm on (same as --inspire-retarget --inspire-finger-norm).
    # Off with --no-inspire-retarget / --no-inspire-finger-norm; --dex3-retarget alone turns the Inspire
    # retarget off unless --inspire-retarget is also given.
    inspire = "--no-inspire-retarget" not in remaining and (
        "--inspire-retarget" in remaining or "--dex3-retarget" not in remaining)
    finger_norm = "--no-inspire-finger-norm" not in remaining
    remaining = [arg for arg in remaining if arg not in (
        "--inspire-retarget", "--no-inspire-retarget", "--inspire-finger-norm", "--no-inspire-finger-norm")]
    if inspire:
        # Hand tracking -> Inspire FTP joints (gear_sonic/utils/teleop/inspire_retarget.py), ZMQ 5558.
        os.environ["SONIC_INSPIRE_RETARGET"] = "1"
        if finger_norm:
            # Per-finger length normalisation of the Inspire DexPilot wrist->fingertip targets.
            os.environ["SONIC_INSPIRE_FINGER_NORM"] = "1"
    # Inspire input: PICO controllers by default (squeeze -> middle/ring/little, trigger -> index);
    # --inspire-hand-tracking selects the hand-tracking DexPilot retarget.
    hand_tracking = "--inspire-hand-tracking" in remaining
    remaining = [arg for arg in remaining if arg != "--inspire-hand-tracking"]
    os.environ["SONIC_INSPIRE_INPUT"] = "hand" if hand_tracking else "controller"
    print(f"[PICO] Inspire {'off' if not inspire else ('hand tracking (finger norm ' + ('on' if finger_norm else 'off') + ')' if hand_tracking else 'controller: squeeze -> middle/ring/little, trigger -> index')}",
          flush=True)
    if "--inspire-capture" in remaining:
        # Raw hand joints + Inspire retarget output -> logs/inspire_capture_<UTC>.jsonl (60 s).
        remaining = [arg for arg in remaining if arg != "--inspire-capture"]
        os.environ["SONIC_INSPIRE_CAPTURE"] = "1"
    if "--dex3-retarget" in remaining:
        # Hand tracking -> Dex3-1 joints (gear_sonic/utils/teleop/dex3_retarget.py), ZMQ 5559.
        remaining = [arg for arg in remaining if arg != "--dex3-retarget"]
        os.environ["SONIC_DEX3_RETARGET"] = "1"
    # Terminal-key clutch (gear_sonic/utils/teleop/key_clutch.py): enabled by default ('r').
    remaining = [arg for arg in remaining if arg != "--key-clutch"]
    os.environ["SONIC_CLUTCH_KEY"] = os.environ.get("SONIC_CLUTCH_KEY", "").strip() or "r"
    if "--start-vr3pt" in remaining:
        # GUI Play enters PLANNER_VR_3PT instead of POSE (pico_manager_thread_server.START_VR3PT).
        remaining = [arg for arg in remaining if arg != "--start-vr3pt"]
        os.environ["SONIC_START_VR3PT"] = "1"
    if "--key-vr3pt" in remaining:
        # Terminal-key POSE <-> PLANNER_VR_3PT toggle (gear_sonic/utils/teleop/key_clutch.py).
        # Key from SONIC_VR3PT_KEY, default 'v'.
        remaining = [arg for arg in remaining if arg != "--key-vr3pt"]
        os.environ["SONIC_VR3PT_KEY"] = os.environ.get("SONIC_VR3PT_KEY", "").strip() or "v"
    os.environ["SONIC_CHECK_WEBXR_GATEWAY"] = "1"
    print_browser_connection()
    sys.argv = ["pico_manager_thread_server", "--manager", "--input-source", "isaac-teleop", *remaining]
    runpy.run_module("gear_sonic.scripts.pico_manager_thread_server", run_name="__main__")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
