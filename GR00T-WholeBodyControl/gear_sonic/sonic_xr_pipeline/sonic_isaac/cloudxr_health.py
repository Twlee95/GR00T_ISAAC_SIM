"""Check runtime AND its TLS gateway; repair only the missing gateway, foreground."""
from __future__ import annotations

import asyncio
import hashlib
import os
from pathlib import Path
import signal
import socket
import ssl

CERT = Path("/root/.cloudxr/certs/server.crt")


def health() -> dict:
    result = {"runtime_tcp_49100": False, "proxy_tcp_48322": False,
              "proxy_tls_48322": False, "ready_for_browser": False}
    for port, key in ((49100, "runtime_tcp_49100"), (48322, "proxy_tcp_48322")):
        try:
            with socket.create_connection(("127.0.0.1", port), timeout=1):
                result[key] = True
        except OSError:
            pass
    if result["proxy_tcp_48322"]:
        try:
            # Trust only the existing local certificate. Never disable chain verification.
            context = ssl.create_default_context(cafile=str(CERT))
            context.check_hostname = False  # Loopback probe, not the headset's hostname.
            with socket.create_connection(("127.0.0.1", 48322), timeout=2) as sock:
                with context.wrap_socket(sock, server_hostname="localhost") as tls:
                    result["certificate_sha256"] = hashlib.sha256(tls.getpeercert(binary_form=True)).hexdigest()
                    result["proxy_tls_48322"] = True
                    # Complete an HTTP request instead of producing an EOF handshake error
                    # in the proxy log on every health check.
                    tls.sendall(b"GET / HTTP/1.1\r\nHost: localhost:48322\r\nConnection: close\r\n\r\n")
                    with tls.makefile("rb") as response:
                        result["proxy_http_status"] = response.readline(512).decode("ascii", errors="replace").strip()
        except (OSError, ssl.SSLError) as exc:
            result["tls_error"] = str(exc)
    if result["proxy_tls_48322"]:
        result["client_http_status"] = _client_status()
    result["ready_for_browser"] = result["runtime_tcp_49100"] and result["proxy_tls_48322"]
    result["note"] = "Local gateway health only; does not prove a headset is connected."
    return result


def _client_status() -> str:
    """HTTP status line of the locally hosted web client (/client/) on 48322."""
    try:
        context = ssl.create_default_context(cafile=str(CERT))
        context.check_hostname = False
        with socket.create_connection(("127.0.0.1", 48322), timeout=2) as sock:
            with context.wrap_socket(sock, server_hostname="localhost") as tls:
                tls.sendall(b"GET /client/ HTTP/1.1\r\nHost: localhost:48322\r\nConnection: close\r\n\r\n")
                with tls.makefile("rb") as response:
                    return response.readline(512).decode("ascii", errors="replace").strip()
    except (OSError, ssl.SSLError) as exc:
        return f"error: {exc}"


def validate_reuse(report: dict, *, repair_command="bash start_pico_sonic_isaac.sh --repair-cloudxr-proxy") -> None:
    reuse = os.environ.get("SONIC_REUSE_CLOUDXR") == "1"
    any_listener = report["runtime_tcp_49100"] or report["proxy_tcp_48322"]
    if reuse and report["ready_for_browser"]:
        return
    if not reuse and not any_listener:
        return  # The SDK will own a fresh runtime + proxy.
    raise RuntimeError(
        "CloudXR is incomplete or cannot be safely reused: " + str(report) + "\n"
        "Do not restart the simulation yet. For a missing 48322 proxy with a live 49100 runtime, "
        "run in another foreground terminal: " + repair_command
    )


async def repair_proxy() -> None:
    report = health()
    if not report["runtime_tcp_49100"]:
        raise RuntimeError("CloudXR runtime 49100 is not running; proxy-only repair cannot fix it.")
    if report["proxy_tcp_48322"]:
        if report["ready_for_browser"]:
            print("CloudXR runtime and TLS proxy are already healthy.", flush=True)
            return
        raise RuntimeError("48322 is occupied but TLS is unhealthy; leaving its owner untouched.")
    from isaacteleop.cloudxr.wss import default_cert_paths, run
    paths = default_cert_paths()
    if not paths.cert_file.is_file() or not paths.key_file.is_file():
        raise RuntimeError("Existing TLS certificate pair is missing; refusing to regenerate it.")
    loop = asyncio.get_running_loop()
    stop = loop.create_future()

    def request_stop():
        if not stop.done():
            stop.set_result(None)

    for sig in (signal.SIGINT, signal.SIGTERM):
        loop.add_signal_handler(sig, request_stop)
    from gear_sonic.utils.teleop.isaac_teleop_client import host_xr_client
    host_client = host_xr_client()
    print("[CLOUDXR] Restoring TLS proxy 48322 -> 127.0.0.1:49100 with the existing certificate"
          + (" (+ patched web client at /client/)." if host_client else "."), flush=True)
    print("[CLOUDXR] Foreground proxy: keep this terminal open. Ctrl+C stops ONLY this proxy.", flush=True)
    try:
        await run(log_file_path=None, stop_future=stop, backend_host="127.0.0.1",
                  backend_port=49100, proxy_port=48322, host_client=host_client)
    finally:
        for sig in (signal.SIGINT, signal.SIGTERM):
            loop.remove_signal_handler(sig)
