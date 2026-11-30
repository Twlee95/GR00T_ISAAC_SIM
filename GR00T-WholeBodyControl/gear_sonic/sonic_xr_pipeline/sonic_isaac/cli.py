"""CLI kept free of Isaac imports so --check and control work without Kit."""
from __future__ import annotations
import argparse
import json
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description="SONIC + PICO recording in the existing Isaac Sim Docker")
    parser.add_argument("--check", action="store_true", help="Read-only dependency check")
    parser.add_argument("--repair-cloudxr-proxy", action="store_true", help="Foreground recovery of missing TLS proxy only; preserves existing certificates/runtime")
    parser.add_argument("--send", choices=["start", "pause", "record", "success", "failure", "reset", "stop", "status"])
    parser.add_argument("--control-socket", default="/tmp/sonic_isaac_control.sock")
    parser.add_argument("--repo-root", type=Path, default=Path(__file__).resolve().parents[3])
    parser.add_argument("--policy-binary", type=Path)
    parser.add_argument("--dataset-file", type=Path)
    parser.add_argument("--task-prompt", default="Manipulate Part3 in the custom demo scene")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--single-gpu", action="store_true", help="Diagnostic: disable multi-GPU rendering; keep the selected simulation GPU")
    parser.add_argument("--xr-status-overlay", action=argparse.BooleanOptionalAction, default=True,
                        help="Custom headset status text only; disabling does not affect PICO Play/Stop or tracking")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--command-timeout", type=float, default=0.25)
    parser.add_argument("--xr-timeout", type=float, default=0.25)
    parser.add_argument("--startup-timeout", type=float, default=300.0)
    parser.add_argument("--record-hz", type=int, default=50, choices=[50], help="Official SONIC control rate")
    parser.add_argument("--physics-hz", type=int, default=200)
    parser.add_argument("--contact-threshold", type=float, default=5.0, help="Net contact force magnitude in N")
    parser.add_argument("--headless", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--mcap-record-path")
    parser.add_argument("--trace-io", action="store_true", help="Opt-in native XR / SMPL / policy / DDS / simulation JSONL diagnostics; does not bypass validation")
    args = parser.parse_args()
    if args.repair_cloudxr_proxy:
        if args.check or args.send:
            parser.error("--repair-cloudxr-proxy cannot be combined with --check or --send")
        import asyncio
        from .cloudxr_health import repair_proxy
        asyncio.run(repair_proxy())
        return
    if args.send:
        from .control import send_command
        print(json.dumps(send_command(args.control_socket, args.send), indent=2))
        return
    if args.physics_hz <= 0 or args.record_hz <= 0 or args.physics_hz % args.record_hz:
        parser.error("physics-hz must be a positive multiple of record-hz")
    if args.command_timeout <= 0 or args.xr_timeout <= 0 or args.contact_threshold <= 0 or args.startup_timeout <= 0:
        parser.error("timeouts and contact-threshold must be positive")
    if args.command_timeout > 0.25:
        parser.error("command-timeout must be <= 0.25s to retain the C++ 0.5s state watchdog margin")
    from .preflight import check
    report = check(args.repo_root, args.policy_binary)
    from .cloudxr_health import health, validate_reuse
    report["cloudxr"] = health()
    if args.check or not report["ready"]:
        print(json.dumps(report, indent=2))
        if not report["ready"]:
            raise SystemExit(2)
        return
    validate_reuse(report["cloudxr"])
    from .runner import run
    run(args)


if __name__ == "__main__":
    main()
