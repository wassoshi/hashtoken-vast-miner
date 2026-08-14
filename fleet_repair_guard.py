#!/usr/bin/env python3
"""Continuously repair only the rentals recorded in this HTK fleet ledger."""
from __future__ import annotations

import argparse
import json
import signal
import time
from pathlib import Path

STOP = False


def stop(signum, frame):  # noqa: ANN001
    global STOP
    STOP = True


signal.signal(signal.SIGINT, stop)
signal.signal(signal.SIGTERM, stop)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--runtime", type=Path, required=True)
    parser.add_argument("--interval", type=float, default=30.0)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.interval < 10:
        raise SystemExit("repair interval must be at least 10 seconds")
    import sys

    sys.path.insert(0, str(args.root))
    from htk_fleet import read_env, repair_fleet_once

    print(json.dumps({"event": "repair_guard_start", "interval_sec": args.interval}), flush=True)
    while not STOP:
        try:
            runtime = json.loads(args.runtime.read_text()) if args.runtime.is_file() else {}
            if runtime.get("status") in {"stopping", "stopped"}:
                break
            result = repair_fleet_once(read_env(args.config))
            if (
                result.get("destroyed")
                or result.get("replaced")
                or result.get("rebooted")
                or result.get("shortfall_gpu_count")
            ):
                print(json.dumps({"event": "repair_cycle", **result}, sort_keys=True), flush=True)
        except Exception as exc:
            print(json.dumps({"event": "repair_cycle_error", "error": repr(exc)}, sort_keys=True), flush=True)
        deadline = time.time() + args.interval
        while not STOP and time.time() < deadline:
            time.sleep(min(0.5, deadline - time.time()))
    print(json.dumps({"event": "repair_guard_stop"}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
