#!/usr/bin/env python3
"""One-command HTK Vast fleet setup, preview, launch, status, and teardown.

Secrets remain on the trusted desktop. Vast workers receive only a scoped
controller token and fetch a keyless worker bundle from that controller.
"""
from __future__ import annotations

import argparse
import fcntl
import getpass
import hashlib
import json
import math
import os
import re
import secrets
import shutil
import signal
import subprocess
import sys
import tarfile
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from htk_live_runtime_adapter import compute_job_constants
from trusted_controller import (
    DEFAULT_CONTRACT,
    EXPECTED_MINT_SELECTOR,
    EthereumGateway,
)
from vast_fleet_manager import (
    VastApi,
    VastApiError,
    create_rental,
    default_onstart,
    destroy,
    make_plan_with_reliability_fallback,
    rent,
    write_json,
)

ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG = ROOT / ".htk_fleet.env"
STATE_DIR = ROOT / "state"
PLAN_PATH = STATE_DIR / "automatic_plan.json"
LEDGER_PATH = STATE_DIR / "automatic_ledger.json"
RUNTIME_PATH = STATE_DIR / "fleet_runtime.json"
WORKER_BUNDLE_PATH = STATE_DIR / "htk_worker_bundle.tar.gz"
CONTROLLER_EVENT_LOG = STATE_DIR / "automatic_controller.jsonl"
VALID_SOLUTION_PATH = STATE_DIR / "valid_solution.json"
TERMINAL_RESULT_PATH = STATE_DIR / "candidate_terminal.json"
REPAIR_LOG = STATE_DIR / "fleet_repair.log"
REPAIR_EVENT_LOG = STATE_DIR / "fleet_repair_events.jsonl"
REPAIR_LOCK = STATE_DIR / "fleet_repair.lock"
SOLUTION_HISTORY_DIR = STATE_DIR / "solutions"
TEMPLATE_BUILD = "hashtoken-public-v1-controller-package-v1"
WORKER_FILES = (
    "frozen/job_snapshot.json",
    "htk_gpu_worker.py",
    "htk_live_runtime_adapter.py",
    "htk_types.py",
    "live_runtime_kernel.cu",
    "requirements-worker.txt",
    "run_8gpu_vast.sh",
    "selftest_live_runtime.py",
)


def read_env(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def write_env(path: Path, values: dict[str, str]) -> None:
    for key, value in values.items():
        if "\n" in key or "\n" in value or "\r" in key or "\r" in value:
            raise ValueError("configuration values may not contain newlines")
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text("".join(f"{key}={value}\n" for key, value in sorted(values.items())))
    os.chmod(tmp, 0o600)
    tmp.replace(path)
    os.chmod(path, 0o600)


def detect_vast_api_key(existing: dict[str, str], home: Path | None = None) -> tuple[str, str]:
    """Find a preconfigured Vast key without inspecting browser sessions."""
    configured = existing.get("VAST_API_KEY", "").strip()
    if configured:
        return configured, "this package's owner-only configuration"

    environment = os.environ.get("VAST_API_KEY", "").strip()
    if environment:
        return environment, "the VAST_API_KEY environment variable"

    user_home = home or Path.home()
    xdg_home = os.environ.get("XDG_CONFIG_HOME", "").strip()
    current_cli_path = (
        Path(xdg_home).expanduser() / "vastai" / "vast_api_key"
        if xdg_home
        else user_home / ".config" / "vastai" / "vast_api_key"
    )
    for path in (current_cli_path, user_home / ".vast_api_key"):
        try:
            value = path.read_text().strip()
        except (FileNotFoundError, PermissionError, OSError):
            continue
        if value:
            return value, f"the Vast CLI credential at {path}"
    return "", ""


def require_config(path: Path) -> dict[str, str]:
    config = read_env(path)
    required = ("RPC_URL", "MINT_PRIVATE_KEY", "FLASHBOTS_AUTH_KEY", "VAST_API_KEY", "CONTROLLER_TOKEN")
    missing = [name for name in required if not config.get(name)]
    if missing:
        raise SystemExit(f"run `python3 htk_fleet.py setup` first; missing: {', '.join(missing)}")
    return config


def ask_secret(label: str, supplied: str | None) -> str:
    value = supplied or getpass.getpass(label + ": ").strip()
    if not value:
        raise SystemExit(f"{label} is required")
    return value


def setup(args: argparse.Namespace) -> int:
    try:
        from eth_account import Account  # type: ignore
    except ImportError as exc:
        raise SystemExit("install desktop requirements first: python3 -m pip install -r requirements-controller.txt") from exc

    existing = read_env(args.config)
    rpc_url = (args.rpc_url or existing.get("RPC_URL") or input("Ethereum mainnet RPC URL: ")).strip()
    if not rpc_url.startswith("https://"):
        raise SystemExit("RPC URL must use HTTPS")
    rpc_backup = (args.rpc_backup_url or existing.get("RPC_BACKUP_URL", "")).strip()
    mint_key = ask_secret("HTK mint-wallet private key", existing.get("MINT_PRIVATE_KEY"))
    detected_vast_key, vast_key_source = detect_vast_api_key(existing)
    if detected_vast_key:
        print(f"Using the Vast API key from {vast_key_source}; the key itself is not displayed.")
    vast_key = ask_secret("Vast API key", detected_vast_key)
    mint_address = Account.from_key(mint_key).address

    flashbots_account = Account.from_key(existing["FLASHBOTS_AUTH_KEY"]) if existing.get("FLASHBOTS_AUTH_KEY") else Account.create()
    flashbots_key = flashbots_account.key.hex()
    if not flashbots_key.startswith("0x"):
        flashbots_key = "0x" + flashbots_key

    gateway = EthereumGateway([rpc_url] + ([rpc_backup] if rpc_backup else []), DEFAULT_CONTRACT)
    chain_id = gateway.chain_id()
    if chain_id != 1:
        raise SystemExit(f"RPC returned chain ID {chain_id}; Ethereum mainnet must be chain ID 1")
    code_hash, code_bytes = gateway.code_hash()
    selector = gateway.mint_calldata(bytes(32))[2:10].lower()
    if selector != EXPECTED_MINT_SELECTOR:
        raise SystemExit(f"live contract mint selector is 0x{selector}, expected 0x{EXPECTED_MINT_SELECTOR}")
    job = gateway.fetch_job()
    constants = compute_job_constants(job.prev_hash, job.max_value)
    if not constants.supported_by_prefix_gate:
        raise SystemExit("the current HTK target is not compatible with the validated CUDA prefix gate")
    from flashbots_private_tx import FlashbotsPrivateTxClient
    flashbots_preflight = FlashbotsPrivateTxClient(
        relay_url="https://relay.flashbots.net",
        auth_private_key=flashbots_key,
        protect_url="https://rpc.flashbots.net/fast",
    ).preflight()

    print("\nVerified live configuration")
    print(f"  Chain ID:           {chain_id}")
    print(f"  HTK contract:       {DEFAULT_CONTRACT}")
    print(f"  Contract code hash: {code_hash}")
    print(f"  Contract code size: {code_bytes} bytes")
    print(f"  Mint wallet:        {mint_address}")
    print(f"  Flashbots identity: {flashbots_account.address} (generated locally; holds no funds)")
    print(f"  Private transport:  Flashbots Protect, chain ID {flashbots_preflight['chain_id']} (read-only check passed)")
    if not args.yes_pin:
        answer = input("\nPin this contract hash and save the local configuration? Type yes: ").strip().lower()
        if answer != "yes":
            raise SystemExit("setup cancelled; nothing was saved")

    config = {
        **existing,
        "RPC_URL": rpc_url,
        "RPC_BACKUP_URL": rpc_backup,
        "CONTRACT_ADDRESS": DEFAULT_CONTRACT,
        "EXPECTED_CONTRACT_CODE_HASH": code_hash,
        "EXPECTED_MINT_ADDRESS": mint_address,
        "EXPECTED_FLASHBOTS_AUTH_ADDRESS": flashbots_account.address,
        "SIMULATION_FROM": mint_address,
        "MINT_PRIVATE_KEY": mint_key,
        "FLASHBOTS_AUTH_KEY": flashbots_key,
        "FLASHBOTS_RELAY_URL": "https://relay.flashbots.net",
        "FLASHBOTS_PROTECT_URL": "https://rpc.flashbots.net/fast",
        "CONTROLLER_TOKEN": secrets.token_hex(32),
        "FLEET_SESSION": "htk-" + secrets.token_hex(16),
        "VAST_API_KEY": vast_key,
        "LIVE_SUBMIT": "1",
        "YES_LIVE_SUBMIT": "1",
        "CONTROLLER_HOST": "127.0.0.1",
        "CONTROLLER_PORT": "8787",
        "MAX_ETH_SPEND": existing.get("MAX_ETH_SPEND", "0.02"),
        "MAX_FEE_GWEI": existing.get("MAX_FEE_GWEI", "40"),
        "PRIORITY_FEE_GWEI": existing.get("PRIORITY_FEE_GWEI", "2"),
        "AUTO_DOWN_ON_TERMINAL": "0",
        "PRIVATE_MAX_BLOCKS": existing.get("PRIVATE_MAX_BLOCKS", "25"),
        "PRIVATE_WINDOWS": existing.get("PRIVATE_WINDOWS", "1"),
        "CROSS_WORKER_RECLAIM_SEC": existing.get("CROSS_WORKER_RECLAIM_SEC", "1200"),
    }
    write_env(args.config, config)
    print(f"\nSetup complete. Configuration saved with owner-only permissions at {args.config}")
    print("The Flashbots identity key was generated automatically; do not fund that identity address.")
    return 0


def flashbots_auth_check(args: argparse.Namespace) -> int:
    """Perform a real, zero-gas authenticated-relay identity check."""
    from flashbots_private_tx import FlashbotsPrivateTxClient

    config = require_config(args.config)
    client = FlashbotsPrivateTxClient(
        relay_url=config.get("FLASHBOTS_RELAY_URL", "https://relay.flashbots.net"),
        auth_private_key=config["FLASHBOTS_AUTH_KEY"],
        protect_url=config.get("FLASHBOTS_PROTECT_URL", "https://rpc.flashbots.net/fast"),
    )
    expected_address = config.get("EXPECTED_FLASHBOTS_AUTH_ADDRESS", "")
    if expected_address and client.auth_address.lower() != expected_address.lower():
        raise RuntimeError(
            f"Flashbots identity mismatch: configured key derives to {client.auth_address}, "
            f"expected {expected_address}"
        )
    protect = client.preflight()
    relay = client.authenticated_relay_probe()
    print("Flashbots transport authentication passed")
    print(f"  Protect chain ID:    {protect['chain_id']}")
    print(f"  Relay identity:      {relay['auth_address']}")
    print(f"  Relay HTTP status:   {relay['http_status']}")
    print("  Transaction sent:    no")
    print("  Gas spent:           no")
    print("  Result:              signed relay request accepted")
    return 0


def expected_attempts(max_value: int) -> float:
    return float(1 << 256) / float(int(max_value) + 1)


def human_duration(seconds: float) -> str:
    if seconds < 3600:
        return f"{seconds / 60:.1f} minutes"
    return f"{seconds / 3600:.2f} hours"


def normalized_capacity(gpus: int) -> tuple[int, int]:
    if gpus <= 0:
        raise SystemExit("--gpus must be positive")
    instances = math.ceil(gpus / 8)
    return instances, instances * 8


def planning_args(args: argparse.Namespace, instances: int) -> argparse.Namespace:
    max_total = args.max_total_dph if args.max_total_dph > 0 else instances * args.max_instance_dph
    return argparse.Namespace(
        limit=args.search_limit,
        instances=instances,
        min_reliability=args.preferred_reliability,
        min_cuda=13.0,
        min_duration_hours=args.min_duration_hours,
        disk_gb=args.disk_gb,
        min_download_mbps=args.min_download_mbps,
        min_upload_mbps=args.min_upload_mbps,
        max_instance_dph=args.max_instance_dph,
        max_total_dph=max_total,
        allow_partial=not bool(getattr(args, "require_full_fleet", False)),
        excluded_machine_ids=list(getattr(args, "excluded_machine_ids", [])),
    )


def prepare_plan(config: dict[str, str], args: argparse.Namespace) -> tuple[dict[str, Any], Any, float, float]:
    instances, _requested_capacity = normalized_capacity(args.gpus)
    api = VastApi(config["VAST_API_KEY"])
    p_args = planning_args(args, instances)
    plan = make_plan_with_reliability_fallback(
        api,
        p_args,
        preferred=args.preferred_reliability,
        floor=args.reliability_floor,
        step=args.reliability_step,
    )
    gateway = EthereumGateway(
        [config["RPC_URL"]] + ([config.get("RPC_BACKUP_URL", "")] if config.get("RPC_BACKUP_URL") else []),
        config.get("CONTRACT_ADDRESS", DEFAULT_CONTRACT),
    )
    job = gateway.fetch_job()
    attempts = expected_attempts(job.max_value)
    selected_gpus = int(plan["gpu_count"])
    if selected_gpus <= 0:
        raise RuntimeError("Vast plan selected no GPUs")
    expected_seconds = attempts / (selected_gpus * args.assumed_ghs * 1e9)
    return plan, job, attempts, expected_seconds


def show_preview(plan: dict[str, Any], job: Any, attempts: float, expected_seconds: float, requested_gpus: int, assumed_ghs: float) -> None:
    actual_gpus = int(plan["gpu_count"])
    hourly = float(plan["planned_total_dph"])
    expected_cost = hourly * expected_seconds / 3600
    reliabilities = [float(item["reliability"]) for item in plan["offers"]]
    print("\nProspective fleet")
    print(f"  Requested GPUs:             {requested_gpus}")
    print(f"  GPUs that will be rented:   {actual_gpus}")
    print(f"  8-GPU instances:            {plan['instance_count']}")
    print(f"  Exact selected instance rent: ${hourly:.2f}/hour")
    print(f"  Expected attempts now:      {attempts:,.0f}")
    print(f"  Assumed speed per GPU:      {assumed_ghs:.2f} GH/s")
    print(f"  Estimated average time:     {human_duration(expected_seconds)}")
    print(f"  Estimated compute/HTK:      ${expected_cost:.2f}")
    print(f"  Reliability selected:       {min(reliabilities):.2%} to {max(reliabilities):.2%}")
    print(f"  Reliability floor reached:  {plan['reliability_policy']['selected_floor']:.2%}")
    print(f"  Current job block:          {job.block_number}")
    print("  Selection:                  cheapest first, one offer per physical machine")
    print("  Excludes:                   variable bandwidth charges and Ethereum gas")
    if plan.get("partial_marketplace_fill"):
        print(
            f"\n  MARKETPLACE SHORTFALL: only {plan['instance_count']} of "
            f"{plan['requested_instance_count']} requested 8-GPU machines are currently compliant."
        )
        print(
            f"  The plan uses the available {actual_gpus} GPUs and does not relax CUDA, "
            "verification, reliability floor, or price limits."
        )
    print("\nThe time is a statistical average, not a deadline or guarantee.")


def build_worker_bundle() -> str:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    missing = [name for name in WORKER_FILES if not (ROOT / name).is_file()]
    if missing:
        raise RuntimeError("worker bundle files missing: " + ", ".join(missing))
    tmp = WORKER_BUNDLE_PATH.with_suffix(".tmp")
    with tarfile.open(tmp, "w:gz") as archive:
        for name in WORKER_FILES:
            archive.add(ROOT / name, arcname=f"htk_worker/{name}", recursive=False)
    tmp.replace(WORKER_BUNDLE_PATH)
    return hashlib.sha256(WORKER_BUNDLE_PATH.read_bytes()).hexdigest()


def authorized_json(url: str, token: str, timeout: int = 10) -> dict[str, Any]:
    req = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"})
    with urllib.request.urlopen(req, timeout=timeout) as response:
        return json.loads(response.read().decode())


def controller_environment(config: dict[str, str]) -> dict[str, str]:
    env = os.environ.copy()
    env.update(config)
    env.update({
        "CONTROLLER_HOST": "127.0.0.1",
        "CONTROLLER_PORT": config.get("CONTROLLER_PORT", "8787"),
        "CONTROLLER_TRANSPORT_ACK": "",
        "LIVE_SUBMIT": "1",
        "YES_LIVE_SUBMIT": "1",
        "FLEET_SESSION": "htk-" + secrets.token_hex(16),
        "LEASE_STATE": str(STATE_DIR / "automatic_nonce_leases.json"),
        "CONTROLLER_LOG": str(CONTROLLER_EVENT_LOG),
        "VALID_SOLUTION_FILE": str(VALID_SOLUTION_PATH),
        "TERMINAL_RESULT_FILE": str(TERMINAL_RESULT_PATH),
        "SOLUTION_HISTORY_DIR": str(SOLUTION_HISTORY_DIR),
        "PACKAGE_FILE": str(WORKER_BUNDLE_PATH),
    })
    return env


CANDIDATE_EVENTS = {
    "candidate_received",
    "candidate_rejected",
    "candidate_dry_run_pass",
    "valid_solution_saved",
    "private_mint_not_included",
    "private_mint_included",
}


def controller_candidate_summary(path: Path, since_ts: float = 0.0) -> dict[str, Any]:
    events: list[dict[str, Any]] = []
    if path.is_file():
        for raw in path.read_text(errors="replace").splitlines():
            try:
                item = json.loads(raw)
            except (TypeError, ValueError):
                continue
            if not isinstance(item, dict) or item.get("event") not in CANDIDATE_EVENTS:
                continue
            if float(item.get("ts_ms", 0)) < float(since_ts) * 1000:
                continue
            events.append(item)
    solution_events = [item for item in events if item.get("solution_nonce_hex")]
    unique_values = sorted({str(item.get("solution_nonce_hex")) for item in solution_events})
    terminal_events = [
        item for item in events
        if item.get("event") in {"candidate_dry_run_pass", "private_mint_not_included", "private_mint_included"}
    ]
    last = (terminal_events or events)[-1] if events else {}
    private = last.get("private_submission") if isinstance(last.get("private_submission"), dict) else {}
    tx = last.get("tx") if isinstance(last.get("tx"), dict) else {}
    eth_call = last.get("eth_call") if isinstance(last.get("eth_call"), dict) else {}
    return {
        "received": len(unique_values),
        "candidate_records": sum(item.get("event") == "candidate_received" for item in events),
        "cpu_verified": len({str(item.get("solution_nonce_hex")) for item in solution_events if item.get("cpu_verified")}),
        "simulation_passed": len({
            str(item.get("solution_nonce_hex"))
            for item in solution_events
            if isinstance(item.get("eth_call"), dict) and bool(item["eth_call"].get("ok"))
        }),
        "simulation_failed": len({
            str(item.get("solution_nonce_hex"))
            for item in solution_events
            if item.get("reason") == "live_contract_eth_call_reverted"
        }),
        "private_attempts": len(terminal_events),
        "included": len({
            str(item.get("solution_nonce_hex"))
            for item in terminal_events
            if item.get("event") == "private_mint_included"
        }),
        "last_event": last.get("event"),
        "last_reason": last.get("reason"),
        "last_solution": last.get("solution_nonce_hex"),
        "last_digest": last.get("digest_hex"),
        "last_eth_call_error": eth_call.get("error"),
        "last_tx_hash": private.get("tx_hash") or tx.get("local_tx_hash"),
    }


def start_controller(config: dict[str, str]) -> subprocess.Popen[Any]:
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    log = (STATE_DIR / "controller_process.log").open("ab")
    proc = subprocess.Popen(
        [sys.executable, str(ROOT / "trusted_controller.py")],
        cwd=ROOT,
        env=controller_environment(config),
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log.close()
    local_url = f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health"
    deadline = time.time() + 45
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"trusted controller exited during startup; inspect {STATE_DIR / 'controller_process.log'}")
        try:
            if authorized_json(local_url, config["CONTROLLER_TOKEN"], timeout=2).get("ok"):
                return proc
        except Exception:
            time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("trusted controller did not become healthy within 45 seconds")


def start_tunnel(config: dict[str, str]) -> tuple[str, subprocess.Popen[Any] | None]:
    override = config.get("CONTROLLER_URL_OVERRIDE", "").rstrip("/")
    if override:
        if not override.startswith("https://"):
            raise RuntimeError("CONTROLLER_URL_OVERRIDE must use HTTPS")
        return override, None
    binary = shutil.which("cloudflared")
    if not binary:
        raise RuntimeError("cloudflared is required for the automatic HTTPS controller URL; on macOS run: brew install cloudflared")
    port = config.get("CONTROLLER_PORT", "8787")
    log_path = STATE_DIR / "cloudflared.log"
    log = log_path.open("wb")
    proc = subprocess.Popen(
        [binary, "tunnel", "--url", f"http://127.0.0.1:{port}", "--no-autoupdate"],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log.close()
    deadline = time.time() + 60
    pattern = re.compile(r"https://[a-z0-9-]+\.trycloudflare\.com")
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"cloudflared exited during startup; inspect {log_path}")
        content = log_path.read_text(errors="replace") if log_path.exists() else ""
        match = pattern.search(content)
        if match:
            return match.group(0), proc
        time.sleep(0.5)
    proc.terminate()
    raise RuntimeError("cloudflared did not provide an HTTPS tunnel URL within 60 seconds")


def start_awake_guard(controller_pid: int) -> subprocess.Popen[Any] | None:
    """Keep a macOS desktop awake while its trusted controller is running."""
    binary = shutil.which("caffeinate")
    if not binary:
        return None
    return subprocess.Popen(
        [binary, "-dimsu", "-w", str(controller_pid)],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        start_new_session=True,
    )


def start_repair_guard(config_path: Path) -> subprocess.Popen[Any]:
    log = REPAIR_LOG.open("ab")
    proc = subprocess.Popen(
        [
            sys.executable,
            str(ROOT / "fleet_repair_guard.py"),
            "--root",
            str(ROOT),
            "--config",
            str(config_path),
            "--runtime",
            str(RUNTIME_PATH),
        ],
        cwd=ROOT,
        stdout=log,
        stderr=subprocess.STDOUT,
        start_new_session=True,
    )
    log.close()
    return proc


def ensure_template(api: VastApi, config_path: Path, config: dict[str, str]) -> str:
    cached = config.get("VAST_TEMPLATE_HASH_ID", "")
    if cached and config.get("VAST_TEMPLATE_BUILD") == TEMPLATE_BUILD:
        return cached
    payload = {
        "name": "HashToken Vast automated 8x5090 fleet public v1",
        "image": "vastai/base-image",
        "tag": config.get("VAST_IMAGE_TAG", "@vastai-automatic-tag"),
        "env": "",
        "onstart": default_onstart(),
        "runtype": "ssh",
        "ssh_direct": True,
        "use_ssh": True,
    }
    response = api.create_template(payload)
    template = response.get("template") or {}
    template_hash = str(template.get("hash_id") or "")
    if not response.get("success") or not template_hash:
        raise RuntimeError(f"Vast template creation failed: {response}")
    config["VAST_TEMPLATE_HASH_ID"] = template_hash
    config["VAST_TEMPLATE_BUILD"] = TEMPLATE_BUILD
    config["VAST_IMAGE_TAG"] = payload["tag"]
    write_env(config_path, config)
    return template_hash


def save_runtime(**fields: Any) -> dict[str, Any]:
    current = json.loads(RUNTIME_PATH.read_text()) if RUNTIME_PATH.exists() else {}
    current.update(fields)
    write_json(RUNTIME_PATH, current)
    return current


def active_workers_by_slot(active_labels: set[str], slots: list[int]) -> dict[int, int]:
    """Count fresh controller heartbeats for each recorded eight-GPU slot."""
    return {
        slot: sum(f"vast-{slot}-gpu-{gpu}" in active_labels for gpu in range(8))
        for slot in slots
    }


def append_repair_event(name: str, **fields: Any) -> None:
    REPAIR_EVENT_LOG.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "ts_ms": int(time.time() * 1000),
        "event": name,
        **fields,
    }
    with REPAIR_EVENT_LOG.open("a") as handle:
        handle.write(json.dumps(payload, sort_keys=True) + "\n")
    print(json.dumps(payload, sort_keys=True), flush=True)


def _created_timestamp(record: dict[str, Any]) -> float:
    try:
        return datetime.fromisoformat(str(record["created_utc"])).timestamp()
    except (KeyError, TypeError, ValueError):
        return 0.0


def instance_worker_state(
    record: dict[str, Any],
    *,
    present: bool,
    workers: int,
    now: float,
    startup_grace: float,
) -> str:
    """Return an operator-facing state without condemning a fresh bootstrap."""
    if present and int(workers) >= 5:
        return "OK"
    age = max(0.0, float(now) - _created_timestamp(record))
    if present and age < float(startup_grace):
        return "STARTING"
    return "REPLACE"


def _current_records(ledger: dict[str, Any]) -> dict[int, dict[str, Any]]:
    current: dict[int, dict[str, Any]] = {}
    for record in ledger.get("instances", []):
        if record.get("destroyed"):
            continue
        current[int(record.get("slot", -1))] = record
    return current


def destroy_recorded_with_repair_lock(config: dict[str, str], ledger_path: Path) -> None:
    """Serialize teardown against both the background and manual repair path."""
    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        destroy(
            VastApi(config["VAST_API_KEY"]),
            argparse.Namespace(ledger=str(ledger_path), execute=True, yes_destroy=True),
        )


def _mark_destroyed(
    record: dict[str, Any],
    response: dict[str, Any],
    reason: str,
    workers: int,
) -> None:
    record["destroyed"] = True
    record["destroyed_utc"] = datetime.now(timezone.utc).isoformat()
    record["destroy_response"] = response
    record["destroy_reason"] = reason
    record["workers_at_removal"] = int(workers)
    record.pop("unhealthy_since_ts", None)


def repair_fleet_once(
    config: dict[str, str],
    *,
    force_below_threshold: bool = False,
    api: VastApi | None = None,
    health: dict[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Remove <5/8 rentals and restore their stable logical slots.

    A short confirmation window avoids destroying a healthy host for one lost
    heartbeat. Missing Vast instances are replaced immediately. Replacement
    workers inherit the same `vast-{slot}-gpu-{n}` labels, which makes the
    controller resume each abandoned nonce lease from its last checkpoint.
    """
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        return {"ok": True, "reason": "no_recorded_fleet", "destroyed": 0, "replaced": 0}
    STATE_DIR.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        try:
            fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return {"ok": True, "reason": "repair_already_running", "destroyed": 0, "replaced": 0}

        runtime = json.loads(RUNTIME_PATH.read_text())
        if runtime.get("status") in {"stopping", "stopped"}:
            return {"ok": True, "reason": "fleet_stopping", "destroyed": 0, "replaced": 0}
        ledger = json.loads(LEDGER_PATH.read_text())
        api = api or VastApi(config["VAST_API_KEY"])
        if health is None:
            health = authorized_json(
                f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health",
                config["CONTROLLER_TOKEN"],
                timeout=5,
            )
        if health.get("mining_paused"):
            return {"ok": True, "reason": "submission_in_progress", "destroyed": 0, "replaced": 0}

        current_time = float(now if now is not None else time.time())
        policy = dict(runtime.get("repair_policy") or {})
        minimum = int(policy.get("minimum_workers", 5))
        startup_grace = float(policy.get("startup_grace_sec", 1200))
        confirm_sec = float(policy.get("unhealthy_confirm_sec", 120))
        if minimum != 5:
            raise RuntimeError("recorded repair policy is invalid: minimum_workers must be 5")
        labels = {str(item) for item in health.get("active_worker_labels", [])}
        account_instances = api.all_instances()
        account_ids = {int(item["id"]) for item in account_instances}
        current = _current_records(ledger)
        counts = active_workers_by_slot(labels, list(current))
        destroyed_records: list[dict[str, Any]] = []

        for slot, record in sorted(current.items()):
            instance_id = int(record["instance_id"])
            workers = int(counts.get(slot, 0))
            if instance_id not in account_ids:
                response = {"success": True, "already_absent": True, "error": "no_such_instance"}
                _mark_destroyed(record, response, "vast_instance_absent", workers)
                destroyed_records.append(dict(record))
                append_repair_event(
                    "repair_target_absent",
                    slot=slot,
                    instance_id=instance_id,
                    workers=workers,
                )
                continue
            if workers >= minimum:
                if record.pop("unhealthy_since_ts", None) is not None:
                    append_repair_event("repair_target_recovered", slot=slot, instance_id=instance_id, workers=workers)
                continue
            age = max(0.0, current_time - _created_timestamp(record))
            if not force_below_threshold and age < startup_grace:
                continue
            unhealthy_since = float(record.get("unhealthy_since_ts") or 0)
            if not unhealthy_since:
                record["unhealthy_since_ts"] = current_time
                append_repair_event(
                    "repair_target_below_threshold",
                    slot=slot,
                    instance_id=instance_id,
                    workers=workers,
                    minimum_workers=minimum,
                    confirmation_sec=0 if force_below_threshold else confirm_sec,
                )
                if not force_below_threshold:
                    continue
            elif not force_below_threshold and current_time - unhealthy_since < confirm_sec:
                continue

            try:
                response = api.destroy(instance_id)
            except VastApiError as exc:
                if exc.status == 404 and "no_such_instance" in exc.body:
                    response = {"success": True, "already_absent": True, "error": "no_such_instance"}
                else:
                    append_repair_event("repair_destroy_failed", slot=slot, instance_id=instance_id, error=repr(exc))
                    continue
            if not response.get("success"):
                append_repair_event("repair_destroy_failed", slot=slot, instance_id=instance_id, response=response)
                continue
            _mark_destroyed(record, response, f"workers_below_{minimum}_of_8", workers)
            destroyed_records.append(dict(record))
            append_repair_event(
                "repair_destroyed",
                slot=slot,
                instance_id=instance_id,
                workers=workers,
                minimum_workers=minimum,
            )
            time.sleep(0.75)

        write_json(LEDGER_PATH, ledger)
        current = _current_records(ledger)
        desired_count = int(runtime.get("instance_count", 0))
        missing_slots = [slot for slot in range(desired_count) if slot not in current]
        replacements: list[dict[str, Any]] = []
        if missing_slots:
            current_dph = sum(float(record.get("dph_total", 0)) for record in current.values())
            hard_total_cap = float(policy.get("max_total_dph", runtime.get("max_total_dph", 0)))
            remaining_budget = max(0.0, hard_total_cap - current_dph)
            search_args = argparse.Namespace(
                limit=int(policy.get("search_limit", 100)),
                instances=len(missing_slots),
                min_reliability=float(policy.get("preferred_reliability", 0.99)),
                min_cuda=13.0,
                min_duration_hours=float(policy.get("min_duration_hours", 12)),
                disk_gb=float(policy.get("disk_gb", 32)),
                min_download_mbps=float(policy.get("min_download_mbps", 100)),
                min_upload_mbps=float(policy.get("min_upload_mbps", 100)),
                max_instance_dph=float(policy.get("max_instance_dph", 5.0)),
                # Search first, then admit the cheapest replacements one by
                # one under the original fleet hard cap. This permits a
                # partial repair when only some missing slots fit the budget.
                max_total_dph=len(missing_slots) * float(policy.get("max_instance_dph", 5.0)),
                allow_partial=True,
                excluded_machine_ids=[
                    int(record.get("machine_id", 0))
                    for record in ledger.get("instances", [])
                    if int(record.get("machine_id", 0)) > 0
                ],
            )
            try:
                replacement_plan = make_plan_with_reliability_fallback(
                    api,
                    search_args,
                    preferred=float(policy.get("preferred_reliability", 0.99)),
                    floor=float(policy.get("reliability_floor", 0.90)),
                    step=float(policy.get("reliability_step", 0.01)),
                )
            except Exception as exc:
                append_repair_event(
                    "replacement_search_failed",
                    missing_slots=missing_slots,
                    current_dph=current_dph,
                    remaining_budget=remaining_budget,
                    error=repr(exc),
                )
                replacement_plan = {"offers": []}

            rental_args = argparse.Namespace(
                controller_token=config["CONTROLLER_TOKEN"],
                controller_url=str(runtime["controller_url"]),
                package_url="",
                package_sha256=str(runtime["worker_bundle_sha256"]),
                template_hash_id=str(runtime["template_hash_id"]),
                image="",
                disk_gb=float(policy.get("disk_gb", 32)),
                runtype="ssh",
                onstart="",
                ack_private_vpn_http=False,
            )
            affordable_offers: list[dict[str, Any]] = []
            replacement_spend = 0.0
            for offer in replacement_plan.get("offers", []):
                offer_dph = float(offer.get("dph_total", 0))
                if replacement_spend + offer_dph <= remaining_budget + 1e-9:
                    affordable_offers.append(offer)
                    replacement_spend += offer_dph
            for slot, offer in zip(missing_slots, affordable_offers):
                try:
                    record = create_rental(
                        api,
                        rental_args,
                        offer,
                        slot=slot,
                        instance_count=desired_count,
                    )
                except Exception as exc:
                    append_repair_event("replacement_rent_failed", slot=slot, error=repr(exc))
                    continue
                record["replacement_generation"] = 1 + max(
                    [
                        int(old.get("replacement_generation", 0))
                        for old in ledger.get("instances", [])
                        if int(old.get("slot", -1)) == slot
                    ]
                    or [0]
                )
                ledger.setdefault("instances", []).append(record)
                replacements.append(dict(record))
                write_json(LEDGER_PATH, ledger)
                append_repair_event("replacement_rented", **record)
                time.sleep(0.75)

        current = _current_records(ledger)
        billable_dph = sum(float(record.get("dph_total", 0)) for record in current.values())
        desired_full = len(current) == int(runtime.get("instance_count", 0))
        prior_status = str(runtime.get("status", ""))
        if not desired_full or destroyed_records or replacements:
            next_status = "repairing"
        elif prior_status in {"starting_local_services", "starting"}:
            next_status = prior_status
        else:
            next_status = "running"
        save_runtime(
            status=next_status,
            billable_gpu_count=len(current) * 8,
            billable_total_dph=billable_dph,
            last_repair_ts=current_time,
            last_repair_destroyed=len(destroyed_records),
            last_repair_replaced=len(replacements),
        )
        return {
            "ok": True,
            "reason": "repair_complete",
            "destroyed": len(destroyed_records),
            "replaced": len(replacements),
            "missing_slots": [slot for slot in range(desired_count) if slot not in current],
            "billable_dph": billable_dph,
        }


def prune_zero_worker_instances(
    config: dict[str, str],
    active_labels: set[str],
    *,
    reason: str,
) -> list[dict[str, Any]]:
    """Destroy only recorded, still-billable instances with zero fresh workers.

    This never searches labels in the user's wider Vast account and therefore
    cannot touch the unrelated Keccak scout or another fleet.
    """
    if not LEDGER_PATH.is_file():
        return []
    ledger = json.loads(LEDGER_PATH.read_text())
    live_records = [item for item in ledger.get("instances", []) if not item.get("destroyed")]
    counts = active_workers_by_slot(
        active_labels,
        [int(item.get("slot", -1)) for item in live_records],
    )
    targets = [item for item in live_records if counts.get(int(item.get("slot", -1)), 0) == 0]
    if not targets:
        return []

    api = VastApi(config["VAST_API_KEY"])
    completed: list[dict[str, Any]] = []
    for record in targets:
        instance_id = int(record["instance_id"])
        try:
            response = api.destroy(instance_id)
        except VastApiError as exc:
            if exc.status == 404 and "no_such_instance" in exc.body:
                response = {"success": True, "already_absent": True, "error": "no_such_instance"}
            else:
                print(f"WARNING: could not prune zero-worker instance {instance_id}: {exc}", flush=True)
                continue
        except Exception as exc:
            print(f"WARNING: could not prune zero-worker instance {instance_id}: {exc}", flush=True)
            continue
        if not response.get("success"):
            print(f"WARNING: Vast refused to prune zero-worker instance {instance_id}: {response}", flush=True)
            continue
        record["destroyed"] = True
        record["destroyed_utc"] = datetime.now(timezone.utc).isoformat()
        record["destroy_response"] = response
        record["destroy_reason"] = reason
        completed.append(dict(record))
        write_json(LEDGER_PATH, ledger)
        event = "already_absent" if response.get("already_absent") else "destroyed"
        print(
            json.dumps({
                "event": event,
                "instance_id": instance_id,
                "slot": int(record.get("slot", -1)),
                "reason": reason,
            }, sort_keys=True),
            flush=True,
        )
        time.sleep(0.75)
    return completed


def cleanup_failed_launch(config: dict[str, str], reason: str) -> bool:
    """Best-effort fail-closed cleanup for a launch that already rented GPUs."""
    runtime = json.loads(RUNTIME_PATH.read_text()) if RUNTIME_PATH.is_file() else {}
    save_runtime(status="stopping_after_launch_failure")
    repair_stopped = stop_repair_guard_safely(runtime.get("repair_pid"))
    if not repair_stopped:
        print("CRITICAL: could not stop the repair guard before cleanup.", flush=True)
        return False
    if LEDGER_PATH.is_file():
        try:
            ledger = json.loads(LEDGER_PATH.read_text())
            if any(not item.get("destroyed") for item in ledger.get("instances", [])):
                destroy_recorded_with_repair_lock(config, LEDGER_PATH)
        except Exception as exc:
            save_runtime(
                status="launch_cleanup_failed",
                launch_failure_reason=reason,
                cleanup_error=repr(exc),
            )
            print(
                "CRITICAL: launch failed and automatic Vast cleanup also failed. "
                "Run `python3 htk_fleet.py down --yes-destroy` immediately. "
                f"Cleanup error: {exc}",
                flush=True,
            )
            return False

    stopped = [
        stop_recorded_process(runtime.get("tunnel_pid"), "cloudflared"),
        stop_recorded_process(runtime.get("awake_pid"), "caffeinate"),
        stop_recorded_process(runtime.get("controller_pid"), "trusted_controller.py"),
    ]
    save_runtime(
        status="launch_failed_cleaned" if all(stopped) else "launch_local_cleanup_failed",
        launch_failure_reason=reason,
        stopped_ts=time.time(),
    )
    return all(stopped)


def launch(config: dict[str, str], args: argparse.Namespace, plan: dict[str, Any]) -> int:
    if RUNTIME_PATH.exists():
        prior = json.loads(RUNTIME_PATH.read_text())
        controller_running = "trusted_controller.py" in pid_command(int(prior.get("controller_pid") or 0))
        tunnel_running = "cloudflared" in pid_command(int(prior.get("tunnel_pid") or 0))
        ledger_path = Path(prior.get("ledger") or LEDGER_PATH)
        active_rentals = False
        if ledger_path.exists():
            ledger = json.loads(ledger_path.read_text())
            active_rentals = any(not item.get("destroyed") for item in ledger.get("instances", []))
        if controller_running or tunnel_running or active_rentals:
            raise SystemExit("a recorded fleet is already active; run `python3 htk_fleet.py status` or `down` first")
    for stale_signal in (VALID_SOLUTION_PATH, TERMINAL_RESULT_PATH):
        stale_signal.unlink(missing_ok=True)
    bundle_sha256 = build_worker_bundle()
    controller = start_controller(config)
    awake = start_awake_guard(controller.pid)
    save_runtime(
        status="starting_local_services",
        controller_pid=controller.pid,
        awake_pid=awake.pid if awake else None,
        tunnel_pid=None,
        plan=str(PLAN_PATH),
        ledger=str(LEDGER_PATH),
        requested_gpus=args.gpus,
        gpu_count=plan["gpu_count"],
        instance_count=plan["instance_count"],
        planned_total_dph=plan["planned_total_dph"],
        created_ts=time.time(),
        controller_log=str(CONTROLLER_EVENT_LOG),
        worker_bundle_sha256=bundle_sha256,
        max_total_dph=float(plan["max_total_dph"]),
        repair_policy={
            "minimum_workers": 5,
            "startup_grace_sec": float(args.startup_timeout),
            "unhealthy_confirm_sec": float(args.unhealthy_confirm_sec),
            "max_instance_dph": float(args.max_instance_dph),
            "max_total_dph": float(plan["max_total_dph"]),
            "preferred_reliability": float(args.preferred_reliability),
            "reliability_floor": float(args.reliability_floor),
            "reliability_step": float(args.reliability_step),
            "min_duration_hours": float(args.min_duration_hours),
            "disk_gb": float(args.disk_gb),
            "min_download_mbps": float(args.min_download_mbps),
            "min_upload_mbps": float(args.min_upload_mbps),
            "search_limit": int(args.search_limit),
        },
    )
    tunnel: subprocess.Popen[Any] | None = None
    try:
        controller_url, tunnel = start_tunnel(config)
        save_runtime(
            status="starting",
            controller_pid=controller.pid,
            awake_pid=awake.pid if awake else None,
            tunnel_pid=tunnel.pid if tunnel else None,
            controller_url=controller_url,
            plan=str(PLAN_PATH),
            ledger=str(LEDGER_PATH),
            requested_gpus=args.gpus,
            gpu_count=plan["gpu_count"],
            instance_count=plan["instance_count"],
            planned_total_dph=plan["planned_total_dph"],
            created_ts=time.time(),
            worker_bundle_sha256=bundle_sha256,
            max_total_dph=float(plan["max_total_dph"]),
            repair_policy={
                "minimum_workers": 5,
                "startup_grace_sec": float(args.startup_timeout),
                "unhealthy_confirm_sec": float(args.unhealthy_confirm_sec),
                "max_instance_dph": float(args.max_instance_dph),
                "max_total_dph": float(plan["max_total_dph"]),
                "preferred_reliability": float(args.preferred_reliability),
                "reliability_floor": float(args.reliability_floor),
                "reliability_step": float(args.reliability_step),
                "min_duration_hours": float(args.min_duration_hours),
                "disk_gb": float(args.disk_gb),
                "min_download_mbps": float(args.min_download_mbps),
                "min_upload_mbps": float(args.min_upload_mbps),
                "search_limit": int(args.search_limit),
            },
        )
        api = VastApi(config["VAST_API_KEY"])
        template_hash = ensure_template(api, args.config, config)
        os.environ["CONTROLLER_TOKEN"] = config["CONTROLLER_TOKEN"]
        rent_args = argparse.Namespace(
            execute=True,
            yes_rent=True,
            plan=str(PLAN_PATH),
            ledger=str(LEDGER_PATH),
            confirm_plan_sha256=plan["plan_sha256"],
            max_total_dph=float(plan["max_total_dph"]),
            controller_url=controller_url,
            package_url="",
            package_sha256=bundle_sha256,
            template_hash_id=template_hash,
            image="",
            disk_gb=args.disk_gb,
            runtype="ssh",
            onstart="",
            ack_private_vpn_http=False,
        )
        rent(api, rent_args)
        repair_guard = start_repair_guard(args.config)
        save_runtime(
            status="starting",
            template_hash_id=template_hash,
            repair_pid=repair_guard.pid,
        )
        print(
            "All rentals were created. In a second terminal you can run "
            "`python3 htk_fleet.py watch` or `python3 htk_fleet.py status --details`.",
            flush=True,
        )
    except BaseException as exc:
        save_runtime(status="launch_failed", launch_failure_reason=repr(exc))
        cleanup_failed_launch(config, repr(exc))
        raise

    expected_workers = int(plan["gpu_count"])
    local_health = f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health"
    deadline = time.time() + args.startup_timeout
    last_count = -1
    last_health: dict[str, Any] = {}
    try:
        while time.time() < deadline:
            if controller.poll() is not None:
                save_runtime(status="controller_failed")
                raise RuntimeError("trusted controller stopped unexpectedly")
            try:
                health = authorized_json(local_health, config["CONTROLLER_TOKEN"], timeout=5)
                last_health = health
                count = int(health.get("active_workers", 0))
                if count != last_count:
                    print(f"GPU workers ready: {count}/{expected_workers}", flush=True)
                    last_count = count
                if count >= expected_workers:
                    save_runtime(status="running", active_workers=count, ready_ts=time.time())
                    print("Fleet is fully online and mining. Flashbots private submission is enabled on the desktop controller.")
                    return 0
            except urllib.error.URLError:
                pass
            time.sleep(10)
    except BaseException as exc:
        cleanup_failed_launch(config, repr(exc))
        raise
    save_runtime(
        status="partial",
        active_workers=max(last_count, 0),
        billable_gpu_count=expected_workers,
        billable_total_dph=float(plan["planned_total_dph"]),
    )
    print(
        f"Startup timeout reached with {max(last_count, 0)}/{expected_workers} GPU workers visible. "
        "The responsive GPUs continue mining. The repair guard destroys any instance that remains below "
        "5/8 workers after confirmation and rents a replacement in the same logical slot. Use "
        "`python3 htk_fleet.py status --details` to inspect it or `down` to stop charges."
    )
    ready_fraction = max(last_count, 0) / max(expected_workers, 1)
    if ready_fraction >= args.minimum_ready_fraction:
        print(f"Partial fleet accepted because {ready_fraction:.1%} is at or above the configured readiness floor.")
        return 0
    return 2


def preview_or_up(args: argparse.Namespace, do_launch: bool) -> int:
    if do_launch and not 0 < args.minimum_ready_fraction <= 1:
        raise SystemExit("--minimum-ready-fraction must be greater than 0 and at most 1")
    if do_launch and args.startup_timeout < 60:
        raise SystemExit("--startup-timeout must be at least 60 seconds")
    config = require_config(args.config)
    plan, job, attempts, seconds = prepare_plan(config, args)
    write_json(PLAN_PATH, plan)
    show_preview(plan, job, attempts, seconds, args.gpus, args.assumed_ghs)
    if not do_launch:
        print(f"\nRead-only preview complete. No Vast instance was rented. Plan: {PLAN_PATH}")
        return 0
    if not args.yes_rent:
        answer = input(
            f"\nRent {plan['instance_count']} instances for exactly ${plan['planned_total_dph']:.2f}/hour? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. No instance was rented.")
            return 0
    return launch(config, args, plan)


def pid_command(pid: int) -> str:
    if pid <= 0:
        return ""
    result = subprocess.run(["ps", "-p", str(pid), "-o", "command="], capture_output=True, text=True, check=False)
    return result.stdout.strip()


def stop_recorded_process(pid: int | None, expected: str, timeout: float = 5.0) -> bool:
    if not pid:
        return True
    command = pid_command(int(pid))
    if expected not in command:
        return True
    try:
        os.kill(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        if expected not in pid_command(int(pid)):
            return True
        time.sleep(0.1)
    if expected in pid_command(int(pid)):
        try:
            os.kill(int(pid), signal.SIGKILL)
        except ProcessLookupError:
            return True
    deadline = time.time() + 2.0
    while time.time() < deadline:
        if expected not in pid_command(int(pid)):
            return True
        time.sleep(0.1)
    return expected not in pid_command(int(pid))


def stop_repair_guard_safely(pid: int | None, timeout: float = 180.0) -> bool:
    """Stop the mutating guard without killing it midway through a rental API call."""
    if not pid or "fleet_repair_guard.py" not in pid_command(int(pid)):
        return True
    try:
        os.kill(int(pid), signal.SIGTERM)
    except ProcessLookupError:
        return True
    deadline = time.time() + timeout
    while time.time() < deadline:
        if "fleet_repair_guard.py" not in pid_command(int(pid)):
            return True
        time.sleep(0.25)
    # Deliberately do not SIGKILL: that could leave a newly created Vast
    # instance billable but not yet appended to the teardown ledger.
    return False


def status(args: argparse.Namespace) -> int:
    config = require_config(args.config)
    if not RUNTIME_PATH.exists():
        print("No automated fleet has been recorded.")
        return 0
    runtime = json.loads(RUNTIME_PATH.read_text())
    print(f"Recorded fleet status: {runtime.get('status', 'unknown')}")
    print(f"Instances:            {runtime.get('instance_count', 0)}")
    billable_gpus = int(runtime.get("billable_gpu_count", runtime.get("gpu_count", 0)))
    billable_dph = float(runtime.get("billable_total_dph", runtime.get("planned_total_dph", 0)))
    print(f"GPUs requested/billable:{runtime.get('requested_gpus', 0)}/{billable_gpus}")
    print(f"Current hourly cost:    ${billable_dph:.2f}")
    ledger_path = Path(runtime.get("ledger") or LEDGER_PATH)
    recorded_active: set[int] = set()
    ledger_instances: list[dict[str, Any]] = []
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
        ledger_instances = list(ledger.get("instances", []))
        recorded_active = {
            int(item["instance_id"])
            for item in ledger.get("instances", [])
            if not item.get("destroyed")
        }
    account_ids: set[int] = set()
    try:
        account_instances = VastApi(config["VAST_API_KEY"]).all_instances()
        account_ids = {int(item["id"]) for item in account_instances}
        current_fleet_ids = recorded_active & account_ids
        print(f"Vast account instances:{len(account_instances)} total")
        print(f"Fleet rentals present: {len(current_fleet_ids)}/{len(recorded_active)} recorded active")
        absent = recorded_active - account_ids
        if absent:
            print(f"Recorded but absent:    {len(absent)} (already manually deleted or expired)")
    except Exception as exc:
        print(f"Vast rental check:     unavailable ({exc})")
    controller_pid = int(runtime.get("controller_pid") or 0)
    tunnel_pid = int(runtime.get("tunnel_pid") or 0)
    repair_pid = int(runtime.get("repair_pid") or 0)
    print(f"Controller process:   {'running' if 'trusted_controller.py' in pid_command(controller_pid) else 'stopped'}")
    print(f"HTTPS tunnel:         {'running' if tunnel_pid and 'cloudflared' in pid_command(tunnel_pid) else ('external' if not tunnel_pid else 'stopped')}")
    print(f"Fleet repair guard:  {'running' if 'fleet_repair_guard.py' in pid_command(repair_pid) else 'stopped'}")
    if runtime.get("status") != "stopped":
        print("After each mint:      continue mining until manual `down`")
    health: dict[str, Any] = {}
    try:
        health = authorized_json(
            f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health",
            config["CONTROLLER_TOKEN"],
            timeout=3,
        )
        print(f"Active GPU workers:   {health.get('active_workers', 0)}/{billable_gpus}")
        print(f"Live private submit:  {health.get('live_submit', False)}")
        print(f"Current job block:    {(health.get('job') or {}).get('block_number')}")
        if health.get("mining_paused"):
            print(f"Mining paused:        yes ({health.get('pause_reason')})")
    except Exception:
        print("Controller health:    unavailable")
    candidate_summary = controller_candidate_summary(
        Path(runtime.get("controller_log") or CONTROLLER_EVENT_LOG),
        since_ts=float(runtime.get("created_ts") or 0),
    )
    print(f"Unique solutions:     {candidate_summary['received']} received this run")
    if candidate_summary["received"]:
        if candidate_summary["candidate_records"] > candidate_summary["received"]:
            print(f"Candidate requests:   {candidate_summary['candidate_records']} records (duplicates deduplicated)")
        print(f"CPU-verified values:   {candidate_summary['cpu_verified']}")
        print(
            f"Contract simulations: {candidate_summary['simulation_passed']} passed, "
            f"{candidate_summary['simulation_failed']} failed"
        )
        print(
            f"Private submissions:  {candidate_summary['private_attempts']} attempted, "
            f"{candidate_summary['included']} included on-chain"
        )
        outcome = str(candidate_summary.get("last_event") or "unknown")
        if candidate_summary.get("last_reason"):
            outcome += f" ({candidate_summary['last_reason']})"
        print(f"Last candidate result: {outcome}")
        if candidate_summary.get("last_digest"):
            print(f"Last solution digest: {candidate_summary['last_digest']}")
        if candidate_summary.get("last_tx_hash"):
            print(f"Last transaction hash: {candidate_summary['last_tx_hash']}")
        if candidate_summary.get("last_eth_call_error"):
            error = str(candidate_summary["last_eth_call_error"]).replace("\n", " ")[:240]
            print(f"Last eth_call error:  {error}")
    if args.details and ledger_instances:
        active_labels = {str(item) for item in health.get("active_worker_labels", [])}
        print("\nPer-instance worker status")
        current_by_slot = _current_records({"instances": ledger_instances})
        for item in sorted(current_by_slot.values(), key=lambda value: int(value.get("slot", 0))):
            slot = int(item.get("slot", 0))
            instance_id = int(item.get("instance_id", 0))
            workers = sum(f"vast-{slot}-gpu-{gpu}" in active_labels for gpu in range(8))
            rental = "present" if instance_id in account_ids else "absent"
            startup_grace = float((runtime.get("repair_policy") or {}).get("startup_grace_sec", 1200))
            state = instance_worker_state(
                item,
                present=rental == "present",
                workers=workers,
                now=time.time(),
                startup_grace=startup_grace,
            )
            print(
                f"  slot {slot:02d} | ID {instance_id} | Vast {rental:7s} | "
                f"workers {workers}/8 | ${float(item.get('dph_total', 0)):.4f}/h | {state}"
            )
    return 0


def watch(args: argparse.Namespace) -> int:
    """Continuously show worker count and important controller events."""
    config = require_config(args.config)
    if not RUNTIME_PATH.exists():
        raise SystemExit("No automated fleet has been recorded.")
    runtime = json.loads(RUNTIME_PATH.read_text())
    billable_gpus = int(runtime.get("billable_gpu_count", runtime.get("gpu_count", 0)))
    since_ms = int(float(runtime.get("created_ts", 0)) * 1000)
    log_path = Path(runtime.get("controller_log") or CONTROLLER_EVENT_LOG)
    local_health = f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health"
    shown: set[tuple[int, str, str, str]] = set()
    last_health = 0.0
    print("Watching the fleet. Press Ctrl-C to stop watching; mining continues.", flush=True)
    try:
        while True:
            if time.time() - last_health >= args.interval:
                try:
                    health = authorized_json(local_health, config["CONTROLLER_TOKEN"], timeout=3)
                    job = health.get("job") or {}
                    paused = f" | PAUSED: {health.get('pause_reason')}" if health.get("mining_paused") else ""
                    print(
                        f"[{time.strftime('%H:%M:%S')}] workers "
                        f"{health.get('active_workers', 0)}/{billable_gpus} "
                        f"| block {job.get('block_number')}{paused}",
                        flush=True,
                    )
                except Exception as exc:
                    print(f"[{time.strftime('%H:%M:%S')}] controller unavailable: {exc}", flush=True)
                last_health = time.time()

            if log_path.is_file():
                for raw in log_path.read_text(errors="replace").splitlines():
                    try:
                        item = json.loads(raw)
                    except (TypeError, ValueError):
                        continue
                    stamp = int(item.get("ts_ms", 0))
                    name = str(item.get("event", ""))
                    marker = (
                        stamp,
                        name,
                        str(item.get("solution_nonce_hex", "")),
                        str(item.get("worker_label", "")),
                    )
                    if stamp < since_ms or marker in shown:
                        continue
                    shown.add(marker)
                    if name == "valid_solution_saved":
                        print("\n*** VALID HTK SOLUTION FOUND ***", flush=True)
                        print(f"value:  {item.get('solution_nonce_hex')}", flush=True)
                        print(f"digest: {item.get('digest_hex')}", flush=True)
                        print(f"saved:  {VALID_SOLUTION_PATH}", flush=True)
                    elif name == "private_mint_included":
                        private = item.get("private_submission") or {}
                        print(f"*** HTK MINT INCLUDED: {private.get('tx_hash')} ***", flush=True)
                        print("Mining resumed automatically; the fleet stays open until manual `down`.", flush=True)
                    elif name == "private_mint_not_included":
                        private = item.get("private_submission") or {}
                        print(f"*** PRIVATE MINT FAILED: {item.get('reason')} ***", flush=True)
                        if private.get("error"):
                            print(f"error: {private.get('error')}", flush=True)
                        print("The valid value is saved locally; mining resumed automatically.", flush=True)
                    elif name == "job_changed":
                        print(f"[{time.strftime('%H:%M:%S')}] HTK job changed", flush=True)
            time.sleep(1)
    except KeyboardInterrupt:
        print("\nStopped watching. The fleet was not stopped.")
        return 0


def repair_now(args: argparse.Namespace) -> int:
    """Immediately enforce the <5/8 replacement policy once."""
    config = require_config(args.config)
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        print("No automated fleet has been recorded.")
        return 0
    if not args.yes_repair:
        answer = input("Destroy every recorded instance currently below 5/8 and replace its slot? Type yes: ").strip().lower()
        if answer != "yes":
            print("Cancelled. No repair action was taken.")
            return 0
    result = repair_fleet_once(config, force_below_threshold=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def down(args: argparse.Namespace) -> int:
    config = require_config(args.config)
    if not RUNTIME_PATH.exists():
        print("No automated fleet has been recorded.")
        return 0
    runtime = json.loads(RUNTIME_PATH.read_text())
    ledger_path = Path(runtime.get("ledger") or LEDGER_PATH)
    active_records = []
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
        active_records = [item for item in ledger.get("instances", []) if not item.get("destroyed")]
    if active_records and not args.yes_destroy:
        answer = input(f"Destroy {len(active_records)} recorded Vast instances and stop the controller? Type yes: ").strip().lower()
        if answer != "yes":
            print("Cancelled. The fleet remains running and charges may continue.")
            return 0
    save_runtime(status="stopping", stopping_ts=time.time())
    repair_stopped = stop_repair_guard_safely(runtime.get("repair_pid"))
    if not repair_stopped:
        save_runtime(status=runtime.get("status", "running"))
        raise RuntimeError("fleet repair guard could not be stopped safely; refusing to race it during teardown")
    if ledger_path.exists():
        ledger = json.loads(ledger_path.read_text())
        active_records = [item for item in ledger.get("instances", []) if not item.get("destroyed")]
    if active_records:
        destroy_recorded_with_repair_lock(config, ledger_path)
    tunnel_stopped = stop_recorded_process(runtime.get("tunnel_pid"), "cloudflared")
    awake_stopped = stop_recorded_process(runtime.get("awake_pid"), "caffeinate")
    controller_stopped = stop_recorded_process(runtime.get("controller_pid"), "trusted_controller.py")
    if not (tunnel_stopped and awake_stopped and controller_stopped):
        raise RuntimeError("one or more recorded local processes could not be stopped safely")
    final_runtime = json.loads(RUNTIME_PATH.read_text()) if RUNTIME_PATH.exists() else runtime
    save_runtime(
        status="stopped",
        stopped_ts=time.time(),
        last_billable_gpu_count=int(final_runtime.get("billable_gpu_count", final_runtime.get("gpu_count", 0))),
        last_billable_total_dph=float(final_runtime.get("billable_total_dph", final_runtime.get("planned_total_dph", 0))),
        billable_gpu_count=0,
        billable_total_dph=0.0,
    )
    print("All recorded Vast rentals are absent or destroyed, and the local controller was stopped.")
    return 0


def add_capacity_args(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--gpus", type=int, required=True, help="requested GPU count; rounded up to a multiple of eight")
    parser.add_argument("--max-instance-dph", type=float, default=5.0, help="hard price cap for each 8-GPU instance")
    parser.add_argument("--max-total-dph", type=float, default=0.0, help="hard fleet hourly cap; default is instances times per-instance cap")
    parser.add_argument("--preferred-reliability", type=float, default=0.99)
    parser.add_argument("--reliability-floor", type=float, default=0.90, help="hard floor; only reliability may relax this far")
    parser.add_argument("--reliability-step", type=float, default=0.01)
    parser.add_argument("--min-duration-hours", type=float, default=12)
    parser.add_argument("--disk-gb", type=float, default=32)
    parser.add_argument("--min-download-mbps", type=float, default=100)
    parser.add_argument("--min-upload-mbps", type=float, default=100)
    parser.add_argument("--search-limit", type=int, default=100)
    parser.add_argument("--assumed-ghs", type=float, default=7.16)
    parser.add_argument(
        "--require-full-fleet",
        action="store_true",
        help="stop instead of offering a smaller fleet when the marketplace cannot fill the request",
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Automated HTK Vast 8x RTX 5090 fleet")
    root.add_argument("--config", type=Path, default=DEFAULT_CONFIG)
    sub = root.add_subparsers(dest="command", required=True)
    setup_p = sub.add_parser("setup", help="one-time local secret and contract setup")
    setup_p.add_argument("--rpc-url")
    setup_p.add_argument("--rpc-backup-url")
    setup_p.add_argument("--yes-pin", action="store_true")
    sub.add_parser(
        "flashbots-auth-check",
        help="prove the configured Flashbots relay signature is accepted without sending a transaction or spending gas",
    )
    preview_p = sub.add_parser("preview", help="read-only exact offer, cost, and time preview")
    add_capacity_args(preview_p)
    up_p = sub.add_parser("up", help="preview, confirm, rent, and start the full fleet")
    add_capacity_args(up_p)
    up_p.add_argument("--yes-rent", action="store_true", help="skip the final interactive rent confirmation")
    up_p.add_argument("--startup-timeout", type=int, default=1200)
    up_p.add_argument(
        "--unhealthy-confirm-sec",
        type=int,
        default=120,
        help="seconds a post-startup instance must remain below 5/8 before replacement",
    )
    up_p.add_argument("--minimum-ready-fraction", type=float, default=0.75)
    status_p = sub.add_parser("status", help="show controller and fleet status")
    status_p.add_argument("--details", action="store_true", help="show workers per rented instance")
    watch_p = sub.add_parser("watch", help="continuously show workers and solution/submission events")
    watch_p.add_argument("--interval", type=float, default=10.0, help="seconds between health summaries")
    repair_p = sub.add_parser("repair-now", help="immediately destroy <5/8 rentals and replace the same slots")
    repair_p.add_argument("--yes-repair", action="store_true")
    down_p = sub.add_parser("down", help="destroy recorded instances and stop local services")
    down_p.add_argument("--yes-destroy", action="store_true")
    return root


def main() -> int:
    args = parser().parse_args()
    if args.command == "setup":
        return setup(args)
    if args.command == "flashbots-auth-check":
        return flashbots_auth_check(args)
    if args.command == "preview":
        return preview_or_up(args, do_launch=False)
    if args.command == "up":
        return preview_or_up(args, do_launch=True)
    if args.command == "status":
        return status(args)
    if args.command == "watch":
        return watch(args)
    if args.command == "repair-now":
        return repair_now(args)
    if args.command == "down":
        return down(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
