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
    is_unavailable_ask_error,
    make_plan_with_reliability_fallback,
    record_unavailable_offer,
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
NONCE_LEASE_PATH = STATE_DIR / "automatic_nonce_leases.json"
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
    capacity = math.ceil(gpus / 4) * 4
    return math.ceil(capacity / 8), capacity


def planning_args(args: argparse.Namespace, requested_gpus: int) -> argparse.Namespace:
    gpu_cap = float(
        getattr(args, "max_gpu_dph", None)
        if getattr(args, "max_gpu_dph", None) is not None
        else float(getattr(args, "max_instance_dph", 5.0)) / 8.0
    )
    max_total = args.max_total_dph if args.max_total_dph > 0 else requested_gpus * gpu_cap
    return argparse.Namespace(
        limit=args.search_limit,
        instances=math.ceil(requested_gpus / 4),
        requested_gpus=requested_gpus,
        allowed_gpu_counts=(4, 8),
        min_reliability=args.preferred_reliability,
        min_cuda=13.0,
        min_duration_hours=args.min_duration_hours,
        disk_gb=args.disk_gb,
        min_download_mbps=args.min_download_mbps,
        min_upload_mbps=args.min_upload_mbps,
        max_gpu_dph=gpu_cap,
        max_total_dph=max_total,
        allow_partial=not bool(getattr(args, "require_full_fleet", False)),
        excluded_machine_ids=list(getattr(args, "excluded_machine_ids", [])),
    )


def prepare_plan(config: dict[str, str], args: argparse.Namespace) -> tuple[dict[str, Any], Any, float, float]:
    _minimum_instances, requested_capacity = normalized_capacity(args.gpus)
    api = VastApi(config["VAST_API_KEY"])
    p_args = planning_args(args, requested_capacity)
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
    sizes = {count: sum(int(item["num_gpus"]) == count for item in plan["offers"]) for count in (4, 8)}
    print(f"  Instances (4x / 8x):        {plan['instance_count']} ({sizes[4]} / {sizes[8]})")
    print(f"  Exact selected instance rent: ${hourly:.2f}/hour")
    print(f"  Expected attempts now:      {attempts:,.0f}")
    print(f"  Assumed speed per GPU:      {assumed_ghs:.2f} GH/s")
    print(f"  Estimated average time:     {human_duration(expected_seconds)}")
    print(f"  Estimated compute/HTK:      ${expected_cost:.2f}")
    print(f"  Reliability selected:       {min(reliabilities):.2%} to {max(reliabilities):.2%}")
    print(f"  Reliability floor reached:  {plan['reliability_policy']['selected_floor']:.2%}")
    print(f"  Current job block:          {job.block_number}")
    print("  Selection:                  cheapest exact 4x/8x mix, one offer per physical machine")
    print("  Excludes:                   variable bandwidth charges and Ethereum gas")
    if plan.get("partial_marketplace_fill"):
        print(
            f"\n  MARKETPLACE SHORTFALL: only {actual_gpus} of "
            f"{plan['requested_gpu_count']} requested GPUs are currently compliant."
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


def active_workers_by_slot(
    active_labels: set[str],
    slots: list[int] | dict[int, int],
) -> dict[int, int]:
    """Count fresh controller heartbeats for each mixed-size stable slot."""
    expected = slots if isinstance(slots, dict) else {slot: 8 for slot in slots}
    return {
        slot: sum(f"vast-{slot}-gpu-{gpu}" in active_labels for gpu in range(gpu_count))
        for slot, gpu_count in expected.items()
    }


def current_slot_hashrates(
    path: Path,
    active_labels: set[str],
    *,
    now_ms: int | None = None,
    max_age_sec: float = 120.0,
) -> dict[int, dict[str, float | int]]:
    """Sum fresh controller-measured checkpoint rates by stable rig slot."""
    if not path.is_file():
        return {}
    try:
        state = json.loads(path.read_text())
    except (OSError, TypeError, ValueError):
        return {}
    current_ms = int(now_ms if now_ms is not None else time.time() * 1000)
    maximum_age_ms = int(float(max_age_sec) * 1000)
    result: dict[int, dict[str, float | int]] = {}
    for label, record in dict(state.get("worker_rates") or {}).items():
        label = str(label)
        if label not in active_labels:
            continue
        match = re.fullmatch(r"vast-(\d+)-gpu-(\d+)", label)
        if not match:
            continue
        age_ms = current_ms - int(record.get("updated_ts_ms", 0))
        if age_ms < 0 or age_ms > maximum_age_ms:
            continue
        ghs = float(record.get("ghs", 0))
        if not math.isfinite(ghs) or ghs < 0:
            continue
        slot = int(match.group(1))
        summary = result.setdefault(slot, {"ghs": 0.0, "sampled_workers": 0})
        summary["ghs"] = float(summary["ghs"]) + ghs
        summary["sampled_workers"] = int(summary["sampled_workers"]) + 1
    return result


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
    expected_workers: int | None = None,
) -> str:
    """Return an operator-facing state without condemning a fresh bootstrap."""
    expected = int(expected_workers if expected_workers is not None else _record_gpu_count(record))
    if present and int(workers) >= expected:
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


def _record_gpu_count(record: dict[str, Any]) -> int:
    """Read a slot's capacity, defaulting legacy ledgers to eight cards."""
    count = int(record.get("num_gpus", 8))
    if count not in {4, 8}:
        raise RuntimeError(f"recorded instance has unsupported GPU count {count}")
    return count


def _desired_slot_gpu_counts(
    runtime: dict[str, Any],
    ledger: dict[str, Any] | None = None,
) -> dict[int, int]:
    """Return the persistent required capacity of every logical slot."""
    desired = _desired_slots(runtime)
    configured = dict(runtime.get("desired_slot_gpus") or {})
    current = _current_records(ledger or {"instances": []})
    result: dict[int, int] = {}
    for slot in desired:
        raw = configured.get(str(slot), configured.get(slot))
        count = int(raw if raw is not None else _record_gpu_count(current[slot]) if slot in current else 8)
        if count not in {4, 8}:
            raise RuntimeError(f"desired slot {slot:02d} has unsupported GPU count {count}")
        result[slot] = count
    return result


def _desired_slots(runtime: dict[str, Any]) -> list[int]:
    """Return the stable logical slots the repair guard must maintain.

    Older runtime files only record a contiguous instance count.  An explicit
    desired_slots list permits a fleet to be scaled down without renumbering
    surviving workers, so their durable nonce leases keep the same labels.
    """
    configured = runtime.get("desired_slots")
    if configured is None:
        return list(range(int(runtime.get("instance_count", 0))))
    slots = sorted({int(slot) for slot in configured})
    if any(slot < 0 for slot in slots):
        raise RuntimeError("recorded desired_slots must contain non-negative integers")
    expected = int(runtime.get("instance_count", len(slots)))
    if len(slots) != expected:
        raise RuntimeError(
            f"recorded desired_slots has {len(slots)} entries but instance_count is {expected}"
        )
    return slots


def _target_gpu_count(runtime: dict[str, Any], ledger: dict[str, Any] | None = None) -> int:
    """Return the capacity goal, migrating older slot-shaped runtime files."""
    raw = runtime.get("target_gpu_count")
    if raw is None:
        raw = runtime.get("requested_gpus")
    if raw is None:
        raw = sum(_desired_slot_gpu_counts(runtime, ledger).values())
    target = int(raw)
    if target <= 0 or target % 4:
        raise RuntimeError("recorded target GPU count must be a positive multiple of four")
    return target


def _reconcile_desired_layout(runtime: dict[str, Any], ledger: dict[str, Any]) -> dict[int, int]:
    """Describe current rentals plus flexible pending capacity as stable slots.

    Active slots retain their labels. Pending capacity is normalized to the
    fewest slots (8 GPUs first, then 4), so two absent 4x placeholders become
    one 8-GPU opportunity without touching healthy rentals.
    """
    current = _current_records(ledger)
    target = _target_gpu_count(runtime, ledger)
    current_capacity = sum(_record_gpu_count(record) for record in current.values())
    if current_capacity > target:
        raise RuntimeError(
            f"recorded active capacity {current_capacity} exceeds target {target}; "
            "disable a slot explicitly before continuing"
        )

    layout = {slot: _record_gpu_count(record) for slot, record in current.items()}
    previous = _desired_slot_gpu_counts(runtime, ledger)
    reusable = [slot for slot in _desired_slots(runtime) if slot not in current]
    remaining = target - current_capacity
    pending_sizes = [8] * (remaining // 8) + ([4] if remaining % 8 else [])
    occupied = set(layout)

    for size in pending_sizes:
        exact = next((slot for slot in reusable if previous.get(slot) == size), None)
        if exact is not None:
            slot = exact
            reusable.remove(slot)
        elif reusable:
            slot = reusable.pop(0)
        else:
            slot = _next_available_slots(sorted(occupied), 1)[0]
        occupied.add(slot)
        layout[slot] = size

    runtime["target_gpu_count"] = target
    runtime["requested_gpus"] = target
    runtime["gpu_count"] = target
    runtime["desired_slots"] = sorted(layout)
    runtime["desired_slot_gpus"] = {str(slot): layout[slot] for slot in sorted(layout)}
    runtime["instance_count"] = len(layout)
    return layout


def _next_available_slots(desired: list[int], count: int) -> list[int]:
    """Choose stable labels by filling holes before extending the fleet."""
    if int(count) <= 0:
        raise ValueError("slot count must be positive")
    occupied = {int(slot) for slot in desired}
    selected: list[int] = []
    candidate = 0
    while len(selected) < int(count):
        if candidate not in occupied:
            selected.append(candidate)
            occupied.add(candidate)
        candidate += 1
    return selected


def _validated_reliability(preferred: float, floor: float) -> tuple[float, float]:
    preferred = float(preferred)
    floor = float(floor)
    if not (0 < floor <= preferred <= 1):
        raise RuntimeError(
            "reliability values must satisfy 0 < floor <= preferred <= 1 "
            "(for example, preferred 0.99 and floor 0.90)"
        )
    return preferred, floor


def _policy_max_gpu_dph(policy: dict[str, Any]) -> float:
    """Migrate an old 8-card instance cap to a per-card cap when needed."""
    if policy.get("max_gpu_dph") is not None:
        return float(policy["max_gpu_dph"])
    return float(policy.get("max_instance_dph", 5.0)) / 8.0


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
    for key in (
        "unhealthy_since_ts",
        "hashrate_unhealthy_since_ts",
        "last_reboot_ts",
        "reboot_attempts",
        "reboot_reason",
    ):
        record.pop(key, None)


def _excluded_replacement_machines(ledger: dict[str, Any], policy: dict[str, Any]) -> list[int]:
    reset_ts = float(policy.get("blacklist_reset_ts", 0))

    def after_reset(raw: Any) -> bool:
        if not reset_ts:
            return True
        try:
            return datetime.fromisoformat(str(raw)).timestamp() >= reset_ts
        except (TypeError, ValueError):
            # A reset explicitly forgives legacy history that predates
            # timestamped exclusion records.
            return False

    excluded = {
        int(value)
        for value in policy.get("excluded_machine_ids", [])
        if int(value) > 0
    }
    excluded.update(
        int(record.get("machine_id", 0))
        for record in ledger.get("instances", [])
        if int(record.get("machine_id", 0)) > 0
        and (not record.get("destroyed") or after_reset(record.get("destroyed_utc")))
    )
    excluded.update(
        int(record.get("machine_id", 0))
        for record in ledger.get("unavailable_offers", [])
        if int(record.get("machine_id", 0)) > 0 and after_reset(record.get("detected_utc"))
    )
    return sorted(excluded)


def rent_missing_slots(
    config: dict[str, str],
    runtime: dict[str, Any],
    ledger: dict[str, Any],
    api: VastApi,
    *,
    max_rounds: int | None = None,
) -> list[dict[str, Any]]:
    """Fill target-capacity shortfall without disturbing successful rentals.

    Vast's marketplace search can briefly return consumed ask IDs. Each such
    ask is recorded and its physical machine is excluded before an immediate
    re-search. Every round plans the cheapest exact 4x/8x mix for the whole
    remaining capacity, so absent slot shapes never constrain the replacement.
    """
    policy = dict(runtime.get("repair_policy") or {})
    replacements: list[dict[str, Any]] = []
    target = _target_gpu_count(runtime, ledger)
    rounds = int(max_rounds if max_rounds is not None else max(4, target // 4 + 2))

    for _round in range(rounds):
        current = _current_records(ledger)
        current_capacity = sum(_record_gpu_count(record) for record in current.values())
        shortfall = target - current_capacity
        if shortfall <= 0:
            break

        layout = _reconcile_desired_layout(runtime, ledger)
        pending_slots = [slot for slot in sorted(layout) if slot not in current]
        current_dph = sum(float(record.get("dph_total", 0)) for record in current.values())
        hard_total_cap = float(policy.get("max_total_dph", runtime.get("max_total_dph", 0)))
        remaining_budget = max(0.0, hard_total_cap - current_dph)
        search_args = argparse.Namespace(
            limit=int(policy.get("search_limit", 100)),
            instances=math.ceil(shortfall / 4),
            requested_gpus=shortfall,
            allowed_gpu_counts=(4, 8),
            min_reliability=float(policy.get("preferred_reliability", 0.99)),
            min_cuda=13.0,
            min_duration_hours=float(policy.get("min_duration_hours", 12)),
            disk_gb=float(policy.get("disk_gb", 32)),
            min_download_mbps=float(policy.get("min_download_mbps", 100)),
            min_upload_mbps=float(policy.get("min_upload_mbps", 100)),
            max_gpu_dph=_policy_max_gpu_dph(policy),
            # Search first, then admit offers one at a time under the original
            # total fleet cap. This permits a safe partial repair.
            max_total_dph=min(remaining_budget, shortfall * _policy_max_gpu_dph(policy)),
            allow_partial=True,
            excluded_machine_ids=_excluded_replacement_machines(ledger, policy),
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
                pending_slots=pending_slots,
                shortfall_gpu_count=shortfall,
                current_dph=current_dph,
                remaining_budget=remaining_budget,
                error=repr(exc),
            )
            break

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
        offers = list(replacement_plan.get("offers", []))
        if not offers:
            append_repair_event(
                "replacement_budget_exhausted",
                pending_slots=pending_slots,
                shortfall_gpu_count=shortfall,
                current_dph=current_dph,
                remaining_budget=remaining_budget,
            )
            break

        stale_ask = False
        successful_this_round = 0
        spend_this_round = 0.0
        for offer in offers:
            offer_gpus = int(offer.get("num_gpus", 8))
            offer_dph = float(offer.get("dph_total", 0))
            if spend_this_round + offer_dph > remaining_budget + 1e-9:
                continue
            current = _current_records(ledger)
            layout = _reconcile_desired_layout(runtime, ledger)
            pending_slots = [slot for slot in sorted(layout) if slot not in current]
            exact = next((slot for slot in pending_slots if layout[slot] == offer_gpus), None)
            slot = exact if exact is not None else pending_slots[0]
            try:
                record = create_rental(
                    api,
                    rental_args,
                    offer,
                    slot=slot,
                    instance_count=len(layout),
                )
            except Exception as exc:
                if is_unavailable_ask_error(exc):
                    unavailable = record_unavailable_offer(
                        ledger,
                        offer,
                        slot=slot,
                        error=exc,
                        phase="capacity_reconciliation",
                    )
                    write_json(LEDGER_PATH, ledger)
                    append_repair_event("replacement_offer_unavailable", **unavailable)
                    stale_ask = True
                    break
                append_repair_event("replacement_rent_failed", slot=slot, error=repr(exc))
                break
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
            successful_this_round += 1
            spend_this_round += offer_dph
            _reconcile_desired_layout(runtime, ledger)
            write_json(LEDGER_PATH, ledger)
            append_repair_event("replacement_rented", **record)
            time.sleep(0.75)

        if stale_ask:
            continue
        if not successful_this_round:
            break

    _reconcile_desired_layout(runtime, ledger)
    return replacements


def repair_fleet_once(
    config: dict[str, str],
    *,
    force_below_threshold: bool = False,
    api: VastApi | None = None,
    health: dict[str, Any] | None = None,
    now: float | None = None,
) -> dict[str, Any]:
    """Recover unhealthy mixed-size rigs, then replace after two reboots."""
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
        _reconcile_desired_layout(runtime, ledger)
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
        startup_grace = float(policy.get("startup_grace_sec", 1200))
        confirm_sec = float(policy.get("unhealthy_confirm_sec", 120))
        hashrate_confirm_sec = float(policy.get("hashrate_confirm_sec", 300))
        reboot_grace_sec = float(policy.get("reboot_grace_sec", 300))
        configured_reboots = int(policy.get("max_reboot_attempts", 2))
        max_reboots = 2
        expected_card_ghs = float(policy.get("expected_card_ghs", 6.0))
        min_hashrate_ratio = float(policy.get("min_hashrate_ratio", 0.75))
        if configured_reboots <= 0:
            raise RuntimeError("recorded repair policy is invalid: max_reboot_attempts must be positive")
        policy["max_reboot_attempts"] = max_reboots
        if expected_card_ghs <= 0 or not 0 < min_hashrate_ratio < 1:
            raise RuntimeError("recorded repair hashrate policy is invalid")
        labels = {str(item) for item in health.get("active_worker_labels", [])}
        account_instances = api.all_instances()
        account_ids = {int(item["id"]) for item in account_instances}
        current = _current_records(ledger)
        desired_slots = _desired_slots(runtime)
        desired_slot_set = set(desired_slots)
        expected_by_slot = {slot: _record_gpu_count(record) for slot, record in current.items()}
        counts = active_workers_by_slot(labels, expected_by_slot)
        slot_hashrates = current_slot_hashrates(
            NONCE_LEASE_PATH,
            labels,
            now_ms=int(current_time * 1000),
            max_age_sec=float(health.get("worker_active_sec", 120.0)),
        )
        destroyed_records: list[dict[str, Any]] = []
        rebooted_records: list[dict[str, Any]] = []

        for slot, record in sorted(current.items()):
            if slot not in desired_slot_set:
                continue
            instance_id = int(record["instance_id"])
            workers = int(counts.get(slot, 0))
            expected_workers = expected_by_slot[slot]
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

            # Do not let pre-reboot heartbeats that are still inside the
            # controller freshness window falsely declare recovery.
            last_reboot = float(record.get("last_reboot_ts") or 0)
            if not force_below_threshold and last_reboot and current_time - last_reboot < reboot_grace_sec:
                continue

            rate = slot_hashrates.get(slot) or {}
            sampled_workers = int(rate.get("sampled_workers", 0))
            per_card_ghs = (
                float(rate.get("ghs", 0)) / expected_workers
                if sampled_workers == expected_workers
                else None
            )
            low_hashrate = (
                per_card_ghs is not None
                and per_card_ghs < expected_card_ghs * min_hashrate_ratio
            )
            workers_missing = workers < expected_workers
            if not workers_missing and not low_hashrate:
                recovered = any(
                    record.get(key) is not None
                    for key in (
                        "unhealthy_since_ts",
                        "hashrate_unhealthy_since_ts",
                        "last_reboot_ts",
                        "reboot_attempts",
                    )
                )
                for key in (
                    "unhealthy_since_ts",
                    "hashrate_unhealthy_since_ts",
                    "last_reboot_ts",
                    "reboot_attempts",
                    "reboot_reason",
                ):
                    record.pop(key, None)
                if recovered:
                    append_repair_event(
                        "repair_target_recovered",
                        slot=slot,
                        instance_id=instance_id,
                        workers=workers,
                        expected_workers=expected_workers,
                        per_card_ghs=per_card_ghs,
                    )
                continue

            age = max(0.0, current_time - _created_timestamp(record))
            if not force_below_threshold and age < startup_grace:
                continue

            reason = (
                f"workers_{workers}_of_{expected_workers}"
                if workers_missing
                else f"hashrate_{per_card_ghs:.3f}_ghs_per_card"
            )
            timestamp_key = "unhealthy_since_ts" if workers_missing else "hashrate_unhealthy_since_ts"
            opposite_key = "hashrate_unhealthy_since_ts" if workers_missing else "unhealthy_since_ts"
            record.pop(opposite_key, None)
            unhealthy_since = float(record.get(timestamp_key) or 0)
            required_confirm = confirm_sec if workers_missing else hashrate_confirm_sec
            if not unhealthy_since:
                record[timestamp_key] = current_time
                append_repair_event(
                    "repair_target_unhealthy",
                    slot=slot,
                    instance_id=instance_id,
                    workers=workers,
                    expected_workers=expected_workers,
                    per_card_ghs=per_card_ghs,
                    reason=reason,
                    confirmation_sec=0 if force_below_threshold else required_confirm,
                )
                if not force_below_threshold:
                    continue
            elif not force_below_threshold and current_time - unhealthy_since < required_confirm:
                continue

            attempts = int(record.get("reboot_attempts", 0))
            if attempts < max_reboots:
                attempt = attempts + 1
                try:
                    response = api.reboot(instance_id)
                except Exception as exc:
                    response = {"success": False, "error": repr(exc)}
                record["reboot_attempts"] = attempt
                record["last_reboot_ts"] = current_time
                record["reboot_reason"] = reason
                record.pop("unhealthy_since_ts", None)
                record.pop("hashrate_unhealthy_since_ts", None)
                rebooted_records.append({
                    "slot": slot,
                    "instance_id": instance_id,
                    "attempt": attempt,
                    "response": response,
                })
                append_repair_event(
                    "repair_reboot_attempted",
                    slot=slot,
                    instance_id=instance_id,
                    attempt=attempt,
                    max_attempts=max_reboots,
                    reason=reason,
                    response=response,
                )
                time.sleep(0.75)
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
            _mark_destroyed(record, response, f"unhealthy_after_{max_reboots}_reboots:{reason}", workers)
            destroyed_records.append(dict(record))
            append_repair_event(
                "repair_destroyed",
                slot=slot,
                instance_id=instance_id,
                workers=workers,
                expected_workers=expected_workers,
                per_card_ghs=per_card_ghs,
                reboot_attempts=max_reboots,
            )
            time.sleep(0.75)

        write_json(LEDGER_PATH, ledger)
        current = _current_records(ledger)
        _reconcile_desired_layout(runtime, ledger)
        target_gpu_count = _target_gpu_count(runtime, ledger)
        current_capacity = sum(_record_gpu_count(record) for record in current.values())
        shortfall_before_scan = max(0, target_gpu_count - current_capacity)
        scan_interval = float(policy.get("marketplace_scan_interval_sec", 60))
        last_scan = float(runtime.get("last_marketplace_scan_ts", 0))
        scan_due = force_below_threshold or current_time - last_scan >= scan_interval
        replacements: list[dict[str, Any]] = []
        if shortfall_before_scan and scan_due:
            runtime["last_marketplace_scan_ts"] = current_time
            replacements = rent_missing_slots(config, runtime, ledger, api)

        current = _current_records(ledger)
        billable_dph = sum(float(record.get("dph_total", 0)) for record in current.values())
        current_capacity = sum(_record_gpu_count(record) for record in current.values())
        _reconcile_desired_layout(runtime, ledger)
        desired_slots = _desired_slots(runtime)
        desired_slot_set = set(desired_slots)
        desired_full = current_capacity >= target_gpu_count
        prior_status = str(runtime.get("status", ""))
        if not desired_full or destroyed_records or replacements or rebooted_records:
            next_status = "repairing"
        elif prior_status in {"starting_local_services", "starting"}:
            next_status = prior_status
        else:
            next_status = "running"
        runtime.update({
            "status": next_status,
            "billable_gpu_count": current_capacity,
            "billable_total_dph": billable_dph,
            "last_repair_ts": current_time,
            "last_repair_destroyed": len(destroyed_records),
            "last_repair_replaced": len(replacements),
            "last_repair_rebooted": len(rebooted_records),
            "repair_policy": policy,
        })
        write_json(RUNTIME_PATH, runtime)
        return {
            "ok": True,
            "reason": "repair_complete",
            "destroyed": len(destroyed_records),
            "replaced": len(replacements),
            "rebooted": len(rebooted_records),
            "missing_slots": [slot for slot in desired_slots if slot not in current],
            "target_gpu_count": target_gpu_count,
            "billable_gpu_count": current_capacity,
            "shortfall_gpu_count": max(0, target_gpu_count - current_capacity),
            "marketplace_scan_due": scan_due,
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
    desired_slots = list(range(int(plan["instance_count"])))
    desired_slot_gpus = {
        str(slot): int(offer.get("num_gpus", 8))
        for slot, offer in enumerate(plan.get("offers", []))
    }
    repair_policy = {
        "startup_grace_sec": float(args.startup_timeout),
        "unhealthy_confirm_sec": float(args.unhealthy_confirm_sec),
        "hashrate_confirm_sec": float(args.hashrate_confirm_sec),
        "reboot_grace_sec": float(args.reboot_grace_sec),
        "max_reboot_attempts": 2,
        "expected_card_ghs": float(args.assumed_ghs),
        "min_hashrate_ratio": float(args.min_hashrate_ratio),
        "marketplace_scan_interval_sec": float(args.marketplace_scan_interval_sec),
        "max_gpu_dph": float(args.max_gpu_dph),
        "max_total_dph": float(plan["max_total_dph"]),
        "preferred_reliability": float(args.preferred_reliability),
        "reliability_floor": float(args.reliability_floor),
        "reliability_step": float(args.reliability_step),
        "min_duration_hours": float(args.min_duration_hours),
        "disk_gb": float(args.disk_gb),
        "min_download_mbps": float(args.min_download_mbps),
        "min_upload_mbps": float(args.min_upload_mbps),
        "search_limit": int(args.search_limit),
        "excluded_machine_ids": list(getattr(args, "excluded_machine_ids", [])),
    }
    save_runtime(
        status="starting_local_services",
        controller_pid=controller.pid,
        awake_pid=awake.pid if awake else None,
        tunnel_pid=None,
        plan=str(PLAN_PATH),
        ledger=str(LEDGER_PATH),
        requested_gpus=int(plan["requested_gpu_count"]),
        target_gpu_count=int(plan["requested_gpu_count"]),
        gpu_count=int(plan["requested_gpu_count"]),
        instance_count=plan["instance_count"],
        desired_slots=desired_slots,
        desired_slot_gpus=desired_slot_gpus,
        planned_total_dph=plan["planned_total_dph"],
        billable_gpu_count=0,
        billable_total_dph=0.0,
        created_ts=time.time(),
        controller_log=str(CONTROLLER_EVENT_LOG),
        worker_bundle_sha256=bundle_sha256,
        max_total_dph=float(plan["max_total_dph"]),
        repair_policy=repair_policy,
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
            requested_gpus=int(plan["requested_gpu_count"]),
            target_gpu_count=int(plan["requested_gpu_count"]),
            gpu_count=int(plan["requested_gpu_count"]),
            instance_count=plan["instance_count"],
            desired_slots=desired_slots,
            desired_slot_gpus=desired_slot_gpus,
            planned_total_dph=plan["planned_total_dph"],
            billable_gpu_count=0,
            billable_total_dph=0.0,
            created_ts=time.time(),
            worker_bundle_sha256=bundle_sha256,
            max_total_dph=float(plan["max_total_dph"]),
            repair_policy=repair_policy,
        )
        api = VastApi(config["VAST_API_KEY"])
        template_hash = ensure_template(api, args.config, config)
        save_runtime(template_hash_id=template_hash)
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
        ledger = json.loads(LEDGER_PATH.read_text())
        current = _current_records(ledger)
        runtime = json.loads(RUNTIME_PATH.read_text())
        _reconcile_desired_layout(runtime, ledger)
        target_gpu_count = _target_gpu_count(runtime, ledger)
        current_capacity = sum(_record_gpu_count(record) for record in current.values())
        runtime["billable_gpu_count"] = current_capacity
        runtime["billable_total_dph"] = sum(float(record.get("dph_total", 0)) for record in current.values())
        write_json(RUNTIME_PATH, runtime)
        if current_capacity < target_gpu_count:
            print(
                f"Retaining {current_capacity}/{target_gpu_count} successfully rented GPUs; "
                "searching for the cheapest compliant mix for the remaining capacity.",
                flush=True,
            )
            rent_missing_slots(config, runtime, ledger, api)
            current = _current_records(ledger)
            _reconcile_desired_layout(runtime, ledger)
            write_json(RUNTIME_PATH, runtime)
            current_capacity = sum(_record_gpu_count(record) for record in current.values())
            if current_capacity < target_gpu_count:
                print(
                    f"{target_gpu_count - current_capacity} GPUs remain unavailable; the repair guard "
                    "will keep rescanning while successful rentals continue starting.",
                    flush=True,
                )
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
    final_ledger = json.loads(LEDGER_PATH.read_text()) if LEDGER_PATH.is_file() else {"instances": []}
    final_current = _current_records(final_ledger)
    save_runtime(
        status="partial",
        active_workers=max(last_count, 0),
        billable_gpu_count=sum(_record_gpu_count(record) for record in final_current.values()),
        billable_total_dph=sum(float(record.get("dph_total", 0)) for record in final_current.values()),
    )
    print(
        f"Startup timeout reached with {max(last_count, 0)}/{expected_workers} GPU workers visible. "
        "The responsive GPUs continue mining. The repair guard reboots an unhealthy instance up to two "
        "times, then rents a same-size replacement if recovery fails. Use "
        "`python3 htk_fleet.py status --details` to inspect it or `down` to stop charges."
    )
    ready_fraction = max(last_count, 0) / max(expected_workers, 1)
    if ready_fraction >= args.minimum_ready_fraction:
        print(f"Partial fleet accepted because {ready_fraction:.1%} is at or above the configured readiness floor.")
        return 0
    return 2


def preview_or_up(args: argparse.Namespace, do_launch: bool) -> int:
    if args.max_gpu_dph <= 0:
        raise SystemExit("--max-gpu-dph must be greater than zero")
    if args.assumed_ghs <= 0:
        raise SystemExit("--assumed-ghs must be greater than zero")
    if do_launch and not 0 < args.minimum_ready_fraction <= 1:
        raise SystemExit("--minimum-ready-fraction must be greater than 0 and at most 1")
    if do_launch and args.startup_timeout < 60:
        raise SystemExit("--startup-timeout must be at least 60 seconds")
    if do_launch and args.marketplace_scan_interval_sec < 30:
        raise SystemExit("--marketplace-scan-interval-sec must be at least 30 seconds")
    if do_launch and not 0 < args.min_hashrate_ratio < 1:
        raise SystemExit("--min-hashrate-ratio must be greater than 0 and below 1")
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
    shortfall_gpus = max(0, int(runtime.get("target_gpu_count", runtime.get("requested_gpus", 0))) - billable_gpus)
    if shortfall_gpus:
        if runtime.get("status") == "running":
            suffix = "automatic marketplace scan enabled"
        else:
            suffix = "automatic scan starts when the fleet is running"
        print(f"Capacity still pending: {shortfall_gpus} GPUs ({suffix})")
    print(f"Current hourly cost:    ${billable_dph:.2f}")
    repair_policy = dict(runtime.get("repair_policy") or {})
    print(
        "Rental price caps:     "
        f"${_policy_max_gpu_dph(repair_policy):.3f}/h per GPU, "
        f"${float(repair_policy.get('max_total_dph', runtime.get('max_total_dph', 0))):.2f}/h fleet"
    )
    print(
        "Reliability search:    "
        f"{float(repair_policy.get('preferred_reliability', 0.99)):.2%} preferred, "
        f"{float(repair_policy.get('reliability_floor', 0.90)):.2%} floor"
    )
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
        slot_hashrates = current_slot_hashrates(
            NONCE_LEASE_PATH,
            active_labels,
            max_age_sec=float(health.get("worker_active_sec", 120.0)),
        )
        measured_total = sum(float(item["ghs"]) for item in slot_hashrates.values())
        print("\nPer-instance worker status")
        if slot_hashrates:
            print(f"  measured fleet hashrate: {measured_total:.2f} GH/s")
        current_by_slot = _current_records({"instances": ledger_instances})
        for item in sorted(current_by_slot.values(), key=lambda value: int(value.get("slot", 0))):
            slot = int(item.get("slot", 0))
            instance_id = int(item.get("instance_id", 0))
            expected_workers = _record_gpu_count(item)
            workers = sum(
                f"vast-{slot}-gpu-{gpu}" in active_labels
                for gpu in range(expected_workers)
            )
            rental = "present" if instance_id in account_ids else "absent"
            startup_grace = float((runtime.get("repair_policy") or {}).get("startup_grace_sec", 1200))
            state = instance_worker_state(
                item,
                present=rental == "present",
                workers=workers,
                now=time.time(),
                startup_grace=startup_grace,
                expected_workers=expected_workers,
            )
            rate = slot_hashrates.get(slot)
            if rate:
                rate_text = f"hashrate {float(rate['ghs']):.2f} GH/s"
                sampled = int(rate["sampled_workers"])
                if sampled < workers:
                    rate_text += f" ({sampled}/{workers} sampled)"
                elif sampled == expected_workers:
                    per_card = float(rate["ghs"]) / expected_workers
                    rate_text += f" ({per_card:.2f} GH/s/card)"
                    policy = dict(runtime.get("repair_policy") or {})
                    threshold = float(policy.get("expected_card_ghs", 6.0)) * float(
                        policy.get("min_hashrate_ratio", 0.75)
                    )
                    if per_card < threshold:
                        state = "LOW HASHRATE"
            else:
                rate_text = "hashrate warming up"
            attempts = int(item.get("reboot_attempts", 0))
            if attempts and state != "OK":
                state = f"RECOVERING {attempts}/2"
            print(
                f"  slot {slot:02d} | ID {instance_id} | Vast {rental:7s} | "
                f"workers {workers}/{expected_workers} | {rate_text} | "
                f"${float(item.get('dph_total', 0)):.4f}/h | {state}"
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
    """Immediately run one reboot-first repair evaluation."""
    config = require_config(args.config)
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        print("No automated fleet has been recorded.")
        return 0
    if not args.yes_repair:
        answer = input(
            "Run the repair check now (reboot unhealthy rigs before replacement)? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. No repair action was taken.")
            return 0
    result = repair_fleet_once(config, force_below_threshold=True)
    print(json.dumps(result, indent=2, sort_keys=True))
    return 0


def disable_slot(args: argparse.Namespace) -> int:
    """Stop maintaining one logical slot without renumbering the survivors."""
    config = require_config(args.config)
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")

    runtime = json.loads(RUNTIME_PATH.read_text())
    slot = int(args.slot)
    desired = _desired_slots(runtime)
    if slot not in desired:
        print(f"Slot {slot:02d} is already disabled; no rental was changed.")
        return 0
    if len(desired) <= 1:
        raise RuntimeError("refusing to disable the fleet's final desired slot; use `down` instead")

    ledger = json.loads(LEDGER_PATH.read_text())
    target = _current_records(ledger).get(slot)
    instance_text = f" Vast instance {int(target['instance_id'])}" if target else ""
    if not args.yes_disable:
        answer = input(
            f"Disable logical slot {slot:02d} and destroy{instance_text or ' its rental if present'}? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. The repair policy and rentals were not changed.")
            return 0

    # Serialize with the guard instead of stopping it. If a marketplace search
    # is already in flight, wait for that cycle to finish and then atomically
    # update the desired set before the next cycle can begin.
    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        waiting_reported = False
        while True:
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                if not waiting_reported:
                    print("Waiting for the current repair/search cycle to finish...", flush=True)
                    waiting_reported = True
                time.sleep(0.5)

        runtime = json.loads(RUNTIME_PATH.read_text())
        ledger = json.loads(LEDGER_PATH.read_text())
        desired = _desired_slots(runtime)
        if slot not in desired:
            print(f"Slot {slot:02d} was disabled by another process.")
        else:
            current = _current_records(ledger)
            target = current.get(slot)
            if target is not None:
                instance_id = int(target["instance_id"])
                try:
                    response = VastApi(config["VAST_API_KEY"]).destroy(instance_id)
                except VastApiError as exc:
                    if exc.status == 404 and "no_such_instance" in exc.body:
                        response = {"success": True, "already_absent": True, "error": "no_such_instance"}
                    else:
                        raise
                if not response.get("success"):
                    raise RuntimeError(f"Vast refused to destroy instance {instance_id}: {response}")
                _mark_destroyed(target, response, "logical_slot_disabled", workers=0)

            desired = [item for item in desired if item != slot]
            remaining = _current_records(ledger)
            desired_gpu_counts = _desired_slot_gpu_counts(runtime, ledger)
            desired_gpu_counts.pop(slot, None)
            desired_gpu_total = sum(desired_gpu_counts.values())
            runtime.update({
                "desired_slots": desired,
                "desired_slot_gpus": {
                    str(item): count for item, count in desired_gpu_counts.items()
                },
                "instance_count": len(desired),
                "requested_gpus": desired_gpu_total,
                "target_gpu_count": desired_gpu_total,
                "gpu_count": desired_gpu_total,
                "billable_gpu_count": sum(_record_gpu_count(record) for record in remaining.values()),
                "billable_total_dph": sum(
                    float(record.get("dph_total", 0)) for record in remaining.values()
                ),
                "status": "running" if set(remaining) == set(desired) else "repairing",
            })
            write_json(LEDGER_PATH, ledger)
            write_json(RUNTIME_PATH, runtime)

    repair_pid = int(runtime.get("repair_pid") or 0)
    if "fleet_repair_guard.py" not in pid_command(repair_pid):
        guard = start_repair_guard(args.config)
        save_runtime(repair_pid=guard.pid)

    print(
        f"Disabled slot {slot:02d}. Repair remains enabled for: "
        + ", ".join(f"{item:02d}" for item in desired)
    )
    return 0


def add_slots(args: argparse.Namespace) -> int:
    """Add desired logical slots while the controller and miners stay live."""
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")
    count = int(args.count)
    if count <= 0 or count > 16:
        raise RuntimeError("--count must be between 1 and 16")

    runtime = json.loads(RUNTIME_PATH.read_text())
    desired = _desired_slots(runtime)
    additions = _next_available_slots(desired, count)
    gpus_per_rig = int(getattr(args, "gpus_per_rig", 8))
    policy = dict(runtime.get("repair_policy") or {})
    old_total_cap = float(policy.get("max_total_dph", runtime.get("max_total_dph", 0)))
    new_total_cap = float(args.max_total_dph) if args.max_total_dph is not None else old_total_cap
    billable_dph = float(runtime.get("billable_total_dph", runtime.get("planned_total_dph", 0)))
    if new_total_cap <= 0 or new_total_cap + 1e-9 < billable_dph:
        raise RuntimeError(
            f"fleet total cap ${new_total_cap:.2f}/h is below the current ${billable_dph:.2f}/h billable cost"
        )

    if not args.yes_add:
        labels = ", ".join(f"{slot:02d}" for slot in additions)
        answer = input(
            f"Add desired slot(s) {labels} under the ${new_total_cap:.2f}/h fleet cap? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. The repair policy and rentals were not changed.")
            return 0

    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        runtime = json.loads(RUNTIME_PATH.read_text())
        desired = _desired_slots(runtime)
        additions = _next_available_slots(desired, count)
        desired = sorted(desired + additions)
        policy = dict(runtime.get("repair_policy") or {})
        desired_gpu_counts = _desired_slot_gpu_counts(runtime, ledger=json.loads(LEDGER_PATH.read_text()))
        desired_gpu_counts.update({slot: gpus_per_rig for slot in additions})
        desired_gpu_total = sum(desired_gpu_counts.values())
        if args.max_total_dph is not None:
            policy["max_total_dph"] = new_total_cap
            runtime["max_total_dph"] = new_total_cap
        runtime.update({
            "desired_slots": desired,
            "desired_slot_gpus": {
                str(slot): gpu_count for slot, gpu_count in desired_gpu_counts.items()
            },
            "instance_count": len(desired),
            "requested_gpus": desired_gpu_total,
            "target_gpu_count": desired_gpu_total,
            "gpu_count": desired_gpu_total,
            "repair_policy": policy,
            "status": "repairing",
        })
        write_json(RUNTIME_PATH, runtime)

    repair_pid = int(runtime.get("repair_pid") or 0)
    if "fleet_repair_guard.py" not in pid_command(repair_pid):
        guard = start_repair_guard(args.config)
        save_runtime(repair_pid=guard.pid)

    labels = ", ".join(f"{slot:02d}" for slot in additions)
    print(f"Added desired slot(s): {labels}")
    print(
        f"Repair guard will rent {gpus_per_rig}-card rigs under the existing "
        f"${_policy_max_gpu_dph(policy):.3f}/GPU/h and ${new_total_cap:.2f}/h fleet caps."
    )
    return 0


def set_reliability(args: argparse.Namespace) -> int:
    """Adjust marketplace reliability thresholds without stopping miners."""
    if not RUNTIME_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")
    if args.preferred_reliability is None and args.reliability_floor is None:
        raise RuntimeError("provide --preferred-reliability, --reliability-floor, or both")

    runtime = json.loads(RUNTIME_PATH.read_text())
    policy = dict(runtime.get("repair_policy") or {})
    preferred, floor = _validated_reliability(
        args.preferred_reliability
        if args.preferred_reliability is not None
        else float(policy.get("preferred_reliability", 0.99)),
        args.reliability_floor
        if args.reliability_floor is not None
        else float(policy.get("reliability_floor", 0.90)),
    )
    if not args.yes_set:
        answer = input(
            f"Set preferred reliability to {preferred:.2%} and hard floor to {floor:.2%}? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. The reliability policy was not changed.")
            return 0

    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        runtime = json.loads(RUNTIME_PATH.read_text())
        policy = dict(runtime.get("repair_policy") or {})
        preferred, floor = _validated_reliability(
            args.preferred_reliability
            if args.preferred_reliability is not None
            else float(policy.get("preferred_reliability", 0.99)),
            args.reliability_floor
            if args.reliability_floor is not None
            else float(policy.get("reliability_floor", 0.90)),
        )
        policy["preferred_reliability"] = preferred
        policy["reliability_floor"] = floor
        runtime["repair_policy"] = policy
        write_json(RUNTIME_PATH, runtime)

    print(f"Reliability policy updated: preferred {preferred:.2%}, hard floor {floor:.2%}")
    print("The repair guard will use it on the next marketplace search; active rentals were unchanged.")
    return 0


def set_price_caps(args: argparse.Namespace) -> int:
    """Adjust future rental admission caps without changing active rentals."""
    if not RUNTIME_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")
    requested_gpu_cap = getattr(args, "max_gpu_dph", None)
    legacy_instance_cap = getattr(args, "max_instance_dph", None)
    if requested_gpu_cap is None and legacy_instance_cap is None and args.max_total_dph is None:
        raise RuntimeError("provide --max-gpu-dph, --max-total-dph, or both")
    if requested_gpu_cap is not None and legacy_instance_cap is not None:
        raise RuntimeError("do not combine --max-gpu-dph with the deprecated --max-instance-dph")

    runtime = json.loads(RUNTIME_PATH.read_text())
    policy = dict(runtime.get("repair_policy") or {})
    gpu_cap = float(
        requested_gpu_cap
        if requested_gpu_cap is not None
        else legacy_instance_cap / 8.0
        if legacy_instance_cap is not None
        else _policy_max_gpu_dph(policy)
    )
    total_cap = float(
        args.max_total_dph
        if args.max_total_dph is not None
        else policy.get("max_total_dph", runtime.get("max_total_dph", 0))
    )
    billable_dph = float(runtime.get("billable_total_dph", runtime.get("planned_total_dph", 0)))
    if gpu_cap <= 0:
        raise RuntimeError("--max-gpu-dph must be greater than zero")
    if total_cap <= 0:
        raise RuntimeError("--max-total-dph must be greater than zero")
    if total_cap + 1e-9 < billable_dph:
        raise RuntimeError(
            f"fleet total cap ${total_cap:.2f}/h is below the current ${billable_dph:.2f}/h billable cost"
        )

    if not args.yes_set:
        answer = input(
            f"Set future rental caps to ${gpu_cap:.3f}/h per GPU and "
            f"${total_cap:.2f}/h fleet-wide? Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. Price caps were not changed.")
            return 0

    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        runtime = json.loads(RUNTIME_PATH.read_text())
        policy = dict(runtime.get("repair_policy") or {})
        billable_dph = float(runtime.get("billable_total_dph", runtime.get("planned_total_dph", 0)))
        gpu_cap = float(
            requested_gpu_cap
            if requested_gpu_cap is not None
            else legacy_instance_cap / 8.0
            if legacy_instance_cap is not None
            else _policy_max_gpu_dph(policy)
        )
        total_cap = float(
            args.max_total_dph
            if args.max_total_dph is not None
            else policy.get("max_total_dph", runtime.get("max_total_dph", 0))
        )
        if gpu_cap <= 0 or total_cap <= 0 or total_cap + 1e-9 < billable_dph:
            raise RuntimeError("price caps became invalid while waiting for the repair lock")
        policy["max_gpu_dph"] = gpu_cap
        policy.pop("max_instance_dph", None)
        policy["max_total_dph"] = total_cap
        runtime["max_total_dph"] = total_cap
        runtime["repair_policy"] = policy
        write_json(RUNTIME_PATH, runtime)

    print(
        f"Price caps updated: ${gpu_cap:.3f}/h per GPU, "
        f"${total_cap:.2f}/h fleet-wide."
    )
    print("Existing rentals were unchanged; the repair guard will apply these caps to future rentals.")
    return 0


def reset_blacklist(args: argparse.Namespace) -> int:
    """Forget historical bad/stale hosts without touching active rentals."""
    if not RUNTIME_PATH.is_file() or not LEDGER_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")
    if not args.yes_reset:
        answer = input(
            "Reset the controller host blacklist? Active rentals will be unchanged. Type yes: "
        ).strip().lower()
        if answer != "yes":
            print("Cancelled. The blacklist was not changed.")
            return 0
    REPAIR_LOCK.parent.mkdir(parents=True, exist_ok=True)
    with REPAIR_LOCK.open("a+") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX)
        runtime = json.loads(RUNTIME_PATH.read_text())
        ledger = json.loads(LEDGER_PATH.read_text())
        policy = dict(runtime.get("repair_policy") or {})
        unavailable_count = len(ledger.get("unavailable_offers", []))
        explicit_count = len(policy.get("excluded_machine_ids", []))
        ledger["unavailable_offers"] = []
        policy["excluded_machine_ids"] = []
        policy["blacklist_reset_ts"] = time.time()
        runtime["repair_policy"] = policy
        write_json(LEDGER_PATH, ledger)
        write_json(RUNTIME_PATH, runtime)
    print(
        f"Blacklist reset: forgot {unavailable_count} stale offers and "
        f"{explicit_count} explicit machine exclusions. Active rentals were unchanged."
    )
    return 0


def restart_controller(args: argparse.Namespace) -> int:
    """Restart only the trusted local controller; workers retry transport."""
    config = require_config(args.config)
    if not RUNTIME_PATH.is_file():
        raise RuntimeError("no automated fleet has been recorded")
    runtime = json.loads(RUNTIME_PATH.read_text())
    try:
        health = authorized_json(
            f"http://127.0.0.1:{config.get('CONTROLLER_PORT', '8787')}/health",
            config["CONTROLLER_TOKEN"],
            timeout=3,
        )
    except Exception:
        health = {}
    if health.get("mining_paused"):
        raise RuntimeError("refusing to restart the controller while a solution submission is in progress")

    preflight = subprocess.run(
        [sys.executable, str(ROOT / "trusted_controller.py"), "--preflight-only"],
        cwd=ROOT,
        env=controller_environment(config),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        timeout=60,
    )
    if preflight.returncode != 0:
        raise RuntimeError(f"replacement controller preflight failed: {preflight.stderr[-500:]}")
    if not stop_recorded_process(runtime.get("controller_pid"), "trusted_controller.py"):
        raise RuntimeError("could not stop the recorded controller safely")
    controller = start_controller(config)
    save_runtime(controller_pid=controller.pid)
    print(f"Trusted controller restarted successfully with PID {controller.pid}.")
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
    parser.add_argument("--gpus", type=int, required=True, help="requested GPU count; rounded up to a multiple of four")
    parser.add_argument("--max-gpu-dph", type=float, default=0.625, help="hard hourly price cap per GPU")
    parser.add_argument("--max-total-dph", type=float, default=0.0, help="hard fleet hourly cap; default is GPU count times per-GPU cap")
    parser.add_argument("--preferred-reliability", type=float, default=0.99)
    parser.add_argument("--reliability-floor", type=float, default=0.90, help="hard floor; only reliability may relax this far")
    parser.add_argument("--reliability-step", type=float, default=0.01)
    parser.add_argument("--min-duration-hours", type=float, default=12)
    parser.add_argument("--disk-gb", type=float, default=32)
    parser.add_argument("--min-download-mbps", type=float, default=100)
    parser.add_argument("--min-upload-mbps", type=float, default=100)
    parser.add_argument("--search-limit", type=int, default=100)
    parser.add_argument(
        "--exclude-machine-id",
        dest="excluded_machine_ids",
        action="append",
        type=int,
        default=[],
        help="exclude a Vast physical machine ID; repeatable",
    )
    parser.add_argument("--assumed-ghs", type=float, default=7.16)
    parser.add_argument(
        "--require-full-fleet",
        action="store_true",
        help="stop instead of offering a smaller fleet when the marketplace cannot fill the request",
    )


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Automated HTK Vast mixed 4x/8x RTX 5090 fleet")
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
        help="seconds a post-startup instance must have missing workers before recovery",
    )
    up_p.add_argument("--hashrate-confirm-sec", type=int, default=300)
    up_p.add_argument("--reboot-grace-sec", type=int, default=300)
    up_p.add_argument(
        "--marketplace-scan-interval-sec",
        type=int,
        default=60,
        help="seconds between automatic searches while GPU capacity is missing",
    )
    up_p.add_argument(
        "--min-hashrate-ratio",
        type=float,
        default=0.70,
        help="replace after sustained per-card speed below this fraction of --assumed-ghs",
    )
    up_p.add_argument("--minimum-ready-fraction", type=float, default=0.75)
    status_p = sub.add_parser("status", help="show controller and fleet status")
    status_p.add_argument("--details", action="store_true", help="show workers per rented instance")
    watch_p = sub.add_parser("watch", help="continuously show workers and solution/submission events")
    watch_p.add_argument("--interval", type=float, default=10.0, help="seconds between health summaries")
    repair_p = sub.add_parser("repair-now", help="immediately run reboot-first health recovery")
    repair_p.add_argument("--yes-repair", action="store_true")
    disable_p = sub.add_parser("disable-slot", help="destroy and stop repairing one stable logical slot")
    disable_p.add_argument("slot", type=int)
    disable_p.add_argument("--yes-disable", action="store_true")
    add_p = sub.add_parser("add-slot", help="add desired stable slots without stopping the running fleet")
    add_p.add_argument("--count", type=int, default=1)
    add_p.add_argument("--gpus-per-rig", type=int, choices=[4, 8], default=8)
    add_p.add_argument(
        "--max-total-dph",
        type=float,
        help="optionally replace the fleet hourly cap; omitted keeps the recorded cap",
    )
    add_p.add_argument("--yes-add", action="store_true")
    reliability_p = sub.add_parser(
        "set-reliability",
        help="change marketplace preferred reliability and hard fallback floor",
    )
    reliability_p.add_argument("--preferred-reliability", type=float)
    reliability_p.add_argument("--reliability-floor", type=float)
    reliability_p.add_argument("--yes-set", action="store_true")
    price_p = sub.add_parser("set-price-caps", help="change future per-GPU and fleet rental caps")
    price_p.add_argument("--max-gpu-dph", type=float)
    price_p.add_argument("--max-instance-dph", type=float, help=argparse.SUPPRESS)
    price_p.add_argument("--max-total-dph", type=float)
    price_p.add_argument("--yes-set", action="store_true")
    blacklist_p = sub.add_parser("reset-blacklist", help="forget historical host exclusions")
    blacklist_p.add_argument("--yes-reset", action="store_true")
    sub.add_parser("restart-controller", help="restart only the trusted local controller")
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
    if args.command == "disable-slot":
        return disable_slot(args)
    if args.command == "add-slot":
        return add_slots(args)
    if args.command == "set-reliability":
        return set_reliability(args)
    if args.command == "set-price-caps":
        return set_price_caps(args)
    if args.command == "reset-blacklist":
        return reset_blacklist(args)
    if args.command == "restart-controller":
        return restart_controller(args)
    if args.command == "down":
        return down(args)
    raise AssertionError(args.command)


if __name__ == "__main__":
    raise SystemExit(main())
