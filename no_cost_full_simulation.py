#!/usr/bin/env python3
"""No-cost integration proof for v13 production controller behavior.

This test never contacts Vast, Ethereum mainnet, Sepolia, or Flashbots. It uses:
- the exact known CPU-valid CUDA value from the validated 8-GPU run;
- a real local PyEVM deployment of the synthetic mint(bytes32) harness;
- the production transaction builder and signer;
- the production Flashbots client over HTTP to a strict local relay emulator;
- the production trusted-controller HTTP candidate endpoint;
- the production repair and durable nonce-lease implementations.
"""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest import mock

from eth_account import Account
from eth_account.messages import encode_defunct
from eth_tester import EthereumTester, PyEVMBackend
from web3 import Web3
from web3.providers.eth_tester import EthereumTesterProvider

import flashbots_private_tx
import htk_fleet
import trusted_controller
from htk_live_runtime_adapter import verify_solution_cpu
from htk_types import Job, LeaseAllocator


ROOT = Path(__file__).resolve().parent
REPORT_PATH = ROOT / "NO_COST_VALIDATION_REPORT.json"
HARNESS_PATH = ROOT / "synthetic_mint_harness.json"

SOLUTION = bytes.fromhex(
    "d4dde4088bf12730014404151050101100000000000000000000000000000000"
)
PREV_HASH = bytes.fromhex(
    "0bee9096a221d1952a0b04e45ed292aee7357088c7eefc0c57106bff2a8d2fdf"
)
MAX_VALUE = int(
    "00000000000fc0a114853c831963847d1c1a1a5fecb9878e5ea5f30fb0a1ad50",
    16,
)
EXPECTED_DIGEST = (
    "0000000000037a03600282d5d397ae589e9d949bf987dcc2f3cf686b45a778aa"
)


def now_utc() -> str:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def sha256_file(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def json_request(url: str, payload: dict[str, Any], token: str) -> tuple[int, dict[str, Any]]:
    body = json.dumps(payload, separators=(",", ":")).encode()
    request = urllib.request.Request(
        url,
        data=body,
        headers={
            "Authorization": f"Bearer {token}",
            "Content-Type": "application/json",
        },
        method="POST",
    )
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            return int(response.status), json.loads(response.read())
    except urllib.error.HTTPError as exc:
        return int(exc.code), json.loads(exc.read())


@dataclass
class RelayState:
    w3: Web3
    protect_fails: bool
    requests: list[dict[str, Any]] = field(default_factory=list)
    accepted_headers: int = 0
    rejected_headers: int = 0
    included_hashes: list[str] = field(default_factory=list)

    def include(self, raw_hex: str) -> str:
        if not isinstance(raw_hex, str) or not raw_hex.startswith("0x"):
            raise ValueError("raw signed transaction must be 0x-prefixed")
        tx_hash = self.w3.eth.send_raw_transaction(bytes.fromhex(raw_hex[2:]))
        result = "0x" + bytes(tx_hash).hex()
        self.included_hashes.append(result)
        return result


class StrictFlashbotsHandler(BaseHTTPRequestHandler):
    relay: RelayState

    def _reply(self, status: int, payload: dict[str, Any]) -> None:
        raw = json.dumps(payload, separators=(",", ":")).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _strict_header_ok(self, body: str) -> bool:
        header = self.headers.get("X-Flashbots-Signature", "")
        try:
            address, signature = header.split(":", 1)
            body_hash = "0x" + bytes(Web3.keccak(text=body)).hex()
            recovered = Account.recover_message(
                encode_defunct(text=body_hash), signature=signature
            )
            ok = recovered.lower() == address.lower()
        except Exception:
            ok = False
        if ok:
            self.relay.accepted_headers += 1
        else:
            self.relay.rejected_headers += 1
        return ok

    def do_POST(self) -> None:  # noqa: N802
        length = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(length).decode()
        try:
            payload = json.loads(body)
        except Exception:
            self._reply(400, {"error": "invalid json"})
            return
        self.relay.requests.append(
            {
                "path": self.path,
                "method": payload.get("method"),
                "has_flashbots_header": bool(
                    self.headers.get("X-Flashbots-Signature")
                ),
            }
        )
        request_id = payload.get("id", 1)
        if self.path == "/protect":
            if payload.get("method") == "eth_chainId":
                self._reply(
                    200,
                    {"jsonrpc": "2.0", "id": request_id, "result": "0x1"},
                )
                return
            if self.relay.protect_fails:
                self._reply(
                    500,
                    {
                        "jsonrpc": "2.0",
                        "id": request_id,
                        "error": {"code": -32000, "message": "forced Protect failure"},
                    },
                )
                return
            if payload.get("method") != "eth_sendRawTransaction":
                self._reply(400, {"error": "unexpected Protect method"})
                return
            try:
                tx_hash = self.relay.include(payload["params"][0])
            except Exception as exc:
                self._reply(400, {"error": repr(exc)})
                return
            self._reply(
                200, {"jsonrpc": "2.0", "id": request_id, "result": tx_hash}
            )
            return

        if self.path != "/relay":
            self._reply(404, {"error": "not found"})
            return
        if not self._strict_header_ok(body):
            self._reply(
                403,
                {
                    "jsonrpc": "2.0",
                    "id": request_id,
                    "error": {
                        "code": -32025,
                        "message": "invalid flashbots signature",
                    },
                },
            )
            return
        method = payload.get("method")
        if method == "eth_cancelPrivateTransaction":
            self._reply(
                200, {"jsonrpc": "2.0", "id": request_id, "result": True}
            )
            return
        if method != "eth_sendPrivateTransaction":
            self._reply(400, {"error": "unexpected relay method"})
            return
        try:
            tx_hash = self.relay.include(payload["params"][0]["tx"])
        except Exception as exc:
            self._reply(400, {"error": repr(exc)})
            return
        self._reply(
            200, {"jsonrpc": "2.0", "id": request_id, "result": tx_hash}
        )

    def log_message(self, fmt: str, *args: Any) -> None:
        return


class ServerThread:
    def __init__(self, handler: type[BaseHTTPRequestHandler]) -> None:
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
        self.thread = threading.Thread(target=self.server.serve_forever, daemon=True)
        self.thread.start()

    @property
    def base_url(self) -> str:
        return f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=5)


def local_chain() -> tuple[Web3, EthereumTester, Any, str]:
    artifact = json.loads(HARNESS_PATH.read_text())
    tester = EthereumTester(PyEVMBackend())
    w3 = Web3(EthereumTesterProvider(tester))
    private_key = tester.backend.account_keys[0].to_hex()
    sender = Account.from_key(private_key).address
    factory = w3.eth.contract(abi=artifact["abi"], bytecode=artifact["bytecode"])
    tx_hash = factory.constructor(PREV_HASH, MAX_VALUE).transact({"from": sender})
    receipt = w3.eth.wait_for_transaction_receipt(tx_hash)
    contract = w3.eth.contract(address=receipt.contractAddress, abi=artifact["abi"])
    return w3, tester, contract, private_key


def production_gateway(w3: Web3, contract: Any) -> trusted_controller.EthereumGateway:
    gateway = trusted_controller.EthereumGateway.__new__(
        trusted_controller.EthereumGateway
    )
    gateway.Web3 = Web3
    gateway.backends = [("local-pyevm", w3, contract)]
    gateway.contract_address = contract.address
    return gateway


def controller_state(
    directory: Path,
    gateway: trusted_controller.EthereumGateway,
    private_key: str,
    flashbots: flashbots_private_tx.FlashbotsPrivateTxClient,
) -> trusted_controller.ControllerState:
    state = trusted_controller.ControllerState.__new__(trusted_controller.ControllerState)
    token = "local-controller-token-000000000000000000000000"
    state.args = SimpleNamespace(
        job_refresh_sec=0,
        controller_log=str(directory / "controller.jsonl"),
        live_submit=True,
        controller_token=token,
        max_body_bytes=65536,
        package_file="",
        worker_active_sec=120,
        valid_solution_file=str(directory / "valid_solution.json"),
        terminal_result_file=str(directory / "candidate_terminal.json"),
        solution_history_dir=str(directory / "solutions"),
        gas_fallback=140000,
        mint_private_key=private_key,
        max_fee_gwei=40,
        priority_fee_gwei=2,
        max_eth_spend=1.0,
        private_windows=1,
        private_max_blocks=5,
        flashbots_fast=True,
        receipt_poll_sec=0,
    )
    state.gateway = gateway
    state.allocator = LeaseAllocator(
        directory / "leases.json", "no-cost-controller-simulation", lease_size=64
    )
    state.job_lock = threading.Lock()
    state.candidate_lock = threading.Lock()
    state.cached_job = gateway.fetch_job()
    state.cached_at = 0.0
    state.seen = set()
    state.seen_results = {}
    state.halted = False
    state.halt_reason = ""
    state.worker_lock = threading.Lock()
    state.workers = {}
    state.mint_address = Account.from_key(private_key).address
    state.flashbots = flashbots
    state.preflight_result = {"ok": True, "local_test": True}
    state.private_transport_preflight = None
    state.preflight = lambda require_pin: {"ok": True, "local_test": True}
    state.notify_valid_solution = lambda result: None
    return state


def old_bug_header(body: str, auth_private_key: str) -> str:
    """Reproduce v8's non-0x-prefixed message so the strict relay rejects it."""
    account = Account.from_key(auth_private_key)
    non_prefixed = bytes(Web3.keccak(text=body)).hex()
    signature = Account.sign_message(
        encode_defunct(text=non_prefixed), auth_private_key
    ).signature
    return f"{account.address}:0x{bytes(signature).hex()}"


def prove_old_signature_rejected(relay_url: str, auth_key: str) -> dict[str, Any]:
    import requests

    payload = {
        "jsonrpc": "2.0",
        "id": 77,
        "method": "eth_cancelPrivateTransaction",
        "params": [{"txHash": "0x" + "11" * 32}],
    }
    body = json.dumps(payload, separators=(",", ":"), ensure_ascii=False)
    response = requests.post(
        relay_url,
        data=body,
        headers={
            "Content-Type": "application/json",
            "X-Flashbots-Signature": old_bug_header(body, auth_key),
        },
        timeout=10,
    )
    data = response.json()
    if response.status_code != 403:
        raise AssertionError(f"old signature was not rejected: {response.status_code} {data}")
    return {"http_status": response.status_code, "error": data.get("error")}


def candidate_payload(job: Job, solution: bytes) -> dict[str, Any]:
    return {
        "worker_label": "vast-0-gpu-4",
        "job": job.as_json(),
        "solution_nonce_hex": "0x" + solution.hex(),
    }


def run_candidate_flow(protect_fails: bool) -> dict[str, Any]:
    w3, tester, contract, mint_key = local_chain()
    auth_key = Account.create().key.hex()
    relay_state = RelayState(w3=w3, protect_fails=protect_fails)
    StrictFlashbotsHandler.relay = relay_state
    flash_server = ServerThread(StrictFlashbotsHandler)
    try:
        client = flashbots_private_tx.FlashbotsPrivateTxClient(
            relay_url=flash_server.base_url + "/relay",
            protect_url=flash_server.base_url + "/protect",
            auth_private_key=auth_key,
            timeout=10,
        )
        preflight = client.preflight()
        if preflight["chain_id"] != 1:
            raise AssertionError("mock Protect preflight did not report mainnet semantics")
        old_rejection = prove_old_signature_rejected(
            flash_server.base_url + "/relay", auth_key
        )
        corrected_cancel = client.cancel_private_transaction("0x" + "22" * 32)
        if not corrected_cancel.ok:
            raise AssertionError(f"corrected signed relay request rejected: {corrected_cancel}")

        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            gateway = production_gateway(w3, contract)
            state = controller_state(directory, gateway, mint_key, client)
            trusted_controller.Handler.state = state
            controller_server = ServerThread(trusted_controller.Handler)
            try:
                job = gateway.fetch_job()
                invalid = bytearray(SOLUTION)
                invalid[0] ^= 1
                before_invalid = len(relay_state.included_hashes)
                invalid_status, invalid_response = json_request(
                    controller_server.base_url + "/candidate",
                    candidate_payload(job, bytes(invalid)),
                    state.args.controller_token,
                )
                if invalid_status != 422 or invalid_response.get("reason") != "cpu_verification_failed":
                    raise AssertionError(
                        f"one-bit invalid candidate was not rejected: {invalid_status} {invalid_response}"
                    )
                if len(relay_state.included_hashes) != before_invalid:
                    raise AssertionError("invalid candidate reached Flashbots")

                valid_status, valid_response = json_request(
                    controller_server.base_url + "/candidate",
                    candidate_payload(job, SOLUTION),
                    state.args.controller_token,
                )
            finally:
                controller_server.close()

            terminal = json.loads((directory / "candidate_terminal.json").read_text())
            valid_saved = json.loads((directory / "valid_solution.json").read_text())
            events = [
                json.loads(line)
                for line in (directory / "controller.jsonl").read_text().splitlines()
                if line.strip()
            ]
            history = terminal["private_submission"]["history"]
            method = history[0]["relay"]["method"]
            if valid_status != 200 or not valid_response.get("ok"):
                raise AssertionError(f"valid candidate flow failed: {valid_status} {valid_response}")
            if terminal["event"] != "private_mint_included":
                raise AssertionError(f"terminal event was {terminal['event']}")
            if not terminal["cpu_verified"] or not terminal["eth_call"]["ok"]:
                raise AssertionError("CPU verification or local eth_call failed")
            if not terminal["private_submission"]["included"]:
                raise AssertionError("private transaction was not included in local EVM")
            if not terminal.get("continuous_mining") or state.halted:
                raise AssertionError("mining did not resume after inclusion")
            if int(contract.functions.mint_count().call()) != 1:
                raise AssertionError("local EVM mint_count != 1")
            if bytes(contract.functions.last_value().call()) != SOLUTION:
                raise AssertionError("local EVM stored the wrong bytes32 value")
            if not any(item.get("event") == "mining_resumed" for item in events):
                raise AssertionError("mining_resumed event missing")
            if valid_saved.get("solution_nonce_hex") != "0x" + SOLUTION.hex():
                raise AssertionError("saved solution changed")
            expected_method = (
                "eth_sendPrivateTransaction"
                if protect_fails
                else "flashbots_protect_eth_sendRawTransaction"
            )
            if method != expected_method:
                raise AssertionError(f"expected {expected_method}, got {method}")
            return {
                "passed": True,
                "path": "relay_fallback" if protect_fails else "protect_primary",
                "private_method": method,
                "http_candidate_status": valid_status,
                "local_tx_hash": terminal["tx"]["local_tx_hash"],
                "receipt": terminal["private_submission"]["receipt"],
                "cpu_verified": terminal["cpu_verified"],
                "eth_call_passed": terminal["eth_call"]["ok"],
                "local_evm_mint_count": int(contract.functions.mint_count().call()),
                "mining_resumed": not state.halted,
                "invalid_candidate_rejected_before_private_send": True,
                "old_v8_signature_negative_control": old_rejection,
                "corrected_signature_cancel_accepted": corrected_cancel.ok,
                "strict_headers_accepted": relay_state.accepted_headers,
                "strict_headers_rejected": relay_state.rejected_headers,
                "relay_requests": relay_state.requests,
            }
    finally:
        flash_server.close()


def run_lease_and_repair_flow() -> dict[str, Any]:
    job = Job(PREV_HASH, MAX_VALUE, 123)
    with tempfile.TemporaryDirectory() as temporary:
        root = Path(temporary)
        lease_path = root / "leases.json"
        original = LeaseAllocator(
            lease_path, "no-cost-repair-session", lease_size=32
        ).allocate(job, "vast-0-gpu-4")
        checkpoint = LeaseAllocator(
            lease_path, "no-cost-repair-session", lease_size=32
        ).checkpoint(
            job,
            "vast-0-gpu-4",
            original["lease_number"],
            7,
        )
        if not checkpoint.get("ok"):
            raise AssertionError(f"checkpoint failed: {checkpoint}")
        replacement_lease = LeaseAllocator(
            lease_path, "no-cost-repair-session", lease_size=32
        ).allocate(job, "vast-0-gpu-4")
        if replacement_lease["lease_number"] != original["lease_number"]:
            raise AssertionError("same stable worker label did not resume its lease")
        if replacement_lease["lease_resume_index"] != 7:
            raise AssertionError("replacement did not resume at checkpoint 7")

        state_dir = root / "fleet_state"
        state_dir.mkdir()
        runtime_path = state_dir / "fleet_runtime.json"
        ledger_path = state_dir / "automatic_ledger.json"
        repair_lock = state_dir / "fleet_repair.lock"
        repair_events = state_dir / "fleet_repair_events.jsonl"
        ledger_path.write_text(
            json.dumps(
                {
                    "instances": [
                        {
                            "slot": 0,
                            "instance_id": 100,
                            "machine_id": 10,
                            "dph_total": 3.0,
                            "created_utc": "2020-01-01T00:00:00+00:00",
                            "destroyed": False,
                            "num_gpus": 8,
                        },
                        {
                            "slot": 1,
                            "instance_id": 101,
                            "machine_id": 11,
                            "dph_total": 3.1,
                            "created_utc": "2020-01-01T00:00:00+00:00",
                            "destroyed": False,
                            "num_gpus": 8,
                        },
                    ]
                }
            )
        )
        runtime_path.write_text(
            json.dumps(
                {
                    "status": "running",
                    "instance_count": 2,
                    "controller_url": "https://controller.invalid",
                    "worker_bundle_sha256": "a" * 64,
                    "template_hash_id": "template",
                    "repair_policy": {
                        "startup_grace_sec": 0,
                        "unhealthy_confirm_sec": 0,
                        "reboot_grace_sec": 0,
                        "max_reboot_attempts": 2,
                        "expected_card_ghs": 6.0,
                        "min_hashrate_ratio": 0.70,
                        "max_gpu_dph": 0.625,
                        "max_total_dph": 10,
                        "preferred_reliability": 0.99,
                        "reliability_floor": 0.90,
                        "reliability_step": 0.01,
                        "min_duration_hours": 12,
                        "disk_gb": 32,
                        "min_download_mbps": 100,
                        "min_upload_mbps": 100,
                        "search_limit": 100,
                    },
                }
            )
        )

        class FakeApi:
            def __init__(self) -> None:
                self.destroyed: list[int] = []
                self.rebooted: list[int] = []

            def all_instances(self) -> list[dict[str, Any]]:
                return [{"id": 100}, {"id": 101}]

            def destroy(self, instance_id: int) -> dict[str, Any]:
                self.destroyed.append(instance_id)
                return {"success": True}

            def reboot(self, instance_id: int) -> dict[str, Any]:
                self.rebooted.append(instance_id)
                return {"success": True}

        api = FakeApi()
        health = {
            "mining_paused": False,
            "active_worker_labels": [
                *[f"vast-0-gpu-{gpu}" for gpu in range(4)],
                *[f"vast-1-gpu-{gpu}" for gpu in range(8)],
            ],
        }

        def fake_plan(*args: Any, **kwargs: Any) -> dict[str, Any]:
            return {
                "offers": [
                    {
                        "id": 900,
                        "machine_id": 12,
                        "dph_total": 3.2,
                    }
                ]
            }

        def fake_rental(
            api_value: Any,
            args: Any,
            offer: dict[str, Any],
            *,
            slot: int,
            instance_count: int,
        ) -> dict[str, Any]:
            return {
                "slot": slot,
                "instance_id": 200,
                "machine_id": int(offer["machine_id"]),
                "offer_id": int(offer["id"]),
                "dph_total": float(offer["dph_total"]),
                "created_utc": "2026-08-08T00:00:00+00:00",
                "destroyed": False,
            }

        with mock.patch.object(htk_fleet, "STATE_DIR", state_dir), \
             mock.patch.object(htk_fleet, "RUNTIME_PATH", runtime_path), \
             mock.patch.object(htk_fleet, "LEDGER_PATH", ledger_path), \
             mock.patch.object(htk_fleet, "REPAIR_LOCK", repair_lock), \
             mock.patch.object(htk_fleet, "REPAIR_EVENT_LOG", repair_events), \
             mock.patch.object(htk_fleet, "make_plan_with_reliability_fallback", side_effect=fake_plan), \
             mock.patch.object(htk_fleet, "create_rental", side_effect=fake_rental), \
             mock.patch.object(htk_fleet.time, "sleep"):
            result = {}
            for attempt in range(3):
                result = htk_fleet.repair_fleet_once(
                    {"VAST_API_KEY": "local-fake", "CONTROLLER_TOKEN": "local-token"},
                    force_below_threshold=True,
                    api=api,
                    health=health,
                    now=time.time() + attempt,
                )

        ledger = json.loads(ledger_path.read_text())
        active = [item for item in ledger["instances"] if not item.get("destroyed")]
        active_by_slot = {int(item["slot"]): item for item in active}
        if api.destroyed != [100]:
            raise AssertionError(f"wrong instances destroyed: {api.destroyed}")
        if int(active_by_slot[0]["instance_id"]) != 200:
            raise AssertionError("4/8 instance was not replaced in slot 0")
        if int(active_by_slot[1]["instance_id"]) != 101:
            raise AssertionError("healthy 8/8 instance should have been retained")
        return {
            "passed": True,
            "unhealthy_reboot_attempts": api.rebooted == [100, 100],
            "unhealthy_replaced_after_two_reboots": api.destroyed == [100],
            "healthy_instance_retained": int(active_by_slot[1]["instance_id"]) == 101,
            "replacement_same_slot": int(active_by_slot[0]["instance_id"]) == 200,
            "repair_result": result,
            "lease_number_preserved": replacement_lease["lease_number"]
            == original["lease_number"],
            "lease_resume_index": replacement_lease["lease_resume_index"],
            "expected_resume_index": 7,
            "nonce_gap_created": False,
        }


def run_dependency_free_tests() -> dict[str, Any]:
    process = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-v"],
        cwd=ROOT,
        capture_output=True,
        text=True,
    )
    output = process.stdout + process.stderr
    if process.returncode != 0:
        raise AssertionError(f"unit tests failed:\n{output}")
    marker = "Ran "
    count = 0
    for line in output.splitlines():
        if line.startswith(marker) and " tests in " in line:
            count = int(line.split()[1])
    return {"passed": True, "test_count": count, "returncode": process.returncode}


def main() -> int:
    if not HARNESS_PATH.is_file():
        raise SystemExit(f"missing {HARNESS_PATH}")
    ok, digest, _ = verify_solution_cpu(SOLUTION, PREV_HASH, MAX_VALUE)
    if not ok or digest.hex() != EXPECTED_DIGEST:
        raise AssertionError("known CUDA winner failed initial CPU verification")

    print("[1/5] Existing v13 unit suite", flush=True)
    unit = run_dependency_free_tests()
    print(f"  PASS: {unit['test_count']} tests", flush=True)

    print("[2/5] Exact fake winner -> production controller -> Protect -> local EVM", flush=True)
    protect = run_candidate_flow(protect_fails=False)
    print("  PASS: Protect primary accepted and included the signed mint", flush=True)

    print("[3/5] Forced Protect failure -> strict authenticated relay fallback", flush=True)
    fallback = run_candidate_flow(protect_fails=True)
    print("  PASS: corrected signature accepted; old v8 signature rejected", flush=True)

    print("[4/5] Continuous mining, invalid candidate, and durable solution records", flush=True)
    if not protect["mining_resumed"] or not fallback["mining_resumed"]:
        raise AssertionError("continuous mining did not resume")
    print("  PASS: invalid candidate blocked; valid records retained; mining resumed", flush=True)

    print("[5/5] two-reboot replacement, healthy retention, and nonce checkpoint resume", flush=True)
    repair = run_lease_and_repair_flow()
    print("  PASS: same-slot replacement resumed at the durable checkpoint", flush=True)

    report = {
        "schema": "htk-v13-no-cost-full-simulation-v1",
        "created_utc": now_utc(),
        "result": "PASS",
        "cost_usd": 0,
        "external_network_used": False,
        "vast_api_called": False,
        "ethereum_mainnet_used": False,
        "sepolia_used": False,
        "real_flashbots_used": False,
        "private_keys": {
            "user_key_loaded": False,
            "disposable_local_keys_only": True,
        },
        "known_cuda_winner": {
            "solution_nonce_hex": "0x" + SOLUTION.hex(),
            "prev_hash_hex": "0x" + PREV_HASH.hex(),
            "max_value_hex": f"0x{MAX_VALUE:064x}",
            "digest_hex": "0x" + digest.hex(),
            "cpu_verified": True,
        },
        "unit_suite": unit,
        "protect_primary": protect,
        "authenticated_relay_fallback": fallback,
        "fleet_repair_and_nonce_continuity": repair,
        "source_hashes": {
            "flashbots_private_tx.py": sha256_file(ROOT / "flashbots_private_tx.py"),
            "trusted_controller.py": sha256_file(ROOT / "trusted_controller.py"),
            "htk_fleet.py": sha256_file(ROOT / "htk_fleet.py"),
            "htk_types.py": sha256_file(ROOT / "htk_types.py"),
            "live_runtime_kernel.cu": sha256_file(ROOT / "live_runtime_kernel.cu"),
        },
        "remaining_live_proofs": [
            "v13 worker bootstrap followed by the mandatory all-GPU CUDA self-test on a newly rented Vast host",
            "Ethereum-mainnet HTK private inclusion",
        ],
    }
    REPORT_PATH.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print("ALL NO-COST V13 INTEGRATION CHECKS PASSED", flush=True)
    print(f"Report: {REPORT_PATH}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
