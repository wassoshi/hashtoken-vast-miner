#!/usr/bin/env python3
"""Trusted HTK fleet controller and Flashbots-only mint submitter.

Run this on the user's desktop or another trusted machine. GPU hosts receive
only a scoped controller token. There is deliberately no public-mempool send
path in this controller.
"""
from __future__ import annotations

import argparse
import hmac
import json
import os
import signal
import subprocess
import threading
import time
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Callable

from htk_live_runtime_adapter import compute_job_constants, verify_solution_cpu
from htk_types import Job, LeaseAllocator, bytes32

DEFAULT_CONTRACT = "0xE5544a2A5fA9b175da60D8Eec67adD5582bB31b0"
DEFAULT_MINT_ADDRESS = "0x0000000000000000000000000000000000000000"
DEFAULT_FLASHBOTS_AUTH_ADDRESS = "0x0000000000000000000000000000000000000000"
EXPECTED_MINT_SELECTOR = "adf2cead"

ABI = [
    {"name": "mint", "type": "function", "stateMutability": "nonpayable", "inputs": [{"name": "value", "type": "bytes32"}], "outputs": []},
    {"name": "prev_hash", "type": "function", "stateMutability": "view", "inputs": [], "outputs": [{"type": "bytes32"}]},
    {"name": "max_value", "type": "function", "stateMutability": "view", "inputs": [], "outputs": [{"type": "uint256"}]},
]

STOP = False


def _stop(signum, frame):  # noqa: ANN001
    global STOP
    STOP = True


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def load_env(path: str = ".env.controller") -> None:
    p = Path(path)
    if not p.exists():
        return
    for raw in p.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip("\"").strip("'")
        if key and key not in os.environ:
            os.environ[key] = value


def env_bool(name: str, default: bool = False) -> bool:
    raw = os.getenv(name)
    return default if raw is None else raw.lower() in {"1", "true", "yes", "on"}


def event(name: str, **fields: Any) -> dict[str, Any]:
    obj = {"ts_ms": int(time.time() * 1000), "event": name, **fields}
    print(json.dumps(obj, sort_keys=True), flush=True)
    return obj


class EthereumGateway:
    """Primary/backup RPC gateway with same-block contract job reads."""

    def __init__(self, rpc_urls: list[str], contract_address: str, timeout: int = 20) -> None:
        from web3 import Web3  # type: ignore

        self.Web3 = Web3
        self.backends: list[tuple[str, Any, Any]] = []
        address = Web3.to_checksum_address(contract_address)
        for url in rpc_urls:
            w3 = Web3(Web3.HTTPProvider(url, request_kwargs={"timeout": int(timeout)}))
            self.backends.append((url, w3, w3.eth.contract(address, abi=ABI)))
        if not self.backends:
            raise ValueError("at least one RPC URL is required")
        self.contract_address = address

    def _any(self, label: str, fn: Callable[[Any, Any], Any]) -> Any:
        errors: list[str] = []
        for index, (url, w3, contract) in enumerate(self.backends):
            try:
                return fn(w3, contract)
            except Exception as exc:
                errors.append(f"rpc[{index}]={type(exc).__name__}:{exc}")
        raise RuntimeError(f"all RPCs failed for {label}: {'; '.join(errors)}")

    def fetch_job(self) -> Job:
        def read(w3, contract):  # noqa: ANN001
            block = int(w3.eth.block_number)
            prev = bytes(contract.functions.prev_hash().call(block_identifier=block))
            max_value = int(contract.functions.max_value().call(block_identifier=block))
            return Job(prev_hash=prev, max_value=max_value, block_number=block)
        return self._any("fetch_job", read)

    def chain_id(self) -> int:
        return int(self._any("chain_id", lambda w3, contract: w3.eth.chain_id))

    def block_number(self) -> int:
        return int(self._any("block_number", lambda w3, contract: w3.eth.block_number))

    def code_hash(self) -> tuple[str, int]:
        def read(w3, contract):  # noqa: ANN001
            code = bytes(w3.eth.get_code(self.contract_address))
            return "0x" + bytes(w3.keccak(code)).hex(), len(code)
        return self._any("get_code", read)

    def mint_calldata(self, solution: bytes) -> str:
        def build(w3, contract):  # noqa: ANN001
            return contract.encode_abi("mint", args=[solution])
        return str(self._any("mint_calldata", build))

    def simulate_mint(self, from_address: str, solution: bytes) -> tuple[bool, str | None]:
        try:
            self._any(
                "simulate_mint",
                lambda w3, contract: contract.functions.mint(solution).call(
                    {"from": self.Web3.to_checksum_address(from_address)}
                ),
            )
            return True, None
        except Exception as exc:
            return False, repr(exc)

    def estimate_gas(self, from_address: str, solution: bytes, fallback: int) -> int:
        try:
            estimate = int(self._any(
                "estimate_gas",
                lambda w3, contract: contract.functions.mint(solution).estimate_gas(
                    {"from": self.Web3.to_checksum_address(from_address)}
                ),
            ))
            return max(100_000, int(estimate * 1.20))
        except Exception as exc:
            event("gas_estimate_fallback", error=repr(exc), fallback=int(fallback))
            return int(fallback)

    def build_signed_mint(
        self,
        private_key: str,
        solution: bytes,
        gas_limit: int,
        max_fee_gwei: float,
        priority_fee_gwei: float,
        max_eth_spend: float,
    ) -> tuple[str, str, dict[str, Any]]:
        from eth_account import Account  # type: ignore

        acct = Account.from_key(private_key)

        def build(w3, contract):  # noqa: ANN001
            address = self.Web3.to_checksum_address(acct.address)
            chain_id = int(w3.eth.chain_id)
            nonce = int(w3.eth.get_transaction_count(address, "pending"))
            latest = w3.eth.get_block("latest")
            tx: dict[str, Any] = {"from": address, "chainId": chain_id, "nonce": nonce, "gas": int(gas_limit)}
            if latest.get("baseFeePerGas") is None:
                raise RuntimeError("Ethereum mainnet EIP-1559 base fee missing; refusing private mint")
            base_fee = int(latest["baseFeePerGas"])
            priority = int(w3.to_wei(priority_fee_gwei, "gwei"))
            if priority <= 0:
                raise RuntimeError("Flashbots private transaction priority fee must be > 0")
            suggested = base_fee * 2 + priority
            cap = int(w3.to_wei(max_fee_gwei, "gwei")) if max_fee_gwei > 0 else suggested
            if cap < base_fee + priority:
                raise RuntimeError(
                    f"MAX_FEE_GWEI cap is below current base fee + priority "
                    f"({float(w3.from_wei(base_fee + priority, 'gwei')):.4f} gwei)"
                )
            max_fee = min(cap, suggested)
            tx.update({"type": 2, "maxFeePerGas": max_fee, "maxPriorityFeePerGas": priority})
            worst_wei = int(gas_limit) * max_fee
            worst_eth = float(w3.from_wei(worst_wei, "ether"))
            if max_eth_spend > 0 and worst_eth > max_eth_spend:
                raise RuntimeError(f"worst-case gas {worst_eth:.8f} ETH exceeds MAX_ETH_SPEND {max_eth_spend}")
            built = contract.functions.mint(solution).build_transaction(tx)
            signed = w3.eth.account.sign_transaction(built, private_key)
            raw = getattr(signed, "raw_transaction", None) or getattr(signed, "rawTransaction")
            raw_hex = raw.hex()
            if not raw_hex.startswith("0x"):
                raw_hex = "0x" + raw_hex
            tx_hash = "0x" + bytes(w3.keccak(raw)).hex()
            info = {
                "from": address,
                "chain_id": chain_id,
                "nonce": nonce,
                "gas_limit": int(gas_limit),
                "base_fee_gwei": float(w3.from_wei(base_fee, "gwei")),
                "priority_fee_gwei": float(w3.from_wei(priority, "gwei")),
                "max_fee_gwei": float(w3.from_wei(max_fee, "gwei")),
                "worst_cost_eth": worst_eth,
            }
            return raw_hex, tx_hash, info

        return self._any("build_signed_mint", build)

    def receipt(self, tx_hash: str) -> dict[str, Any] | None:
        def read(w3, contract):  # noqa: ANN001
            try:
                receipt = w3.eth.get_transaction_receipt(tx_hash)
                return dict(receipt)
            except Exception:
                return None
        return self._any("receipt", read)


class ControllerState:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        urls = [args.rpc_url] + ([args.rpc_backup_url] if args.rpc_backup_url else [])
        self.gateway = EthereumGateway(urls, args.contract_address, args.rpc_timeout)
        self.allocator = LeaseAllocator(
            args.lease_state,
            args.fleet_session,
            args.lease_size,
            cross_worker_reclaim_sec=args.cross_worker_reclaim_sec,
        )
        self.job_lock = threading.Lock()
        self.candidate_lock = threading.Lock()
        self.cached_job: Job | None = None
        self.cached_at = 0.0
        self.seen: set[str] = set()
        self.seen_results: dict[str, dict[str, Any]] = {}
        self.halted = False
        self.halt_reason = ""
        self.worker_lock = threading.Lock()
        self.workers: dict[str, dict[str, Any]] = {}
        self.mint_address = args.simulation_from
        self.flashbots = None
        if args.mint_private_key:
            from eth_account import Account  # type: ignore
            self.mint_address = Account.from_key(args.mint_private_key).address
        if args.live_submit:
            from flashbots_private_tx import FlashbotsPrivateTxClient
            self.flashbots = FlashbotsPrivateTxClient(
                args.flashbots_relay_url,
                args.flashbots_auth_key,
                args.flashbots_timeout,
                protect_url=args.flashbots_protect_url,
            )
        self.preflight_result = self.preflight(require_pin=args.live_submit)
        self.private_transport_preflight: dict[str, Any] | None = None
        if self.flashbots is not None:
            self.private_transport_preflight = self.flashbots.preflight()
            self.log("private_transport_preflight_pass", **self.private_transport_preflight)

    def log(self, name: str, **fields: Any) -> None:
        obj = event(name, **fields)
        path = Path(self.args.controller_log)
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as handle:
            handle.write(json.dumps(obj, sort_keys=True) + "\n")

    def save_private_json(self, path_value: str, value: dict[str, Any]) -> None:
        path = Path(path_value)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(path.suffix + ".tmp")
        tmp.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")
        os.chmod(tmp, 0o600)
        tmp.replace(path)
        os.chmod(path, 0o600)

    def notify_valid_solution(self, result: dict[str, Any]) -> None:
        digest = str(result.get("digest_hex", ""))
        print("\a\n*** VALID HTK SOLUTION FOUND AND SAVED ***", flush=True)
        try:
            subprocess.Popen(
                [
                    "osascript",
                    "-e",
                    f'display notification "{digest[:22]}…" with title "HTK solution found" sound name "Glass"',
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
            )
        except (FileNotFoundError, OSError):
            pass

    def terminal_result(
        self,
        key: str,
        event_name: str,
        status: int,
        result: dict[str, Any],
    ) -> tuple[int, dict[str, Any]]:
        result["continuous_mining"] = True
        self.seen_results[key] = dict(result)
        self.log(event_name, **result)
        terminal = {"ts_ms": int(time.time() * 1000), "event": event_name, **result}
        self.save_private_json(self.args.terminal_result_file, terminal)
        history_dir = Path(getattr(self.args, "solution_history_dir", "state/solutions"))
        digest = str(result.get("digest_hex", "unknown")).removeprefix("0x")
        history_name = f"{terminal['ts_ms']}_{digest}_terminal.json"
        self.save_private_json(str(history_dir / history_name), terminal)
        # Pause only protects the single signing/submission critical section.
        # The fleet remains rented and resumes after either inclusion or a
        # terminal private-submission failure; manual `down` is still required.
        self.halted = False
        self.halt_reason = ""
        self.log(
            "mining_resumed",
            after_event=event_name,
            solution_nonce_hex=result.get("solution_nonce_hex"),
            continuous_mining=True,
        )
        return status, result

    def current_job(self, force: bool = False) -> Job:
        with self.job_lock:
            if force or self.cached_job is None or time.time() - self.cached_at >= self.args.job_refresh_sec:
                fresh = self.gateway.fetch_job()
                if self.cached_job is not None and not fresh.same_as(self.cached_job):
                    self.log("job_changed", old=self.cached_job.as_json(), new=fresh.as_json())
                self.cached_job = fresh
                self.cached_at = time.time()
            return self.cached_job

    def note_worker(self, worker_label: str, **fields: Any) -> None:
        if not worker_label:
            return
        with self.worker_lock:
            previous = self.workers.get(worker_label, {})
            self.workers[worker_label] = {
                **previous,
                **fields,
                "worker_label": worker_label,
                "last_seen_ts": time.time(),
            }

    def health(self) -> dict[str, Any]:
        cutoff = time.time() - self.args.worker_active_sec
        with self.worker_lock:
            active = [dict(item) for item in self.workers.values() if float(item.get("last_seen_ts", 0)) >= cutoff]
        return {
            "ok": True,
            "live_submit": self.args.live_submit,
            "job": self.current_job().as_json(),
            "active_workers": len(active),
            "workers_seen": len(self.workers),
            "worker_active_sec": self.args.worker_active_sec,
            "active_worker_labels": sorted(str(item.get("worker_label")) for item in active),
            "workers_seen_labels": sorted(self.workers),
            "mining_paused": self.halted,
            "pause_reason": self.halt_reason or None,
            "valid_solution_file": getattr(self.args, "valid_solution_file", None),
            "continuous_mining": True,
        }

    def preflight(self, require_pin: bool) -> dict[str, Any]:
        chain_id = self.gateway.chain_id()
        if chain_id != 1:
            raise RuntimeError(f"refusing non-mainnet chain_id={chain_id}")
        code_hash, code_bytes = self.gateway.code_hash()
        if code_bytes <= 0:
            raise RuntimeError("configured HTK address has no deployed bytecode")
        expected = self.args.expected_code_hash.lower()
        if require_pin and not expected:
            raise RuntimeError(
                "EXPECTED_CONTRACT_CODE_HASH is required for LIVE_SUBMIT. Run --preflight-only first, "
                "inspect the reported hash, then pin it in .env.controller."
            )
        if expected and code_hash.lower() != expected:
            raise RuntimeError(f"contract bytecode hash mismatch: live={code_hash} expected={expected}")
        selector = self.gateway.mint_calldata(bytes(32))[2:10].lower()
        if selector != EXPECTED_MINT_SELECTOR:
            raise RuntimeError(f"mint(bytes32) selector mismatch: {selector}")
        job = self.current_job(force=True)
        constants = compute_job_constants(job.prev_hash, job.max_value)
        result = {
            "ok": True,
            "chain_id": chain_id,
            "contract": self.gateway.contract_address,
            "contract_code_hash": code_hash,
            "contract_code_bytes": code_bytes,
            "mint_selector": "0x" + selector,
            "job": job.as_json(),
            "cuda_prefix_gate_supported": constants.supported_by_prefix_gate,
        }
        self.log("contract_preflight_pass", **result)
        return result

    def lease(self, worker_label: str) -> dict[str, Any]:
        self.note_worker(worker_label, activity="lease")
        if self.halted:
            return {"ok": True, "paused": True, "reason": self.halt_reason}
        return self.allocator.allocate(self.current_job(), worker_label)

    def job_status(self, worker_label: str) -> dict[str, Any]:
        self.note_worker(worker_label, activity="job_poll")
        if self.halted:
            return {"ok": True, "paused": True, "reason": self.halt_reason}
        return {"ok": True, "paused": False, "job": self.current_job().as_json()}

    def checkpoint(self, payload: dict[str, Any]) -> dict[str, Any]:
        worker_label = str(payload.get("worker_label", ""))
        if not worker_label or len(worker_label) > 128:
            return {"ok": False, "reason": "valid_worker_label_required"}
        job = Job.from_json(dict(payload.get("job") or {}))
        self.note_worker(worker_label, activity="lease_checkpoint")
        return self.allocator.checkpoint(
            job,
            worker_label,
            int(payload["lease_number"]),
            int(payload["completed_index"]),
        )

    def process_candidate(self, candidate: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        with self.candidate_lock:
            return self._process_candidate(candidate)

    def _process_candidate(self, candidate: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        solution = bytes32(str(candidate.get("solution_nonce_hex", "")))
        candidate_job = Job.from_json(dict(candidate.get("job") or {}))
        key = candidate_job.job_id + ":" + solution.hex()
        if key in self.seen:
            prior = dict(self.seen_results.get(key) or {})
            return 200, {
                "ok": bool(prior.get("ok")),
                "reason": prior.get("reason"),
                "duplicate": True,
                "private_submission": prior.get("private_submission") or {},
            }
        live = self.current_job(force=True)
        result: dict[str, Any] = {
            "ok": False,
            "worker_label": candidate.get("worker_label"),
            "solution_nonce_hex": "0x" + solution.hex(),
            "candidate_job": candidate_job.as_json(),
            "live_job": live.as_json(),
        }
        self.log("candidate_received", **result)
        if not live.same_as(candidate_job):
            result["reason"] = "stale_job"
            self.log("candidate_rejected", **result)
            return 409, result
        ok, digest, digest_int = verify_solution_cpu(solution, live.prev_hash, live.max_value)
        result.update({"cpu_verified": bool(ok), "digest_hex": "0x" + digest.hex(), "digest_int_hex": f"0x{digest_int:064x}"})
        if not ok:
            result["reason"] = "cpu_verification_failed"
            self.log("candidate_rejected", **result)
            return 422, result
        if not self.mint_address:
            result["reason"] = "SIMULATION_FROM_or_mint_key_required"
            self.log("candidate_rejected", **result)
            return 503, result
        sim_ok, sim_error = self.gateway.simulate_mint(self.mint_address, solution)
        result["eth_call"] = {"ok": sim_ok, "error": sim_error}
        result["calldata"] = self.gateway.mint_calldata(solution)
        if not sim_ok:
            result["reason"] = "live_contract_eth_call_reverted"
            self.log("candidate_rejected", **result)
            return 422, result
        if not self.args.live_submit:
            result.update({"ok": True, "dry_run": True, "private_send_skipped": True})
            self.seen.add(key)
            self.seen_results[key] = dict(result)
            self.log("candidate_dry_run_pass", **result)
            return 200, result

        # The value is now independently proven by CUDA, CPU Keccak and a live
        # contract eth_call. Persist it *before* any external submission.
        self.halted = True
        self.halt_reason = "valid_solution_submission_in_progress"
        self.seen.add(key)
        self.seen_results[key] = {"ok": False, "reason": "submission_in_progress"}
        valid_record = {"ts_ms": int(time.time() * 1000), "event": "valid_solution_saved", **result}
        self.save_private_json(self.args.valid_solution_file, valid_record)
        history_dir = Path(getattr(self.args, "solution_history_dir", "state/solutions"))
        digest_name = str(result.get("digest_hex", "unknown")).removeprefix("0x")
        self.save_private_json(
            str(history_dir / f"{valid_record['ts_ms']}_{digest_name}_valid.json"),
            valid_record,
        )
        self.log("valid_solution_saved", **result)
        self.notify_valid_solution(result)

        try:
            self.preflight(require_pin=True)
            gas = self.gateway.estimate_gas(self.mint_address, solution, self.args.gas_fallback)
            raw_tx, local_tx_hash, tx_info = self.gateway.build_signed_mint(
                self.args.mint_private_key,
                solution,
                gas,
                self.args.max_fee_gwei,
                self.args.priority_fee_gwei,
                self.args.max_eth_spend,
            )
            result["tx"] = {**tx_info, "local_tx_hash": local_tx_hash}
            last_check = self.current_job(force=True)
            if not last_check.same_as(live):
                result["reason"] = "job_changed_before_private_send"
                return self.terminal_result(key, "candidate_rejected", 409, result)
            private = self._private_send_and_monitor(raw_tx, local_tx_hash, live)
            result["private_submission"] = private
            result["ok"] = bool(private.get("included"))
        except Exception as exc:
            result.update({
                "ok": False,
                "reason": "private_submission_exception",
                "private_submission": {"included": False, "error": repr(exc)},
            })

        if not result["ok"]:
            result["reason"] = result.get("reason") or result.get("private_submission", {}).get("reason", "not_included")
            return self.terminal_result(key, "private_mint_not_included", 502, result)
        return self.terminal_result(key, "private_mint_included", 200, result)

    def _private_send_and_monitor(self, raw_tx: str, local_tx_hash: str, job: Job) -> dict[str, Any]:
        assert self.flashbots is not None
        history: list[dict[str, Any]] = []
        relay_hash = local_tx_hash
        for window in range(self.args.private_windows):
            start_block = self.gateway.block_number()
            sent = self.flashbots.send_private_transaction(
                raw_tx,
                current_block=start_block,
                max_blocks=self.args.private_max_blocks,
                fast=self.args.flashbots_fast,
                privacy_hints=["hash"],
            )
            history.append({"window": window + 1, "start_block": start_block, "relay": sent.__dict__})
            if not sent.ok:
                return {"included": False, "reason": "flashbots_relay_rejected", "history": history}
            relay_hash = sent.tx_hash or relay_hash
            deadline = start_block + self.args.private_max_blocks
            while not STOP and self.gateway.block_number() <= deadline:
                receipt = self.gateway.receipt(relay_hash) or self.gateway.receipt(local_tx_hash)
                if receipt is not None:
                    status = int(receipt.get("status", 0))
                    return {
                        "included": status == 1,
                        "reason": "included" if status == 1 else "included_but_reverted",
                        "tx_hash": relay_hash,
                        "receipt": {"status": status, "blockNumber": int(receipt.get("blockNumber", 0))},
                        "history": history,
                    }
                latest = self.current_job(force=True)
                if not latest.same_as(job):
                    if sent.method == "eth_sendPrivateTransaction":
                        cancel = self.flashbots.cancel_private_transaction(relay_hash)
                        history.append({"cancel_after_stale": cancel.__dict__})
                    else:
                        history.append({"protect_stale": "will not be included if mint now reverts"})
                    return {"included": False, "reason": "job_changed_before_inclusion", "tx_hash": relay_hash, "history": history}
                time.sleep(self.args.receipt_poll_sec)
        if sent.method == "eth_sendPrivateTransaction":
            cancel = self.flashbots.cancel_private_transaction(relay_hash)
            history.append({"cancel_after_expiry": cancel.__dict__})
        else:
            history.append({"protect_window_ended": True})
        return {"included": False, "reason": "private_submission_windows_expired", "tx_hash": relay_hash, "history": history}


class Handler(BaseHTTPRequestHandler):
    state: ControllerState

    def _json(self, status: int, obj: dict[str, Any]) -> None:
        raw = json.dumps(obj, sort_keys=True).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def _authorized(self) -> bool:
        expected = f"Bearer {self.state.args.controller_token}"
        supplied = self.headers.get("Authorization", "")
        return hmac.compare_digest(supplied.encode(), expected.encode())

    def do_GET(self) -> None:  # noqa: N802
        if not self._authorized():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        try:
            parsed = urllib.parse.urlparse(self.path)
            if parsed.path == "/health":
                self._json(200, self.state.health())
            elif parsed.path == "/job":
                worker = urllib.parse.parse_qs(parsed.query).get("worker", [""])[0]
                self._json(200, self.state.job_status(worker))
            elif parsed.path == "/lease":
                worker = urllib.parse.parse_qs(parsed.query).get("worker", [""])[0]
                if not worker or len(worker) > 128:
                    self._json(400, {"ok": False, "error": "valid worker label required"})
                else:
                    self._json(200, self.state.lease(worker))
            elif parsed.path == "/package":
                package = Path(self.state.args.package_file)
                if not self.state.args.package_file or not package.is_file():
                    self._json(404, {"ok": False, "error": "worker package unavailable"})
                else:
                    raw = package.read_bytes()
                    self.send_response(200)
                    self.send_header("Content-Type", "application/gzip")
                    self.send_header("Content-Length", str(len(raw)))
                    self.send_header("Cache-Control", "no-store")
                    self.end_headers()
                    self.wfile.write(raw)
            elif parsed.path == "/preflight":
                self._json(200, self.state.preflight(require_pin=self.state.args.live_submit))
            else:
                self._json(404, {"ok": False, "error": "not found"})
        except Exception as exc:
            self.state.log("controller_get_error", path=self.path, error=repr(exc))
            self._json(500, {"ok": False, "error": repr(exc)})

    def do_POST(self) -> None:  # noqa: N802
        if not self._authorized():
            self._json(401, {"ok": False, "error": "unauthorized"})
            return
        endpoint = urllib.parse.urlparse(self.path).path
        if endpoint not in {"/candidate", "/checkpoint"}:
            self._json(404, {"ok": False, "error": "not found"})
            return
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= self.state.args.max_body_bytes:
                self._json(413, {"ok": False, "error": "invalid body length"})
                return
            candidate = json.loads(self.rfile.read(length).decode())
            if endpoint == "/checkpoint":
                result = self.state.checkpoint(candidate)
                self._json(200 if result.get("ok") else 409, result)
                return
            status, response = self.state.process_candidate(candidate)
            private = response.get("private_submission") or {}
            # GPU hosts only need an acknowledgement. Full solution, calldata,
            # RPC diagnostics, and relay history remain on the trusted desktop.
            self._json(status, {
                "ok": bool(response.get("ok")),
                "reason": response.get("reason"),
                "duplicate": bool(response.get("duplicate", False)),
                "dry_run": bool(response.get("dry_run", False)),
                "tx_hash": private.get("tx_hash"),
            })
        except (ValueError, KeyError, json.JSONDecodeError) as exc:
            self._json(400, {"ok": False, "error": repr(exc)})
        except Exception as exc:
            self.state.log("candidate_handler_error", error=repr(exc))
            self._json(500, {"ok": False, "error": repr(exc)})

    def log_message(self, fmt: str, *args: Any) -> None:
        return


def parse_args() -> argparse.Namespace:
    load_env()
    p = argparse.ArgumentParser(description="Trusted HTK controller; Flashbots private submission only")
    p.add_argument("--listen-host", default=os.getenv("CONTROLLER_HOST", "127.0.0.1"))
    p.add_argument("--listen-port", type=int, default=int(os.getenv("CONTROLLER_PORT", "8787")))
    p.add_argument("--controller-token", default=os.getenv("CONTROLLER_TOKEN", ""))
    p.add_argument("--transport-ack", default=os.getenv("CONTROLLER_TRANSPORT_ACK", ""))
    p.add_argument("--rpc-url", default=os.getenv("RPC_URL"))
    p.add_argument("--rpc-backup-url", default=os.getenv("RPC_BACKUP_URL", ""))
    p.add_argument("--rpc-timeout", type=int, default=int(os.getenv("RPC_TIMEOUT", "20")))
    p.add_argument("--contract-address", default=os.getenv("CONTRACT_ADDRESS", DEFAULT_CONTRACT))
    p.add_argument("--expected-code-hash", default=os.getenv("EXPECTED_CONTRACT_CODE_HASH", ""))
    p.add_argument("--expected-mint-address", default=os.getenv("EXPECTED_MINT_ADDRESS", DEFAULT_MINT_ADDRESS))
    p.add_argument("--expected-flashbots-auth-address", default=os.getenv("EXPECTED_FLASHBOTS_AUTH_ADDRESS", DEFAULT_FLASHBOTS_AUTH_ADDRESS))
    p.add_argument("--simulation-from", default=os.getenv("SIMULATION_FROM", DEFAULT_MINT_ADDRESS))
    p.add_argument("--fleet-session", default=os.getenv("FLEET_SESSION", "change-me"))
    p.add_argument("--lease-state", default=os.getenv("LEASE_STATE", "state/nonce_leases.json"))
    p.add_argument("--lease-size", type=int, default=int(os.getenv("LEASE_SIZE", "4096")))
    p.add_argument(
        "--cross-worker-reclaim-sec",
        type=float,
        default=float(os.getenv("CROSS_WORKER_RECLAIM_SEC", "1200")),
    )
    p.add_argument("--job-refresh-sec", type=float, default=float(os.getenv("JOB_REFRESH_SEC", "1.0")))
    p.add_argument("--live-submit", action="store_true", default=env_bool("LIVE_SUBMIT"))
    p.add_argument("--yes-live-submit", action="store_true", default=env_bool("YES_LIVE_SUBMIT"))
    p.add_argument("--mint-private-key", default=os.getenv("MINT_PRIVATE_KEY", ""))
    p.add_argument("--flashbots-auth-key", default=os.getenv("FLASHBOTS_AUTH_KEY", ""))
    p.add_argument("--flashbots-relay-url", default=os.getenv("FLASHBOTS_RELAY_URL", "https://relay.flashbots.net"))
    p.add_argument("--flashbots-protect-url", default=os.getenv("FLASHBOTS_PROTECT_URL", "https://rpc.flashbots.net/fast"))
    p.add_argument("--flashbots-timeout", type=int, default=int(os.getenv("FLASHBOTS_TIMEOUT", "20")))
    p.add_argument("--flashbots-fast", action=argparse.BooleanOptionalAction, default=env_bool("FLASHBOTS_FAST", True))
    p.add_argument("--private-max-blocks", type=int, default=int(os.getenv("PRIVATE_MAX_BLOCKS", "25")))
    p.add_argument("--private-windows", type=int, default=int(os.getenv("PRIVATE_WINDOWS", "1")))
    p.add_argument("--receipt-poll-sec", type=float, default=float(os.getenv("RECEIPT_POLL_SEC", "2.0")))
    p.add_argument("--max-fee-gwei", type=float, default=float(os.getenv("MAX_FEE_GWEI", "40")))
    p.add_argument("--priority-fee-gwei", type=float, default=float(os.getenv("PRIORITY_FEE_GWEI", "2")))
    p.add_argument("--max-eth-spend", type=float, default=float(os.getenv("MAX_ETH_SPEND", "0.02")))
    p.add_argument("--gas-fallback", type=int, default=int(os.getenv("GAS_FALLBACK", "140000")))
    p.add_argument("--controller-log", default=os.getenv("CONTROLLER_LOG", "logs/controller.jsonl"))
    p.add_argument("--valid-solution-file", default=os.getenv("VALID_SOLUTION_FILE", "state/valid_solution.json"))
    p.add_argument("--terminal-result-file", default=os.getenv("TERMINAL_RESULT_FILE", "state/candidate_terminal.json"))
    p.add_argument("--solution-history-dir", default=os.getenv("SOLUTION_HISTORY_DIR", "state/solutions"))
    p.add_argument("--package-file", default=os.getenv("PACKAGE_FILE", ""))
    p.add_argument("--worker-active-sec", type=float, default=float(os.getenv("WORKER_ACTIVE_SEC", "120")))
    p.add_argument("--max-body-bytes", type=int, default=int(os.getenv("MAX_BODY_BYTES", "65536")))
    p.add_argument("--preflight-only", action="store_true")
    return p.parse_args()


def validate(args: argparse.Namespace) -> None:
    if not args.rpc_url:
        raise SystemExit("RPC_URL required on trusted controller")
    if len(args.controller_token) < 32:
        raise SystemExit("CONTROLLER_TOKEN must be at least 32 characters")
    if args.fleet_session in {"", "change-me"}:
        raise SystemExit("FLEET_SESSION must be a unique value for this fleet run")
    if args.listen_host not in {"127.0.0.1", "localhost", "::1"} and args.transport_ack != "private-vpn-or-tls":
        raise SystemExit(
            "non-loopback controller requires CONTROLLER_TRANSPORT_ACK=private-vpn-or-tls; "
            "put it behind Tailscale/WireGuard or an HTTPS reverse proxy"
        )
    if args.live_submit != args.yes_live_submit:
        raise SystemExit("live minting requires both LIVE_SUBMIT=1 and YES_LIVE_SUBMIT=1")
    if args.live_submit:
        if not args.mint_private_key or not args.flashbots_auth_key:
            raise SystemExit("MINT_PRIVATE_KEY and FLASHBOTS_AUTH_KEY required for live submit")
        from eth_account import Account  # type: ignore
        mint_address = Account.from_key(args.mint_private_key).address
        auth_address = Account.from_key(args.flashbots_auth_key).address
        if mint_address.lower() != args.expected_mint_address.lower():
            raise SystemExit(f"mint key address {mint_address} does not match EXPECTED_MINT_ADDRESS")
        if auth_address.lower() != args.expected_flashbots_auth_address.lower():
            raise SystemExit(f"Flashbots auth key address {auth_address} does not match EXPECTED_FLASHBOTS_AUTH_ADDRESS")
        if not args.flashbots_relay_url.startswith("https://"):
            raise SystemExit("Flashbots relay URL must use HTTPS")
        if not args.flashbots_protect_url.startswith("https://"):
            raise SystemExit("Flashbots Protect URL must use HTTPS")
    if args.priority_fee_gwei <= 0:
        raise SystemExit("PRIORITY_FEE_GWEI must be > 0")
    if args.package_file and not Path(args.package_file).is_file():
        raise SystemExit("PACKAGE_FILE does not exist")


def main() -> int:
    args = parse_args()
    validate(args)
    state = ControllerState(args)
    if args.preflight_only:
        print(json.dumps(state.preflight_result, indent=2, sort_keys=True))
        return 0
    Handler.state = state
    server = ThreadingHTTPServer((args.listen_host, args.listen_port), Handler)
    server.timeout = 1.0
    state.log(
        "controller_start",
        listen=f"{args.listen_host}:{args.listen_port}",
        live_submit=args.live_submit,
        contract=state.gateway.contract_address,
        mint_address=state.mint_address,
        public_mempool_fallback=False,
    )
    while not STOP:
        server.handle_request()
    server.server_close()
    state.log("controller_stop")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
