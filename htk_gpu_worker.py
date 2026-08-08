#!/usr/bin/env python3
"""Keyless HTK CUDA worker for untrusted Vast hosts.

This file intentionally has no Ethereum RPC, wallet-key, transaction-signing,
or transaction-broadcast code. It only leases work and returns CPU-verified
candidates to the trusted controller.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import ssl
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any

from htk_live_runtime_adapter import LiveRuntimeKernelRunner, verify_solution_cpu
from htk_types import Job, MASK64

STOP = False
FULL_PACKED_BLOCKS = 8_388_608


def _stop(signum, frame):  # noqa: ANN001
    global STOP
    STOP = True


signal.signal(signal.SIGINT, _stop)
signal.signal(signal.SIGTERM, _stop)


def event(name: str, **fields: Any) -> None:
    print(json.dumps({"ts_ms": int(time.time() * 1000), "event": name, **fields}, sort_keys=True), flush=True)


class ControllerClient:
    def __init__(self, base_url: str, token: str, timeout: int, allow_insecure_http: bool) -> None:
        self.base = base_url.rstrip("/")
        self.token = token
        self.timeout = int(timeout)
        parsed = urllib.parse.urlparse(self.base)
        if parsed.scheme not in {"http", "https"}:
            raise ValueError("CONTROLLER_URL must begin with http:// or https://")
        if parsed.scheme == "http" and parsed.hostname not in {"127.0.0.1", "localhost", "::1"} and not allow_insecure_http:
            raise ValueError(
                "refusing non-local plain HTTP controller; use HTTPS/private VPN, or explicitly set "
                "ALLOW_INSECURE_CONTROLLER_HTTP=1 only when the network layer is encrypted"
            )
        if not token:
            raise ValueError("CONTROLLER_TOKEN is required")

    def request(
        self,
        method: str,
        path: str,
        data: dict[str, Any] | None = None,
        accept_error_json: bool = False,
    ) -> dict[str, Any]:
        raw = None if data is None else json.dumps(data, separators=(",", ":")).encode()
        attempt = 0
        endpoint = path.split("?", 1)[0]
        while not STOP:
            req = urllib.request.Request(
                self.base + path,
                data=raw,
                method=method,
                headers={"Authorization": f"Bearer {self.token}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=ssl.create_default_context()) as resp:
                    return json.loads(resp.read().decode())
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")
                try:
                    parsed = json.loads(body)
                except (TypeError, ValueError):
                    parsed = None
                if accept_error_json and isinstance(parsed, dict):
                    return parsed
                if exc.code not in {429, 500, 502, 503, 504}:
                    raise RuntimeError(f"controller HTTP {exc.code}: {body}") from exc
                error_name = f"HTTP_{exc.code}"
            except (urllib.error.URLError, TimeoutError) as exc:
                error_name = type(exc).__name__
            attempt += 1
            delay = min(2 ** min(attempt - 1, 5), 30)
            event(
                "controller_transport_retry",
                endpoint=endpoint,
                attempt=attempt,
                delay_sec=delay,
                error=error_name,
            )
            deadline = time.time() + delay
            while not STOP and time.time() < deadline:
                time.sleep(min(0.25, max(deadline - time.time(), 0.0)))
        raise RuntimeError("worker stopped while waiting for the controller")

    def lease(self, worker_label: str) -> dict[str, Any]:
        q = urllib.parse.urlencode({"worker": worker_label})
        return self.request("GET", f"/lease?{q}")

    def job_status(self, worker_label: str) -> dict[str, Any]:
        q = urllib.parse.urlencode({"worker": worker_label})
        return self.request("GET", f"/job?{q}")

    def submit(self, candidate: dict[str, Any]) -> dict[str, Any]:
        # A discovered value stays in memory and transport failures are retried.
        # Structured controller rejections are returned for the audit log rather
        # than retried as if they were network failures.
        return self.request("POST", "/candidate", candidate, accept_error_json=True)

    def checkpoint(self, progress: dict[str, Any]) -> dict[str, Any]:
        return self.request("POST", "/checkpoint", progress, accept_error_json=True)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Keyless HTK Vast GPU worker")
    p.add_argument("--controller-url", default=os.getenv("CONTROLLER_URL"))
    p.add_argument("--controller-token", default=os.getenv("CONTROLLER_TOKEN", ""))
    p.add_argument("--worker-label", default=os.getenv("WORKER_LABEL", "vast-worker"))
    p.add_argument("--gpu", type=int, default=int(os.getenv("GPU_ID", "0")))
    p.add_argument("--source", default=os.getenv("KERNEL_SOURCE", "live_runtime_kernel.cu"))
    p.add_argument("--arch", default=os.getenv("CUDA_ARCH", "sm_120"))
    p.add_argument("--blocks", type=int, default=int(os.getenv("BLOCKS", str(FULL_PACKED_BLOCKS))))
    p.add_argument("--poll-sec", type=float, default=float(os.getenv("JOB_POLL_SEC", "45.0")))
    p.add_argument(
        "--checkpoint-every",
        type=int,
        default=int(os.getenv("CHECKPOINT_EVERY_ROUNDS", "16")),
        help="commit the completed nonce prefix this many CUDA launches apart",
    )
    p.add_argument("--http-timeout", type=int, default=int(os.getenv("CONTROLLER_TIMEOUT", "15")))
    p.add_argument("--max-runtime-sec", type=float, default=float(os.getenv("MAX_RUNTIME_SEC", "0")))
    p.add_argument("--allow-insecure-controller-http", action="store_true", default=os.getenv("ALLOW_INSECURE_CONTROLLER_HTTP", "0") == "1")
    return p.parse_args()


def validate(args: argparse.Namespace) -> None:
    if not args.controller_url:
        raise SystemExit("CONTROLLER_URL required")
    if not 0 < args.blocks <= FULL_PACKED_BLOCKS:
        raise SystemExit(f"BLOCKS must be 1..{FULL_PACKED_BLOCKS}")
    if args.checkpoint_every <= 0:
        raise SystemExit("CHECKPOINT_EVERY_ROUNDS must be positive")
    forbidden = [name for name in ("PRIVATE_KEY", "MINT_PRIVATE_KEY", "FLASHBOTS_AUTH_KEY", "RPC_URL", "VAST_API_KEY") if os.getenv(name)]
    if forbidden:
        raise SystemExit("refusing to start: secrets/RPC must not be present on a GPU worker: " + ", ".join(forbidden))


def main() -> int:
    args = parse_args()
    validate(args)
    client = ControllerClient(args.controller_url, args.controller_token, args.http_timeout, args.allow_insecure_controller_http)
    source = Path(args.source)
    if not source.is_absolute():
        source = Path(__file__).resolve().parent / source
    runner = LiveRuntimeKernelRunner(source, arch=args.arch, gpu_id=args.gpu)
    start = time.time()
    hashes = 0
    rounds = 0
    pause_reported = False
    event("worker_start", worker=args.worker_label, gpu=args.gpu, blocks=args.blocks, compile_sec=runner.compile_seconds)
    try:
        while not STOP:
            if args.max_runtime_sec > 0 and time.time() - start >= args.max_runtime_sec:
                break
            lease = client.lease(args.worker_label)
            if lease.get("paused"):
                if not pause_reported:
                    event(
                        "mining_paused",
                        worker=args.worker_label,
                        reason=lease.get("reason"),
                    )
                    pause_reported = True
                time.sleep(5)
                continue
            pause_reported = False
            job = Job.from_json(lease["job"])
            runner.set_job(job.prev_hash, job.max_value)
            base = int(lease["base_start_u64"], 0)
            count = int(lease["base_count"])
            lease_number = int(lease["lease_number"])
            resume_index = int(lease.get("lease_resume_index", 0))
            lease_total_count = int(lease.get("lease_total_count", resume_index + count))
            completed_index = resume_index
            last_checkpoint_index = resume_index
            last_poll = time.time()
            event(
                "lease",
                worker=args.worker_label,
                lease_number=lease_number,
                job_id=job.job_id,
                base_start=lease["base_start_u64"],
                base_count=count,
                lease_total_count=lease_total_count,
                resume_index=resume_index,
                reclaimed=bool(lease.get("reclaimed")),
                original_worker_label=lease.get("original_worker_label"),
            )

            def checkpoint_progress() -> bool:
                nonlocal last_checkpoint_index
                if completed_index == last_checkpoint_index:
                    return True
                reply = client.checkpoint({
                    "worker_label": args.worker_label,
                    "job": job.as_json(),
                    "lease_number": lease_number,
                    "completed_index": completed_index,
                })
                if not reply.get("ok"):
                    event(
                        "lease_checkpoint_rejected",
                        worker=args.worker_label,
                        lease_number=lease_number,
                        completed_index=completed_index,
                        reason=reply.get("reason"),
                    )
                    return False
                last_checkpoint_index = completed_index
                event(
                    "lease_checkpoint",
                    worker=args.worker_label,
                    lease_number=lease_number,
                    committed_index=completed_index,
                    lease_total_count=lease_total_count,
                    finished=bool(reply.get("finished")),
                )
                return True

            lease_owned = True
            for offset in range(count):
                if STOP:
                    break
                if args.max_runtime_sec > 0 and time.time() - start >= args.max_runtime_sec:
                    break
                if time.time() - last_poll >= args.poll_sec:
                    status = client.job_status(args.worker_label)
                    last_poll = time.time()
                    if status.get("paused"):
                        checkpoint_progress()
                        event(
                            "mining_paused",
                            worker=args.worker_label,
                            reason=status.get("reason"),
                        )
                        pause_reported = True
                        break
                    latest = Job.from_json(status["job"])
                    if not latest.same_as(job):
                        checkpoint_progress()
                        event("stale_lease_discarded", worker=args.worker_label, old_job=job.job_id, new_job=latest.job_id, unused_bases=count - offset)
                        break
                base_nonce = (base + offset) & MASK64
                result = runner.launch_once(base_nonce_u64=base_nonce, blocks=args.blocks)
                rounds += 1
                hashes += int(result["hashes_searched"])
                # One CUDA launch exhausts this complete 2^32-nonce sub-range.
                # Commit only after it returns, so a killed worker never skips
                # work that was merely assigned but not completed.
                completed_index = resume_index + offset + 1
                if rounds == 1 or rounds % 16 == 0 or result.get("has_solution"):
                    event("round", worker=args.worker_label, job_id=job.job_id, base_nonce=f"0x{base_nonce:016x}", ghs=result.get("ghs"), rounds=rounds, hashes=hashes, found=bool(result.get("has_solution")))
                if (
                    completed_index - last_checkpoint_index >= args.checkpoint_every
                    or result.get("has_solution")
                    or completed_index == lease_total_count
                ):
                    if not checkpoint_progress():
                        lease_owned = False
                        break
                if not result.get("has_solution"):
                    continue
                solution_hex = str(result.get("solution_nonce_hex", ""))
                solution = bytes.fromhex(solution_hex)
                ok, digest, digest_int = verify_solution_cpu(solution, job.prev_hash, job.max_value)
                candidate = {
                    "worker_label": args.worker_label,
                    "gpu": args.gpu,
                    "job": job.as_json(),
                    "base_nonce_u64": f"0x{base_nonce:016x}",
                    "solution_nonce_hex": "0x" + solution.hex(),
                    "digest_hex": "0x" + digest.hex(),
                    "digest_int_hex": f"0x{digest_int:064x}",
                    "cpu_verified": bool(ok),
                }
                if not ok:
                    event("gpu_false_positive", **candidate)
                    continue
                response = client.submit(candidate)
                # Do not persist the solution or full controller diagnostics on an
                # untrusted marketplace host. The trusted controller keeps details.
                event(
                    "candidate_response",
                    worker=args.worker_label,
                    ok=bool(response.get("ok")),
                    reason=response.get("reason"),
                    dry_run=bool(response.get("dry_run")),
                    tx_hash=response.get("tx_hash"),
                )
                break
            if lease_owned:
                # Covers SIGTERM/runtime expiry between periodic commits. It is
                # harmless if the final launch was already checkpointed.
                checkpoint_progress()
    finally:
        runner.close()
    elapsed = max(time.time() - start, 1e-9)
    event("worker_stop", worker=args.worker_label, rounds=rounds, hashes=hashes, elapsed_sec=elapsed, average_ghs=hashes / elapsed / 1e9)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
