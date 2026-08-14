#!/usr/bin/env python3
"""Shared, dependency-light job and nonce-lease primitives."""
from __future__ import annotations

import hashlib
import json
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

MASK64 = (1 << 64) - 1
HASHES_PER_BASE = 1 << 32


def strip_0x(value: str) -> str:
    return value[2:] if isinstance(value, str) and value.startswith("0x") else value


def bytes32(value: str) -> bytes:
    raw = bytes.fromhex(strip_0x(value))
    if len(raw) != 32:
        raise ValueError(f"expected bytes32, got {len(raw)} bytes")
    return raw


@dataclass(frozen=True)
class Job:
    prev_hash: bytes
    max_value: int
    block_number: int

    @property
    def prev_hash_hex(self) -> str:
        return "0x" + self.prev_hash.hex()

    @property
    def max_value_hex(self) -> str:
        return f"0x{self.max_value:064x}"

    @property
    def job_id(self) -> str:
        payload = self.prev_hash + int(self.max_value).to_bytes(32, "big")
        return hashlib.sha256(b"HTK_JOB_V4\x00" + payload).hexdigest()

    def same_as(self, other: "Job") -> bool:
        return self.prev_hash == other.prev_hash and int(self.max_value) == int(other.max_value)

    def as_json(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id,
            "prev_hash": self.prev_hash_hex,
            "max_value": self.max_value_hex,
            "block_number": int(self.block_number),
        }

    @classmethod
    def from_json(cls, data: dict[str, Any]) -> "Job":
        job = cls(
            prev_hash=bytes32(str(data["prev_hash"])),
            max_value=int(str(data["max_value"]), 0),
            block_number=int(data.get("block_number", 0)),
        )
        supplied = data.get("job_id")
        if supplied and supplied != job.job_id:
            raise ValueError("job_id does not match prev_hash/max_value")
        return job


class LeaseAllocator:
    """Persist disjoint ranges and resume abandoned work without nonce gaps.

    Workers checkpoint the first not-yet-searched index inside a lease. A
    replacement using the same slot/GPU label receives that lease immediately
    from the last checkpoint. If no same-label replacement appears, another
    worker may reclaim it after the longer cross-worker timeout. At worst a
    small checkpoint window is searched twice; committed work is never skipped.
    """

    def __init__(
        self,
        state_path: str | Path,
        fleet_session: str,
        lease_size: int = 4096,
        cross_worker_reclaim_sec: float = 1200.0,
    ) -> None:
        if not fleet_session or fleet_session == "change-me":
            raise ValueError("FLEET_SESSION must be a unique non-default value")
        if lease_size <= 0:
            raise ValueError("lease_size must be positive")
        self.path = Path(state_path)
        self.fleet_session = fleet_session
        self.lease_size = int(lease_size)
        self.cross_worker_reclaim_sec = float(cross_worker_reclaim_sec)
        if self.cross_worker_reclaim_sec < 60:
            raise ValueError("cross_worker_reclaim_sec must be at least 60 seconds")
        self.lock = threading.Lock()
        self._state: dict[str, Any] = {}
        self._load()

    def _load(self) -> None:
        if self.path.exists():
            self._state = json.loads(self.path.read_text())
        else:
            self._state = {}

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(self.path.suffix + ".tmp")
        tmp.write_text(json.dumps(self._state, indent=2, sort_keys=True) + "\n")
        tmp.replace(self.path)

    def _seed(self, job: Job) -> int:
        digest = hashlib.sha256(
            b"HTK_LEASE_V4\x00"
            + self.fleet_session.encode("utf-8")
            + b"\x00"
            + job.prev_hash
            + int(job.max_value).to_bytes(32, "big")
        ).digest()
        return int.from_bytes(digest[:8], "little")

    def allocate(self, job: Job, worker_label: str) -> dict[str, Any]:
        with self.lock:
            if self._state.get("job_id") != job.job_id:
                previous_rates = dict(self._state.get("worker_rates", {}))
                self._state = {
                    "job_id": job.job_id,
                    "seed_u64": self._seed(job),
                    "next_offset": 0,
                    "leases_issued": 0,
                    "active_leases": {},
                    "worker_rates": previous_rates,
                    "fleet_session_sha256_8": hashlib.sha256(self.fleet_session.encode()).hexdigest()[:16],
                }
            active: dict[str, dict[str, Any]] = self._state.setdefault("active_leases", {})
            now_ms = int(time.time() * 1000)

            # A restarted/replacement worker with the same stable slot/GPU
            # label always resumes its own unfinished lease first.
            for lease in active.values():
                if str(lease.get("assigned_worker_label")) == str(worker_label):
                    lease["last_checkpoint_ts_ms"] = now_ms
                    self._state["updated_ts_ms"] = now_ms
                    self._save()
                    return self._grant(job, lease, reclaimed=True)

            # Eventually rescue a lease whose original label never returns.
            stale_before = now_ms - int(self.cross_worker_reclaim_sec * 1000)
            stale = [
                lease for lease in active.values()
                if int(lease.get("last_checkpoint_ts_ms", 0)) <= stale_before
            ]
            if stale:
                lease = min(stale, key=lambda item: int(item["lease_number"]))
                previous = str(lease.get("assigned_worker_label", ""))
                lease["previous_worker_label"] = previous
                lease["assigned_worker_label"] = str(worker_label)
                lease["last_checkpoint_ts_ms"] = now_ms
                lease["reclaim_count"] = int(lease.get("reclaim_count", 0)) + 1
                self._state["updated_ts_ms"] = now_ms
                self._save()
                return self._grant(job, lease, reclaimed=True)

            offset = int(self._state["next_offset"])
            if offset + self.lease_size > (1 << 64):
                raise RuntimeError("uint64 base-nonce lease space exhausted for this job")
            start = (int(self._state["seed_u64"]) + offset) & MASK64
            self._state["next_offset"] = offset + self.lease_size
            self._state["leases_issued"] = int(self._state["leases_issued"]) + 1
            lease_number = int(self._state["leases_issued"])
            lease = {
                "lease_number": lease_number,
                "base_start_u64": start,
                "base_count": self.lease_size,
                "committed_index": 0,
                "original_worker_label": str(worker_label),
                "assigned_worker_label": str(worker_label),
                "last_checkpoint_ts_ms": now_ms,
                "reclaim_count": 0,
            }
            active[str(lease_number)] = lease
            self._state["last_worker_label"] = str(worker_label)
            self._state["updated_ts_ms"] = now_ms
            self._save()
            return self._grant(job, lease, reclaimed=False)

    def _grant(self, job: Job, lease: dict[str, Any], reclaimed: bool) -> dict[str, Any]:
        committed = int(lease.get("committed_index", 0))
        total = int(lease["base_count"])
        start = (int(lease["base_start_u64"]) + committed) & MASK64
        return {
            "base_start_u64": f"0x{start:016x}",
            "base_count": total - committed,
            "lease_total_count": total,
            "lease_resume_index": committed,
            "lease_number": int(lease["lease_number"]),
            "reclaimed": bool(reclaimed or int(lease.get("reclaim_count", 0))),
            "original_worker_label": str(lease.get("original_worker_label", "")),
            "job": job.as_json(),
        }

    def checkpoint(
        self,
        job: Job,
        worker_label: str,
        lease_number: int,
        completed_index: int,
    ) -> dict[str, Any]:
        """Commit a gap-free prefix of a lease; reject late/reassigned workers."""
        with self.lock:
            if self._state.get("job_id") != job.job_id:
                return {"ok": False, "reason": "stale_job"}
            active: dict[str, dict[str, Any]] = self._state.setdefault("active_leases", {})
            key = str(int(lease_number))
            lease = active.get(key)
            if lease is None:
                return {"ok": False, "reason": "lease_not_active"}
            if str(lease.get("assigned_worker_label")) != str(worker_label):
                return {
                    "ok": False,
                    "reason": "lease_reassigned",
                    "assigned_worker_label": lease.get("assigned_worker_label"),
                }
            committed = int(lease.get("committed_index", 0))
            completed = int(completed_index)
            total = int(lease["base_count"])
            if not committed <= completed <= total:
                return {
                    "ok": False,
                    "reason": "invalid_completed_index",
                    "committed_index": committed,
                    "lease_total_count": total,
                }
            now_ms = int(time.time() * 1000)
            previous_checkpoint_ms = int(lease.get("last_checkpoint_ts_ms", 0))
            completed_delta = completed - committed
            elapsed_ms = now_ms - previous_checkpoint_ms
            if completed_delta > 0 and elapsed_ms > 0:
                sample_ghs = (
                    float(completed_delta) * float(HASHES_PER_BASE) / (float(elapsed_ms) / 1000.0) / 1e9
                )
                worker_rates: dict[str, dict[str, Any]] = self._state.setdefault("worker_rates", {})
                previous_rate = worker_rates.get(str(worker_label), {})
                old_ghs = previous_rate.get("ghs")
                # Smooth checkpoint jitter while still reacting within a few
                # reports when a rig throttles or recovers.
                ghs = sample_ghs if old_ghs is None else 0.35 * sample_ghs + 0.65 * float(old_ghs)
                worker_rates[str(worker_label)] = {
                    "ghs": ghs,
                    "sample_ghs": sample_ghs,
                    "updated_ts_ms": now_ms,
                    "lease_number": int(lease_number),
                }
            lease["committed_index"] = completed
            lease["last_checkpoint_ts_ms"] = now_ms
            finished = completed == total
            if finished:
                del active[key]
            self._state["updated_ts_ms"] = now_ms
            self._save()
            return {
                "ok": True,
                "lease_number": int(lease_number),
                "committed_index": completed,
                "lease_total_count": total,
                "finished": finished,
            }
