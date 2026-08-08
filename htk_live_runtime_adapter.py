#!/usr/bin/env python3
"""
Live-state runtime adapter for the optimized HTK CUDA kernel.

This is deliberately dry-run infrastructure only:
- no private key handling
- no transaction building
- no transaction signing
- no mint() submission

The GPU is treated only as a fast candidate generator. Every surfaced candidate
is verified on the CPU as:

    legacy_keccak256(solution_nonce_bytes32 || prev_hash_bytes32) <= max_value

before any future submitter would be allowed to use it.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

MASK64 = (1 << 64) - 1
MASK32 = (1 << 32) - 1
# The V34/V37 hot gate assumes the first 50 digest bits must be zero.
# This is valid for targets whose first 64-bit big-endian word is <= 0x3fff.
MAX_PREFIX_GATE_TARGET64 = 0x0000000000003FFF


def keccak_256(data: bytes) -> bytes:
    """Ethereum/legacy Keccak-256, not NIST SHA3-256."""
    try:
        from web3 import Web3  # type: ignore
        return bytes(Web3.keccak(data))
    except Exception:
        pass
    try:
        from eth_hash.auto import keccak  # type: ignore
        return bytes(keccak(data))
    except Exception:
        pass
    try:
        from Crypto.Hash import keccak  # type: ignore
        h = keccak.new(digest_bits=256)
        h.update(data)
        return h.digest()
    except Exception as exc:
        raise RuntimeError(
            "Need Ethereum Keccak. Install one of: web3, eth-hash, or pycryptodome."
        ) from exc


def strip_0x(value: str) -> str:
    return value[2:] if value.startswith("0x") else value


def hex32_to_bytes(value: str) -> bytes:
    raw = bytes.fromhex(strip_0x(value))
    if len(raw) != 32:
        raise ValueError(f"expected bytes32 hex, got {len(raw)} bytes")
    return raw


def rol32(value: int, shift: int) -> int:
    value &= MASK32
    return ((value << shift) & MASK32) | (value >> (32 - shift))


def interleave_u64(value: int) -> tuple[int, int]:
    """Split a 64-bit integer into bit-interleaved even/odd 32-bit halves."""
    value &= MASK64
    even = 0
    odd = 0
    for bit in range(32):
        even |= ((value >> (2 * bit)) & 1) << bit
        odd |= ((value >> (2 * bit + 1)) & 1) << bit
    return even & MASK32, odd & MASK32


def deinterleave_u64(even: int, odd: int) -> int:
    """Inverse of interleave_u64()."""
    even &= MASK32
    odd &= MASK32
    value = 0
    for bit in range(32):
        value |= ((even >> bit) & 1) << (2 * bit)
        value |= ((odd >> bit) & 1) << (2 * bit + 1)
    return value & MASK64


def candidate_bytes_from_parts(base_even: int, base_odd: int, packed_id: int) -> bytes:
    """
    Reconstruct bytes32 nonce emitted by write_solution_bi_index32().

    bytes 0..7   = deinterleaved base_even/base_odd, raw little-endian uint64
    bytes 8..15  = deinterleaved packed_id/0, raw little-endian uint64
    bytes 16..31 = zero padding
    """
    first_u64 = deinterleave_u64(base_even, base_odd)
    second_u64 = deinterleave_u64(packed_id, 0)
    return first_u64.to_bytes(8, "little") + second_u64.to_bytes(8, "little") + bytes(16)


def old_kernel_candidate_bytes(base_nonce_part: int, thread_id: int) -> bytes:
    """Old kernel.cu nonce layout for compatibility checks."""
    return (
        (base_nonce_part & MASK64).to_bytes(8, "little")
        + (thread_id & MASK64).to_bytes(8, "little")
        + bytes(16)
    )


def target_words_be32(max_value: int) -> list[int]:
    raw = int(max_value).to_bytes(32, "big")
    return [int.from_bytes(raw[i : i + 4], "big") for i in range(0, 32, 4)]


def verify_solution_cpu(solution_nonce: bytes, prev_hash: bytes, max_value: int) -> tuple[bool, bytes, int]:
    if len(solution_nonce) != 32:
        raise ValueError(f"solution_nonce must be 32 bytes, got {len(solution_nonce)}")
    if len(prev_hash) != 32:
        raise ValueError(f"prev_hash must be 32 bytes, got {len(prev_hash)}")
    digest = keccak_256(solution_nonce + prev_hash)
    digest_int = int.from_bytes(digest, "big")
    return digest_int <= int(max_value), digest, digest_int


@dataclass(frozen=True)
class JobConstants:
    prev_hash: bytes
    max_value: int
    target_words: tuple[int, ...]
    prev_e: tuple[int, int, int, int]
    prev_o: tuple[int, int, int, int]
    fr_e: tuple[int, int, int, int, int]
    fr_o: tuple[int, int, int, int, int]
    target64: int

    @property
    def prev_hash_hex(self) -> str:
        return "0x" + self.prev_hash.hex()

    @property
    def max_value_hex(self) -> str:
        return f"0x{self.max_value:064x}"

    @property
    def supported_by_prefix_gate(self) -> bool:
        return 0 < self.target64 <= MAX_PREFIX_GATE_TARGET64

    def as_jsonable(self) -> dict:
        return {
            "prev_hash_hex": self.prev_hash_hex,
            "max_value_hex": self.max_value_hex,
            "target64_hex": f"0x{self.target64:016x}",
            "target_words_be32": [f"0x{x:08x}" for x in self.target_words],
            "prev_interleaved_even": [f"0x{x:08x}" for x in self.prev_e],
            "prev_interleaved_odd": [f"0x{x:08x}" for x in self.prev_o],
            "first_round_interleaved_even": [f"0x{x:08x}" for x in self.fr_e],
            "first_round_interleaved_odd": [f"0x{x:08x}" for x in self.fr_o],
            "supported_by_prefix_gate": self.supported_by_prefix_gate,
        }


def compute_job_constants(prev_hash: bytes, max_value: int) -> JobConstants:
    """
    Compute constant-memory arrays for live_runtime_kernel.cu.

    The formulas reproduce the first Keccak round specialization for the exact
    HTK message layout: 32-byte nonce || 32-byte prev_hash, Keccak padding at
    lane 8 low bit and lane 16 high bit.
    """
    if len(prev_hash) != 32:
        raise ValueError(f"prev_hash must be 32 bytes, got {len(prev_hash)}")
    if not (0 < int(max_value) < (1 << 256)):
        raise ValueError("max_value must be in 1..2^256-1")

    prev_e: list[int] = []
    prev_o: list[int] = []
    for i in range(4):
        lane = int.from_bytes(prev_hash[i * 8 : (i + 1) * 8], "little")
        e, o = interleave_u64(lane)
        prev_e.append(e)
        prev_o.append(o)

    # Column-parity/theta constants for variable lane0=(XE,XO) and lane1=(YE,YO).
    # Padding: lane8 = 0x01, lane16 = 0x8000000000000000.
    fr_e = [0] * 5
    fr_o = [0] * 5
    fr_e[0] = prev_e[0] ^ rol32(prev_o[2] ^ 0x80000000, 1)
    fr_o[0] = prev_o[0] ^ prev_e[2]
    fr_e[1] = prev_e[1] ^ rol32(prev_o[3], 1)
    fr_o[1] = prev_o[1] ^ prev_e[3]
    fr_e[2] = prev_e[2]
    fr_o[2] = prev_o[2] ^ 0x80000001
    fr_e[3] = prev_e[3] ^ rol32(prev_o[0], 1)
    fr_o[3] = prev_o[3] ^ prev_e[0]
    fr_e[4] = 0x00000001 ^ rol32(prev_o[1], 1)
    fr_o[4] = prev_e[1]

    words = tuple(target_words_be32(max_value))
    target64 = int.from_bytes(int(max_value).to_bytes(32, "big")[:8], "big")
    jc = JobConstants(
        prev_hash=prev_hash,
        max_value=int(max_value),
        target_words=words,
        prev_e=tuple(x & MASK32 for x in prev_e),
        prev_o=tuple(x & MASK32 for x in prev_o),
        fr_e=tuple(x & MASK32 for x in fr_e),
        fr_o=tuple(x & MASK32 for x in fr_o),
        target64=target64,
    )
    if not jc.supported_by_prefix_gate:
        raise ValueError(
            f"target64=0x{target64:016x} is not supported by the V37 50-leading-zero hot gate; "
            "use a full-comparator kernel instead."
        )
    return jc


@dataclass(frozen=True)
class FrozenJobSnapshot:
    ethereum_block_number: int
    prev_hash: bytes
    max_value: int
    max_value_hex: str
    prev_hash_hex: str

    @classmethod
    def load(cls, path: os.PathLike[str] | str) -> "FrozenJobSnapshot":
        data = json.loads(Path(path).read_text())
        prev_hash_hex = data["prev_hash_hex"]
        max_value_hex = data["max_value_hex"]
        return cls(
            ethereum_block_number=int(data.get("ethereum_block_number", 0)),
            prev_hash=hex32_to_bytes(prev_hash_hex),
            max_value=int(max_value_hex, 16),
            max_value_hex=max_value_hex,
            prev_hash_hex=prev_hash_hex,
        )


def fetch_live_job(rpc_url: str, contract_addr: str) -> tuple[bytes, int, int]:
    """Return (prev_hash, max_value, current_block). Read-only RPC only."""
    from web3 import Web3  # type: ignore

    w3 = Web3(Web3.HTTPProvider(rpc_url, request_kwargs={"timeout": 20}))
    abi = [
        {"name": "prev_hash", "type": "function", "stateMutability": "view", "inputs": [], "outputs": [{"type": "bytes32"}]},
        {"name": "max_value", "type": "function", "stateMutability": "view", "inputs": [], "outputs": [{"type": "uint256"}]},
    ]
    contract = w3.eth.contract(Web3.to_checksum_address(contract_addr), abi=abi)
    prev = bytes(contract.functions.prev_hash().call())
    max_value = int(contract.functions.max_value().call())
    block_no = int(w3.eth.block_number)
    return prev, max_value, block_no


class LiveRuntimeKernelRunner:
    """Compile once, update constant memory per live job, launch dry-run rounds."""

    def __init__(self, source_path: os.PathLike[str] | str, arch: str = "sm_120", gpu_id: int = 0) -> None:
        import numpy as np  # noqa: F401
        import pycuda.driver as drv  # type: ignore
        from pycuda.compiler import SourceModule  # type: ignore

        self.drv = drv
        self.np = np
        drv.init()
        self.device = drv.Device(gpu_id)
        self.context = self.device.make_context()
        source = Path(source_path).read_text()
        t0 = time.time()
        self.module = SourceModule(source, options=[f"-arch={arch}", "--maxrregcount=128"], no_extern_c=True)
        self.compile_seconds = time.time() - t0
        self.kernel = self.module.get_function("find_solution_autotune")
        self.validate_kernel = self.module.get_function("validate_autotune_batch")
        self.d_solution = drv.mem_alloc(32)
        self.d_flag = drv.mem_alloc(4)
        self.job: Optional[JobConstants] = None

    def close(self) -> None:
        try:
            self.d_solution.free()
            self.d_flag.free()
        finally:
            self.context.pop()
            self.context.detach()

    def _copy_constant_u32(self, name: str, values: tuple[int, ...] | list[int]) -> None:
        arr = self.np.array([int(v) & MASK32 for v in values], dtype=self.np.uint32)
        ptr, size = self.module.get_global(name)
        if arr.nbytes > size:
            raise ValueError(f"constant {name} size mismatch: {arr.nbytes} > {size}")
        self.drv.memcpy_htod(ptr, arr)

    def set_job(self, prev_hash: bytes, max_value: int) -> JobConstants:
        job = compute_job_constants(prev_hash, max_value)
        self._copy_constant_u32("c_prev_e", job.prev_e)
        self._copy_constant_u32("c_prev_o", job.prev_o)
        self._copy_constant_u32("c_fr_e", job.fr_e)
        self._copy_constant_u32("c_fr_o", job.fr_o)
        self._copy_constant_u32("c_target_be32", job.target_words)
        self.job = job
        return job

    def launch_once(self, base_nonce_u64: int, blocks: int, block_size: int = 256) -> dict:
        if self.job is None:
            raise RuntimeError("set_job(prev_hash, max_value) must be called before launch")
        if block_size != 256:
            raise ValueError("V37 winner was tuned for block_size=256")
        if blocks <= 0:
            raise ValueError("blocks must be positive")

        base_even, base_odd = interleave_u64(base_nonce_u64)
        self.drv.memset_d32(self.d_flag, 0, 1)
        t0 = time.time()
        self.kernel(
            self.d_solution,
            self.np.uint32(base_even),
            self.np.uint32(base_odd),
            self.d_flag,
            block=(block_size, 1, 1),
            grid=(int(blocks), 1, 1),
        )
        self.drv.Context.synchronize()
        seconds = time.time() - t0

        flag = self.np.zeros(1, dtype=self.np.int32)
        solution = bytearray(32)
        self.drv.memcpy_dtoh(flag, self.d_flag)
        has_solution = bool(int(flag[0]))
        result = {
            "base_nonce_u64": int(base_nonce_u64) & MASK64,
            "base_even": int(base_even),
            "base_odd": int(base_odd),
            "blocks": int(blocks),
            "block_size": int(block_size),
            "hashes_searched": int(blocks) * int(block_size) * 2,
            "seconds": seconds,
            "ghs": (int(blocks) * int(block_size) * 2) / seconds / 1e9 if seconds > 0 else None,
            "has_solution": has_solution,
        }
        if has_solution:
            self.drv.memcpy_dtoh(solution, self.d_solution)
            sol = bytes(solution)
            ok, digest, digest_int = verify_solution_cpu(sol, self.job.prev_hash, self.job.max_value)
            result.update(
                {
                    "solution_nonce_hex": sol.hex(),
                    "cpu_verified_full_target": bool(ok),
                    "cpu_digest_hex": digest.hex(),
                    "cpu_digest_int_hex": f"0x{digest_int:064x}",
                    "target_hex": self.job.max_value_hex,
                }
            )
        return result
