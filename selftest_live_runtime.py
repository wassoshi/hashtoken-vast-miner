#!/usr/bin/env python3
"""
GPU self-tests for live_runtime_kernel.cu.

Run this on the RTX 5090 host. It performs no RPC calls, no private-key loading,
and no transaction sending.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from htk_live_runtime_adapter import (
    FrozenJobSnapshot,
    LiveRuntimeKernelRunner,
    candidate_bytes_from_parts,
    compute_job_constants,
    deinterleave_u64,
    interleave_u64,
    keccak_256,
)


def test_constants(snapshot_path: Path) -> None:
    print("[1/5] first-round constant derivation vs frozen snapshot")
    raw = json.loads(snapshot_path.read_text())
    snap = FrozenJobSnapshot.load(snapshot_path)
    jc = compute_job_constants(snap.prev_hash, snap.max_value)
    assert [f"0x{x:08x}" for x in jc.prev_e] == raw["prev_interleaved_even"]
    assert [f"0x{x:08x}" for x in jc.prev_o] == raw["prev_interleaved_odd"]
    assert [f"0x{x:08x}" for x in jc.fr_e] == raw["first_round_interleaved_even"]
    assert [f"0x{x:08x}" for x in jc.fr_o] == raw["first_round_interleaved_odd"]
    assert [f"0x{x:08x}" for x in jc.target_words] == raw["target_words_be32"]
    print("      PASS")


def test_python_nonce_roundtrip() -> None:
    print("[2/5] Python nonce layout roundtrip")
    cases = [
        (0, 0),
        (1, 0),
        (0x1122334455667788, 0x01020304),
        (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF),
    ]
    for base_u64, packed_id in cases:
        base_even, base_odd = interleave_u64(base_u64)
        assert deinterleave_u64(base_even, base_odd) == (base_u64 & ((1 << 64) - 1))
        nonce = candidate_bytes_from_parts(base_even, base_odd, packed_id)
        assert nonce[:8] == (base_u64 & ((1 << 64) - 1)).to_bytes(8, "little")
        assert nonce[16:] == bytes(16)
    print("      PASS")


def test_gpu_nonce_writer(source_path: Path, arch: str) -> None:
    print("[3/5] GPU write_solution_bi_index32 byte layout")
    import pycuda.driver as drv  # type: ignore
    import pycuda.autoinit  # noqa: F401  # type: ignore
    from pycuda.compiler import SourceModule  # type: ignore

    source = source_path.read_text()
    debug_entry = r'''
__global__ void debug_write_solution_adapter(
    unsigned char* __restrict__ d_solution_nonce,
    uint32_t base_even,
    uint32_t base_odd,
    uint32_t packed_id) {
    write_solution_bi_index32(d_solution_nonce, base_even, base_odd, packed_id);
}
'''
    if source.rstrip().endswith('} // extern C'):
        source = source.rsplit('} // extern C', 1)[0] + debug_entry + '\n} // extern C\n'
    elif source.rstrip().endswith('} // extern "C"'):
        source = source.rsplit('} // extern "C"', 1)[0] + debug_entry + '\n} // extern "C"\n'
    else:
        source += '\nextern "C" {\n' + debug_entry + '\n}\n'

    mod = SourceModule(source, options=[f"-arch={arch}", "--maxrregcount=128"], no_extern_c=True)
    kernel = mod.get_function("debug_write_solution_adapter")
    d_solution = drv.mem_alloc(32)
    try:
        cases = [
            (0x0000000000000000, 0),
            (0x1122334455667788, 1),
            (0x1122334455667788, 0x01020304),
            (0xFFFFFFFFFFFFFFFF, 0xFFFFFFFF),
        ]
        for base_u64, packed_id in cases:
            base_even, base_odd = interleave_u64(base_u64)
            expected = candidate_bytes_from_parts(base_even, base_odd, packed_id)
            out = bytearray(32)
            kernel(
                d_solution,
                np.uint32(base_even),
                np.uint32(base_odd),
                np.uint32(packed_id),
                block=(1, 1, 1),
                grid=(1, 1),
            )
            drv.Context.synchronize()
            drv.memcpy_dtoh(out, d_solution)
            if bytes(out) != expected:
                raise AssertionError(
                    f"nonce byte mismatch base={base_u64:016x} packed={packed_id:08x}\n"
                    f"gpu={bytes(out).hex()}\npy ={expected.hex()}"
                )
    finally:
        d_solution.free()
    print("      PASS")


def test_validate_batch(runner: LiveRuntimeKernelRunner, snapshot: FrozenJobSnapshot, cases: int) -> None:
    print("[4/5] runtime-constant GPU final-lane output vs CPU Keccak")
    import pycuda.driver as drv  # type: ignore

    job = runner.set_job(snapshot.prev_hash, snapshot.max_value)
    kernel = runner.validate_kernel
    rng = np.random.default_rng(0x48544B370506)
    base_even = rng.integers(0, 1 << 32, size=cases, dtype=np.uint32)
    base_odd = rng.integers(0, 1 << 32, size=cases, dtype=np.uint32)
    packed_a = rng.integers(0, 1 << 32, size=cases, dtype=np.uint32)
    packed_b = rng.integers(0, 1 << 32, size=cases, dtype=np.uint32)
    halves = np.zeros(cases * 4, dtype=np.uint32)
    candidates = np.zeros(cases * 2, dtype=np.int32)
    arrays = (base_even, base_odd, packed_a, packed_b, halves, candidates)
    allocations = [drv.mem_alloc(a.nbytes) for a in arrays]
    try:
        for alloc, arr in zip(allocations[:4], arrays[:4]):
            drv.memcpy_htod(alloc, arr)
        block = 64
        grid = (cases + block - 1) // block
        kernel(
            allocations[0], allocations[1], allocations[2], allocations[3],
            allocations[4], allocations[5], np.uint32(cases),
            block=(block, 1, 1), grid=(grid, 1, 1),
        )
        drv.Context.synchronize()
        drv.memcpy_dtoh(halves, allocations[4])
        drv.memcpy_dtoh(candidates, allocations[5])

        for index in range(cases):
            for side, packed in enumerate((int(packed_a[index]), int(packed_b[index]))):
                nonce = candidate_bytes_from_parts(int(base_even[index]), int(base_odd[index]), packed)
                digest = keccak_256(nonce + snapshot.prev_hash)
                lane0 = int.from_bytes(digest[:8], "little")
                cpu_even, cpu_odd = interleave_u64(lane0)
                offset = index * 4 + side * 2
                gpu_even = int(halves[offset])
                gpu_odd = int(halves[offset + 1])
                if (gpu_even, gpu_odd) != (cpu_even, cpu_odd):
                    raise AssertionError(
                        f"digest lane mismatch case={index} side={side}: "
                        f"GPU=({gpu_even:08x},{gpu_odd:08x}) "
                        f"CPU=({cpu_even:08x},{cpu_odd:08x})"
                    )
                cpu_prefix_candidate = int(int.from_bytes(digest[:8], "big") <= job.target64)
                gpu_prefix_candidate = int(candidates[index * 2 + side])
                if gpu_prefix_candidate != cpu_prefix_candidate:
                    raise AssertionError(
                        f"candidate flag mismatch case={index} side={side}: "
                        f"GPU={gpu_prefix_candidate} CPU={cpu_prefix_candidate}"
                    )
    finally:
        for alloc in allocations:
            alloc.free()
    print(f"      PASS ({cases} random A/B pairs)")


def test_real_kernel_dry_launch(runner: LiveRuntimeKernelRunner) -> None:
    print("[5/5] runtime live kernel dry launch, no tx")
    result = runner.launch_once(base_nonce_u64=0x1122334455667788, blocks=16)
    print(f"      PASS dry launch completed; solution_found_flag={int(result['has_solution'])}")
    print("      Note: flag=0 is normal at real difficulty for such a tiny launch.")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", default="live_runtime_kernel.cu")
    parser.add_argument("--snapshot", default="frozen/job_snapshot.json")
    parser.add_argument("--arch", default="sm_120")
    parser.add_argument("--gpu", type=int, default=0)
    parser.add_argument("--cases", type=int, default=64)
    args = parser.parse_args()

    root = Path(__file__).resolve().parent
    source = (root / args.source).resolve()
    snapshot_path = (root / args.snapshot).resolve()
    snapshot = FrozenJobSnapshot.load(snapshot_path)

    test_constants(snapshot_path)
    test_python_nonce_roundtrip()
    test_gpu_nonce_writer(source, args.arch)
    runner = LiveRuntimeKernelRunner(source, arch=args.arch, gpu_id=args.gpu)
    try:
        print(f"      compile_seconds={runner.compile_seconds:.3f}")
        test_validate_batch(runner, snapshot, args.cases)
        test_real_kernel_dry_launch(runner)
    finally:
        runner.close()
    print("ALL LIVE RUNTIME ADAPTER TESTS PASSED")


if __name__ == "__main__":
    main()
