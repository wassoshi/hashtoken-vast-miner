# Validation record

## Preserved CUDA implementation

- `live_runtime_kernel.cu` SHA-256:
  `945414597dced3b666ea6af8dddacdaae2af397f8c5185367d05fad9f1504097`
- `htk_live_runtime_adapter.py` SHA-256:
  `5289451f27f694cd930c147d7933b6052ad648426d512281b3c07189033d281f`

The public-wallet adaptation does not alter the kernel, nonce encoding,
Keccak padding, digest extraction, or runtime adapter.

## GPU and bootstrap evidence

- A synthetic 8× RTX 5090 end-to-end run passed all checks at about 57.3 GH/s
  and found its configured winner after 624.95 seconds. Exact value, digest,
  target, calldata, and positive/negative EVM controls are retained in
  `VALIDATED_8GPU_FINAL_REPORT.json`.
- A live Python 3.12 Vast host built PyCUDA 2026.1 successfully after installing
  NumPy 2.5.1 first and using `--no-build-isolation`. The build took 61.282
  seconds; details are in `PYCUDA_LIVE_BOOTSTRAP_TEST.json`.
- The launcher runs the exact CUDA/nonce/Keccak self-test on every GPU and
  refuses to mine if any GPU fails.

## Local end-to-end evidence

`NO_COST_VALIDATION_REPORT.json` records a passing disposable local test of:

- the known CUDA winner and one-bit negative control;
- CPU Keccak verification;
- exact `mint(bytes32)` calldata;
- live controller candidate handling;
- signed transaction execution in a local PyEVM chain;
- Flashbots Protect primary behavior;
- authenticated-relay fallback and corrected signature header;
- continuous mining after inclusion;
- two-reboot unhealthy-rig replacement, healthy-rig retention, and durable
  nonce checkpoint resumption.

Run it yourself without Vast or mainnet cost:

```bash
bash run_no_cost_validation.sh
```

## Test suite

The public release runs 79 unit tests. They cover known vectors, lease
continuity, cross-worker reclaim, stale-owner rejection, hard Vast constraints,
mixed 4x/8x exact-capacity planning, per-card price caps, partial marketplace
fills, launch cleanup, 404 teardown, reboot-first recovery, second-failure
replacement, sustained per-card hashrate checks,
secret isolation, Flashbots authentication behavior, continuous mining, and
the absence of a pinned personal wallet in the public controller.

No software test can guarantee a future mainnet inclusion or profit. Vast,
Ethereum, Flashbots, and the HTK contract are external systems whose state can
change. Setup therefore re-reads mainnet chain ID, contract bytecode hash,
selector, current job, and private transport before saving configuration.
