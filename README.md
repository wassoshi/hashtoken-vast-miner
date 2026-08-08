# HashToken Vast Miner

Open-source automation for mining HashToken (HTK) with fleets of verified
8× RTX 5090 machines on Vast.ai. The trusted controller runs on your Mac;
Vast workers receive mining jobs but never receive your wallet key, Ethereum
RPC credential, Vast API key, or Flashbots identity key.

Start with [QUICKSTART_MAC.md](QUICKSTART_MAC.md). It is written for someone
who has never used Terminal or Vast.ai before.

## What it automates

- Searches Vast for verified 8× RTX 5090 offers with CUDA 13 or newer.
- Relaxes host reliability down to 90% when needed, but does not relax GPU,
  CUDA, verification, price, disk, duration, or network safety limits.
- Selects the cheapest compliant physical machines first.
- Shows the exact prospective hourly cost and statistical average solve time
  before renting anything.
- Installs and self-tests the CUDA miner on every GPU.
- Replaces an instance that remains below 5/8 healthy workers after its
  startup grace and confirmation period.
- Gives replacements the same logical worker labels so unfinished nonce
  ranges resume from durable checkpoints rather than being skipped.
- Independently verifies every GPU candidate with desktop CPU Keccak and a
  live contract `eth_call` before signing.
- Sends mint transactions privately through Flashbots Protect, with the
  authenticated Flashbots relay as fallback. There is no public-mempool
  fallback.
- Continues mining after a solution. Only `down` stops rentals and charges.

## Important warnings

This program rents real hardware and can spend your Vast balance. Mining is
probabilistic: the estimated solve time is an average, not a deadline or a
guarantee. Difficulty, HTK price, Vast prices, host availability, gas costs,
and relay behavior can change. Preview first, use a dedicated low-balance
mining wallet, and always run `down` when finished.

Never put a seed phrase into this software. Setup asks for the private key of
the dedicated Ethereum address that should receive the mint.

## Quick commands

After completing one-time setup:

```bash
# Read-only price and time estimate; rents nothing
python3 htk_fleet.py preview --gpus 8 --max-instance-dph 5 --max-total-dph 5 --require-full-fleet

# Rent and start one 8-GPU instance
python3 htk_fleet.py up --gpus 8 --max-instance-dph 5 --max-total-dph 5 --require-full-fleet

# Detailed live status
python3 htk_fleet.py status --details

# Live event display; Ctrl-C closes only the display
python3 htk_fleet.py watch

# Destroy this fleet and stop its local processes
python3 htk_fleet.py down --yes-destroy
```

GPU requests are rounded up to complete 8-GPU instances. Without
`--require-full-fleet`, a marketplace shortfall launches the compliant
capacity currently available and reports the shortfall explicitly.

## Validation

See [VALIDATION.md](VALIDATION.md). The CUDA kernel is intentionally included
as source so users can audit the exact endian, padding, extraction, and nonce
logic. Obfuscating or embedding only a binary would not keep the kernel secret
from a determined user and would make compatibility and review worse.

## Security and publishing

Read [SECURITY.md](SECURITY.md) before live use. If you are publishing a fork,
read [GITHUB_UPLOAD.md](GITHUB_UPLOAD.md) and run:

```bash
python3 release_audit.py
```

## License

MIT. See [LICENSE](LICENSE). This software is provided without warranty; see
[DISCLAIMER.md](DISCLAIMER.md).
