# HashToken Vast Miner

Open-source automation for mining HashToken (HTK) with fleets of verified
4x and 8x RTX 5090 machines on Vast.ai. The trusted controller runs locally;
Vast workers receive mining jobs but never receive your wallet key, Ethereum
RPC credential, Vast API key, or Flashbots identity key.

Start with [QUICKSTART_MAC.md](QUICKSTART_MAC.md). It is written for someone
who has never used Terminal or Vast.ai before.

## What it automates

- Searches Vast for verified 4x and 8x RTX 5090 offers with CUDA 13 or newer.
- Relaxes host reliability down to 90% when needed, but does not relax GPU,
  CUDA, verification, price, disk, duration, or network safety limits.
- Selects the cheapest exact-capacity mix with at most one offer per physical machine.
- Keeps rescanning every 60 seconds when the initial marketplace cannot fill
  the requested GPU capacity. Outstanding capacity is shape-flexible: for
  example, two missing 4-card slots may be satisfied by one cheaper 8-card rig.
- Never replaces a healthy working rental for price optimization; marketplace
  re-planning applies only to missing capacity and failed rigs.
- Shows the exact prospective hourly cost and statistical average solve time
  before renting anything.
- Installs and self-tests the CUDA miner on every GPU.
- Requires every card in a rig to report, and monitors fresh measured hashrate
  per card. An unhealthy rig is rebooted up to two times before its capacity
  is returned to the flexible replacement planner.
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
python3 htk_fleet.py preview --gpus 8 --max-gpu-dph 0.625 --max-total-dph 5 --require-full-fleet

# Rent and start one 8-GPU instance
python3 htk_fleet.py up --gpus 8 --max-gpu-dph 0.625 --max-total-dph 5 --require-full-fleet

# Detailed live status
python3 htk_fleet.py status --details

# Live event display; Ctrl-C closes only the display
python3 htk_fleet.py watch

# Add 8 GPUs while the current fleet keeps mining
python3 htk_fleet.py add-slot --count 1 --gpus-per-rig 8

# Change the caps used for missing capacity and future replacements
python3 htk_fleet.py set-price-caps --max-gpu-dph 0.625 --max-total-dph 20

# Change the preferred host reliability and hard fallback floor
python3 htk_fleet.py set-reliability --preferred-reliability 0.99 --reliability-floor 0.90

# Forget historical failed-host exclusions (does not touch active rentals)
python3 htk_fleet.py reset-blacklist --yes-reset

# Destroy this fleet and stop its local processes
python3 htk_fleet.py down --yes-destroy
```

GPU requests are rounded up to a multiple of four. The planner may combine
4-card and 8-card rigs, and the price ceiling is applied per GPU. Without
`--require-full-fleet`, a marketplace shortfall launches the compliant
capacity currently available, reports the shortfall explicitly, and continues
searching automatically until the target is reached or you stop the fleet.

## Managing a running fleet

The fleet target can be changed without stopping the controller or healthy GPU
workers. `add-slot` adds either 4 or 8 GPUs per requested logical slot. The
repair guard then chooses the cheapest compliant 4-card/8-card combination for
the total missing capacity, so an 8-GPU addition may be fulfilled by one 8-card
rig or two 4-card rigs. If no compliant offer is available, the capacity stays
pending and the guard searches again every 60 seconds.

```bash
# Add 16 GPUs to the target and keep the existing fleet-wide cap
python3 htk_fleet.py add-slot --count 2 --gpus-per-rig 8

# Add 8 GPUs and raise the fleet-wide cap in the same operation
python3 htk_fleet.py add-slot --count 1 --gpus-per-rig 8 --max-total-dph 25

# Remove one logical slot from the target and destroy only that rental
python3 htk_fleet.py disable-slot 3

# Apply new limits to missing capacity and future replacement rentals
python3 htk_fleet.py set-price-caps --max-gpu-dph 0.55 --max-total-dph 25

# Adjust reliability used by subsequent marketplace searches
python3 htk_fleet.py set-reliability --preferred-reliability 0.98 --reliability-floor 0.94

# Run the health/recovery cycle immediately instead of waiting for its cadence
python3 htk_fleet.py repair-now

# Restart only the trusted controller after a local configuration change
python3 htk_fleet.py restart-controller
```

Interactive commands ask for confirmation unless their corresponding `--yes-*`
flag is supplied. Raising or lowering price and reliability limits does not
replace a healthy active rental. Those settings apply when filling missing GPU
capacity or replacing a rig that failed health checks.

`status --details` reports the worker count and fresh measured aggregate and
per-card hashrate for each rig. A rig with missing workers or sustained
per-card hashrate below `--min-hashrate-ratio` of `--assumed-ghs` is rebooted
twice, with a grace period after each attempt. If it is still unhealthy, the
rig is destroyed and its GPU capacity is returned to the mixed-size planner.

The repair guard remembers unavailable offers and previously used physical
hosts to avoid immediate failure loops. `reset-blacklist` clears those
historical exclusions while leaving active rentals untouched.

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
