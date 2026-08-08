# Security model

## Secrets that stay on the trusted Mac

- Ethereum RPC URL
- mint-wallet private key
- Vast API key
- generated Flashbots identity private key
- controller master state and candidate audit records

Vast workers receive only a random scoped controller token, controller URL,
package checksum, logical slot, and public mining job data. Worker source has
no transaction signing or broadcasting code.

## Required operator practices

- Use a dedicated low-balance mining wallet, not a main wallet.
- Never enter a seed phrase. The software needs only the dedicated address's
  private key.
- Keep `.htk_fleet.env` local. It is owner-readable only and ignored by Git.
- Rotate any RPC/API/private key that was pasted into chat, a screenshot, an
  issue, a commit, or another public place.
- Give the Vast API key only the User Read/Write, Instances Read/Write, and
  Misc permissions needed by the miner. Billing/Earning permissions are not
  required.
- Keep the Mac awake and network-connected during a fleet run.
- Always run `down --yes-destroy` and verify the Vast Instances page when done.

## Transaction path

Every GPU positive is recomputed with independent CPU Keccak and checked with
the live HTK contract via `eth_call`. Only then does the trusted controller
sign exact `mint(bytes32)` calldata. Flashbots Protect is primary and the
authenticated Flashbots relay is fallback. The controller deliberately has no
public-mempool fallback.

The configured `MAX_ETH_SPEND` and fee caps limit the worst-case gas amount the
controller will sign. They do not cap Vast rental charges; preview and the
Vast limits do that separately.

## Publishing and logs

Do not publish `.htk_fleet.env`, `state/`, `.venv-controller/`, logs,
screenshots of setup, or copied Terminal output containing credentials. Run
`python3 release_audit.py` before publishing a fork.

Solution and controller logs can contain transaction hashes, wallet addresses,
instance IDs, and mining values. They should be treated as private operational
records even though they should not contain private keys.

## Kernel visibility

The CUDA kernel is source-visible by design. A distributed cubin or PTX can be
extracted and reverse-engineered, so bundling only compiled code would provide
obscurity rather than secrecy while making audits and GPU compatibility worse.

## Reporting a vulnerability

Do not open a public issue containing a private key, API key, RPC URL, wallet
recovery phrase, or unredacted run archive. Revoke/rotate the credential first,
then report only the minimal redacted reproduction.
