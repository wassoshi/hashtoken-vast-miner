# Beginner Mac setup

Follow the sections in order. Do not rent GPUs until the read-only preview
shows a price you accept.

## 1. Prepare a dedicated Ethereum wallet

Create a new Ethereum address used only for HTK mining. Put only enough ETH in
it for mint transaction gas. Do not use your main wallet.

You will need that address's raw private key during setup. This is a 32-byte
hexadecimal secret, usually beginning with `0x`. It is not the wallet password
and it is not the 12- or 24-word recovery phrase. Use only your wallet
provider's official instructions to export it.

Never send the private key or recovery phrase to another person, paste it into
chat, publish it on GitHub, or store it on a Vast machine.

## 2. Create and fund a Vast.ai account

1. Open [Vast.ai](https://vast.ai/) and create an account.
2. Verify the email address from the message Vast sends you. Vast requires
   email verification before renting.
3. Sign in and open **Billing**.
4. Choose **Add Credit** and fund the account.
5. Enable account two-factor authentication for better account security.

Do not guess how much credit a full mining run needs. The miner's `preview`
command shows the live hourly rate. Fund the intended number of hours plus a
margin. When the Vast balance reaches zero, instances may stop while storage
can remain billable, so always destroy rentals with `down`.

Official references: [Vast quickstart](https://docs.vast.ai/guides/get-started/quickstart)
and [Vast billing](https://docs.vast.ai/guides/reference/billing).

## 3. Create a Vast API key

1. In Vast, open **Keys**, then **API Keys**.
2. Click **New** or **Create API Key**.
3. Name it `hashtoken-miner-mac`.
4. For a scoped key, enable:
   - **User: Read and Write** — required to read/create the reusable template.
   - **Instances: Read and Write** — required to rent, inspect, replace, and
     destroy this fleet.
   - **Miscellaneous: Enabled** — required to search marketplace offers.
5. Leave **Billing/Earning** permissions disabled; the miner does not need
   them.
6. Do not require per-request 2FA on this automation key.
7. Create the key and copy it immediately. Vast displays it only once.

Keep it temporarily in a local password manager. Setup stores it in an
owner-only file on the Mac. Official reference:
[Vast API keys](https://docs.vast.ai/guides/reference/api-keys).

## 4. Create an Alchemy Ethereum Mainnet RPC URL

1. Create an account at [Alchemy](https://www.alchemy.com/).
2. In the Alchemy dashboard, open **Apps** and choose **Create new app**.
3. Name it `HashToken Miner`.
4. Enable the **Ethereum** chain and select **Mainnet**.
5. Open the app's **Endpoints** page.
6. Copy the HTTPS endpoint. It looks like
   `https://eth-mainnet.g.alchemy.com/v2/...`.

That full URL is a credential. Never publish it. If it has been pasted into a
public place, rotate/delete the Alchemy key and create a new one before live
use.

Official references: [create an Alchemy API key](https://www.alchemy.com/docs/create-an-api-key)
and [Ethereum API quickstart](https://www.alchemy.com/docs/reference/ethereum-api-quickstart).

## 5. Install Python 3.12 on the Mac

The release is validated with Python 3.12. Download a Python 3.12 macOS
64-bit universal2 installer from the official
[Python macOS downloads](https://www.python.org/downloads/macos/) page. Open
the downloaded `.pkg` and follow the installer.

Open Terminal using Spotlight: press Command-Space, type `Terminal`, and press
Return. Apple's Terminal guide is
[here](https://support.apple.com/guide/terminal/welcome/mac).

Check Python:

```bash
python3.12 --version
```

It should print `Python 3.12.x`.

## 6. Download and enter the miner folder

Download the repository ZIP from GitHub and double-click it in Finder. The
folder will usually be named `hashtoken-vast-miner-main`.

In Terminal, type `cd ` including the space, drag the extracted folder from
Finder into the Terminal window, and press Return. This avoids typing the path.

Confirm the folder:

```bash
pwd
ls README.md htk_fleet.py
```

## 7. Run one-time setup

Run:

```bash
bash setup_mac.sh
```

The script creates an isolated Python environment, installs the desktop
dependencies, and starts secure interactive setup.

Setup asks for:

1. **Ethereum mainnet RPC URL** — paste the Alchemy HTTPS endpoint and press
   Return. This field is visible.
2. **HTK mint-wallet private key** — first copy the dedicated wallet's private
   key, then press Command-V once and Return. This is a hidden field: Terminal
   deliberately shows no dots, stars, or characters.
3. **Vast API key** — if it was not found in the official Vast CLI location,
   copy it, press Command-V once and Return. This is also hidden.
4. Review the derived mint address, contract, live bytecode hash, and
   Flashbots identity. Confirm the derived mint address is your dedicated
   wallet.
5. At the final prompt, type exactly `yes` and press Return.

The secrets are saved to `.htk_fleet.env` with owner-only permissions. They
are never copied into the worker package.

If Command-V pastes `python3 htk_fleet.py setup`, your clipboard contains that
old command rather than the key. Copy the correct value again. Do not use
`pbpaste`, `echo`, screenshots, or chat to diagnose a private key.

## 8. Test Flashbots without sending a transaction

Run:

```bash
python3 htk_fleet.py flashbots-auth-check
```

This sends a signed cancellation query for a random nonexistent transaction.
It sends no Ethereum transaction, cannot mint, and spends no gas. A successful
result proves that the current Flashbots identity signature is accepted.

## 9. Preview one small fleet

Run:

```bash
python3 htk_fleet.py preview --gpus 8 --max-gpu-dph 0.625 --max-total-dph 5 --require-full-fleet
```

Preview is read-only. It does not rent anything. Read these lines carefully:

- GPUs that will be rented
- exact selected instance rent per hour
- estimated average time
- estimated compute per HTK
- marketplace shortfall, if any

The time is a statistical average. A result can arrive much earlier or much
later.

## 10. Start the one-instance test

If the preview price is acceptable:

```bash
python3 htk_fleet.py up --gpus 8 --max-gpu-dph 0.625 --max-total-dph 5 --require-full-fleet
```

The program asks you to type `yes` before it rents. Worker installation can
take several minutes. PyCUDA compilation may appear quiet while a wheel is
building. Each host receives a startup grace period; the miner will not hash
until all-GPU CUDA/nonce/Keccak self-tests pass.

## 11. Watch from a second Terminal window

Open a second Terminal window. Enter the same folder by typing `cd ` and
dragging it from Finder, then run:

```bash
source .venv-controller/bin/activate
python3 htk_fleet.py watch
```

For a snapshot with every instance:

```bash
python3 htk_fleet.py status --details
```

`STARTING` with 0/4 or 0/8 can be normal during installation. `OK` means all
cards in that rig are reporting. After the startup grace, a rig with a missing
worker or sustained low per-card hashrate is rebooted up to two times. If it
still does not recover, a same-size compliant replacement is sought.

Pressing Ctrl-C in `watch` closes only the display. It does not stop mining or
billing.

## 12. Stop mining and charges

Run this from either Terminal:

```bash
python3 htk_fleet.py down --yes-destroy
python3 htk_fleet.py status
```

Status should show the controller, tunnel, and repair guard stopped, with zero
current billable fleet GPUs and `$0.00` current hourly cost. You can also check
the Vast Instances page. An unrelated instance that is not recorded in this
fleet's ledger is intentionally left alone.

## 13. Scale only after the small test

The only required scaling change is `--gpus`. For example:

```bash
python3 htk_fleet.py preview --gpus 240
python3 htk_fleet.py up --gpus 240
```

The planner finds the cheapest exact mix of four- and eight-GPU rigs. If the
marketplace cannot supply all requested GPUs and `--require-full-fleet` is
omitted, preview and launch use the safe partial fleet and report it. The
repair guard rescans automatically every 60 seconds until the requested GPU
capacity is reached. Pending slot shapes are flexible, so one 8-card offer can
replace two absent 4-card placeholders. Healthy working rentals are not
replaced merely because a cheaper offer appears.

## Common problems

- **`No module named numpy` while installing PyCUDA:** the production worker
  bootstrap installs NumPy first. If manually testing, install NumPy first,
  then use `--no-build-isolation` for PyCUDA.
- **0/8 during the first minutes:** check `status --details`; compilation and
  the all-GPU self-test must finish first.
- **Vast says Connecting:** allow the startup grace. If it never becomes
  healthy, the repair guard replaces it after confirmation.
- **Flashbots check says `tx not found`:** for the authentication probe this is
  expected; it means the signed request reached relay lookup.
- **You manually deleted a Vast instance:** the repair guard may replace it
  while the fleet is running. Use `down --yes-destroy` to stop the fleet.
- **Mac closes or loses Internet:** Vast GPU processes may keep hashing, but
  they cannot receive jobs/candidates reliably without the desktop controller.
  Billing continues. Keep the Mac awake, connected, and running.
