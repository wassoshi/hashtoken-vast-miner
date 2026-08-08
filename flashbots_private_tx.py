#!/usr/bin/env python3
"""Flashbots-only private transaction transport for the trusted controller.

The primary path is Flashbots Protect RPC.  It accepts a normal signed
``eth_sendRawTransaction`` request and forwards transactions containing
calldata privately.  The authenticated relay is retained as a fallback.

The mint transaction is always signed locally by ``MINT_PRIVATE_KEY``.  No
private key is sent to Flashbots or to a Vast host.
"""
from __future__ import annotations

import json
import os
import secrets
import time
from dataclasses import dataclass
from typing import Any, Optional

import requests
from eth_account import Account  # type: ignore
from eth_account.messages import encode_defunct  # type: ignore
from web3 import Web3  # type: ignore


DEFAULT_RELAY_URL = "https://relay.flashbots.net"
DEFAULT_PROTECT_URL = "https://rpc.flashbots.net/fast"


def _compact_json(payload: dict[str, Any]) -> str:
    return json.dumps(payload, separators=(",", ":"), ensure_ascii=False)


def _prefixed_hex(value: bytes) -> str:
    """Return version-independent 0x-prefixed lowercase hex."""
    return "0x" + value.hex().removeprefix("0x")


def flashbots_signature_header(body: str, auth_private_key: str) -> str:
    """Build a relay-compatible ``X-Flashbots-Signature`` header.

    ``HexBytes.hex()`` changed to return non-prefixed text in newer HexBytes
    releases.  The relay signs the *0x-prefixed* Keccak digest string, so the
    prefix is made explicit instead of depending on the installed version.
    """
    acct = Account.from_key(auth_private_key)
    body_hash_hex = _prefixed_hex(bytes(Web3.keccak(text=body)))
    msg = encode_defunct(text=body_hash_hex)
    signature = Account.sign_message(msg, auth_private_key).signature
    sig_hex = _prefixed_hex(bytes(signature))
    recovered = Account.recover_message(msg, signature=signature)
    if recovered.lower() != acct.address.lower():
        raise RuntimeError("local Flashbots signature recovery failed")
    return f"{acct.address}:{sig_hex}"


@dataclass(frozen=True)
class PrivateTxResult:
    ok: bool
    method: str
    relay_url: str
    tx_hash: Optional[str] = None
    response: Optional[dict[str, Any]] = None
    status_code: Optional[int] = None
    error: Optional[str] = None


class FlashbotsPrivateTxClient:
    def __init__(
        self,
        relay_url: str = DEFAULT_RELAY_URL,
        auth_private_key: Optional[str] = None,
        timeout: int = 20,
        protect_url: str = DEFAULT_PROTECT_URL,
    ) -> None:
        self.relay_url = relay_url.rstrip("/")
        self.protect_url = protect_url.rstrip("/")
        self.auth_private_key = auth_private_key or os.getenv("FLASHBOTS_AUTH_KEY")
        self.timeout = int(timeout)
        if not self.auth_private_key:
            self.auth_private_key = Account.create().key.hex()

    @property
    def auth_address(self) -> str:
        return Account.from_key(self.auth_private_key).address

    def _post(
        self,
        url: str,
        payload: dict[str, Any],
        *,
        signed_relay_request: bool,
        allow_json_rpc_error: bool = False,
    ) -> tuple[dict[str, Any], int]:
        body = _compact_json(payload)
        headers = {"Content-Type": "application/json"}
        if signed_relay_request:
            headers["X-Flashbots-Signature"] = flashbots_signature_header(
                body, self.auth_private_key
            )
        response = requests.post(url, data=body, headers=headers, timeout=self.timeout)
        try:
            data = response.json()
        except Exception:
            data = {"raw_text": response.text}
        if response.status_code >= 400:
            raise RuntimeError(f"Flashbots HTTP {response.status_code}: {data}")
        if isinstance(data, dict) and data.get("error") and not allow_json_rpc_error:
            raise RuntimeError(f"Flashbots JSON-RPC error: {data['error']}")
        return data, int(response.status_code)

    def preflight(self) -> dict[str, Any]:
        """Read-only reachability and chain check; sends no transaction."""
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000_000,
            "method": "eth_chainId",
            "params": [],
        }
        data, status = self._post(
            self.protect_url, payload, signed_relay_request=False
        )
        chain_id = int(str(data.get("result")), 16)
        if chain_id != 1:
            raise RuntimeError(
                f"Flashbots Protect returned chain ID {chain_id}, expected Ethereum mainnet"
            )
        return {
            "ok": True,
            "chain_id": chain_id,
            "protect_url": self.protect_url,
            "http_status": status,
            "authenticated_relay_fallback": self.relay_url,
            "auth_address": self.auth_address,
        }

    def authenticated_relay_probe(self) -> dict[str, Any]:
        """Prove the relay accepts this identity without sending a transaction.

        The signed request asks the relay to cancel a cryptographically random,
        nonexistent transaction hash.  A ``false`` result is expected: it means
        there was nothing to cancel.  Reaching that result without an HTTP or
        JSON-RPC error proves the ``X-Flashbots-Signature`` was accepted while
        spending no gas and exposing no mint transaction.
        """
        probe_tx_hash = "0x" + secrets.token_hex(32)
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000_000,
            "method": "eth_cancelPrivateTransaction",
            "params": [{"txHash": probe_tx_hash}],
        }
        data, status = self._post(
            self.relay_url,
            payload,
            signed_relay_request=True,
            allow_json_rpc_error=True,
        )
        error = data.get("error") if isinstance(data, dict) else None
        if error:
            error_text = str(error).lower()
            if "tx not found" not in error_text:
                raise RuntimeError(f"Flashbots JSON-RPC error: {error}")
        return {
            "ok": True,
            "authenticated_header_accepted": True,
            "relay_url": self.relay_url,
            "auth_address": self.auth_address,
            "http_status": status,
            "relay_cancel_result": bool(data.get("result")),
            "relay_response": "tx_not_found" if error else "result",
            "probe_tx_hash": probe_tx_hash,
            "transaction_sent": False,
            "gas_spent": False,
        }

    def _protect_send(self, raw_signed_tx: str) -> PrivateTxResult:
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000_000,
            "method": "eth_sendRawTransaction",
            "params": [raw_signed_tx],
        }
        try:
            data, status = self._post(
                self.protect_url, payload, signed_relay_request=False
            )
            return PrivateTxResult(
                ok=True,
                method="flashbots_protect_eth_sendRawTransaction",
                relay_url=self.protect_url,
                tx_hash=data.get("result"),
                response=data,
                status_code=status,
            )
        except Exception as exc:
            return PrivateTxResult(
                ok=False,
                method="flashbots_protect_eth_sendRawTransaction",
                relay_url=self.protect_url,
                error=repr(exc),
            )

    def _authenticated_relay_send(
        self,
        raw_signed_tx: str,
        current_block: int,
        max_blocks: int,
        fast: bool,
        privacy_hints: Optional[list[str]],
    ) -> PrivateTxResult:
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000_000,
            "method": "eth_sendPrivateTransaction",
            "params": [{
                "tx": raw_signed_tx,
                "maxBlockNumber": hex(int(current_block) + int(max_blocks)),
                "preferences": {
                    "fast": bool(fast),
                    "privacy": {"hints": privacy_hints or ["hash"]},
                },
            }],
        }
        try:
            data, status = self._post(
                self.relay_url, payload, signed_relay_request=True
            )
            return PrivateTxResult(
                ok=True,
                method="eth_sendPrivateTransaction",
                relay_url=self.relay_url,
                tx_hash=data.get("result"),
                response=data,
                status_code=status,
            )
        except Exception as exc:
            return PrivateTxResult(
                ok=False,
                method="eth_sendPrivateTransaction",
                relay_url=self.relay_url,
                error=repr(exc),
            )

    def send_private_transaction(
        self,
        raw_signed_tx: str,
        current_block: int,
        max_blocks: int = 5,
        fast: bool = True,
        privacy_hints: Optional[list[str]] = None,
        refund_address: Optional[str] = None,
        refund_percent: Optional[int] = None,
    ) -> PrivateTxResult:
        del refund_address, refund_percent
        if not raw_signed_tx.startswith("0x"):
            raw_signed_tx = "0x" + raw_signed_tx

        protect = self._protect_send(raw_signed_tx)
        if protect.ok:
            return protect

        fallback = self._authenticated_relay_send(
            raw_signed_tx,
            current_block=current_block,
            max_blocks=max_blocks,
            fast=fast,
            privacy_hints=privacy_hints,
        )
        if fallback.ok:
            response = dict(fallback.response or {})
            response["protect_primary_error"] = protect.error
            return PrivateTxResult(
                **{**fallback.__dict__, "response": response}
            )
        return PrivateTxResult(
            ok=False,
            method="flashbots_protect_then_authenticated_relay",
            relay_url=f"{self.protect_url} -> {self.relay_url}",
            error=f"Protect failed: {protect.error}; relay fallback failed: {fallback.error}",
        )

    def cancel_private_transaction(self, tx_hash: str) -> PrivateTxResult:
        payload = {
            "jsonrpc": "2.0",
            "id": int(time.time() * 1000) % 1_000_000_000,
            "method": "eth_cancelPrivateTransaction",
            "params": [{"txHash": tx_hash}],
        }
        try:
            data, status = self._post(
                self.relay_url, payload, signed_relay_request=True
            )
            return PrivateTxResult(
                ok=bool(data.get("result")),
                method="eth_cancelPrivateTransaction",
                relay_url=self.relay_url,
                tx_hash=tx_hash,
                response=data,
                status_code=status,
            )
        except Exception as exc:
            return PrivateTxResult(
                ok=False,
                method="eth_cancelPrivateTransaction",
                relay_url=self.relay_url,
                tx_hash=tx_hash,
                error=repr(exc),
            )
