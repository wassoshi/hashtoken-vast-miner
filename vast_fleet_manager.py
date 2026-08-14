#!/usr/bin/env python3
"""Budget-guarded Vast.ai API manager for 4x/8x RTX 5090 HTK workers.

Search/list are read-only. Renting, remote execution, and destruction each
require two explicit command-line gates. Instance IDs created by this tool are
written immediately to a ledger; destroy only accepts IDs from that ledger.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import shlex
import ssl
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

API = "https://console.vast.ai"


class VastApiError(RuntimeError):
    def __init__(self, method: str, path: str, status: int, body: str) -> None:
        self.method = method
        self.path = path
        self.status = int(status)
        self.body = body
        super().__init__(f"Vast API {method} {path} returned HTTP {status}: {body}")


def tls_context() -> ssl.SSLContext:
    """Use the venv's certifi bundle on macOS, with a system-CA fallback."""
    try:
        import certifi  # type: ignore
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def canonical(data: Any) -> bytes:
    return json.dumps(data, sort_keys=True, separators=(",", ":")).encode()


def digest(data: Any) -> str:
    return hashlib.sha256(canonical(data)).hexdigest()


def write_json(path: str | Path, data: Any) -> None:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(target.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(target)


class VastApi:
    def __init__(self, api_key: str, timeout: int = 30) -> None:
        if not api_key:
            raise ValueError("VAST_API_KEY is required in your local environment")
        self.key = api_key
        self.timeout = int(timeout)

    def call(self, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
        raw = None if payload is None else canonical(payload)
        for attempt in range(4):
            req = urllib.request.Request(
                API + path,
                data=raw,
                method=method,
                headers={"Authorization": f"Bearer {self.key}", "Content-Type": "application/json"},
            )
            try:
                with urllib.request.urlopen(req, timeout=self.timeout, context=tls_context()) as resp:
                    body = resp.read().decode()
                    return json.loads(body) if body else {"success": True}
            except urllib.error.HTTPError as exc:
                body = exc.read().decode(errors="replace")
                retryable = exc.code == 429 or 500 <= exc.code < 600
                if retryable and attempt < 3:
                    retry_after = exc.headers.get("Retry-After") if exc.headers else None
                    delay = float(retry_after) if retry_after and retry_after.isdigit() else float(2 ** attempt)
                    time.sleep(min(max(delay, 0.5), 8.0))
                    continue
                raise VastApiError(method, path, exc.code, body) from exc
        raise AssertionError("unreachable Vast API retry loop")

    def search(self, payload: dict[str, Any]) -> list[dict[str, Any]]:
        data = self.call("POST", "/api/v0/bundles", payload)
        offers = data.get("offers", [])
        if isinstance(offers, dict):
            offers = [offers]
        if not isinstance(offers, list):
            raise RuntimeError("unexpected Vast search response: offers is not a list")
        return [dict(item) for item in offers]

    def create(self, offer_id: int, payload: dict[str, Any]) -> dict[str, Any]:
        return self.call("PUT", f"/api/v0/asks/{int(offer_id)}", payload)

    def create_template(self, payload: dict[str, Any]) -> dict[str, Any]:
        return self.call("POST", "/api/v0/template", payload)

    def instances(self) -> dict[str, Any]:
        return self.call("GET", "/api/v1/instances")

    def all_instances(self) -> list[dict[str, Any]]:
        """Return every current account instance across Vast's 25-item pages."""
        instances: list[dict[str, Any]] = []
        after_token = ""
        for page in range(100):
            query: dict[str, str | int] = {
                "limit": 25,
                "select_cols": json.dumps(
                    ["id", "label", "actual_status", "cur_state", "num_gpus", "dph_total"]
                ),
            }
            if after_token:
                query["after_token"] = after_token
            path = "/api/v1/instances?" + urllib.parse.urlencode(query)
            data = self.call("GET", path)
            page_items = data.get("instances", [])
            if not isinstance(page_items, list):
                raise RuntimeError("unexpected Vast instances response")
            instances.extend(dict(item) for item in page_items)
            after_token = str(data.get("next_token") or "")
            if not after_token:
                return instances
            time.sleep(1.05)
        raise RuntimeError("Vast instances pagination exceeded 100 pages")

    def execute(self, instance_id: int, command: str) -> dict[str, Any]:
        return self.call("PUT", f"/api/v0/instances/command/{int(instance_id)}", {"command": command})

    def destroy(self, instance_id: int) -> dict[str, Any]:
        return self.call("DELETE", f"/api/v0/instances/{int(instance_id)}")

    def reboot(self, instance_id: int) -> dict[str, Any]:
        """Restart an instance container while retaining its Vast GPU priority."""
        return self.call("PUT", f"/api/v0/instances/reboot/{int(instance_id)}/")


def price_of(offer: dict[str, Any]) -> float:
    for key in ("dph_total", "dph_total_adj"):
        if offer.get(key) is not None:
            return float(offer[key])
    search = offer.get("search") or {}
    if search.get("totalHour") is not None:
        return float(search["totalHour"])
    raise ValueError(f"offer {offer.get('id')} has no recognized hourly price")


def offer_id(offer: dict[str, Any]) -> int:
    return int(offer.get("id") or offer.get("ask_contract_id"))


def is_unavailable_ask_error(exc: BaseException) -> bool:
    """Return true only when Vast says a marketplace ask disappeared.

    Search results can briefly retain an ask after another renter consumed it.
    This condition is safe to recover from by excluding that physical machine
    and selecting another compliant offer. Other rental failures remain fatal.
    """
    current: BaseException | None = exc
    seen: set[int] = set()
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        if isinstance(current, VastApiError) and "no_such_ask" in current.body.lower():
            return True
        if "no_such_ask" in str(current).lower():
            return True
        current = current.__cause__ or current.__context__
    return False


def record_unavailable_offer(
    ledger: dict[str, Any],
    offer: dict[str, Any],
    *,
    slot: int,
    error: BaseException,
    phase: str,
) -> dict[str, Any]:
    """Persist an unavailable ask so later searches do not select it again."""
    record = {
        "slot": int(slot),
        "offer_id": int(offer["offer_id"]),
        "machine_id": int(offer.get("machine_id", 0)),
        "dph_total": float(offer.get("dph_total", 0)),
        "phase": str(phase),
        "error": repr(error),
        "detected_utc": datetime.now(timezone.utc).isoformat(),
    }
    unavailable = ledger.setdefault("unavailable_offers", [])
    if not any(int(item.get("offer_id", 0)) == record["offer_id"] for item in unavailable):
        unavailable.append(record)
    ledger["failed_slot"] = int(slot)
    ledger["failure_response"] = repr(error)
    return record


def allowed_gpu_counts(args: argparse.Namespace) -> tuple[int, ...]:
    configured = getattr(args, "allowed_gpu_counts", None) or (4, 8)
    values = tuple(sorted({int(value) for value in configured}))
    if not values or any(value not in {4, 8} for value in values):
        raise ValueError("allowed GPU counts must contain 4, 8, or both")
    return values


def requested_gpu_count(args: argparse.Namespace) -> int:
    requested = getattr(args, "requested_gpus", None)
    return int(requested if requested is not None else int(getattr(args, "instances", 0)) * 8)


def max_gpu_dph(args: argparse.Namespace) -> float:
    configured = getattr(args, "max_gpu_dph", None)
    if configured is not None:
        return float(configured)
    # Read old callers and state safely during migration.
    return float(getattr(args, "max_instance_dph", 5.0)) / 8.0


def selected_gpu_count(offers: list[dict[str, Any]]) -> int:
    return sum(int(offer.get("num_gpus", 0)) for offer in offers)


def search_payload(args: argparse.Namespace) -> dict[str, Any]:
    gpu_counts = allowed_gpu_counts(args)
    return {
        "limit": int(args.limit),
        "type": "on-demand",
        "verified": {"eq": True},
        "rentable": {"eq": True},
        "rented": {"eq": False},
        # Vast documentation currently shows both raw spellings. Accept either
        # while the local compliance gate still enforces exactly RTX 5090.
        "gpu_name": {"in": ["RTX_5090", "RTX 5090"]},
        "num_gpus": {"in": list(gpu_counts)},
        "reliability": {"gte": float(args.min_reliability)},
        "cuda_max_good": {"gte": float(args.min_cuda)},
        "duration": {"gte": int(float(args.min_duration_hours) * 3600)},
        "disk_space": {"gte": float(args.disk_gb)},
        "inet_down": {"gte": float(args.min_download_mbps)},
        "inet_up": {"gte": float(args.min_upload_mbps)},
        # The API only exposes total instance price. Local compliance below
        # enforces the exact per-card ceiling for both 4x and 8x offers.
        "dph_total": {"lte": max_gpu_dph(args) * max(gpu_counts)},
        "order": [["dph_total", "asc"]],
    }


def offer_is_verified(offer: dict[str, Any]) -> bool:
    """Accept both the legacy and current Vast verified-host response fields."""
    legacy = offer.get("verified")
    if legacy is not None:
        if isinstance(legacy, str):
            return legacy.strip().lower() in {"true", "1", "verified"}
        return bool(legacy)

    current = str(offer.get("verification", "")).strip().lower()
    if current:
        return current == "verified"

    try:
        return int(offer.get("vericode", 0)) > 0
    except (TypeError, ValueError):
        return False


def compliant(offer: dict[str, Any], args: argparse.Namespace) -> bool:
    name = str(offer.get("gpu_name", "")).replace(" ", "_").upper()
    gpu_count = int(offer.get("num_gpus", 0))
    return (
        name == "RTX_5090"
        and gpu_count in allowed_gpu_counts(args)
        and offer_is_verified(offer)
        and bool(offer.get("rentable", False))
        and not bool(offer.get("rented", False))
        and float(offer.get("reliability", 0)) >= args.min_reliability
        and float(offer.get("cuda_max_good", 0)) >= args.min_cuda
        and float(offer.get("duration", 0)) >= args.min_duration_hours * 3600
        and float(offer.get("disk_space", 0)) >= args.disk_gb
        and float(offer.get("inet_down", 0)) >= args.min_download_mbps
        and float(offer.get("inet_up", 0)) >= args.min_upload_mbps
        and gpu_count > 0
        and price_of(offer) / gpu_count <= max_gpu_dph(args)
    )


def summary(offer: dict[str, Any]) -> dict[str, Any]:
    return {
        "offer_id": offer_id(offer),
        "machine_id": int(offer.get("machine_id", 0)),
        "host_id": int(offer.get("host_id", 0)),
        "gpu_name": offer.get("gpu_name"),
        "num_gpus": int(offer.get("num_gpus", 0)),
        "dph_total": price_of(offer),
        "dph_per_gpu": price_of(offer) / int(offer.get("num_gpus", 1)),
        "reliability": float(offer.get("reliability", 0)),
        "cuda_max_good": float(offer.get("cuda_max_good", 0)),
        "duration_hours": float(offer.get("duration", 0)) / 3600,
        "disk_space_gb": float(offer.get("disk_space", 0)),
        "inet_down_mbps": float(offer.get("inet_down", 0)),
        "inet_up_mbps": float(offer.get("inet_up", 0)),
        "geolocation": offer.get("geolocation"),
    }


def select_offers(offers: list[dict[str, Any]], args: argparse.Namespace) -> list[dict[str, Any]]:
    """Choose the cheapest exact mixed-size fleet, one offer per machine.

    When partial fills are enabled, the largest achievable capacity below the
    target is returned. Dynamic programming is used because a greedy total-
    price sort can choose a cheap 4x rig that prevents a cheaper exact mix.
    """
    target = requested_gpu_count(args)
    if target <= 0 or target % 4:
        raise ValueError("requested GPU count must be a positive multiple of four")
    filtered = [o for o in offers if compliant(o, args)]
    excluded = {int(value) for value in getattr(args, "excluded_machine_ids", [])}
    grouped: dict[int, list[dict[str, Any]]] = {}
    for offer in filtered:
        machine = int(offer.get("machine_id", 0))
        if machine and machine in excluded:
            continue
        key = machine if machine else -offer_id(offer)
        grouped.setdefault(key, []).append(offer)

    # capacity -> (total cost, negative reliability sum, summarized offers)
    states: dict[int, tuple[float, float, list[dict[str, Any]]]] = {0: (0.0, 0.0, [])}
    for machine_offers in grouped.values():
        next_states = dict(states)
        for capacity, (cost, reliability_score, chosen) in states.items():
            for offer in machine_offers:
                count = int(offer.get("num_gpus", 0))
                new_capacity = capacity + count
                if new_capacity > target:
                    continue
                candidate = (
                    cost + price_of(offer),
                    reliability_score - float(offer.get("reliability", 0)),
                    chosen + [summary(offer)],
                )
                incumbent = next_states.get(new_capacity)
                if incumbent is None or candidate[:2] < incumbent[:2]:
                    next_states[new_capacity] = candidate
        states = next_states
    capacity = target if target in states else max(states)
    result = states[capacity][2]
    result.sort(key=lambda item: (float(item["dph_total"]), -float(item["reliability"])))
    return result


def reliability_thresholds(preferred: float, floor: float, step: float) -> list[float]:
    preferred = float(preferred)
    floor = float(floor)
    step = float(step)
    if not 0 < floor <= preferred <= 1:
        raise ValueError("reliability must satisfy 0 < floor <= preferred <= 1")
    if not 0 < step <= 0.10:
        raise ValueError("reliability step must be between 0 and 0.10")
    values: list[float] = []
    current = preferred
    while current > floor:
        values.append(round(current, 6))
        current -= step
    if not values or values[-1] != round(floor, 6):
        values.append(round(floor, 6))
    return values


def select_offers_with_reliability_fallback(
    api: VastApi,
    args: argparse.Namespace,
    preferred: float,
    floor: float,
    step: float,
) -> tuple[list[dict[str, Any]], float, list[dict[str, Any]]]:
    """Relax only reliability until the requested fleet is full or the floor is reached.

    GPU model/count, verified status, CUDA, duration, disk, network, and price
    constraints remain fixed. At each threshold the cheapest compliant offers
    win, with reliability used only as a tie-breaker.
    """
    pooled: dict[int, dict[str, Any]] = {}
    attempts: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    for threshold in reliability_thresholds(preferred, floor, step):
        if attempts:
            time.sleep(0.4)
        tier_args = argparse.Namespace(**vars(args))
        tier_args.min_reliability = threshold
        query = search_payload(tier_args)
        found = api.search(query)
        for item in found:
            pooled[offer_id(item)] = item
        selected = select_offers(list(pooled.values()), tier_args)
        attempts.append({
            "min_reliability": threshold,
            "offers_returned": len(found),
            "distinct_compliant_found": len(selected),
        })
        found_gpus = selected_gpu_count(selected)
        attempts[-1]["compliant_gpu_count"] = found_gpus
        if found_gpus >= requested_gpu_count(args):
            return selected, threshold, attempts
    if selected and bool(getattr(args, "allow_partial", False)):
        return selected, float(attempts[-1]["min_reliability"]), attempts
    diagnostics = "; ".join(
        f"{item['min_reliability']:.0%}: API returned {item['offers_returned']}, "
        f"locally compliant {item['distinct_compliant_found']}"
        for item in attempts
    )
    raise RuntimeError(
        f"only {attempts[-1].get('compliant_gpu_count', 0) if attempts else 0} compliant "
        f"RTX 5090 GPUs on distinct 4x/8x machines found after relaxing reliability to {floor:.2%}; "
        f"requested {requested_gpu_count(args)} GPUs. No other safety or price constraint was relaxed. "
        f"Search diagnostics: {diagnostics}"
    )


def make_plan(api: VastApi, args: argparse.Namespace) -> dict[str, Any]:
    query = search_payload(args)
    offers = api.search(query)
    chosen = select_offers(offers, args)
    requested = requested_gpu_count(args)
    actual = selected_gpu_count(chosen)
    if actual < requested:
        raise RuntimeError(f"only {actual} compliant RTX 5090 GPUs found; requested {requested}")
    total = sum(item["dph_total"] for item in chosen)
    if total > args.max_total_dph:
        raise RuntimeError(f"selected fleet costs ${total:.4f}/h, above --max-total-dph ${args.max_total_dph:.4f}/h")
    plan: dict[str, Any] = {
        "schema": "htk-vast-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "query": query,
        "instance_count": len(chosen),
        "gpu_count": actual,
        "max_total_dph": float(args.max_total_dph),
        "planned_total_dph": total,
        "offers": chosen,
    }
    plan["plan_sha256"] = digest(plan)
    return plan


def make_plan_with_reliability_fallback(
    api: VastApi,
    args: argparse.Namespace,
    preferred: float = 0.99,
    floor: float = 0.90,
    step: float = 0.01,
) -> dict[str, Any]:
    chosen, selected_floor, attempts = select_offers_with_reliability_fallback(
        api, args, preferred, floor, step
    )
    total = sum(item["dph_total"] for item in chosen)
    if total > args.max_total_dph:
        raise RuntimeError(
            f"selected fleet costs ${total:.4f}/h, above --max-total-dph ${args.max_total_dph:.4f}/h"
        )
    requested = requested_gpu_count(args)
    actual = selected_gpu_count(chosen)
    plan: dict[str, Any] = {
        "schema": "htk-vast-plan-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "requested_instance_count": int(getattr(args, "instances", 0)),
        "requested_gpu_count": requested,
        "instance_count": len(chosen),
        "gpu_count": actual,
        "partial_marketplace_fill": actual < requested,
        "shortfall_instance_count": 0,
        "shortfall_gpu_count": requested - actual,
        "max_total_dph": float(args.max_total_dph),
        "planned_total_dph": total,
        "reliability_policy": {
            "preferred": float(preferred),
            "floor": float(floor),
            "step": float(step),
            "selected_floor": float(selected_floor),
            "attempts": attempts,
        },
        "selection_order": "lowest-cost exact 4x/8x capacity; reliability breaks price ties",
        "offers": chosen,
    }
    plan["plan_sha256"] = digest(plan)
    return plan


def verify_plan(plan: dict[str, Any]) -> None:
    supplied = str(plan.get("plan_sha256", ""))
    copy = dict(plan)
    copy.pop("plan_sha256", None)
    if not supplied or not hmac_compare(supplied, digest(copy)):
        raise RuntimeError("plan SHA-256 is missing or invalid")


def hmac_compare(a: str, b: str) -> bool:
    import hmac
    return hmac.compare_digest(a.encode(), b.encode())


def safe_env_value(name: str, value: str) -> str:
    if not value or any(ch.isspace() for ch in value) or "'" in value or '"' in value:
        raise ValueError(f"{name} must be non-empty and contain no spaces or quotes")
    return value


def default_onstart() -> str:
    return (
        "set -eu; mkdir -p /root/hashtoken_miner_install; cd /root; "
        "if [ -n \"${HTK_PACKAGE_URL:-}\" ]; then "
        "curl -fsSL \"$HTK_PACKAGE_URL\" -o /root/hashtoken_miner.tar.gz; "
        "else curl -fsSL -H \"Authorization: Bearer $CONTROLLER_TOKEN\" "
        "\"$CONTROLLER_URL/package\" -o /root/hashtoken_miner.tar.gz; fi; "
        "if [ -n \"${HTK_PACKAGE_SHA256:-}\" ]; then "
        "echo \"$HTK_PACKAGE_SHA256  /root/hashtoken_miner.tar.gz\" | sha256sum -c -; fi; "
        "tar -xzf /root/hashtoken_miner.tar.gz -C /root/hashtoken_miner_install --strip-components=1; "
        "cd /root/hashtoken_miner_install; "
        "(python3 -m pip install --disable-pip-version-check \"numpy==2.5.1\" && "
        "python3 -m pip install --disable-pip-version-check --no-build-isolation "
        "\"pycuda==2026.1\" \"pycryptodome==3.23.0\") || "
        "python3 -m pip install --disable-pip-version-check -r requirements-worker.txt; "
        "mkdir -p logs; nohup bash run_8gpu_vast.sh >> logs/pod.log 2>&1 &"
    )


def create_rental(
    api: VastApi,
    args: argparse.Namespace,
    offer: dict[str, Any],
    *,
    slot: int,
    instance_count: int,
) -> dict[str, Any]:
    """Create one ledger-ready rental for a stable logical fleet slot."""
    token = safe_env_value("CONTROLLER_TOKEN", str(args.controller_token))
    controller = safe_env_value("CONTROLLER_URL", str(args.controller_url))
    package = str(getattr(args, "package_url", "")).strip()
    if package:
        package = safe_env_value("HTK_PACKAGE_URL", package)
        if not package.startswith("https://"):
            raise SystemExit("--package-url must use HTTPS")
    if not controller.startswith("https://") and not args.ack_private_vpn_http:
        raise SystemExit("controller must use HTTPS unless --ack-private-vpn-http is explicitly set")
    if not args.template_hash_id and not args.image:
        raise SystemExit("provide a tested --template-hash-id or --image")

    env_parts = {
        "HTK_INSTANCE_SLOT": str(int(slot)),
        "HTK_INSTANCE_COUNT": str(int(instance_count)),
        "GPUS_PER_INSTANCE": str(int(offer.get("num_gpus", 8))),
        "CONTROLLER_URL": controller,
        "CONTROLLER_TOKEN": token,
        "ALLOW_INSECURE_CONTROLLER_HTTP": "1" if args.ack_private_vpn_http else "0",
    }
    if package:
        env_parts["HTK_PACKAGE_URL"] = package
    if getattr(args, "package_sha256", ""):
        env_parts["HTK_PACKAGE_SHA256"] = safe_env_value("HTK_PACKAGE_SHA256", args.package_sha256)
    payload: dict[str, Any] = {
        "label": f"hashtoken-{int(slot):02d}",
        "disk": float(args.disk_gb),
        "runtype": args.runtype,
        "target_state": "running",
        "cancel_unavail": True,
        "env": {key: safe_env_value(key, value) for key, value in env_parts.items()},
        "onstart": args.onstart or default_onstart(),
    }
    if args.template_hash_id:
        payload["template_hash_id"] = args.template_hash_id
    if args.image:
        payload["image"] = args.image
    response = api.create(int(offer["offer_id"]), payload)
    if not response.get("success") or not response.get("new_contract"):
        raise RuntimeError(f"Vast rent failed for replacement slot {slot}: {response}")
    return {
        "slot": int(slot),
        "instance_id": int(response["new_contract"]),
        "offer_id": int(offer["offer_id"]),
        "machine_id": int(offer["machine_id"]),
        "dph_total": float(offer["dph_total"]),
        "num_gpus": int(offer.get("num_gpus", 8)),
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "destroyed": False,
    }


def rent(api: VastApi, args: argparse.Namespace) -> None:
    if not (args.execute and args.yes_rent):
        raise SystemExit("rent is locked: pass both --execute and --yes-rent")
    plan = json.loads(Path(args.plan).read_text())
    verify_plan(plan)
    if args.confirm_plan_sha256 != plan["plan_sha256"]:
        raise SystemExit("--confirm-plan-sha256 must exactly match the plan")
    if float(plan["planned_total_dph"]) > args.max_total_dph:
        raise SystemExit("plan exceeds this invocation's --max-total-dph")
    args.controller_token = safe_env_value("CONTROLLER_TOKEN", os.getenv("CONTROLLER_TOKEN", ""))
    ledger: dict[str, Any] = {
        "schema": "htk-vast-ledger-v1",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "plan_sha256": plan["plan_sha256"],
        "planned_total_dph": plan["planned_total_dph"],
        "instances": [],
        "secrets_written": False,
    }
    write_json(args.ledger, ledger)
    count = int(plan["instance_count"])
    for slot, offer in enumerate(plan["offers"]):
        try:
            record = create_rental(api, args, offer, slot=slot, instance_count=count)
        except Exception as exc:
            if is_unavailable_ask_error(exc):
                unavailable = record_unavailable_offer(
                    ledger,
                    offer,
                    slot=slot,
                    error=exc,
                    phase="initial_rent",
                )
                write_json(args.ledger, ledger)
                print(json.dumps({"event": "offer_unavailable", **unavailable}, sort_keys=True), flush=True)
                continue
            ledger["failed_slot"] = slot
            ledger["failure_response"] = repr(exc)
            write_json(args.ledger, ledger)
            raise RuntimeError(
                f"Vast rent failed at slot {slot}; existing rentals were left intact and recorded in {args.ledger}"
            ) from exc
        ledger["instances"].append(record)
        write_json(args.ledger, ledger)
        print(json.dumps({"event": "rented", **record}, sort_keys=True), flush=True)
        if slot + 1 < count:
            time.sleep(0.75)


def destroy(api: VastApi, args: argparse.Namespace) -> None:
    if not (args.execute and args.yes_destroy):
        raise SystemExit("destroy is locked: pass both --execute and --yes-destroy")
    ledger = json.loads(Path(args.ledger).read_text())
    for record in ledger.get("instances", []):
        if record.get("destroyed"):
            continue
        instance_id = int(record["instance_id"])
        try:
            response = api.destroy(instance_id)
        except VastApiError as exc:
            if exc.status == 404 and "no_such_instance" in exc.body:
                response = {
                    "success": True,
                    "already_absent": True,
                    "error": "no_such_instance",
                }
            else:
                raise
        if not response.get("success"):
            raise RuntimeError(f"destroy failed for instance {instance_id}: {response}")
        record["destroyed"] = True
        record["destroyed_utc"] = datetime.now(timezone.utc).isoformat()
        record["destroy_response"] = response
        write_json(args.ledger, ledger)
        event = "already_absent" if response.get("already_absent") else "destroyed"
        print(json.dumps({"event": event, "instance_id": instance_id}, sort_keys=True), flush=True)
        time.sleep(0.75)


def execute_ledger(api: VastApi, args: argparse.Namespace) -> None:
    if not (args.execute and args.yes_execute):
        raise SystemExit("remote execute is locked: pass both --execute and --yes-execute")
    if len(args.command) > 512:
        raise SystemExit("Vast execute command is limited to 512 characters")
    ledger = json.loads(Path(args.ledger).read_text())
    for record in ledger.get("instances", []):
        if record.get("destroyed"):
            continue
        response = api.execute(int(record["instance_id"]), args.command)
        print(json.dumps({"instance_id": int(record["instance_id"]), "response": response}, sort_keys=True), flush=True)
        time.sleep(0.75)


def add_search_args(p: argparse.ArgumentParser) -> None:
    p.add_argument("--limit", type=int, default=100)
    p.add_argument("--instances", type=int, default=12)
    p.add_argument("--requested-gpus", type=int, help="exact requested GPU capacity; must be a multiple of four")
    p.add_argument("--gpu-count", dest="allowed_gpu_counts", action="append", type=int, choices=[4, 8])
    p.add_argument("--min-reliability", type=float, default=0.98)
    p.add_argument("--min-cuda", type=float, default=13.0)
    p.add_argument("--min-duration-hours", type=float, default=12)
    p.add_argument("--disk-gb", type=float, default=32)
    p.add_argument("--min-download-mbps", type=float, default=100)
    p.add_argument("--min-upload-mbps", type=float, default=100)
    p.add_argument("--max-gpu-dph", type=float, default=0.625)
    p.add_argument("--max-total-dph", type=float, required=True)


def parser() -> argparse.ArgumentParser:
    root = argparse.ArgumentParser(description="Safe Vast.ai 4x/8x RTX 5090 fleet manager")
    root.add_argument("--api-key", default=os.getenv("VAST_API_KEY", ""))
    sub = root.add_subparsers(dest="command_name", required=True)
    search = sub.add_parser("search", help="read-only offer search")
    add_search_args(search)
    plan = sub.add_parser("plan", help="search and save an immutable rent plan")
    add_search_args(plan)
    plan.add_argument("--output", default="vast/plan.json")
    listing = sub.add_parser("list", help="read-only current instance list")
    rent_p = sub.add_parser("rent", help="rent exact offers from a plan")
    rent_p.add_argument("--plan", required=True)
    rent_p.add_argument("--ledger", default="vast/ledger.json")
    rent_p.add_argument("--confirm-plan-sha256", required=True)
    rent_p.add_argument("--max-total-dph", type=float, required=True)
    rent_p.add_argument("--controller-url", required=True)
    rent_p.add_argument("--package-url", default="")
    rent_p.add_argument("--package-sha256", default="")
    rent_p.add_argument("--template-hash-id", default="")
    rent_p.add_argument("--image", default="")
    rent_p.add_argument("--disk-gb", type=float, default=32)
    rent_p.add_argument("--runtype", choices=["ssh", "jupyter", "ssh_direct", "jupyter_direct", "ssh_proxy", "jupyter_proxy"], default="ssh")
    rent_p.add_argument("--onstart", default="")
    rent_p.add_argument("--ack-private-vpn-http", action="store_true")
    rent_p.add_argument("--execute", action="store_true")
    rent_p.add_argument("--yes-rent", action="store_true")
    destroy_p = sub.add_parser("destroy", help="destroy only instances in a ledger")
    destroy_p.add_argument("--ledger", required=True)
    destroy_p.add_argument("--execute", action="store_true")
    destroy_p.add_argument("--yes-destroy", action="store_true")
    execute_p = sub.add_parser("execute", help="execute a constrained command on ledger instances")
    execute_p.add_argument("--ledger", required=True)
    execute_p.add_argument("--command", required=True)
    execute_p.add_argument("--execute", action="store_true")
    execute_p.add_argument("--yes-execute", action="store_true")
    return root


def main() -> int:
    args = parser().parse_args()
    api = VastApi(args.api_key)
    if args.command_name == "search":
        offers = api.search(search_payload(args))
        selected = select_offers(offers, args)
        print(json.dumps({"count": len(selected), "offers": selected}, indent=2, sort_keys=True))
    elif args.command_name == "plan":
        plan = make_plan(api, args)
        write_json(args.output, plan)
        print(json.dumps(plan, indent=2, sort_keys=True))
        print(f"\nSaved {args.output}; plan SHA-256: {plan['plan_sha256']}")
    elif args.command_name == "list":
        print(json.dumps(api.instances(), indent=2, sort_keys=True))
    elif args.command_name == "rent":
        rent(api, args)
    elif args.command_name == "destroy":
        destroy(api, args)
    elif args.command_name == "execute":
        execute_ledger(api, args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
