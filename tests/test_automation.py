import os
import hashlib
import argparse
import json
import signal
import tarfile
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import htk_fleet as fleet
import vast_fleet_manager as vast


class AutomationTests(unittest.TestCase):
    def test_current_slot_hashrates_sums_only_fresh_active_workers(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            path.write_text(json.dumps({
                "worker_rates": {
                    "vast-2-gpu-0": {"ghs": 5.5, "updated_ts_ms": 99000},
                    "vast-2-gpu-1": {"ghs": 6.0, "updated_ts_ms": 98000},
                    "vast-3-gpu-0": {"ghs": 9.0, "updated_ts_ms": 1},
                    "vast-4-gpu-0": {"ghs": 8.0, "updated_ts_ms": 99000},
                }
            }))
            rates = fleet.current_slot_hashrates(
                path,
                {"vast-2-gpu-0", "vast-2-gpu-1", "vast-3-gpu-0"},
                now_ms=100000,
                max_age_sec=10,
            )
            self.assertEqual(rates[2]["sampled_workers"], 2)
            self.assertAlmostEqual(rates[2]["ghs"], 11.5)
            self.assertNotIn(3, rates)
            self.assertNotIn(4, rates)

    def test_gpu_count_rounds_up_to_four_gpu_capacity(self):
        self.assertEqual(fleet.normalized_capacity(240), (30, 240))
        self.assertEqual(fleet.normalized_capacity(241), (31, 244))

    def test_expected_attempts_uses_full_256_bit_probability(self):
        self.assertEqual(fleet.expected_attempts((1 << 255) - 1), 2.0)

    def test_automatic_planning_allows_safe_partial_marketplace_fill(self):
        request = type("Request", (), {
            "max_total_dph": 0.0,
            "max_instance_dph": 5.0,
            "search_limit": 100,
            "preferred_reliability": 0.99,
            "min_duration_hours": 12,
            "disk_gb": 32,
            "min_download_mbps": 100,
            "min_upload_mbps": 100,
            "require_full_fleet": False,
        })()
        planned = fleet.planning_args(request, 30)
        self.assertTrue(planned.allow_partial)
        self.assertEqual(planned.min_cuda, 13.0)

    def test_full_fleet_switch_disables_partial_fill(self):
        request = type("Request", (), {
            "max_total_dph": 0.0,
            "max_instance_dph": 5.0,
            "search_limit": 100,
            "preferred_reliability": 0.99,
            "min_duration_hours": 12,
            "disk_gb": 32,
            "min_download_mbps": 100,
            "min_upload_mbps": 100,
            "require_full_fleet": True,
        })()
        self.assertFalse(fleet.planning_args(request, 30).allow_partial)

    def test_worker_bundle_has_no_desktop_secrets_or_signer(self):
        self.assertIn("frozen/job_snapshot.json", fleet.WORKER_FILES)
        self.assertNotIn("trusted_controller.py", fleet.WORKER_FILES)
        self.assertNotIn("flashbots_private_tx.py", fleet.WORKER_FILES)
        self.assertNotIn("htk_fleet.py", fleet.WORKER_FILES)
        self.assertFalse(any(name.startswith(".env") for name in fleet.WORKER_FILES))

    def test_generated_worker_bundle_is_exact_and_checksummed(self):
        with tempfile.TemporaryDirectory() as directory:
            original_state = fleet.STATE_DIR
            original_bundle = fleet.WORKER_BUNDLE_PATH
            try:
                fleet.STATE_DIR = Path(directory)
                fleet.WORKER_BUNDLE_PATH = Path(directory) / "worker.tar.gz"
                reported = fleet.build_worker_bundle()
                actual = hashlib.sha256(fleet.WORKER_BUNDLE_PATH.read_bytes()).hexdigest()
                self.assertEqual(reported, actual)
                with tarfile.open(fleet.WORKER_BUNDLE_PATH, "r:gz") as archive:
                    names = sorted(item.name for item in archive.getmembers() if item.isfile())
                self.assertEqual(names, sorted(f"htk_worker/{name}" for name in fleet.WORKER_FILES))
                self.assertIn("htk_worker/frozen/job_snapshot.json", names)
            finally:
                fleet.STATE_DIR = original_state
                fleet.WORKER_BUNDLE_PATH = original_bundle

    def test_default_onstart_fetches_package_from_controller(self):
        command = vast.default_onstart()
        self.assertIn('$CONTROLLER_URL/package', command)
        self.assertIn('Authorization: Bearer $CONTROLLER_TOKEN', command)
        self.assertIn('HTK_PACKAGE_SHA256', command)

    def test_default_onstart_uses_existing_root_directory(self):
        command = vast.default_onstart()
        self.assertIn('/root/hashtoken_miner_install', command)
        self.assertNotIn('/workspace', command)

    def test_default_onstart_installs_numpy_before_no_isolation_pycuda_build(self):
        command = vast.default_onstart()
        numpy_install = command.index('"numpy==2.5.1"')
        pycuda_build = command.index('--no-build-isolation')
        self.assertLess(numpy_install, pycuda_build)
        self.assertIn('--no-build-isolation', command)
        self.assertIn('"pycuda==2026.1"', command)
        self.assertIn('"pycryptodome==3.23.0"', command)
        self.assertIn('|| python3 -m pip install --disable-pip-version-check', command)

    def test_automatic_template_uses_ssh_not_jupyter(self):
        class FakeApi:
            def __init__(self):
                self.payload = None

            def create_template(self, payload):
                self.payload = payload
                return {"success": True, "template": {"hash_id": "test-template"}}

        with tempfile.TemporaryDirectory() as directory:
            api = FakeApi()
            config = {}
            path = Path(directory) / ".htk_fleet.env"
            result = fleet.ensure_template(api, path, config)
            self.assertEqual(result, "test-template")
            self.assertEqual(api.payload["runtype"], "ssh")
            self.assertTrue(api.payload["ssh_direct"])
            self.assertNotIn("jupyter_dir", api.payload)

    def test_local_automatic_config_is_owner_only(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / ".htk_fleet.env"
            fleet.write_env(path, {"RPC_URL": "https://example.invalid", "SECRET": "value"})
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertEqual(fleet.read_env(path)["SECRET"], "value")

    def test_vast_api_key_detection_does_not_scan_sibling_packages(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "htk_vast_production_fleet_v7_2026-08-08"
            new = root / "htk_vast_production_fleet_v8_2026-08-08"
            old.mkdir()
            new.mkdir()
            fleet.write_env(old / ".htk_fleet.env", {
                "RPC_URL": "https://rpc.example",
                "MINT_PRIVATE_KEY": "mint-secret",
                "VAST_API_KEY": "vast-secret",
            })
            with mock.patch.dict(os.environ, {}, clear=True):
                detected, source = fleet.detect_vast_api_key({}, home=new)
            self.assertEqual(detected, "")
            self.assertEqual(source, "")

    def test_vast_api_key_detection_prefers_environment_over_cli_file(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            key_path = home / ".config" / "vastai" / "vast_api_key"
            key_path.parent.mkdir(parents=True)
            key_path.write_text("cli-secret\n")
            with mock.patch.dict(os.environ, {"VAST_API_KEY": "environment-secret"}, clear=True):
                detected, source = fleet.detect_vast_api_key({}, home=home)
            self.assertEqual(detected, "environment-secret")
            self.assertIn("environment variable", source)

    def test_vast_api_key_detection_reads_official_cli_file(self):
        with tempfile.TemporaryDirectory() as directory:
            home = Path(directory)
            key_path = home / ".config" / "vastai" / "vast_api_key"
            key_path.parent.mkdir(parents=True)
            key_path.write_text("cli-secret\n")
            with mock.patch.dict(os.environ, {}, clear=True):
                detected, source = fleet.detect_vast_api_key({}, home=home)
            self.assertEqual(detected, "cli-secret")
            self.assertIn(str(key_path), source)

    def test_vast_api_key_detection_prefers_current_package_config(self):
        with mock.patch.dict(os.environ, {"VAST_API_KEY": "environment-secret"}, clear=True):
            detected, source = fleet.detect_vast_api_key({"VAST_API_KEY": "package-secret"})
        self.assertEqual(detected, "package-secret")
        self.assertIn("this package", source)

    def test_shutdown_waits_for_recorded_controller_to_exit(self):
        commands = ["python trusted_controller.py", "python trusted_controller.py", ""]
        with mock.patch.object(fleet, "pid_command", side_effect=commands), \
             mock.patch.object(fleet.os, "kill") as kill, \
             mock.patch.object(fleet.time, "sleep"):
            stopped = fleet.stop_recorded_process(123, "trusted_controller.py", timeout=1)
        self.assertTrue(stopped)
        kill.assert_called_once_with(123, signal.SIGTERM)

    def test_repair_guard_shutdown_never_sigkills_mid_rental(self):
        commands = ["python fleet_repair_guard.py", "python fleet_repair_guard.py", ""]
        with mock.patch.object(fleet, "pid_command", side_effect=commands), \
             mock.patch.object(fleet.os, "kill") as kill, \
             mock.patch.object(fleet.time, "sleep"):
            stopped = fleet.stop_repair_guard_safely(456, timeout=1)
        self.assertTrue(stopped)
        kill.assert_called_once_with(456, signal.SIGTERM)

    def test_repair_reboots_unhealthy_rigs_before_replacement(self):
        class FakeApi:
            def __init__(self):
                self.destroyed = []
                self.rebooted = []

            def all_instances(self):
                return [{"id": 100}, {"id": 101}]

            def destroy(self, instance_id):
                self.destroyed.append(instance_id)
                return {"success": True}

            def reboot(self, instance_id):
                self.rebooted.append(instance_id)
                return {"success": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            ledger_path.write_text(json.dumps({
                "instances": [
                    {"slot": 0, "instance_id": 100, "machine_id": 10, "dph_total": 3.0, "created_utc": "2020-01-01T00:00:00+00:00", "destroyed": False},
                    {"slot": 1, "instance_id": 101, "machine_id": 11, "dph_total": 3.1, "created_utc": "2020-01-01T00:00:00+00:00", "destroyed": False},
                ]
            }))
            runtime_path.write_text(json.dumps({
                "status": "running",
                "instance_count": 2,
                "controller_url": "https://controller.example",
                "worker_bundle_sha256": "a" * 64,
                "template_hash_id": "template",
                "repair_policy": {
                    "minimum_workers": 5,
                    "startup_grace_sec": 0,
                    "unhealthy_confirm_sec": 0,
                    "max_instance_dph": 5,
                    "max_total_dph": 10,
                    "preferred_reliability": 0.99,
                    "reliability_floor": 0.90,
                    "reliability_step": 0.01,
                    "min_duration_hours": 12,
                    "disk_gb": 32,
                    "min_download_mbps": 100,
                    "min_upload_mbps": 100,
                    "search_limit": 100,
                },
            }))
            active = {f"vast-0-gpu-{gpu}" for gpu in range(4)}
            active.update(f"vast-1-gpu-{gpu}" for gpu in range(5))
            health = {"active_worker_labels": sorted(active), "mining_paused": False}
            api = FakeApi()
            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "REPAIR_EVENT_LOG", root / "repair.jsonl"), \
                 mock.patch.object(fleet, "make_plan_with_reliability_fallback", return_value={
                     "offers": [{"offer_id": 900, "machine_id": 12, "dph_total": 3.2}]
                 }), \
                 mock.patch.object(fleet, "create_rental", return_value={
                     "slot": 0, "instance_id": 200, "offer_id": 900, "machine_id": 12,
                     "dph_total": 3.2, "created_utc": "2026-08-08T00:00:00+00:00", "destroyed": False,
                 }) as create, \
                 mock.patch.object(fleet.time, "sleep"):
                result = fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api,
                    health=health,
                    force_below_threshold=True,
                )
            self.assertEqual(result["destroyed"], 0)
            self.assertEqual(result["replaced"], 0)
            self.assertEqual(result["rebooted"], 2)
            self.assertEqual(api.rebooted, [100, 101])
            self.assertEqual(api.destroyed, [])
            create.assert_not_called()
            persisted = json.loads(ledger_path.read_text())
            self.assertFalse(persisted["instances"][0]["destroyed"])
            self.assertFalse(persisted["instances"][1]["destroyed"])
            self.assertEqual(persisted["instances"][0]["reboot_attempts"], 1)
            self.assertEqual(json.loads(runtime_path.read_text())["status"], "repairing")

    def test_repair_replaces_capacity_after_two_failed_reboots(self):
        class FakeApi:
            def __init__(self):
                self.destroyed = []

            def all_instances(self):
                return [{"id": 100}]

            def destroy(self, instance_id):
                self.destroyed.append(instance_id)
                return {"success": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            ledger_path.write_text(json.dumps({"instances": [{
                "slot": 0, "instance_id": 100, "machine_id": 10, "num_gpus": 4,
                "dph_total": 2.0, "created_utc": "2020-01-01T00:00:00+00:00",
                "destroyed": False, "reboot_attempts": 2, "last_reboot_ts": 1,
            }]}))
            runtime_path.write_text(json.dumps({
                "status": "running", "instance_count": 1, "desired_slots": [0],
                "desired_slot_gpus": {"0": 4},
                "repair_policy": {
                    "startup_grace_sec": 0, "unhealthy_confirm_sec": 0,
                    "reboot_grace_sec": 0, "max_reboot_attempts": 2,
                    "expected_card_ghs": 6.0, "min_hashrate_ratio": 0.7,
                    "max_total_dph": 5.0,
                },
            }))
            api = FakeApi()
            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "REPAIR_EVENT_LOG", root / "repair.jsonl"), \
                 mock.patch.object(fleet, "rent_missing_slots", return_value=[{"slot": 0}]) as rent_missing, \
                 mock.patch.object(fleet.time, "sleep"):
                result = fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api,
                    health={"active_worker_labels": [], "mining_paused": False},
                    force_below_threshold=True,
                    now=1000,
                )
            self.assertEqual(result["destroyed"], 1)
            self.assertEqual(result["replaced"], 1)
            self.assertEqual(api.destroyed, [100])
            rent_missing.assert_called_once()

    def test_sustained_low_per_card_hashrate_triggers_reboot(self):
        class FakeApi:
            def __init__(self):
                self.rebooted = []

            def all_instances(self):
                return [{"id": 100}]

            def reboot(self, instance_id):
                self.rebooted.append(instance_id)
                return {"success": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            leases_path = root / "leases.json"
            ledger_path.write_text(json.dumps({"instances": [{
                "slot": 0, "instance_id": 100, "machine_id": 10, "num_gpus": 4,
                "dph_total": 2.0, "created_utc": "2020-01-01T00:00:00+00:00",
                "destroyed": False,
            }]}))
            runtime_path.write_text(json.dumps({
                "status": "running", "instance_count": 1, "desired_slots": [0],
                "desired_slot_gpus": {"0": 4},
                "repair_policy": {
                    "startup_grace_sec": 0, "unhealthy_confirm_sec": 0,
                    "hashrate_confirm_sec": 0, "reboot_grace_sec": 0,
                    "max_reboot_attempts": 2, "expected_card_ghs": 6.0,
                    "min_hashrate_ratio": 0.7, "max_total_dph": 5.0,
                },
            }))
            leases_path.write_text(json.dumps({"worker_rates": {
                f"vast-0-gpu-{gpu}": {"ghs": 3.0, "updated_ts_ms": 1000000}
                for gpu in range(4)
            }}))
            labels = {f"vast-0-gpu-{gpu}" for gpu in range(4)}
            api = FakeApi()
            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "NONCE_LEASE_PATH", leases_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "REPAIR_EVENT_LOG", root / "repair.jsonl"), \
                 mock.patch.object(fleet, "rent_missing_slots", return_value=[]), \
                 mock.patch.object(fleet.time, "sleep"):
                result = fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api,
                    health={"active_worker_labels": sorted(labels), "mining_paused": False},
                    force_below_threshold=True,
                    now=1000,
                )
            self.assertEqual(result["rebooted"], 1)
            self.assertEqual(api.rebooted, [100])

    def test_missing_slot_retries_stale_asks_without_destroying_successful_rentals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            ledger = {
                "instances": [
                    {
                        "slot": 0,
                        "instance_id": 100,
                        "offer_id": 10,
                        "machine_id": 10,
                        "dph_total": 3.0,
                        "created_utc": "2026-08-08T00:00:00+00:00",
                        "destroyed": False,
                    }
                ],
                "unavailable_offers": [
                    {"slot": 1, "offer_id": 40, "machine_id": 40, "dph_total": 3.0}
                ],
            }
            runtime = {
                "status": "starting",
                "instance_count": 2,
                "controller_url": "https://controller.example",
                "worker_bundle_sha256": "a" * 64,
                "template_hash_id": "template",
                "max_total_dph": 10,
                "repair_policy": {
                    "max_instance_dph": 5,
                    "max_total_dph": 10,
                    "preferred_reliability": 0.99,
                    "reliability_floor": 0.90,
                    "reliability_step": 0.01,
                    "min_duration_hours": 12,
                    "disk_gb": 32,
                    "min_download_mbps": 100,
                    "min_upload_mbps": 100,
                    "search_limit": 100,
                    "excluded_machine_ids": [99],
                },
            }
            ledger_path.write_text(json.dumps(ledger))
            runtime_path.write_text(json.dumps(runtime))
            plans = [
                {"offers": [{"offer_id": 500, "machine_id": 50, "dph_total": 3.2}]},
                {"offers": [{"offer_id": 501, "machine_id": 51, "dph_total": 3.3}]},
            ]

            def create(_api, _args, offer, *, slot, instance_count):
                self.assertEqual(instance_count, 2)
                if offer["offer_id"] == 500:
                    raise vast.VastApiError(
                        "PUT",
                        "/api/v0/asks/500",
                        400,
                        '{"success":false,"msg":"no_such_ask"}',
                    )
                return {
                    "slot": slot,
                    "instance_id": 200,
                    "offer_id": offer["offer_id"],
                    "machine_id": offer["machine_id"],
                    "dph_total": offer["dph_total"],
                    "created_utc": "2026-08-08T00:01:00+00:00",
                    "destroyed": False,
                }

            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "REPAIR_EVENT_LOG", root / "repair.jsonl"), \
                 mock.patch.object(fleet, "make_plan_with_reliability_fallback", side_effect=plans) as planner, \
                 mock.patch.object(fleet, "create_rental", side_effect=create), \
                 mock.patch.object(fleet.time, "sleep"):
                replacements = fleet.rent_missing_slots(
                    {"CONTROLLER_TOKEN": "x" * 64},
                    runtime,
                    ledger,
                    mock.Mock(),
                    max_rounds=4,
                )

            self.assertEqual([item["instance_id"] for item in replacements], [200])
            persisted = json.loads(ledger_path.read_text())
            self.assertEqual(
                [(item["slot"], item["instance_id"]) for item in persisted["instances"]],
                [(0, 100), (1, 200)],
            )
            self.assertEqual(
                [item["machine_id"] for item in persisted["unavailable_offers"]],
                [40, 50],
            )
            second_search_args = planner.call_args_list[1].args[1]
            self.assertEqual(second_search_args.excluded_machine_ids, [10, 40, 50, 99])

    def test_two_pending_four_gpu_slots_normalize_to_one_eight_gpu_slot(self):
        runtime = {
            "target_gpu_count": 8,
            "requested_gpus": 8,
            "instance_count": 2,
            "desired_slots": [0, 1],
            "desired_slot_gpus": {"0": 4, "1": 4},
        }
        layout = fleet._reconcile_desired_layout(runtime, {"instances": []})
        self.assertEqual(layout, {0: 8})
        self.assertEqual(runtime["desired_slots"], [0])
        self.assertEqual(runtime["desired_slot_gpus"], {"0": 8})

    def test_partial_fleet_rents_cheapest_mix_until_target_capacity(self):
        with tempfile.TemporaryDirectory() as directory:
            ledger_path = Path(directory) / "automatic_ledger.json"
            ledger = {"instances": [{
                "slot": 0, "instance_id": 100, "machine_id": 10,
                "num_gpus": 8, "dph_total": 3.0,
                "created_utc": "2026-08-08T00:00:00+00:00", "destroyed": False,
            }]}
            runtime = {
                "target_gpu_count": 24, "requested_gpus": 24,
                "instance_count": 1, "desired_slots": [0],
                "desired_slot_gpus": {"0": 8},
                "controller_url": "https://controller.example",
                "worker_bundle_sha256": "a" * 64, "template_hash_id": "template",
                "max_total_dph": 12,
                "repair_policy": {"max_gpu_dph": 0.6, "max_total_dph": 12},
            }
            offers = [
                {"offer_id": 501, "machine_id": 51, "num_gpus": 8, "dph_total": 3.1},
                {"offer_id": 502, "machine_id": 52, "num_gpus": 8, "dph_total": 3.2},
            ]

            def fake_create(_api, _args, offer, *, slot, instance_count):
                return {
                    "slot": slot, "instance_id": 200 + slot,
                    "offer_id": offer["offer_id"], "machine_id": offer["machine_id"],
                    "num_gpus": offer["num_gpus"], "dph_total": offer["dph_total"],
                    "created_utc": "2026-08-08T00:01:00+00:00", "destroyed": False,
                }

            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "make_plan_with_reliability_fallback", return_value={"offers": offers}) as plan, \
                 mock.patch.object(fleet, "create_rental", side_effect=fake_create), \
                 mock.patch.object(fleet.time, "sleep"):
                replacements = fleet.rent_missing_slots(
                    {"CONTROLLER_TOKEN": "x" * 64}, runtime, ledger, mock.Mock(), max_rounds=1
                )
            self.assertEqual(len(replacements), 2)
            current = fleet._current_records(ledger)
            self.assertEqual(sum(fleet._record_gpu_count(item) for item in current.values()), 24)
            self.assertEqual(runtime["desired_slots"], [0, 1, 2])
            self.assertEqual(plan.call_args.args[1].requested_gpus, 16)
            self.assertEqual(plan.call_args.args[1].allowed_gpu_counts, (4, 8))

    def test_shortfall_rescans_but_healthy_working_slot_is_never_destroyed(self):
        class FakeApi:
            def __init__(self):
                self.destroyed = []

            def all_instances(self):
                return [{"id": 100}]

            def destroy(self, instance_id):
                self.destroyed.append(instance_id)
                return {"success": True}

        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            ledger_path.write_text(json.dumps({"instances": [{
                "slot": 0, "instance_id": 100, "machine_id": 10,
                "num_gpus": 8, "dph_total": 3.0,
                "created_utc": "2020-01-01T00:00:00+00:00", "destroyed": False,
            }]}))
            runtime_path.write_text(json.dumps({
                "status": "running", "target_gpu_count": 16, "requested_gpus": 16,
                "instance_count": 1, "desired_slots": [0], "desired_slot_gpus": {"0": 8},
                "repair_policy": {
                    "max_reboot_attempts": 2, "expected_card_ghs": 6.0,
                    "min_hashrate_ratio": 0.7, "marketplace_scan_interval_sec": 60,
                    "max_total_dph": 10,
                },
            }))
            labels = {f"vast-0-gpu-{gpu}" for gpu in range(8)}
            api = FakeApi()
            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "REPAIR_EVENT_LOG", root / "repair.jsonl"), \
                 mock.patch.object(fleet, "rent_missing_slots", return_value=[]) as refill:
                first = fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api, health={"active_worker_labels": sorted(labels), "mining_paused": False}, now=1000,
                )
                fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api, health={"active_worker_labels": sorted(labels), "mining_paused": False}, now=1030,
                )
                fleet.repair_fleet_once(
                    {"VAST_API_KEY": "test", "CONTROLLER_TOKEN": "x" * 64},
                    api=api, health={"active_worker_labels": sorted(labels), "mining_paused": False}, now=1061,
                )
            self.assertEqual(refill.call_count, 2)
            self.assertEqual(first["shortfall_gpu_count"], 8)
            self.assertEqual(api.destroyed, [])

    def test_explicit_desired_slots_preserve_a_hole_when_repairing(self):
        runtime = {
            "instance_count": 4,
            "desired_slots": [0, 1, 2, 4],
            "controller_url": "https://controller.example",
            "worker_bundle_sha256": "a" * 64,
            "template_hash_id": "template",
            "repair_policy": {
                "max_instance_dph": 5,
                "max_total_dph": 20,
                "preferred_reliability": 0.99,
                "reliability_floor": 0.90,
                "reliability_step": 0.01,
                "min_duration_hours": 12,
                "disk_gb": 32,
                "min_download_mbps": 100,
                "min_upload_mbps": 100,
                "search_limit": 100,
            },
        }
        ledger = {
            "instances": [
                {
                    "slot": slot,
                    "instance_id": 100 + slot,
                    "machine_id": 10 + slot,
                    "dph_total": 3.0,
                    "destroyed": False,
                }
                for slot in (0, 1, 2)
            ]
        }
        created_slots = []

        def create(_api, _args, offer, *, slot, instance_count):
            created_slots.append(slot)
            self.assertEqual(instance_count, 4)
            return {
                "slot": slot,
                "instance_id": 200,
                "offer_id": offer["offer_id"],
                "machine_id": offer["machine_id"],
                "dph_total": offer["dph_total"],
                "destroyed": False,
            }

        with tempfile.TemporaryDirectory() as directory, \
             mock.patch.object(fleet, "LEDGER_PATH", Path(directory) / "ledger.json"), \
             mock.patch.object(fleet, "REPAIR_EVENT_LOG", Path(directory) / "repair.jsonl"), \
             mock.patch.object(fleet, "make_plan_with_reliability_fallback", return_value={
                 "offers": [{"offer_id": 500, "machine_id": 50, "dph_total": 3.2}]
             }), \
             mock.patch.object(fleet, "create_rental", side_effect=create), \
             mock.patch.object(fleet.time, "sleep"):
            replacements = fleet.rent_missing_slots(
                {"CONTROLLER_TOKEN": "x" * 64},
                runtime,
                ledger,
                mock.Mock(),
            )

        self.assertEqual(created_slots, [4])
        self.assertEqual([item["slot"] for item in replacements], [4])
        self.assertNotIn(3, [item["slot"] for item in ledger["instances"]])

    def test_add_slots_fills_holes_before_extending_fleet(self):
        self.assertEqual(fleet._next_available_slots([0, 1, 2, 4], 1), [3])
        self.assertEqual(fleet._next_available_slots([0, 1, 2, 4], 3), [3, 5, 6])

    def test_add_slot_updates_desired_set_without_changing_billable_count(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_path = root / "fleet_runtime.json"
            ledger_path = root / "automatic_ledger.json"
            runtime_path.write_text(json.dumps({
                "status": "running",
                "instance_count": 4,
                "desired_slots": [0, 1, 2, 4],
                "requested_gpus": 32,
                "gpu_count": 32,
                "billable_gpu_count": 32,
                "billable_total_dph": 11.5,
                "repair_pid": 123,
                "repair_policy": {"max_instance_dph": 5, "max_total_dph": 25},
            }))
            ledger_path.write_text(json.dumps({"instances": []}))
            args = argparse.Namespace(
                count=1,
                gpus_per_rig=4,
                max_total_dph=None,
                yes_add=True,
                config=root / ".env",
            )
            with mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "pid_command", return_value="fleet_repair_guard.py"):
                self.assertEqual(fleet.add_slots(args), 0)

            persisted = json.loads(runtime_path.read_text())
            self.assertEqual(persisted["desired_slots"], [0, 1, 2, 3, 4])
            self.assertEqual(persisted["instance_count"], 5)
            self.assertEqual(persisted["requested_gpus"], 36)
            self.assertEqual(persisted["desired_slot_gpus"]["3"], 4)
            self.assertEqual(persisted["billable_gpu_count"], 32)
            self.assertEqual(persisted["billable_total_dph"], 11.5)

    def test_set_reliability_updates_policy_without_changing_slots(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_path = root / "fleet_runtime.json"
            runtime_path.write_text(json.dumps({
                "desired_slots": [0, 1, 2, 4],
                "instance_count": 4,
                "repair_policy": {
                    "preferred_reliability": 0.99,
                    "reliability_floor": 0.90,
                },
            }))
            args = argparse.Namespace(
                preferred_reliability=0.97,
                reliability_floor=0.94,
                yes_set=True,
            )
            with mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"):
                self.assertEqual(fleet.set_reliability(args), 0)

            persisted = json.loads(runtime_path.read_text())
            self.assertEqual(persisted["desired_slots"], [0, 1, 2, 4])
            self.assertEqual(persisted["repair_policy"]["preferred_reliability"], 0.97)
            self.assertEqual(persisted["repair_policy"]["reliability_floor"], 0.94)

    def test_reliability_floor_cannot_exceed_preferred(self):
        with self.assertRaises(RuntimeError):
            fleet._validated_reliability(0.95, 0.96)

    def test_set_price_caps_changes_policy_without_touching_billable_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_path = root / "fleet_runtime.json"
            runtime_path.write_text(json.dumps({
                "billable_total_dph": 20.0,
                "max_total_dph": 30.0,
                "repair_policy": {"max_instance_dph": 5.0, "max_total_dph": 30.0},
            }))
            args = argparse.Namespace(
                max_gpu_dph=0.55,
                max_instance_dph=None,
                max_total_dph=28.0,
                yes_set=True,
            )
            with mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"):
                self.assertEqual(fleet.set_price_caps(args), 0)

            persisted = json.loads(runtime_path.read_text())
            self.assertEqual(persisted["repair_policy"]["max_gpu_dph"], 0.55)
            self.assertNotIn("max_instance_dph", persisted["repair_policy"])
            self.assertEqual(persisted["repair_policy"]["max_total_dph"], 28.0)
            self.assertEqual(persisted["max_total_dph"], 28.0)
            self.assertEqual(persisted["billable_total_dph"], 20.0)

    def test_reset_blacklist_preserves_active_rentals(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_path = root / "fleet_runtime.json"
            ledger_path = root / "automatic_ledger.json"
            runtime_path.write_text(json.dumps({
                "repair_policy": {"excluded_machine_ids": [10, 11]},
            }))
            ledger_path.write_text(json.dumps({
                "instances": [{"instance_id": 100, "machine_id": 20, "destroyed": False}],
                "unavailable_offers": [{"offer_id": 1, "machine_id": 30}],
            }))
            args = argparse.Namespace(yes_reset=True)
            with mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"):
                self.assertEqual(fleet.reset_blacklist(args), 0)
            runtime = json.loads(runtime_path.read_text())
            ledger = json.loads(ledger_path.read_text())
            self.assertEqual(runtime["repair_policy"]["excluded_machine_ids"], [])
            self.assertGreater(runtime["repair_policy"]["blacklist_reset_ts"], 0)
            self.assertEqual(ledger["unavailable_offers"], [])
            self.assertFalse(ledger["instances"][0]["destroyed"])

    def test_fresh_zero_worker_rental_is_starting_not_replace(self):
        record = {"created_utc": "2026-08-08T12:00:00+00:00"}
        created = fleet._created_timestamp(record)
        self.assertEqual(
            fleet.instance_worker_state(
                record,
                present=True,
                workers=0,
                now=created + 300,
                startup_grace=1200,
            ),
            "STARTING",
        )
        self.assertEqual(
            fleet.instance_worker_state(
                record,
                present=True,
                workers=0,
                now=created + 1201,
                startup_grace=1200,
            ),
            "REPLACE",
        )
        self.assertEqual(
            fleet.instance_worker_state(
                record,
                present=False,
                workers=0,
                now=created + 10,
                startup_grace=1200,
            ),
            "REPLACE",
        )

    def test_down_zeros_current_billable_cost_and_preserves_last_cost(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            runtime_path = root / "fleet_runtime.json"
            ledger_path = root / "automatic_ledger.json"
            ledger_path.write_text(json.dumps({"instances": []}))
            runtime_path.write_text(json.dumps({
                "status": "running",
                "ledger": str(ledger_path),
                "gpu_count": 8,
                "billable_gpu_count": 8,
                "planned_total_dph": 3.5,
                "billable_total_dph": 3.5,
                "repair_pid": 1,
                "tunnel_pid": 2,
                "awake_pid": 3,
                "controller_pid": 4,
            }))
            args = type("Args", (), {
                "config": root / ".env",
                "yes_destroy": True,
            })()
            with mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "require_config", return_value={"VAST_API_KEY": "test"}), \
                 mock.patch.object(fleet, "stop_repair_guard_safely", return_value=True), \
                 mock.patch.object(fleet, "stop_recorded_process", return_value=True):
                self.assertEqual(fleet.down(args), 0)
            stopped = json.loads(runtime_path.read_text())
            self.assertEqual(stopped["status"], "stopped")
            self.assertEqual(stopped["billable_gpu_count"], 0)
            self.assertEqual(stopped["billable_total_dph"], 0.0)
            self.assertEqual(stopped["last_billable_gpu_count"], 8)
            self.assertEqual(stopped["last_billable_total_dph"], 3.5)

    def test_failed_launch_cleans_recorded_rentals_and_local_processes(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            ledger_path = root / "automatic_ledger.json"
            runtime_path = root / "fleet_runtime.json"
            ledger_path.write_text(json.dumps({
                "instances": [{"instance_id": 777, "destroyed": False}]
            }))
            runtime_path.write_text(json.dumps({
                "controller_pid": 1,
                "tunnel_pid": 2,
                "awake_pid": 3,
                "repair_pid": 4,
            }))
            with mock.patch.object(fleet, "LEDGER_PATH", ledger_path), \
                 mock.patch.object(fleet, "RUNTIME_PATH", runtime_path), \
                 mock.patch.object(fleet, "REPAIR_LOCK", root / "repair.lock"), \
                 mock.patch.object(fleet, "VastApi"), \
                 mock.patch.object(fleet, "destroy") as destroy, \
                 mock.patch.object(fleet, "stop_recorded_process", return_value=True):
                cleaned = fleet.cleanup_failed_launch({"VAST_API_KEY": "test"}, "boom")
            self.assertTrue(cleaned)
            destroy.assert_called_once()
            self.assertEqual(json.loads(runtime_path.read_text())["status"], "launch_failed_cleaned")

    def test_status_candidate_summary_preserves_failure_reason_and_tx_hash(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "controller.jsonl"
            records = [
                {"ts_ms": 900, "event": "private_mint_included", "cpu_verified": True},
                {
                    "ts_ms": 1100,
                    "event": "candidate_rejected",
                    "cpu_verified": True,
                    "reason": "live_contract_eth_call_reverted",
                    "eth_call": {"ok": False, "error": "execution reverted"},
                    "digest_hex": "0xdead",
                    "solution_nonce_hex": "0x" + "01" * 32,
                },
                {
                    "ts_ms": 1200,
                    "event": "private_mint_not_included",
                    "cpu_verified": True,
                    "reason": "flashbots_relay_rejected",
                    "eth_call": {"ok": True, "error": None},
                    "tx": {"local_tx_hash": "0xlocal"},
                    "solution_nonce_hex": "0x" + "02" * 32,
                },
                {
                    "ts_ms": 1300,
                    "event": "private_mint_included",
                    "cpu_verified": True,
                    "eth_call": {"ok": True, "error": None},
                    "private_submission": {"tx_hash": "0xincluded"},
                    "solution_nonce_hex": "0x" + "03" * 32,
                },
            ]
            path.write_text("\n".join(json.dumps(item) for item in records) + "\n")
            summary = fleet.controller_candidate_summary(path, since_ts=1.0)
        self.assertEqual(summary["received"], 3)
        self.assertEqual(summary["cpu_verified"], 3)
        self.assertEqual(summary["simulation_passed"], 2)
        self.assertEqual(summary["simulation_failed"], 1)
        self.assertEqual(summary["private_attempts"], 2)
        self.assertEqual(summary["included"], 1)
        self.assertEqual(summary["last_event"], "private_mint_included")
        self.assertEqual(summary["last_tx_hash"], "0xincluded")


if __name__ == "__main__":
    unittest.main()
