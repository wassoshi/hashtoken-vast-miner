import os
import hashlib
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
    def test_gpu_count_rounds_up_to_eight_gpu_instances(self):
        self.assertEqual(fleet.normalized_capacity(240), (30, 240))
        self.assertEqual(fleet.normalized_capacity(241), (31, 248))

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

    def test_repair_destroys_below_five_and_reuses_the_same_slot(self):
        class FakeApi:
            def __init__(self):
                self.destroyed = []

            def all_instances(self):
                return [{"id": 100}, {"id": 101}]

            def destroy(self, instance_id):
                self.destroyed.append(instance_id)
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
            self.assertEqual(result["destroyed"], 1)
            self.assertEqual(result["replaced"], 1)
            self.assertEqual(api.destroyed, [100])
            self.assertEqual(create.call_args.kwargs["slot"], 0)
            persisted = json.loads(ledger_path.read_text())
            self.assertTrue(persisted["instances"][0]["destroyed"])
            self.assertFalse(persisted["instances"][1]["destroyed"])
            self.assertEqual(persisted["instances"][2]["slot"], 0)
            self.assertEqual(persisted["instances"][2]["instance_id"], 200)
            self.assertEqual(json.loads(runtime_path.read_text())["status"], "repairing")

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
