import argparse
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import vast_fleet_manager as vast


def args():
    return argparse.Namespace(
        limit=100,
        instances=2,
        min_reliability=0.98,
        min_cuda=13.0,
        min_duration_hours=12,
        disk_gb=32,
        min_download_mbps=100,
        min_upload_mbps=100,
        max_gpu_dph=0.625,
        max_total_dph=10.0,
    )


def offer(ident, machine, price, reliability=0.99, gpu_count=8):
    return {
        "id": ident,
        "machine_id": machine,
        "host_id": machine + 100,
        "gpu_name": "RTX 5090",
        "num_gpus": gpu_count,
        "verified": True,
        "dph_total": price,
        "reliability": reliability,
        "cuda_max_good": 13.0,
        "duration": 86400,
        "disk_space": 100,
        "inet_down": 1000,
        "inet_up": 1000,
        "rentable": True,
        "rented": False,
    }


class VastTests(unittest.TestCase):
    def test_reboot_uses_documented_vast_endpoint(self):
        api = vast.VastApi("test-key")
        with mock.patch.object(api, "call", return_value={"success": True}) as call:
            self.assertEqual(api.reboot(123), {"success": True})
        call.assert_called_once_with("PUT", "/api/v0/instances/reboot/123/")

    def test_query_representation(self):
        query = vast.search_payload(args())
        self.assertEqual(query["type"], "on-demand")
        self.assertEqual(query["gpu_name"], {"in": ["RTX_5090", "RTX 5090"]})
        self.assertEqual(query["num_gpus"], {"in": [4, 8]})
        self.assertEqual(query["dph_total"], {"lte": 5.0})
        self.assertEqual(query["cuda_max_good"], {"gte": 13.0})
        self.assertEqual(query["order"], [["dph_total", "asc"]])

    def test_cheapest_distinct_machines(self):
        selected = vast.select_offers(
            [offer(1, 10, 3.0), offer(2, 10, 3.1), offer(3, 11, 4.0), offer(4, 12, 6.0)],
            args(),
        )
        self.assertEqual([item["offer_id"] for item in selected], [1, 3])

    def test_cheapest_exact_capacity_can_mix_four_and_eight_gpu_rigs(self):
        requested = args()
        requested.requested_gpus = 12
        selected = vast.select_offers(
            [
                offer(1, 10, 3.0, gpu_count=8),
                offer(2, 11, 1.9, gpu_count=4),
                offer(3, 12, 3.2, gpu_count=8),
                offer(4, 13, 2.0, gpu_count=4),
            ],
            requested,
        )
        self.assertEqual(sum(item["num_gpus"] for item in selected), 12)
        self.assertEqual({item["offer_id"] for item in selected}, {1, 2})

    def test_per_gpu_cap_applies_equally_to_four_and_eight_gpu_rigs(self):
        requested = args()
        requested.requested_gpus = 4
        selected = vast.select_offers(
            [offer(1, 10, 2.6, gpu_count=4), offer(2, 11, 2.4, gpu_count=4)],
            requested,
        )
        self.assertEqual([item["offer_id"] for item in selected], [2])

    def test_replacement_excludes_every_previously_used_machine(self):
        requested = args()
        requested.instances = 1
        requested.excluded_machine_ids = [10]
        selected = vast.select_offers(
            [offer(1, 10, 2.0), offer(2, 11, 3.0)],
            requested,
        )
        self.assertEqual([item["offer_id"] for item in selected], [2])

    def test_current_api_verified_representation(self):
        current = offer(1, 10, 3.0)
        current.pop("verified")
        current["verification"] = "verified"
        current["vericode"] = 1
        self.assertTrue(vast.compliant(current, args()))

    def test_unverified_current_api_offer_is_rejected(self):
        current = offer(1, 10, 3.0)
        current.pop("verified")
        current["verification"] = "unverified"
        current["vericode"] = 0
        self.assertFalse(vast.compliant(current, args()))

    def test_reliability_relaxes_only_until_fleet_is_full(self):
        inventory = [
            offer(1, 10, 4.00, 0.995),
            offer(2, 11, 3.50, 0.991),
            offer(3, 12, 3.00, 0.985),
            offer(4, 13, 2.50, 0.970),
        ]

        class FakeApi:
            def __init__(self):
                self.thresholds = []

            def search(self, query):
                threshold = query["reliability"]["gte"]
                self.thresholds.append(threshold)
                return [item for item in inventory if item["reliability"] >= threshold]

        requested = args()
        requested.instances = 3
        requested.max_total_dph = 20
        fake = FakeApi()
        selected, floor, attempts = vast.select_offers_with_reliability_fallback(
            fake, requested, preferred=0.99, floor=0.95, step=0.01
        )
        self.assertEqual(fake.thresholds, [0.99, 0.98])
        self.assertEqual(floor, 0.98)
        self.assertEqual([item["offer_id"] for item in selected], [3, 2, 1])
        self.assertEqual(attempts[-1]["distinct_compliant_found"], 3)

    def test_reliability_fallback_never_relaxes_cuda_or_price(self):
        bad_cuda = offer(10, 20, 1.0, 0.99)
        bad_cuda["cuda_max_good"] = 12.8
        too_expensive = offer(11, 21, 6.0, 0.99)

        class FakeApi:
            def search(self, query):
                return [bad_cuda, too_expensive]

        requested = args()
        requested.instances = 1
        with self.assertRaisesRegex(RuntimeError, "No other safety or price constraint was relaxed"):
            vast.select_offers_with_reliability_fallback(
                FakeApi(), requested, preferred=0.99, floor=0.97, step=0.01
            )

    def test_partial_marketplace_fill_is_explicit_and_keeps_hard_constraints(self):
        inventory = [
            offer(1, 10, 2.50, 0.995),
            offer(2, 11, 3.00, 0.930),
        ]

        class FakeApi:
            def search(self, query):
                threshold = query["reliability"]["gte"]
                return [item for item in inventory if item["reliability"] >= threshold]

        requested = args()
        requested.instances = 3
        requested.max_total_dph = 15
        requested.allow_partial = True
        with mock.patch.object(vast.time, "sleep"):
            plan = vast.make_plan_with_reliability_fallback(
                FakeApi(), requested, preferred=0.99, floor=0.90, step=0.01
            )
        self.assertTrue(plan["partial_marketplace_fill"])
        self.assertEqual(plan["requested_instance_count"], 3)
        self.assertEqual(plan["instance_count"], 2)
        self.assertEqual(plan["requested_gpu_count"], 24)
        self.assertEqual(plan["gpu_count"], 16)
        self.assertEqual(plan["shortfall_gpu_count"], 8)
        self.assertTrue(all(item["cuda_max_good"] >= 13.0 for item in plan["offers"]))
        self.assertTrue(all(item["dph_total"] <= 5.0 for item in plan["offers"]))

    def test_full_fleet_mode_still_stops_on_marketplace_shortfall(self):
        class FakeApi:
            def search(self, query):
                return [offer(1, 10, 2.5, 0.99)]

        requested = args()
        requested.instances = 2
        requested.allow_partial = False
        with mock.patch.object(vast.time, "sleep"):
            with self.assertRaisesRegex(RuntimeError, "requested 16 GPUs"):
                vast.make_plan_with_reliability_fallback(
                    FakeApi(), requested, preferred=0.99, floor=0.98, step=0.01
                )

    def test_plan_hash_tamper_detection(self):
        base = {"schema": "htk-vast-plan-v1", "offers": [{"offer_id": 1}], "planned_total_dph": 3.0}
        base["plan_sha256"] = vast.digest(base)
        vast.verify_plan(base)
        base["planned_total_dph"] = 9.0
        with self.assertRaises(RuntimeError):
            vast.verify_plan(base)

    def test_rent_uses_current_instance_env_object(self):
        class FakeApi:
            def __init__(self):
                self.payload = None

            def create(self, offer_id, payload):
                self.payload = payload
                return {"success": True, "new_contract": 12345}

        with tempfile.TemporaryDirectory() as directory:
            plan = {
                "schema": "htk-vast-plan-v1",
                "planned_total_dph": 3.0,
                "instance_count": 1,
                "offers": [{"offer_id": 7, "machine_id": 9, "dph_total": 3.0}],
            }
            plan["plan_sha256"] = vast.digest(plan)
            plan_path = Path(directory) / "plan.json"
            ledger_path = Path(directory) / "ledger.json"
            plan_path.write_text(json.dumps(plan))
            request = argparse.Namespace(
                execute=True,
                yes_rent=True,
                plan=str(plan_path),
                ledger=str(ledger_path),
                confirm_plan_sha256=plan["plan_sha256"],
                max_total_dph=5.0,
                controller_url="https://example.invalid",
                package_url="",
                package_sha256="a" * 64,
                template_hash_id="template-test",
                image="",
                disk_gb=32,
                runtype="ssh",
                onstart="",
                ack_private_vpn_http=False,
            )
            api = FakeApi()
            with mock.patch.dict(os.environ, {"CONTROLLER_TOKEN": "scope-token"}, clear=False):
                vast.rent(api, request)
            self.assertIsInstance(api.payload["env"], dict)
            self.assertEqual(api.payload["env"]["CONTROLLER_TOKEN"], "scope-token")
            self.assertEqual(api.payload["env"]["HTK_INSTANCE_SLOT"], "0")
            self.assertEqual(api.payload["env"]["GPUS_PER_INSTANCE"], "8")
            self.assertEqual(api.payload["label"], "hashtoken-00")
            self.assertEqual(api.payload["runtype"], "ssh")

    def test_rent_keeps_successful_slots_when_one_ask_disappears(self):
        class FakeApi:
            def create(self, offer_id, payload):
                if offer_id == 8:
                    raise vast.VastApiError(
                        "PUT",
                        "/api/v0/asks/8",
                        400,
                        '{"success":false,"error":"invalid_args","msg":"no_such_ask"}',
                    )
                return {"success": True, "new_contract": 1000 + offer_id}

        with tempfile.TemporaryDirectory() as directory:
            plan = {
                "schema": "htk-vast-plan-v1",
                "planned_total_dph": 9.0,
                "instance_count": 3,
                "offers": [
                    {"offer_id": 7, "machine_id": 70, "dph_total": 3.0},
                    {"offer_id": 8, "machine_id": 80, "dph_total": 3.0},
                    {"offer_id": 9, "machine_id": 90, "dph_total": 3.0},
                ],
            }
            plan["plan_sha256"] = vast.digest(plan)
            plan_path = Path(directory) / "plan.json"
            ledger_path = Path(directory) / "ledger.json"
            plan_path.write_text(json.dumps(plan))
            request = argparse.Namespace(
                execute=True,
                yes_rent=True,
                plan=str(plan_path),
                ledger=str(ledger_path),
                confirm_plan_sha256=plan["plan_sha256"],
                max_total_dph=10.0,
                controller_url="https://example.invalid",
                package_url="",
                package_sha256="a" * 64,
                template_hash_id="template-test",
                image="",
                disk_gb=32,
                runtype="ssh",
                onstart="",
                ack_private_vpn_http=False,
            )
            with mock.patch.dict(os.environ, {"CONTROLLER_TOKEN": "scope-token"}, clear=False), \
                 mock.patch.object(vast.time, "sleep"):
                vast.rent(FakeApi(), request)

            ledger = json.loads(ledger_path.read_text())
            self.assertEqual([item["slot"] for item in ledger["instances"]], [0, 2])
            self.assertEqual([item["machine_id"] for item in ledger["instances"]], [70, 90])
            self.assertEqual(ledger["unavailable_offers"][0]["offer_id"], 8)
            self.assertEqual(ledger["unavailable_offers"][0]["machine_id"], 80)
            self.assertEqual(ledger["failed_slot"], 1)

    def test_destroy_treats_manually_deleted_instance_as_success(self):
        class FakeApi:
            def destroy(self, instance_id):
                raise vast.VastApiError(
                    "DELETE",
                    f"/api/v0/instances/{instance_id}",
                    404,
                    '{"success": false, "error": "no_such_instance"}',
                )

        with tempfile.TemporaryDirectory() as directory:
            ledger_path = Path(directory) / "ledger.json"
            ledger_path.write_text(json.dumps({"instances": [{"instance_id": 123, "destroyed": False}]}))
            request = argparse.Namespace(ledger=str(ledger_path), execute=True, yes_destroy=True)
            with mock.patch.object(vast.time, "sleep"):
                vast.destroy(FakeApi(), request)
            ledger = json.loads(ledger_path.read_text())
            self.assertTrue(ledger["instances"][0]["destroyed"])
            self.assertTrue(ledger["instances"][0]["destroy_response"]["already_absent"])

    def test_all_instances_follows_current_api_pagination(self):
        class FakeApi(vast.VastApi):
            def __init__(self):
                self.paths = []

            def call(self, method, path, payload=None):
                self.paths.append(path)
                if "after_token=" not in path:
                    return {
                        "instances": [{"id": index} for index in range(1, 26)],
                        "next_token": "page-two",
                    }
                return {"instances": [{"id": 26}], "next_token": None}

        api = FakeApi()
        with mock.patch.object(vast.time, "sleep"):
            instances = api.all_instances()
        self.assertEqual([item["id"] for item in instances], list(range(1, 27)))
        self.assertEqual(len(api.paths), 2)
        self.assertIn("after_token=page-two", api.paths[1])


if __name__ == "__main__":
    unittest.main()
