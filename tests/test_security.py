import itertools
import unittest
import urllib.error
from pathlib import Path
from unittest import mock

import htk_gpu_worker as worker


ROOT = Path(__file__).resolve().parents[1]


class SecurityTests(unittest.TestCase):
    def test_gpu_worker_has_no_sign_or_broadcast_path(self):
        source = (ROOT / "htk_gpu_worker.py").read_text()
        for forbidden in ("send_raw_transaction", "eth_sendRawTransaction", "sign_transaction", "Account.from_key"):
            self.assertNotIn(forbidden, source)

    def test_controller_has_no_public_broadcast_fallback(self):
        source = (ROOT / "trusted_controller.py").read_text()
        self.assertNotIn("send_raw_transaction", source)
        self.assertIn("privacy_hints=[\"hash\"]", source)
        self.assertIn("cancel_private_transaction", source)

    def test_public_release_has_no_pinned_personal_wallet(self):
        fleet_source = (ROOT / "htk_fleet.py").read_text()
        controller_source = (ROOT / "trusted_controller.py").read_text()
        self.assertNotIn("if mint_address.lower() !=", fleet_source)
        self.assertIn(
            'DEFAULT_MINT_ADDRESS = "0x0000000000000000000000000000000000000000"',
            controller_source,
        )
        self.assertIn('"EXPECTED_MINT_ADDRESS": mint_address', fleet_source)

    def test_flashbots_private_method_and_header(self):
        source = (ROOT / "flashbots_private_tx.py").read_text()
        self.assertIn('DEFAULT_PROTECT_URL = "https://rpc.flashbots.net/fast"', source)
        self.assertIn('"eth_sendRawTransaction"', source)
        self.assertIn('"eth_sendPrivateTransaction"', source)
        self.assertIn('"X-Flashbots-Signature"', source)
        self.assertIn('"eth_cancelPrivateTransaction"', source)
        self.assertIn('def authenticated_relay_probe', source)
        self.assertIn('"transaction_sent": False', source)
        self.assertIn('"gas_spent": False', source)
        self.assertIn('return "0x" + value.hex().removeprefix("0x")', source)

    def test_worker_obeys_controller_pause_signal(self):
        source = (ROOT / "htk_gpu_worker.py").read_text()
        self.assertIn('if lease.get("paused")', source)
        self.assertIn('if status.get("paused")', source)
        self.assertIn('"mining_paused"', source)

    def test_operational_defaults(self):
        worker = (ROOT / "htk_gpu_worker.py").read_text()
        launcher = (ROOT / "run_8gpu_vast.sh").read_text()
        worker_env = (ROOT / ".env.worker.example").read_text()
        fleet_manager = (ROOT / "vast_fleet_manager.py").read_text()
        self.assertIn('os.getenv("JOB_POLL_SEC", "45.0")', worker)
        self.assertIn('JOB_POLL_SEC="${JOB_POLL_SEC:-45.0}"', launcher)
        self.assertIn("JOB_POLL_SEC=45.0", worker_env)
        self.assertIn('p.add_argument("--min-cuda", type=float, default=13.0)', fleet_manager)

    def test_launcher_refuses_missing_frozen_selftest_snapshot(self):
        launcher = (ROOT / "run_8gpu_vast.sh").read_text()
        self.assertIn('SELFTEST_SNAPSHOT="frozen/job_snapshot.json"', launcher)
        self.assertIn('if [ ! -s "$SELFTEST_SNAPSHOT" ]', launcher)

    def test_worker_retries_controller_transport_without_spooling_candidate(self):
        class FakeResponse:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

            def read(self):
                return b'{"ok": true}'

        client = worker.ControllerClient("https://controller.example", "scope-token", 2, False)
        clock = itertools.count(start=0, step=2)
        with mock.patch.object(
            worker.urllib.request,
            "urlopen",
            side_effect=[urllib.error.URLError("temporary"), FakeResponse()],
        ) as urlopen, mock.patch.object(worker.time, "time", side_effect=clock), \
             mock.patch.object(worker.time, "sleep"):
            result = client.submit({"solution_nonce_hex": "0x" + "00" * 32})
        self.assertTrue(result["ok"])
        self.assertEqual(urlopen.call_count, 2)
        source = (ROOT / "htk_gpu_worker.py").read_text()
        self.assertNotIn("candidate_spool", source)


if __name__ == "__main__":
    unittest.main()
