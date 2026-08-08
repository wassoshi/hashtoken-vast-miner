import json
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace

import trusted_controller as controller
from htk_types import Job
from tests.keccak_reference import keccak_256


SOLUTION = bytes.fromhex("d4dde4088bf12730014404151050101100000000000000000000000000000000")
PREV = bytes.fromhex("0bee9096a221d1952a0b04e45ed292aee7357088c7eefc0c57106bff2a8d2fdf")
TARGET = int("00000000000fc0a114853c831963847d1c1a1a5fecb9878e5ea5f30fb0a1ad50", 16)


class FakeGateway:
    def __init__(self, job):
        self.job = job

    def fetch_job(self):
        return self.job

    def simulate_mint(self, address, solution):
        return True, None

    def mint_calldata(self, solution):
        return "0xadf2cead" + solution.hex()

    def estimate_gas(self, address, solution, fallback):
        return 100000

    def build_signed_mint(self, *args):
        return "0xraw", "0xtx", {"nonce": 0, "gas_limit": 100000}

    def block_number(self):
        return 125

    def receipt(self, tx_hash):
        return {"status": 1, "blockNumber": 126}


def state_for(job, log_path):
    state = controller.ControllerState.__new__(controller.ControllerState)
    state.args = SimpleNamespace(
        job_refresh_sec=0,
        controller_log=str(log_path),
        live_submit=False,
    )
    state.gateway = FakeGateway(job)
    state.job_lock = threading.Lock()
    state.candidate_lock = threading.Lock()
    state.cached_job = job
    state.cached_at = 0
    state.seen = set()
    state.seen_results = {}
    state.halted = False
    state.halt_reason = ""
    state.mint_address = controller.DEFAULT_MINT_ADDRESS
    return state


class ControllerTests(unittest.TestCase):
    def test_worker_package_endpoint_requires_scoped_token(self):
        with tempfile.TemporaryDirectory() as directory:
            package = Path(directory) / "worker.tar.gz"
            package.write_bytes(b"worker-only-test-bundle")
            controller.Handler.state = SimpleNamespace(
                args=SimpleNamespace(controller_token="scope-token", package_file=str(package))
            )
            server = ThreadingHTTPServer(("127.0.0.1", 0), controller.Handler)
            thread = threading.Thread(target=server.serve_forever, daemon=True)
            thread.start()
            url = f"http://127.0.0.1:{server.server_address[1]}/package"
            try:
                with self.assertRaises(urllib.error.HTTPError) as denied:
                    urllib.request.urlopen(url, timeout=2)
                self.assertEqual(denied.exception.code, 401)
                request = urllib.request.Request(url, headers={"Authorization": "Bearer scope-token"})
                with urllib.request.urlopen(request, timeout=2) as response:
                    self.assertEqual(response.read(), b"worker-only-test-bundle")
            finally:
                server.shutdown()
                server.server_close()
                thread.join(timeout=2)

    def test_worker_health_registry(self):
        state = controller.ControllerState.__new__(controller.ControllerState)
        state.args = SimpleNamespace(worker_active_sec=120, live_submit=False)
        state.worker_lock = threading.Lock()
        state.workers = {}
        state.halted = False
        state.halt_reason = ""
        job = Job(PREV, TARGET, 123)
        state.current_job = lambda: job
        state.note_worker("vast-2-gpu-7", activity="job_poll")
        health = state.health()
        self.assertEqual(health["active_workers"], 1)
        self.assertEqual(health["workers_seen"], 1)

    def test_exact_candidate_dry_run_path(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Job(PREV, TARGET, 123)
            state = state_for(job, Path(directory) / "controller.jsonl")
            original = controller.verify_solution_cpu
            controller.verify_solution_cpu = lambda solution, prev, target: (
                int.from_bytes(keccak_256(solution + prev), "big") <= target,
                keccak_256(solution + prev),
                int.from_bytes(keccak_256(solution + prev), "big"),
            )
            try:
                status, result = state.process_candidate({
                    "worker_label": "vast-0-gpu-4",
                    "job": job.as_json(),
                    "solution_nonce_hex": "0x" + SOLUTION.hex(),
                })
            finally:
                controller.verify_solution_cpu = original
            self.assertEqual(status, 200)
            self.assertTrue(result["ok"])
            self.assertTrue(result["dry_run"])
            self.assertTrue(result["eth_call"]["ok"])
            self.assertEqual(result["calldata"], "0xadf2cead" + SOLUTION.hex())

    def test_stale_candidate_is_rejected_before_simulation(self):
        with tempfile.TemporaryDirectory() as directory:
            candidate_job = Job(PREV, TARGET, 123)
            live_job = Job(bytes([9]) * 32, TARGET, 124)
            state = state_for(live_job, Path(directory) / "controller.jsonl")
            status, result = state.process_candidate({
                "worker_label": "vast-0-gpu-0",
                "job": candidate_job.as_json(),
                "solution_nonce_hex": "0x" + SOLUTION.hex(),
            })
            self.assertEqual(status, 409)
            self.assertEqual(result["reason"], "stale_job")

    def test_live_candidate_is_persisted_then_continuous_mining_resumes(self):
        with tempfile.TemporaryDirectory() as directory:
            job = Job(PREV, TARGET, 123)
            root = Path(directory)
            state = state_for(job, root / "controller.jsonl")
            state.args = SimpleNamespace(**{
                **vars(state.args),
                "live_submit": True,
                "valid_solution_file": str(root / "valid_solution.json"),
                "terminal_result_file": str(root / "candidate_terminal.json"),
                "solution_history_dir": str(root / "solutions"),
                "gas_fallback": 140000,
                "mint_private_key": "0xkey",
                "max_fee_gwei": 40,
                "priority_fee_gwei": 2,
                "max_eth_spend": 0.02,
                "private_windows": 1,
                "private_max_blocks": 5,
                "flashbots_fast": True,
                "receipt_poll_sec": 0,
            })
            state.preflight = lambda require_pin: {"ok": True}
            state.notify_valid_solution = lambda result: None

            class Relay:
                calls = 0

                def send_private_transaction(self, *args, **kwargs):
                    self.calls += 1
                    return SimpleNamespace(
                        ok=True,
                        tx_hash="0xtx",
                        method="flashbots_protect_eth_sendRawTransaction",
                    )

            relay = Relay()
            state.flashbots = relay
            original = controller.verify_solution_cpu
            controller.verify_solution_cpu = lambda solution, prev, target: (
                True,
                keccak_256(solution + prev),
                int.from_bytes(keccak_256(solution + prev), "big"),
            )
            candidate = {
                "worker_label": "vast-0-gpu-4",
                "job": job.as_json(),
                "solution_nonce_hex": "0x" + SOLUTION.hex(),
            }
            try:
                status, result = state.process_candidate(candidate)
                duplicate_status, duplicate = state.process_candidate(candidate)
            finally:
                controller.verify_solution_cpu = original
            self.assertEqual(status, 200)
            self.assertTrue(result["ok"])
            self.assertFalse(state.halted)
            self.assertEqual(state.halt_reason, "")
            self.assertTrue(result["continuous_mining"])
            self.assertTrue((root / "valid_solution.json").is_file())
            self.assertTrue((root / "candidate_terminal.json").is_file())
            self.assertEqual(len(list((root / "solutions").glob("*_valid.json"))), 1)
            self.assertEqual(len(list((root / "solutions").glob("*_terminal.json"))), 1)
            self.assertEqual(duplicate_status, 200)
            self.assertTrue(duplicate["duplicate"])
            self.assertEqual(relay.calls, 1)

    def test_private_inclusion_monitor(self):
        state = controller.ControllerState.__new__(controller.ControllerState)
        state.args = SimpleNamespace(
            private_windows=1,
            private_max_blocks=5,
            flashbots_fast=True,
            receipt_poll_sec=0,
        )
        state.gateway = SimpleNamespace(
            block_number=lambda: 100,
            receipt=lambda tx_hash: {"status": 1, "blockNumber": 101},
        )
        state.current_job = lambda force=False: Job(PREV, TARGET, 100)

        class Relay:
            def send_private_transaction(self, *args, **kwargs):
                return SimpleNamespace(ok=True, tx_hash="0xabc", method="eth_sendPrivateTransaction")

            def cancel_private_transaction(self, tx_hash):
                raise AssertionError("included transaction must not be cancelled")

        state.flashbots = Relay()
        result = state._private_send_and_monitor("0xraw", "0xlocal", Job(PREV, TARGET, 100))
        self.assertTrue(result["included"])
        self.assertEqual(result["receipt"]["status"], 1)


if __name__ == "__main__":
    unittest.main()
