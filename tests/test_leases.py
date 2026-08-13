import tempfile
import unittest
import json
from pathlib import Path
from unittest import mock

from htk_types import Job, LeaseAllocator


class LeaseTests(unittest.TestCase):
    def test_checkpoint_records_effective_worker_hashrate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            job = Job(bytes(range(32)), 12345, 100)
            allocator = LeaseAllocator(path, "test-session", lease_size=8)
            with mock.patch("htk_types.time.time", side_effect=[1000.0, 1002.0]):
                lease = allocator.allocate(job, "vast-3-gpu-2")
                result = allocator.checkpoint(job, "vast-3-gpu-2", lease["lease_number"], 4)
            self.assertTrue(result["ok"])
            state = json.loads(path.read_text())
            rate = state["worker_rates"]["vast-3-gpu-2"]
            expected_ghs = 4 * (1 << 32) / 2.0 / 1e9
            self.assertAlmostEqual(rate["ghs"], expected_ghs)
            self.assertEqual(rate["updated_ts_ms"], 1002000)

    def test_disjoint_and_persistent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            job = Job(bytes(range(32)), 12345, 100)
            first = LeaseAllocator(path, "test-session", lease_size=8)
            a = first.allocate(job, "a")
            b = first.allocate(job, "b")
            self.assertEqual((int(b["base_start_u64"], 0) - int(a["base_start_u64"], 0)) & ((1 << 64) - 1), 8)
            resumed = LeaseAllocator(path, "test-session", lease_size=8)
            c = resumed.allocate(job, "c")
            self.assertEqual((int(c["base_start_u64"], 0) - int(a["base_start_u64"], 0)) & ((1 << 64) - 1), 16)

    def test_new_job_gets_new_namespace(self):
        with tempfile.TemporaryDirectory() as directory:
            allocator = LeaseAllocator(Path(directory) / "leases.json", "test-session", lease_size=4)
            a = allocator.allocate(Job(bytes(32), 100, 1), "a")
            b = allocator.allocate(Job(bytes([1]) * 32, 100, 2), "a")
            self.assertNotEqual(a["job"]["job_id"], b["job"]["job_id"])
            self.assertEqual(b["lease_number"], 1)

    def test_same_worker_label_resumes_from_checkpoint(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            job = Job(bytes(range(32)), 12345, 100)
            allocator = LeaseAllocator(path, "test-session", lease_size=8)
            original = allocator.allocate(job, "vast-4-gpu-2")
            committed = allocator.checkpoint(job, "vast-4-gpu-2", original["lease_number"], 3)
            self.assertTrue(committed["ok"])
            replacement = LeaseAllocator(path, "test-session", lease_size=8).allocate(job, "vast-4-gpu-2")
            self.assertEqual(replacement["lease_number"], original["lease_number"])
            self.assertEqual(replacement["lease_resume_index"], 3)
            self.assertEqual(replacement["base_count"], 5)
            self.assertEqual(
                (int(replacement["base_start_u64"], 0) - int(original["base_start_u64"], 0)) & ((1 << 64) - 1),
                3,
            )

    def test_completed_lease_is_not_replayed(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            job = Job(bytes(range(32)), 12345, 100)
            allocator = LeaseAllocator(path, "test-session", lease_size=8)
            first = allocator.allocate(job, "a")
            self.assertTrue(allocator.checkpoint(job, "a", first["lease_number"], 8)["finished"])
            second = allocator.allocate(job, "a")
            self.assertNotEqual(second["lease_number"], first["lease_number"])
            self.assertEqual(
                (int(second["base_start_u64"], 0) - int(first["base_start_u64"], 0)) & ((1 << 64) - 1),
                8,
            )

    def test_stale_lease_can_move_to_another_worker_without_a_gap(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "leases.json"
            job = Job(bytes(range(32)), 12345, 100)
            allocator = LeaseAllocator(path, "test-session", lease_size=8, cross_worker_reclaim_sec=60)
            first = allocator.allocate(job, "failed-label")
            allocator.checkpoint(job, "failed-label", first["lease_number"], 4)
            state = json.loads(path.read_text())
            state["active_leases"][str(first["lease_number"])]["last_checkpoint_ts_ms"] = 0
            path.write_text(json.dumps(state))
            rescued_allocator = LeaseAllocator(path, "test-session", lease_size=8, cross_worker_reclaim_sec=60)
            rescued = rescued_allocator.allocate(job, "healthy-label")
            self.assertEqual(rescued["lease_number"], first["lease_number"])
            self.assertEqual(rescued["lease_resume_index"], 4)
            self.assertEqual(rescued["base_count"], 4)
            late = rescued_allocator.checkpoint(job, "failed-label", first["lease_number"], 5)
            self.assertEqual(late["reason"], "lease_reassigned")


if __name__ == "__main__":
    unittest.main()
