import unittest

import htk_live_runtime_adapter as adapter
from tests.keccak_reference import keccak_256


class VectorTests(unittest.TestCase):
    def test_empty_legacy_keccak(self):
        self.assertEqual(
            keccak_256(b"").hex(),
            "c5d2460186f7233c927e7db2dcc703c0e500b653ca82273b7bfad8045d85a470",
        )

    def test_successful_eight_gpu_vector_and_calldata(self):
        solution = bytes.fromhex("d4dde4088bf12730014404151050101100000000000000000000000000000000")
        prev_hash = bytes.fromhex("0bee9096a221d1952a0b04e45ed292aee7357088c7eefc0c57106bff2a8d2fdf")
        target = int("00000000000fc0a114853c831963847d1c1a1a5fecb9878e5ea5f30fb0a1ad50", 16)
        expected_digest = "0000000000037a03600282d5d397ae589e9d949bf987dcc2f3cf686b45a778aa"
        self.assertEqual(keccak_256(solution + prev_hash).hex(), expected_digest)
        original = adapter.keccak_256
        adapter.keccak_256 = keccak_256
        try:
            ok, digest, digest_int = adapter.verify_solution_cpu(solution, prev_hash, target)
        finally:
            adapter.keccak_256 = original
        self.assertTrue(ok)
        self.assertEqual(digest.hex(), expected_digest)
        self.assertLessEqual(digest_int, target)
        calldata = "adf2cead" + solution.hex()
        self.assertEqual(
            calldata,
            "adf2ceadd4dde4088bf12730014404151050101100000000000000000000000000000000",
        )

    def test_one_bit_mutation_fails(self):
        solution = bytes.fromhex("d5dde4088bf12730014404151050101100000000000000000000000000000000")
        prev_hash = bytes.fromhex("0bee9096a221d1952a0b04e45ed292aee7357088c7eefc0c57106bff2a8d2fdf")
        target = int("00000000000fc0a114853c831963847d1c1a1a5fecb9878e5ea5f30fb0a1ad50", 16)
        digest = keccak_256(solution + prev_hash)
        self.assertEqual(digest.hex(), "8b28eabc68daad637878239e6c5845b01ad416caa07ff0a166749fb2d57f107e")
        self.assertGreater(int.from_bytes(digest, "big"), target)


if __name__ == "__main__":
    unittest.main()
