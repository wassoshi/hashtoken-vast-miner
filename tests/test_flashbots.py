import unittest
from unittest import mock

try:
    from flashbots_private_tx import FlashbotsPrivateTxClient
except ModuleNotFoundError:
    FlashbotsPrivateTxClient = None


AUTH_KEY = "0x" + "11" * 32


@unittest.skipIf(
    FlashbotsPrivateTxClient is None,
    "controller dependencies are not installed in the dependency-free worker test environment",
)
class FlashbotsTransportTests(unittest.TestCase):
    def test_authenticated_probe_accepts_expected_false_cancel_result(self):
        client = FlashbotsPrivateTxClient(auth_private_key=AUTH_KEY)
        with mock.patch.object(
            client,
            "_post",
            return_value=({"jsonrpc": "2.0", "id": 1, "result": False}, 200),
        ) as post:
            result = client.authenticated_relay_probe()
        self.assertTrue(result["ok"])
        self.assertTrue(result["authenticated_header_accepted"])
        self.assertFalse(result["relay_cancel_result"])
        self.assertFalse(result["transaction_sent"])
        self.assertFalse(result["gas_spent"])
        payload = post.call_args.args[1]
        self.assertEqual(payload["method"], "eth_cancelPrivateTransaction")
        self.assertRegex(payload["params"][0]["txHash"], r"^0x[0-9a-f]{64}$")
        self.assertTrue(post.call_args.kwargs["signed_relay_request"])
        self.assertTrue(post.call_args.kwargs["allow_json_rpc_error"])

    def test_authenticated_probe_accepts_live_relay_tx_not_found_response(self):
        client = FlashbotsPrivateTxClient(auth_private_key=AUTH_KEY)
        with mock.patch.object(
            client,
            "_post",
            return_value=({
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32700, "message": "tx not found", "data": None},
            }, 200),
        ):
            result = client.authenticated_relay_probe()
        self.assertTrue(result["ok"])
        self.assertEqual(result["relay_response"], "tx_not_found")

    def test_authenticated_probe_does_not_mask_relay_rejection(self):
        client = FlashbotsPrivateTxClient(auth_private_key=AUTH_KEY)
        with mock.patch.object(
            client,
            "_post",
            return_value=({
                "jsonrpc": "2.0",
                "id": 1,
                "error": {"code": -32025, "message": "invalid flashbots signature"},
            }, 403),
        ):
            with self.assertRaisesRegex(RuntimeError, "invalid flashbots signature"):
                client.authenticated_relay_probe()


if __name__ == "__main__":
    unittest.main()
