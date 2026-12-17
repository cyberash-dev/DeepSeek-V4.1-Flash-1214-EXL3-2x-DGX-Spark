import unittest

import client


class ClientTests(unittest.TestCase):
    def test_targets_the_loopback_chat_endpoint(self) -> None:
        self.assertEqual(client.URL, "http://127.0.0.1:18888/v1/chat/completions")
