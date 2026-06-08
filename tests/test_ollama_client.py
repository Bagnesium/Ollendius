from __future__ import annotations

import unittest
from http.client import RemoteDisconnected
from unittest.mock import patch

from ollendius_jarvis.ollama_client import OllamaClient, OllamaError


class OllamaClientTests(unittest.TestCase):
    def test_remote_disconnect_becomes_ollama_error(self) -> None:
        client = OllamaClient("http://127.0.0.1:11434")
        with patch(
            "ollendius_jarvis.ollama_client.urlopen",
            side_effect=RemoteDisconnected("closed"),
        ):
            with self.assertRaises(OllamaError) as raised:
                client.list_models()
        self.assertIn("Could not reach Ollama", str(raised.exception))


if __name__ == "__main__":
    unittest.main()
