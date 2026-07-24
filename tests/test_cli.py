from __future__ import annotations

import unittest
from io import StringIO
from types import SimpleNamespace
from unittest.mock import patch

from ollendius_jarvis.cli import _print_process_result


class CLITests(unittest.TestCase):
    def test_print_process_result_does_not_claim_success_on_allowed_failure(self) -> None:
        completed = SimpleNamespace(returncode=5, stdout="", stderr="Boot-out failed")
        output = StringIO()
        with patch("sys.stdout", output):
            _print_process_result(completed, "Stopped always-on Ollendius voice listener.", allow_failure=True)
        text = output.getvalue()
        self.assertIn("No running service to stop cleanly", text)
        self.assertIn("Boot-out failed", text)
        self.assertNotIn("Stopped always-on Ollendius voice listener.", text)


if __name__ == "__main__":
    unittest.main()
