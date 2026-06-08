from __future__ import annotations

import unittest

from ollendius_jarvis.safety import is_dangerous_shell, truncate


class SafetyTests(unittest.TestCase):
    def test_blocks_obvious_destructive_commands(self) -> None:
        self.assertTrue(is_dangerous_shell("rm -rf /"))
        self.assertTrue(is_dangerous_shell("sudo rm file"))
        self.assertFalse(is_dangerous_shell("python -m unittest discover -s tests"))

    def test_truncate(self) -> None:
        self.assertEqual(truncate("abc", 10), "abc")
        self.assertIn("truncated", truncate("abcdef", 3))


if __name__ == "__main__":
    unittest.main()
