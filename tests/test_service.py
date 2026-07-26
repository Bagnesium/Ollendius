from __future__ import annotations

import unittest
from tempfile import TemporaryDirectory
from pathlib import Path
from unittest.mock import patch

from ollendius_jarvis.config import JarvisConfig
from ollendius_jarvis.service import (
    _jarvis_executable,
    build_launch_agent,
    disable_ollama_app_helper,
    ollama_app_helper_status,
)


class ServiceTests(unittest.TestCase):
    def test_launch_agent_uses_configured_model_and_is_silent_by_default(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "qwen3.5:9b",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(config, wake_word="hey", stt_backend="whisper")
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertIn("--model qwen3.5:9b", command)
        self.assertIn("--stt whisper", command)
        self.assertNotIn("--speak", command)
        self.assertIn("curl -fsS --max-time 2 http://127.0.0.1:11434/api/tags", command)
        self.assertIn("ollama serve", command)
        self.assertNotIn("open -ga Ollama", command)
        self.assertNotIn("open -gj -a Ollama", command)

    def test_launch_agent_can_pin_input_device(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "qwen3.5:9b",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(config, input_device="2")
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertIn("--input-device 2", command)

    def test_launch_agent_can_opt_into_speech(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "qwen3.5:9b",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(
                config,
                speak=True,
                tts_backend="kokoro",
                tts_voice="af_heart",
            )
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertIn("--speak", command)
        self.assertIn("--tts-backend kokoro", command)
        self.assertIn("--tts-voice af_heart", command)

    def test_launch_agent_gui_startup_is_explicit_and_hidden(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "llama3.2",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
                "ollama_start_mode": "app",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(config)
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertIn("open -gj -a Ollama", command)
        self.assertNotIn("open -ga Ollama", command)

    def test_launch_agent_auto_startup_does_not_open_gui(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "llama3.2",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
                "ollama_start_mode": "auto",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(config)
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertIn("ollama serve", command)
        self.assertNotIn("open -g", command)

    def test_launch_agent_can_disable_ollama_startup(self) -> None:
        config = JarvisConfig(
            path=Path("/tmp/ollendius-test-config.json"),
            data={
                "default_model": "llama3.2",
                "workspace": ".",
                "ollama_host": "http://127.0.0.1:11434",
                "ollama_start_mode": "none",
            },
        )
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            payload = build_launch_agent(config)
        command = " ".join(str(part) for part in payload["ProgramArguments"])
        self.assertNotIn("ollama serve", command)
        self.assertNotIn("open -g", command)

    def test_jarvis_executable_prefers_invoked_virtualenv_script(self) -> None:
        with TemporaryDirectory() as directory:
            invoked = Path(directory) / "ollendius"
            invoked.write_text("#!/bin/sh\n", encoding="utf-8")
            with patch("ollendius_jarvis.service.sys.argv", [str(invoked)]):
                with patch("ollendius_jarvis.service.shutil.which", return_value="/usr/local/bin/ollendius"):
                    self.assertEqual(_jarvis_executable(), str(invoked.resolve()))

    def test_disable_ollama_app_helper_targets_gui_domain(self) -> None:
        with patch("ollendius_jarvis.service._domain", return_value="gui/502"):
            with patch("ollendius_jarvis.service._launchctl") as launchctl:
                disable_ollama_app_helper()
        launchctl.assert_called_once_with(["disable", "gui/502/com.ollama.ollama"])

    def test_ollama_app_helper_status_reports_disabled_and_not_running(self) -> None:
        disabled = type("Completed", (), {"returncode": 0, "stdout": '"com.ollama.ollama" => disabled'})
        status = type("Completed", (), {"returncode": 0, "stdout": "state = exited"})
        with patch("ollendius_jarvis.service.platform.system", return_value="Darwin"):
            with patch("ollendius_jarvis.service._launchctl", side_effect=[disabled, status]):
                self.assertEqual(ollama_app_helper_status(), "disabled, not running")


if __name__ == "__main__":
    unittest.main()
