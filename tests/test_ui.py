from __future__ import annotations

import contextlib
import io
import unittest
from os import terminal_size
from unittest.mock import patch

from ollendius_jarvis import ui


class UITests(unittest.TestCase):
    def test_animation_style_auto_selects_cinematic_for_large_terminal(self) -> None:
        with patch("ollendius_jarvis.ui.shutil.get_terminal_size", return_value=terminal_size((100, 30))):
            self.assertEqual(ui.animation_style("auto"), "cinematic")

    def test_animation_style_auto_selects_compact_for_small_terminal(self) -> None:
        with patch("ollendius_jarvis.ui.shutil.get_terminal_size", return_value=terminal_size((80, 20))):
            self.assertEqual(ui.animation_style("auto"), "compact")

    def test_animation_style_env_override_wins(self) -> None:
        with patch.dict("ollendius_jarvis.ui.os.environ", {"OLLENDIUS_ANIMATION_STYLE": "compact"}):
            self.assertEqual(ui.animation_style("cinematic"), "compact")

    def test_resolve_animation_design_uses_builtin_preset(self) -> None:
        with patch("ollendius_jarvis.ui.shutil.get_terminal_size", return_value=terminal_size((100, 30))):
            design = ui.resolve_animation_design(preset="ember")
        self.assertEqual(design.style, "cinematic")
        self.assertEqual(design.theme.name, "ember")
        self.assertEqual(design.fps, 22)

    def test_resolve_animation_design_uses_custom_preset(self) -> None:
        design = ui.resolve_animation_design(
            preset="my-preset",
            custom_presets={"my-preset": {"style": "compact", "theme": "mono", "fps": 12}},
        )
        self.assertEqual(design.style, "compact")
        self.assertEqual(design.theme.name, "mono")
        self.assertEqual(design.fps, 12)

    def test_cinematic_frame_contains_hud_and_preview(self) -> None:
        with patch("ollendius_jarvis.ui.shutil.get_terminal_size", return_value=terminal_size((100, 30))):
            frame = ui._speech_frame(
                1.25,
                label="Ollendius",
                preview="Hello from the local assistant.",
                style="cinematic",
            )
        self.assertIn("OLLENDIUS // VOICE CORE", frame)
        self.assertIn("Hello from the local assistant.", frame)
        self.assertIn("╔", frame)

    def test_small_terminal_falls_back_to_compact_frame(self) -> None:
        with patch("ollendius_jarvis.ui.shutil.get_terminal_size", return_value=terminal_size((70, 18))):
            frame = ui._speech_frame(
                0.5,
                label="Ollendius",
                preview="This should stay compact.",
                style="cinematic",
            )
        self.assertIn("Ollendius speaking", frame)
        self.assertNotIn("VOICE CORE", frame)
        self.assertEqual(frame.count("\n"), 0)

    def test_cinematic_canvas_uses_alternate_screen_and_clears(self) -> None:
        stream = io.StringIO()
        with patch("ollendius_jarvis.ui.sys.stderr", stream):
            with ui._SpeechCanvas("cinematic") as canvas:
                canvas.draw("frame")
        output = stream.getvalue()
        self.assertIn("\033[?1049h", output)
        self.assertIn("\033[H\033[2J", output)
        self.assertIn("\033[?1049l", output)

    def test_preview_animations_uses_real_tts(self) -> None:
        with (
            patch("ollendius_jarvis.ui.animations_enabled", return_value=True),
            patch("ollendius_jarvis.ui.status", side_effect=lambda _msg: contextlib.nullcontext()),
            patch("ollendius_jarvis.voice.speak") as speak,
        ):
            ui.preview_animations(
                text="Local AI, clean terminal output",
                include_status=False,
                voice_settings={"tts_backend": "kokoro"},
            )
        speak.assert_called_once()
        kwargs = speak.call_args.kwargs
        self.assertTrue(kwargs["block"])
        self.assertEqual(kwargs["backend"], "kokoro")

    def test_token_stream_renderer_keeps_answer_on_stdout_and_status_on_stderr(self) -> None:
        stdout = io.StringIO()
        stderr = io.StringIO()
        design = ui.resolve_animation_design(style="compact", theme="mono")
        renderer = ui.TokenStreamRenderer(model="llama3.2", design=design, enabled=True)
        with (
            patch("ollendius_jarvis.ui.sys.stdout", stdout),
            patch("ollendius_jarvis.ui.sys.stderr", stderr),
        ):
            renderer.start()
            renderer.write("Hello")
            renderer.write(" world")
            renderer.finish()
        self.assertEqual(stdout.getvalue(), "ollendius[llama3.2]> Hello world\n")
        self.assertIn("STREAM", stderr.getvalue())


if __name__ == "__main__":
    unittest.main()
