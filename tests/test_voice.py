from __future__ import annotations

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from ollendius_jarvis.voice import (
    AudioChunk,
    VoiceError,
    audio_rms,
    auto_tts_candidates,
    available_tts_backends,
    clean_spoken_text,
    infer_tts_language,
    kokoro_lang_code,
    kokoro_supports_language,
    piper_voice_paths,
    piper_voice_preset,
    record_audio,
    resolve_kokoro_voice,
    transcribe_audio,
)


class VoiceTests(unittest.TestCase):
    def test_silence_gate_skips_transcription(self) -> None:
        chunk = AudioChunk(samples=np.zeros(16000, dtype=np.float32), sample_rate=16000)
        self.assertEqual(audio_rms(chunk), 0.0)
        self.assertEqual(
            transcribe_audio(
                chunk,
                {
                    "stt_backend": "whisper",
                    "silence_rms_threshold": 0.003,
                    "whisper_model": "mlx-community/whisper-large-v3-turbo-q4",
                },
            ),
            "",
        )

    def test_auto_tts_candidates_fall_back_to_system(self) -> None:
        with (
            patch("ollendius_jarvis.voice._module_available", return_value=False),
            patch("ollendius_jarvis.voice.shutil.which", return_value=None),
        ):
            self.assertEqual(auto_tts_candidates({}), ["system"])

    def test_auto_tts_candidates_prefer_configured_local_voices(self) -> None:
        def has_module(name: str) -> bool:
            return name in {"kokoro", "chatterbox"}

        def which(command: str) -> str | None:
            return "/usr/local/bin/piper" if command == "piper" else None

        settings = {
            "tts_command": "local-tts",
            "tts_chatterbox_reference": "/tmp/voice.wav",
            "tts_piper_model": "/tmp/piper.onnx",
            "reply_language": "en",
        }
        with (
            patch("ollendius_jarvis.voice._module_available", side_effect=has_module),
            patch("ollendius_jarvis.voice.shutil.which", side_effect=which),
        ):
            self.assertEqual(
                auto_tts_candidates(settings),
                ["command", "chatterbox", "kokoro", "piper", "system"],
            )

    def test_kokoro_skips_unsupported_languages_in_auto_mode(self) -> None:
        with patch("ollendius_jarvis.voice._module_available", return_value=True):
            self.assertEqual(auto_tts_candidates({"reply_language": "ru"}), ["system"])

    def test_kokoro_lang_and_voice_resolution(self) -> None:
        self.assertEqual(kokoro_lang_code("spanish"), "e")
        self.assertEqual(kokoro_lang_code("ru"), "a")
        lang, voice = resolve_kokoro_voice({"reply_language": "es"})
        self.assertEqual(lang, "e")
        self.assertEqual(voice, "ef_dora")
        self.assertFalse(kokoro_supports_language("ru"))
        self.assertTrue(kokoro_supports_language("en"))

    def test_piper_voice_paths(self) -> None:
        paths = piper_voice_paths("kazakh", Path("/tmp/voices"))
        self.assertEqual(paths["model"], Path("/tmp/voices/kk_KZ-issai-high.onnx"))
        self.assertEqual(paths["config"], Path("/tmp/voices/kk_KZ-issai-high.onnx.json"))

    def test_piper_voice_aliases(self) -> None:
        self.assertEqual(piper_voice_preset("english").key, "en")
        self.assertEqual(piper_voice_preset("zh-cn").key, "zh")

    def test_infer_tts_language_from_piper_model(self) -> None:
        self.assertEqual(
            infer_tts_language({"tts_piper_model": "/tmp/kk_KZ-issai-high.onnx"}),
            "kk",
        )

    def test_clean_spoken_text_removes_script_junk(self) -> None:
        self.assertEqual(
            clean_spoken_text(
                "<think>hidden</think> Cyrillic456: **Сәлем**, мен `Оллендиуспын` 2026.",
                language="kk",
            ),
            "Сәлем, мен Оллендиуспын екі мың жиырма алты.",
        )

    def test_unsupported_urdu_is_explicit(self) -> None:
        with self.assertRaises(VoiceError) as raised:
            piper_voice_preset("urdu")
        self.assertIn("Urdu is not available", str(raised.exception))

    def test_record_audio_wraps_device_errors(self) -> None:
        class FakeSoundDevice:
            def rec(self, *_args, **_kwargs):
                raise RuntimeError("device busy")

            def query_devices(self):
                return "0 Built-in Mic"

        with patch("ollendius_jarvis.voice._require_numpy_sounddevice", return_value=(np, FakeSoundDevice())):
            with self.assertRaises(VoiceError) as raised:
                record_audio(seconds=0.1, input_device="0")
        self.assertIn("Could not open device 0", str(raised.exception))
        self.assertIn("--input-device", str(raised.exception))

    def test_available_tts_backends_requires_existing_piper_model(self) -> None:
        with TemporaryDirectory() as directory:
            model = Path(directory) / "voice.onnx"
            model.write_bytes(b"fake")
            with (
                patch("ollendius_jarvis.voice._module_available", return_value=False),
                patch("ollendius_jarvis.voice._piper_available", return_value=True),
            ):
                self.assertIn("piper", available_tts_backends({"tts_piper_model": str(model)}))
                self.assertNotIn("piper", available_tts_backends({"tts_piper_model": str(model) + ".missing"}))


if __name__ == "__main__":
    unittest.main()
