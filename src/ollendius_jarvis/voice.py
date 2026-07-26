from __future__ import annotations

import contextlib
import importlib.util
import io
import json
import os
import platform
import re
import shlex
import shutil
import ssl
import subprocess
import tempfile
import threading
import wave
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.error import URLError
from urllib.request import urlopen

from .config import app_home
from .ui import animate_speech_process


class VoiceError(RuntimeError):
    """Raised when voice input/output cannot complete."""


@dataclass
class AudioChunk:
    samples: Any
    sample_rate: int


_VOSK_MODEL_CACHE: dict[str, Any] = {}
_KOKORO_PIPELINES: dict[str, Any] = {}
_CHATTERBOX_MODELS: dict[tuple[str, str], Any] = {}
_PIPER_VOICES: dict[str, Any] = {}
_SPEECH_PROCESS: subprocess.Popen[Any] | None = None
_TEMP_AUDIO_FILES: set[Path] = set()

PIPER_VOICE_BASE_URL = "https://huggingface.co/rhasspy/piper-voices/resolve/v1.0.0"
PIPER_UNAVAILABLE_LANGUAGES = {
    "ur": "Urdu is not available in rhasspy/piper-voices v1.0.0. Use --tts-backend command with a custom Urdu TTS model.",
    "urdu": "Urdu is not available in rhasspy/piper-voices v1.0.0. Use --tts-backend command with a custom Urdu TTS model.",
    "ja": "Japanese is not available in rhasspy/piper-voices v1.0.0.",
    "japanese": "Japanese is not available in rhasspy/piper-voices v1.0.0.",
    "ko": "Korean is not available in rhasspy/piper-voices v1.0.0.",
    "korean": "Korean is not available in rhasspy/piper-voices v1.0.0.",
}


@dataclass(frozen=True)
class PiperVoicePreset:
    key: str
    label: str
    language: str
    repo_path: str
    sample_text: str

    @property
    def filename(self) -> str:
        return Path(self.repo_path).name

    @property
    def voice_id(self) -> str:
        return self.filename.removesuffix(".onnx")


PIPER_VOICE_PRESETS: dict[str, PiperVoicePreset] = {
    "en": PiperVoicePreset(
        "en",
        "English (US)",
        "en_US",
        "en/en_US/lessac/high/en_US-lessac-high.onnx",
        "Hello, I am Ollendius.",
    ),
    "ru": PiperVoicePreset(
        "ru",
        "Russian",
        "ru_RU",
        "ru/ru_RU/irina/medium/ru_RU-irina-medium.onnx",
        "Привет, я Оллендиус.",
    ),
    "es": PiperVoicePreset(
        "es",
        "Spanish",
        "es_MX",
        "es/es_MX/claude/high/es_MX-claude-high.onnx",
        "Hola, soy Ollendius.",
    ),
    "zh": PiperVoicePreset(
        "zh",
        "Chinese (Mandarin)",
        "zh_CN",
        "zh/zh_CN/huayan/medium/zh_CN-huayan-medium.onnx",
        "你好，我是 Ollendius。",
    ),
    "pt": PiperVoicePreset(
        "pt",
        "Portuguese (Brazil)",
        "pt_BR",
        "pt/pt_BR/faber/medium/pt_BR-faber-medium.onnx",
        "Ola, eu sou o Ollendius.",
    ),
    "fr": PiperVoicePreset(
        "fr",
        "French",
        "fr_FR",
        "fr/fr_FR/siwis/medium/fr_FR-siwis-medium.onnx",
        "Bonjour, je suis Ollendius.",
    ),
    "de": PiperVoicePreset(
        "de",
        "German",
        "de_DE",
        "de/de_DE/thorsten/high/de_DE-thorsten-high.onnx",
        "Hallo, ich bin Ollendius.",
    ),
    "hi": PiperVoicePreset(
        "hi",
        "Hindi",
        "hi_IN",
        "hi/hi_IN/pratham/medium/hi_IN-pratham-medium.onnx",
        "नमस्ते, मैं Ollendius हूं।",
    ),
    "kk": PiperVoicePreset(
        "kk",
        "Kazakh",
        "kk_KZ",
        "kk/kk_KZ/issai/high/kk_KZ-issai-high.onnx",
        "Сәлем! Мен Оллендиуспын.",
    ),
    "ar": PiperVoicePreset(
        "ar",
        "Arabic (Jordan)",
        "ar_JO",
        "ar/ar_JO/kareem/medium/ar_JO-kareem-medium.onnx",
        "مرحبا، أنا Ollendius.",
    ),
    "fa": PiperVoicePreset(
        "fa",
        "Persian",
        "fa_IR",
        "fa/fa_IR/ganji/medium/fa_IR-ganji-medium.onnx",
        "سلام، من Ollendius هستم.",
    ),
    "it": PiperVoicePreset(
        "it",
        "Italian",
        "it_IT",
        "it/it_IT/paola/medium/it_IT-paola-medium.onnx",
        "Ciao, sono Ollendius.",
    ),
    "tr": PiperVoicePreset(
        "tr",
        "Turkish",
        "tr_TR",
        "tr/tr_TR/dfki/medium/tr_TR-dfki-medium.onnx",
        "Merhaba, ben Ollendius.",
    ),
    "nl": PiperVoicePreset(
        "nl",
        "Dutch",
        "nl_NL",
        "nl/nl_NL/pim/medium/nl_NL-pim-medium.onnx",
        "Hallo, ik ben Ollendius.",
    ),
    "pl": PiperVoicePreset(
        "pl",
        "Polish",
        "pl_PL",
        "pl/pl_PL/gosia/medium/pl_PL-gosia-medium.onnx",
        "Czesc, jestem Ollendius.",
    ),
    "uk": PiperVoicePreset(
        "uk",
        "Ukrainian",
        "uk_UA",
        "uk/uk_UA/ukrainian_tts/medium/uk_UA-ukrainian_tts-medium.onnx",
        "Привіт, я Ollendius.",
    ),
    "vi": PiperVoicePreset(
        "vi",
        "Vietnamese",
        "vi_VN",
        "vi/vi_VN/vais1000/medium/vi_VN-vais1000-medium.onnx",
        "Xin chao, toi la Ollendius.",
    ),
}

PIPER_VOICE_ALIASES = {
    "english": "en",
    "en-us": "en",
    "us": "en",
    "russian": "ru",
    "spanish": "es",
    "es-mx": "es",
    "chinese": "zh",
    "mandarin": "zh",
    "zh-cn": "zh",
    "portuguese": "pt",
    "pt-br": "pt",
    "french": "fr",
    "german": "de",
    "hindi": "hi",
    "kazakh": "kk",
    "arabic": "ar",
    "persian": "fa",
    "farsi": "fa",
    "italian": "it",
    "turkish": "tr",
    "dutch": "nl",
    "polish": "pl",
    "ukrainian": "uk",
    "vietnamese": "vi",
}

SPOKEN_LANGUAGE_NAMES = {
    "en": "English",
    "ru": "Russian",
    "es": "Spanish",
    "zh": "Chinese",
    "pt": "Portuguese",
    "fr": "French",
    "de": "German",
    "hi": "Hindi",
    "kk": "Kazakh",
    "ar": "Arabic",
    "fa": "Persian",
    "it": "Italian",
    "tr": "Turkish",
    "nl": "Dutch",
    "pl": "Polish",
    "uk": "Ukrainian",
    "vi": "Vietnamese",
    "ur": "Urdu",
}

WHISPER_LANGUAGE_PROMPTS = {
    "kk": "Сәлем, Оллендиус, қазақ тілі, Spotify, музыка, плейлист, Асука, Скай.",
    "en": "Jarvis, Ollendius, Spotify, Playboi Carti, Sky, Asuka, playlist, VS Code, Terminal.",
}

KOKORO_LANG_CODES: dict[str, str] = {
    "en": "a",
    "en-us": "a",
    "us": "a",
    "english": "a",
    "en-gb": "b",
    "gb": "b",
    "british": "b",
    "es": "e",
    "spanish": "e",
    "fr": "f",
    "french": "f",
    "hi": "h",
    "hindi": "h",
    "it": "i",
    "italian": "i",
    "ja": "j",
    "japanese": "j",
    "pt": "p",
    "portuguese": "p",
    "pt-br": "p",
    "zh": "z",
    "chinese": "z",
    "mandarin": "z",
    "zh-cn": "z",
}

KOKORO_DEFAULT_VOICES: dict[str, str] = {
    "a": "am_adam",
    "b": "bm_george",
    "e": "ef_dora",
    "f": "ff_siwis",
    "h": "hf_alpha",
    "i": "if_sara",
    "j": "jf_alpha",
    "p": "pf_dora",
    "z": "zf_xiaobei",
}

_KAZAKH_DIGITS = {
    0: "нөл",
    1: "бір",
    2: "екі",
    3: "үш",
    4: "төрт",
    5: "бес",
    6: "алты",
    7: "жеті",
    8: "сегіз",
    9: "тоғыз",
}
_KAZAKH_TENS = {
    10: "он",
    20: "жиырма",
    30: "отыз",
    40: "қырық",
    50: "елу",
    60: "алпыс",
    70: "жетпіс",
    80: "сексен",
    90: "тоқсан",
}


def _require_numpy_sounddevice() -> tuple[Any, Any]:
    try:
        import numpy as np
        import sounddevice as sd
    except ImportError as exc:
        raise VoiceError(
            "Voice input requires optional dependencies. Run: pip install -e '.[voice]'"
        ) from exc
    return np, sd


def record_audio(seconds: float = 7.0, sample_rate: int = 16000, input_device: str | int | None = None) -> AudioChunk:
    np, sd = _require_numpy_sounddevice()
    frames = int(float(seconds) * int(sample_rate))
    if frames <= 0:
        raise VoiceError("Recording duration must be positive.")
    device: str | int | None = input_device
    if isinstance(device, str) and device.strip().isdigit():
        device = int(device.strip())
    try:
        audio = sd.rec(frames, samplerate=sample_rate, channels=1, dtype="float32", device=device)
        sd.wait()
    except Exception as exc:
        devices = ""
        try:
            devices = f"\nAvailable audio devices:\n{sd.query_devices()}"
        except Exception:
            pass
        selected = f" device {device!r}" if device is not None else " the default input device"
        raise VoiceError(
            f"Could not open{selected} for recording. Close other voice apps, check macOS Microphone "
            f"permission for Terminal/Codex, or run with --input-device DEVICE_ID.{devices}"
        ) from exc
    return AudioChunk(samples=np.asarray(audio).reshape(-1), sample_rate=sample_rate)


def transcribe_vosk(chunk: AudioChunk, model_path: str | None) -> str:
    try:
        import vosk
    except ImportError as exc:
        raise VoiceError("Vosk is not installed. Run: pip install -e '.[voice]'") from exc
    try:
        vosk.SetLogLevel(-1)
    except AttributeError:
        pass
    if not model_path:
        raise VoiceError("Set voice.vosk_model_path or VOSK_MODEL_PATH to a downloaded Vosk model.")
    path = Path(model_path).expanduser()
    if not path.exists():
        raise VoiceError(f"Vosk model path does not exist: {path}")

    np, _sd = _require_numpy_sounddevice()
    clipped = np.clip(chunk.samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16).tobytes()
    cache_key = str(path.resolve())
    model = _VOSK_MODEL_CACHE.get(cache_key)
    if model is None:
        model = vosk.Model(cache_key)
        _VOSK_MODEL_CACHE[cache_key] = model
    recognizer = vosk.KaldiRecognizer(model, chunk.sample_rate)
    recognizer.AcceptWaveform(pcm)
    result = json.loads(recognizer.FinalResult())
    return str(result.get("text", "")).strip()


def transcribe_whisper(
    chunk: AudioChunk,
    *,
    model: str = "mlx-community/whisper-large-v3-turbo-q4",
    language: str | None = "en",
    initial_prompt: str | None = None,
) -> str:
    try:
        import mlx_whisper
    except ImportError as exc:
        raise VoiceError("MLX Whisper is not installed. Run: pip install -e '.[voice]'") from exc

    ensure_ffmpeg_on_path()
    audio_path = write_temp_wav(chunk)
    options: dict[str, Any] = {
        "path_or_hf_repo": model,
        "temperature": 0.0,
        "verbose": None,
    }
    if language:
        options["language"] = language
    if initial_prompt:
        options["initial_prompt"] = initial_prompt

    try:
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
            try:
                result = mlx_whisper.transcribe(str(audio_path), **options)
            except TypeError:
                # Older mlx-whisper versions may not accept every OpenAI-style option.
                options.pop("verbose", None)
                result = mlx_whisper.transcribe(str(audio_path), **options)
    finally:
        audio_path.unlink(missing_ok=True)

    if not isinstance(result, dict):
        raise VoiceError("MLX Whisper returned an unexpected transcription result.")
    return str(result.get("text", "")).strip()


def ensure_ffmpeg_on_path() -> str | None:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg
    except ImportError:
        return None
    ffmpeg = Path(imageio_ffmpeg.get_ffmpeg_exe())
    shim_dir = Path(os.environ.get("OLLENDIUS_HOME", "~/.ollendius")).expanduser() / "bin"
    shim_dir.mkdir(parents=True, exist_ok=True)
    shim = shim_dir / "ffmpeg"
    if not shim.exists():
        try:
            shim.symlink_to(ffmpeg)
        except OSError:
            shim.write_text(f"#!/bin/sh\nexec {ffmpeg!s} \"$@\"\n", encoding="utf-8")
            shim.chmod(0o755)
    parent = str(shim_dir)
    current_path = os.environ.get("PATH", "")
    if parent not in current_path.split(os.pathsep):
        os.environ["PATH"] = parent + os.pathsep + current_path
    return str(shim)


def transcribe_audio(
    chunk: AudioChunk,
    voice_config: dict[str, Any],
    *,
    backend: str | None = None,
    whisper_model: str | None = None,
    language: str | None = None,
) -> str:
    silence_threshold = float(voice_config.get("silence_rms_threshold", 0.003) or 0)
    if silence_threshold > 0 and audio_rms(chunk) < silence_threshold:
        return ""

    selected = (backend or voice_config.get("stt_backend") or "whisper").lower()
    if selected == "whisper":
        model = whisper_model or str(
            voice_config.get("whisper_model") or "mlx-community/whisper-large-v3-turbo-q4"
        )
        configured_language = voice_config.get("whisper_language", "en")
        selected_language = language if language is not None else configured_language
        initial_prompt = voice_config.get("whisper_initial_prompt")
        return transcribe_whisper(
            chunk,
            model=model,
            language=str(selected_language) if selected_language else None,
            initial_prompt=str(initial_prompt) if initial_prompt else None,
        )
    if selected == "vosk":
        return transcribe_vosk(chunk, voice_config.get("vosk_model_path"))
    raise VoiceError(f"Unsupported STT backend: {selected}")


def audio_rms(chunk: AudioChunk) -> float:
    np, _sd = _require_numpy_sounddevice()
    audio = np.asarray(chunk.samples, dtype=np.float32).reshape(-1)
    if audio.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(audio))))


def piper_voice_preset(language: str) -> PiperVoicePreset:
    key = language.strip().lower().replace("_", "-")
    key = PIPER_VOICE_ALIASES.get(key, key)
    if key in PIPER_UNAVAILABLE_LANGUAGES:
        raise VoiceError(PIPER_UNAVAILABLE_LANGUAGES[key])
    preset = PIPER_VOICE_PRESETS.get(key)
    if not preset:
        supported = ", ".join(sorted(PIPER_VOICE_PRESETS))
        raise VoiceError(f"Unsupported Piper voice language: {language}. Supported: {supported}")
    return preset


def normalize_spoken_language(language: str | None) -> str | None:
    if not language:
        return None
    key = str(language).strip().lower().replace("_", "-")
    if key in {"", "none", "off", "silent"}:
        return None
    if key in {"auto", "default"}:
        return "auto"
    return PIPER_VOICE_ALIASES.get(key, key)


def spoken_language_name(language: str | None) -> str | None:
    key = normalize_spoken_language(language)
    if not key or key == "auto":
        return None
    return SPOKEN_LANGUAGE_NAMES.get(key, key)


def piper_voice_language_from_model(model_path: str | Path | None) -> str | None:
    if not model_path:
        return None
    filename = Path(str(model_path)).name
    for preset in PIPER_VOICE_PRESETS.values():
        if filename == preset.filename:
            return preset.key
    return None


def infer_tts_language(settings: dict[str, Any] | None) -> str | None:
    settings = settings or {}
    explicit = normalize_spoken_language(
        str(settings.get("_reply_language_override") or settings.get("reply_language") or "auto")
    )
    if explicit and explicit != "auto":
        return explicit
    return piper_voice_language_from_model(settings.get("tts_piper_model"))


def kokoro_lang_code(language: str | None) -> str:
    key = normalize_spoken_language(language)
    if not key or key == "auto":
        configured = str(language or "").strip().lower()
        if configured in KOKORO_LANG_CODES:
            return KOKORO_LANG_CODES[configured]
        return "a"
    return KOKORO_LANG_CODES.get(key, "a")


def kokoro_supports_language(language: str | None) -> bool:
    key = normalize_spoken_language(language)
    if not key or key == "auto":
        return True
    return key in KOKORO_LANG_CODES


def resolve_kokoro_voice(settings: dict[str, Any], *, voice: str | None = None) -> tuple[str, str]:
    settings = settings or {}
    spoken_language = infer_tts_language(settings)
    explicit_language = normalize_spoken_language(
        str(settings.get("_reply_language_override") or settings.get("reply_language") or "auto")
    )
    if explicit_language and explicit_language != "auto":
        lang = kokoro_lang_code(explicit_language)
    else:
        lang = str(settings.get("tts_kokoro_lang") or kokoro_lang_code(spoken_language))
    voice_name = str(voice or settings.get("tts_kokoro_voice") or KOKORO_DEFAULT_VOICES.get(lang, "am_adam"))
    return lang, voice_name


def whisper_initial_prompt_for_language(language: str | None) -> str | None:
    key = normalize_spoken_language(language)
    if not key or key == "auto":
        return None
    if key in WHISPER_LANGUAGE_PROMPTS:
        return WHISPER_LANGUAGE_PROMPTS[key]
    preset = PIPER_VOICE_PRESETS.get(key)
    return preset.sample_text if preset else None


def clean_spoken_text(text: str, language: str | None = None) -> str:
    cleaned = str(text or "")
    if not cleaned.strip():
        return ""

    cleaned = re.sub(r"\x1b\[[0-?]*[ -/]*[@-~]", "", cleaned)
    cleaned = re.sub(r"<think>.*?</think>", " ", cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r"</?think>", " ", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"```.*?```", " code omitted ", cleaned, flags=re.DOTALL)
    cleaned = re.sub(r"`([^`]+)`", r"\1", cleaned)
    cleaned = re.sub(r"!\[[^\]]*]\([^)]*\)", "", cleaned)
    cleaned = re.sub(r"\[([^\]]+)]\([^)]*\)", r"\1", cleaned)
    cleaned = re.sub(r"(?im)^\s{0,3}#{1,6}\s*", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*[-*+]\s+", "", cleaned)
    cleaned = re.sub(r"(?m)^\s*\d+[.)]\s+", "", cleaned)
    cleaned = re.sub(r"\b(?:cyrillic|latin|transliteration)\s*\d*\b\s*[:：-]*\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:kazakh|қазақша)\s+(?:cyrillic|кириллица)\b\s*[:：-]*\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\b(?:assistant|ollendius|jarvis)\s*[:：]\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = cleaned.translate(str.maketrans({"“": '"', "”": '"', "‘": "'", "’": "'"}))
    cleaned = re.sub(r"[*_#>\[\]{}<>|~^]", " ", cleaned)

    if normalize_spoken_language(language) == "kk":
        cleaned = re.sub(
            r"(?<![\w.])\d{1,6}(?!\w)",
            lambda match: _kazakh_number_to_words(int(match.group(0))),
            cleaned,
        )

    cleaned = re.sub(r"\s+([,.!?;:])", r"\1", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def _kazakh_number_to_words(value: int) -> str:
    if value == 0:
        return _KAZAKH_DIGITS[0]
    if value < 0 or value >= 1_000_000:
        return " ".join(_KAZAKH_DIGITS[int(char)] for char in str(abs(value)))

    parts: list[str] = []
    thousands = value // 1000
    remainder = value % 1000
    if thousands:
        if thousands == 1:
            parts.append("мың")
        else:
            parts.append(f"{_kazakh_under_1000(thousands)} мың")
    if remainder:
        parts.append(_kazakh_under_1000(remainder))
    return " ".join(parts)


def _kazakh_under_1000(value: int) -> str:
    parts: list[str] = []
    hundreds = value // 100
    remainder = value % 100
    if hundreds:
        if hundreds == 1:
            parts.append("жүз")
        else:
            parts.append(f"{_KAZAKH_DIGITS[hundreds]} жүз")
    if remainder:
        tens = remainder // 10 * 10
        ones = remainder % 10
        if tens:
            parts.append(_KAZAKH_TENS[tens])
        if ones:
            parts.append(_KAZAKH_DIGITS[ones])
    return " ".join(parts)


def piper_voice_paths(language: str, base_dir: Path | None = None) -> dict[str, Path]:
    preset = piper_voice_preset(language)
    directory = base_dir or (app_home() / "voices")
    model = directory / preset.filename
    config = directory / f"{preset.filename}.json"
    return {"model": model, "config": config}


def install_piper_voice(language: str, base_dir: Path | None = None) -> tuple[PiperVoicePreset, dict[str, Path]]:
    preset = piper_voice_preset(language)
    paths = piper_voice_paths(preset.key, base_dir)
    paths["model"].parent.mkdir(parents=True, exist_ok=True)
    for suffix, path in (("", paths["model"]), (".json", paths["config"])):
        if path.exists() and path.stat().st_size > 0:
            continue
        url = f"{PIPER_VOICE_BASE_URL}/{preset.repo_path}{suffix}"
        _download_file(url, path)
    return preset, paths


def installed_piper_voice_presets(base_dir: Path | None = None) -> list[PiperVoicePreset]:
    installed = []
    for preset in PIPER_VOICE_PRESETS.values():
        paths = piper_voice_paths(preset.key, base_dir)
        if paths["model"].exists() and paths["config"].exists():
            installed.append(preset)
    return installed


def _download_file(url: str, destination: Path) -> None:
    temp_path = destination.with_suffix(destination.suffix + ".tmp")
    try:
        with urlopen(url, timeout=120, context=_ssl_context()) as response, temp_path.open("wb") as file:
            while True:
                chunk = response.read(1024 * 1024)
                if not chunk:
                    break
                file.write(chunk)
    except URLError as exc:
        temp_path.unlink(missing_ok=True)
        raise VoiceError(f"Could not download {url}: {exc}") from exc
    temp_path.replace(destination)


def _ssl_context() -> ssl.SSLContext:
    try:
        import certifi

        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


def speak(
    text: str,
    voice: str | None = None,
    *,
    block: bool = False,
    backend: str | None = None,
    settings: dict[str, Any] | None = None,
) -> None:
    if not text.strip():
        return
    settings = settings or {}
    spoken_language = infer_tts_language(settings)
    text = clean_spoken_text(text, language=spoken_language)
    if not text.strip():
        return
    selected = str(backend or settings.get("tts_backend") or "auto").strip().lower()
    if selected in {"none", "off", "silent"}:
        stop_speaking()
        return

    stop_speaking()
    if selected == "auto":
        failures: list[str] = []
        for candidate in auto_tts_candidates(settings):
            try:
                _speak_with_backend(candidate, text, voice, block=block, settings=settings)
                return
            except VoiceError as exc:
                failures.append(f"{candidate}: {exc}")
        detail = "; ".join(failures) if failures else "no candidate backends were available"
        raise VoiceError(f"No text-to-speech backend worked ({detail}).")

    _speak_with_backend(selected, text, voice, block=block, settings=settings)


def available_tts_backends(settings: dict[str, Any] | None = None) -> list[str]:
    settings = settings or {}
    backends = ["system", "command"]
    if _module_available("kokoro"):
        backends.append("kokoro")
    if _piper_available():
        backends.append("piper")
    if _module_available("chatterbox"):
        backends.append("chatterbox")
    configured = [backend for backend in backends if _backend_configured(backend, settings)]
    return sorted(set(configured + ["auto", "none"]))


def auto_tts_candidates(settings: dict[str, Any] | None = None) -> list[str]:
    settings = settings or {}
    candidates: list[str] = []
    if settings.get("tts_command"):
        candidates.append("command")
    if _module_available("chatterbox") and settings.get("tts_chatterbox_reference"):
        candidates.append("chatterbox")
    if _module_available("kokoro") and kokoro_supports_language(infer_tts_language(settings)):
        candidates.append("kokoro")
    if _piper_available() and settings.get("tts_piper_model"):
        candidates.append("piper")
    candidates.append("system")
    return candidates


def _speak_with_backend(
    backend: str,
    text: str,
    voice: str | None,
    *,
    block: bool,
    settings: dict[str, Any],
) -> None:
    if backend == "system":
        _speak_system(text, voice=voice, block=block, settings=settings)
        return
    if backend == "command":
        _speak_command(
            text,
            command=str(settings.get("tts_command") or ""),
            block=block,
            settings=settings,
        )
        return
    if backend == "piper":
        _speak_piper(text, settings=settings, block=block)
        return
    if backend == "kokoro":
        _speak_kokoro(text, voice=voice, settings=settings, block=block)
        return
    if backend == "chatterbox":
        _speak_chatterbox(text, settings=settings, block=block)
        return
    raise VoiceError(f"Unsupported TTS backend: {backend}")


def _backend_configured(backend: str, settings: dict[str, Any]) -> bool:
    if backend == "system":
        return True
    if backend == "command":
        return bool(settings.get("tts_command"))
    if backend == "piper":
        model = settings.get("tts_piper_model")
        return bool(_piper_available() and model and Path(str(model)).expanduser().exists())
    if backend == "kokoro":
        return bool(_module_available("kokoro") and kokoro_supports_language(infer_tts_language(settings)))
    if backend == "chatterbox":
        return bool(_module_available("chatterbox") and settings.get("tts_chatterbox_reference"))
    return False


def _module_available(name: str) -> bool:
    return importlib.util.find_spec(name) is not None


def _piper_available() -> bool:
    return bool(_module_available("piper") or shutil.which("piper"))


def _speak_system(
    text: str,
    *,
    voice: str | None = None,
    block: bool = False,
    settings: dict[str, Any],
) -> None:
    global _SPEECH_PROCESS
    system = platform.system()
    if system == "Darwin":
        args = ["say"]
        if voice:
            args.extend(["-v", voice])
        _SPEECH_PROCESS = subprocess.Popen([*args, text])
        _wait_for_speech(block, text=text, settings=settings)
        return
    if system == "Windows":
        escaped = text.replace("'", "''")
        _SPEECH_PROCESS = subprocess.Popen(
            [
                "powershell",
                "-NoProfile",
                "-Command",
                "Add-Type -AssemblyName System.Speech; "
                f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; $s.Speak('{escaped}')",
            ]
        )
        _wait_for_speech(block, text=text, settings=settings)
        return

    for command in ("spd-say", "espeak"):
        try:
            _SPEECH_PROCESS = subprocess.Popen([command, text])
            _wait_for_speech(block, text=text, settings=settings)
            return
        except FileNotFoundError:
            continue
    raise VoiceError("No local system text-to-speech command found. Install spd-say or espeak.")


def _speak_command(
    text: str,
    *,
    command: str,
    block: bool,
    settings: dict[str, Any],
) -> None:
    global _SPEECH_PROCESS
    if not command.strip():
        raise VoiceError("Set voice.tts_command to use the command TTS backend.")
    args = shlex.split(command)
    if not args:
        raise VoiceError("voice.tts_command was empty after parsing.")
    try:
        _SPEECH_PROCESS = subprocess.Popen(args, stdin=subprocess.PIPE, text=True)
    except FileNotFoundError as exc:
        raise VoiceError(f"TTS command not found: {args[0]}") from exc
    if _SPEECH_PROCESS.stdin:
        _SPEECH_PROCESS.stdin.write(text)
        _SPEECH_PROCESS.stdin.close()
    _wait_for_speech(block, text=text, settings=settings)


def _speak_piper(text: str, *, settings: dict[str, Any], block: bool) -> None:
    model = settings.get("tts_piper_model")
    if not model:
        raise VoiceError("Set voice.tts_piper_model to a local Piper .onnx voice file.")
    model_path = Path(str(model)).expanduser()
    if not model_path.exists():
        raise VoiceError(f"Piper voice model does not exist: {model_path}")

    if _module_available("piper"):
        _speak_piper_python(text, model_path=model_path, settings=settings, block=block)
        return

    piper = shutil.which("piper")
    if not piper:
        raise VoiceError("Piper is not installed. Run: pip install -e '.[tts]'")

    output = _new_temp_wav()
    command = [piper, "--model", str(model_path), "--output_file", str(output)]
    length_scale = settings.get("tts_piper_length_scale")
    if length_scale is not None:
        command.extend(["--length_scale", str(length_scale)])
    noise_scale = settings.get("tts_piper_noise_scale")
    if noise_scale is not None:
        command.extend(["--noise_scale", str(noise_scale)])

    completed = subprocess.run(command, input=text, text=True, capture_output=True, check=False)
    if completed.returncode != 0:
        output.unlink(missing_ok=True)
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        raise VoiceError(f"Piper TTS failed: {detail}")
    _play_audio_file(output, block=block, text=text, settings=settings)


def _speak_piper_python(
    text: str,
    *,
    model_path: Path,
    settings: dict[str, Any],
    block: bool,
) -> None:
    try:
        import numpy as np
        import soundfile as sf
        from piper import PiperVoice
    except ImportError as exc:
        raise VoiceError("Piper Python TTS is not installed. Run: pip install -e '.[tts]'") from exc

    cache_key = str(model_path.resolve())
    voice = _PIPER_VOICES.get(cache_key)
    if voice is None:
        try:
            voice = PiperVoice.load(str(model_path))
        except Exception as exc:  # pragma: no cover - depends on optional model runtime
            raise VoiceError(f"Could not load Piper voice model: {exc}") from exc
        _PIPER_VOICES[cache_key] = voice

    try:
        chunks = [chunk.audio_float_array for chunk in voice.synthesize(text)]
        audio = np.concatenate(chunks)
    except Exception as exc:  # pragma: no cover - depends on optional model runtime
        raise VoiceError(f"Piper synthesis failed: {exc}") from exc
    output = _new_temp_wav()
    sf.write(str(output), audio, int(voice.config.sample_rate))
    _play_audio_file(output, block=block, text=text, settings=settings)


def _speak_kokoro(
    text: str,
    *,
    voice: str | None,
    settings: dict[str, Any],
    block: bool,
) -> None:
    try:
        import numpy as np
        import soundfile as sf
        from kokoro import KPipeline
    except ImportError as exc:
        raise VoiceError("Kokoro TTS is not installed. Run: pip install -e '.[tts]'") from exc

    lang, voice_name = resolve_kokoro_voice(settings, voice=voice)
    pipeline = _KOKORO_PIPELINES.get(lang)
    if pipeline is None:
        pipeline = KPipeline(lang_code=lang)
        _KOKORO_PIPELINES[lang] = pipeline

    audio_chunks = []
    try:
        for _graphemes, _phonemes, audio in pipeline(text, voice=voice_name):
            audio_chunks.append(_as_numpy_audio(audio, np))
    except Exception as exc:  # pragma: no cover - depends on optional model runtime
        raise VoiceError(f"Kokoro TTS failed: {exc}") from exc
    if not audio_chunks:
        raise VoiceError("Kokoro produced no audio.")

    output = _new_temp_wav()
    sf.write(str(output), np.concatenate(audio_chunks), 24000)
    _play_audio_file(output, block=block, text=text, settings=settings)


def _speak_chatterbox(text: str, *, settings: dict[str, Any], block: bool) -> None:
    try:
        import torchaudio as ta
    except ImportError as exc:
        raise VoiceError("Chatterbox TTS needs torchaudio from chatterbox-tts.") from exc

    variant = str(settings.get("tts_chatterbox_variant") or "turbo").lower()
    device = str(settings.get("tts_chatterbox_device") or "cpu")
    reference = settings.get("tts_chatterbox_reference")
    if reference:
        reference_path = Path(str(reference)).expanduser()
        if not reference_path.exists():
            raise VoiceError(f"Chatterbox reference voice file does not exist: {reference_path}")
    else:
        reference_path = None

    model_key = (variant, device)
    model = _CHATTERBOX_MODELS.get(model_key)
    if model is None:
        try:
            if variant == "turbo":
                from chatterbox.tts_turbo import ChatterboxTurboTTS

                model = ChatterboxTurboTTS.from_pretrained(device=device)
            elif variant == "multilingual":
                from chatterbox.mtl_tts import ChatterboxMultilingualTTS

                model = ChatterboxMultilingualTTS.from_pretrained(device=device)
            else:
                from chatterbox.tts import ChatterboxTTS

                model = ChatterboxTTS.from_pretrained(device=device)
        except ImportError as exc:
            raise VoiceError(
                "Chatterbox TTS is not installed. Install chatterbox-tts in a compatible Python environment."
            ) from exc
        _CHATTERBOX_MODELS[model_key] = model

    kwargs: dict[str, Any] = {}
    if reference_path:
        kwargs["audio_prompt_path"] = str(reference_path)
    language_id = settings.get("tts_chatterbox_language_id")
    if variant == "multilingual" and language_id:
        kwargs["language_id"] = str(language_id)
    for key in ("exaggeration", "cfg_weight"):
        value = settings.get(f"tts_chatterbox_{key}")
        if value is not None:
            kwargs[key] = float(value)

    try:
        wav = model.generate(text, **kwargs)
    except Exception as exc:  # pragma: no cover - depends on optional model runtime
        raise VoiceError(f"Chatterbox TTS failed: {exc}") from exc

    output = _new_temp_wav()
    ta.save(str(output), wav, int(getattr(model, "sr", 24000)))
    _play_audio_file(output, block=block, text=text, settings=settings)


def _as_numpy_audio(audio: Any, np: Any) -> Any:
    if hasattr(audio, "detach"):
        audio = audio.detach().cpu().numpy()
    return np.asarray(audio, dtype=np.float32).reshape(-1)


def _new_temp_wav() -> Path:
    temp = tempfile.NamedTemporaryFile(prefix="ollendius-tts-", suffix=".wav", delete=False)
    temp.close()
    path = Path(temp.name)
    _TEMP_AUDIO_FILES.add(path)
    return path


def _play_audio_file(
    path: Path,
    *,
    block: bool,
    text: str,
    settings: dict[str, Any],
) -> None:
    global _SPEECH_PROCESS
    args = _audio_player_args(path)
    if not args:
        path.unlink(missing_ok=True)
        _TEMP_AUDIO_FILES.discard(path)
        raise VoiceError("No local audio playback command found for generated TTS audio.")
    _SPEECH_PROCESS = subprocess.Popen(args)
    if block:
        _wait_for_speech(block, text=text, settings=settings)
        _SPEECH_PROCESS = None
        _cleanup_temp_audio(path)
    else:
        process = _SPEECH_PROCESS
        threading.Thread(target=_cleanup_when_done, args=(process, path), daemon=True).start()


def _audio_player_args(path: Path) -> list[str] | None:
    system = platform.system()
    if system == "Darwin":
        player = shutil.which("afplay")
        return [player, str(path)] if player else None
    if system == "Windows":
        escaped = str(path).replace("'", "''")
        return [
            "powershell",
            "-NoProfile",
            "-Command",
            f"$p = New-Object Media.SoundPlayer '{escaped}'; $p.PlaySync()",
        ]
    for command in ("paplay", "aplay", "ffplay"):
        player = shutil.which(command)
        if not player:
            continue
        if command == "ffplay":
            return [player, "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)]
        return [player, str(path)]
    return None


def _wait_for_speech(block: bool, *, text: str, settings: dict[str, Any]) -> None:
    global _SPEECH_PROCESS
    if block and _SPEECH_PROCESS:
        if bool(settings.get("tts_animation", True)):
            label = str(settings.get("tts_animation_label") or "Ollendius")
            style = str(settings.get("tts_animation_style") or "auto")
            theme = str(settings.get("tts_animation_theme") or "aurora")
            preset = str(settings.get("tts_animation_preset") or "sota")
            fps = int(settings.get("tts_animation_fps") or 20)
            custom_presets = settings.get("tts_animation_presets")
            animate_speech_process(
                _SPEECH_PROCESS,
                text,
                label=label,
                style=style,
                theme=theme,
                preset=preset,
                fps=fps,
                custom_presets=custom_presets if isinstance(custom_presets, dict) else None,
            )
        else:
            _SPEECH_PROCESS.wait()
        _SPEECH_PROCESS = None


def _cleanup_when_done(process: subprocess.Popen[Any], path: Path) -> None:
    process.wait()
    _cleanup_temp_audio(path)


def _cleanup_temp_audio(path: Path) -> None:
    path.unlink(missing_ok=True)
    _TEMP_AUDIO_FILES.discard(path)


def stop_speaking() -> bool:
    global _SPEECH_PROCESS
    stopped = False
    if _SPEECH_PROCESS and _SPEECH_PROCESS.poll() is None:
        _SPEECH_PROCESS.terminate()
        try:
            _SPEECH_PROCESS.wait(timeout=1.0)
        except subprocess.TimeoutExpired:
            _SPEECH_PROCESS.kill()
        stopped = True
    _SPEECH_PROCESS = None

    system = platform.system()
    if system == "Darwin":
        for command in ("say", "afplay"):
            completed = subprocess.run(
                ["killall", command],
                text=True,
                capture_output=True,
                check=False,
            )
            stopped = stopped or completed.returncode == 0
    elif system == "Linux":
        for command in ("spd-say", "espeak", "paplay", "aplay", "ffplay", "piper"):
            completed = subprocess.run(
                ["pkill", "-x", command],
                text=True,
                capture_output=True,
                check=False,
            )
            stopped = stopped or completed.returncode == 0
    for path in list(_TEMP_AUDIO_FILES):
        _cleanup_temp_audio(path)
    return stopped


def list_tts_voices() -> list[str]:
    system = platform.system()
    if system == "Darwin":
        completed = subprocess.run(["say", "-v", "?"], text=True, capture_output=True, check=False)
        if completed.returncode != 0:
            raise VoiceError(completed.stderr.strip() or "Could not list macOS voices.")
        return [line.rstrip() for line in completed.stdout.splitlines() if line.strip()]
    if system == "Linux":
        for args in (["espeak", "--voices"], ["spd-say", "--help"]):
            try:
                completed = subprocess.run(args, text=True, capture_output=True, check=False)
            except FileNotFoundError:
                continue
            if completed.returncode == 0:
                return [line.rstrip() for line in completed.stdout.splitlines() if line.strip()]
    if system == "Windows":
        return ["Windows default voice"]
    return []


def _fingerprint(samples: Any, sample_rate: int) -> list[float]:
    np, _sd = _require_numpy_sounddevice()
    audio = np.asarray(samples, dtype=np.float32).reshape(-1)
    if audio.size < sample_rate:
        raise VoiceError("Need at least one second of audio for a voice fingerprint.")
    audio = audio - float(np.mean(audio))
    peak = float(np.max(np.abs(audio))) or 1.0
    audio = audio / peak

    frame_size = max(int(sample_rate * 0.03), 256)
    hop = max(int(sample_rate * 0.015), 128)
    if audio.size < frame_size:
        raise VoiceError("Audio sample is too short for fingerprinting.")

    frames = []
    for start in range(0, audio.size - frame_size + 1, hop):
        frame = audio[start : start + frame_size] * np.hanning(frame_size)
        spectrum = np.abs(np.fft.rfft(frame)) + 1e-8
        bands = np.array_split(np.log(spectrum), 32)
        frames.append([float(np.mean(band)) for band in bands])

    matrix = np.asarray(frames, dtype=np.float32)
    vector = np.concatenate([matrix.mean(axis=0), matrix.std(axis=0)])
    norm = float(np.linalg.norm(vector)) or 1.0
    return (vector / norm).astype(float).tolist()


def enroll_voice(
    profile_path: Path,
    *,
    samples: int = 3,
    seconds: float = 4.0,
    sample_rate: int = 16000,
) -> None:
    np, _sd = _require_numpy_sounddevice()
    vectors = []
    for index in range(samples):
        print(f"Recording voice sample {index + 1}/{samples}...")
        chunk = record_audio(seconds=seconds, sample_rate=sample_rate)
        vectors.append(_fingerprint(chunk.samples, chunk.sample_rate))
    average = np.asarray(vectors, dtype=np.float32).mean(axis=0)
    norm = float(np.linalg.norm(average)) or 1.0
    payload = {
        "sample_rate": sample_rate,
        "fingerprint": (average / norm).astype(float).tolist(),
    }
    profile_path.parent.mkdir(parents=True, exist_ok=True)
    profile_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")


def verify_voice(profile_path: Path, chunk: AudioChunk, threshold: float = 0.72) -> tuple[bool, float]:
    np, _sd = _require_numpy_sounddevice()
    if not profile_path.exists():
        raise VoiceError(f"Voice profile does not exist: {profile_path}")
    payload = json.loads(profile_path.read_text(encoding="utf-8"))
    reference = np.asarray(payload["fingerprint"], dtype=np.float32)
    candidate = np.asarray(_fingerprint(chunk.samples, chunk.sample_rate), dtype=np.float32)
    score = float(np.dot(reference, candidate) / ((np.linalg.norm(reference) * np.linalg.norm(candidate)) or 1.0))
    return score >= threshold, score


def write_temp_wav(chunk: AudioChunk) -> Path:
    np, _sd = _require_numpy_sounddevice()
    clipped = np.clip(chunk.samples, -1.0, 1.0)
    pcm = (clipped * 32767).astype(np.int16)
    handle = tempfile.NamedTemporaryFile(suffix=".wav", delete=False)
    handle.close()
    path = Path(handle.name)
    with wave.open(str(path), "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(chunk.sample_rate)
        wav.writeframes(pcm.tobytes())
    return path
