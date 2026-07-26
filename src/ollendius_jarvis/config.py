from __future__ import annotations

import json
import os
from copy import deepcopy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


DEFAULT_OLLAMA_HOST = "http://localhost:11434"


def app_home() -> Path:
    return Path(os.environ.get("OLLENDIUS_HOME", "~/.ollendius")).expanduser()


def default_config_path() -> Path:
    return Path(os.environ.get("OLLENDIUS_CONFIG", app_home() / "config.json")).expanduser()


def default_workspace() -> str:
    return str(Path.cwd())


DEFAULT_CONFIG: dict[str, Any] = {
    "ollama_host": DEFAULT_OLLAMA_HOST,
    "ollama_start_mode": "serve",
    "ollama_start_timeout": 20,
    "default_model": None,
    "models": [],
    "workspace": None,
    "voice": {
        "stt_backend": "whisper",
        "whisper_model": "mlx-community/whisper-large-v3-turbo-q4",
        "whisper_language": "en",
        "whisper_initial_prompt": "Jarvis, Ollendius, Spotify, Playboi Carti, Sky, Asuka, playlist, VS Code, Terminal.",
        "voice_model": None,
        "reply_language": "auto",
        "vosk_model_path": None,
        "speaker_profile": "default",
        "speaker_threshold": 0.72,
        "silence_rms_threshold": 0.003,
        "sample_rate": 16000,
        "input_device": None,
        "listen_seconds": 7.0,
        "tts_backend": "piper",
        "tts_voice": None,
        "tts_block": True,
        "tts_animation": True,
        "tts_animation_style": "auto",
        "tts_animation_theme": "aurora",
        "tts_animation_preset": "sota",
        "tts_animation_fps": 20,
        "tts_animation_presets": {},
        "tts_animation_label": "Ollendius",
        "tts_command": None,
        "tts_kokoro_voice": "am_adam",
        "tts_kokoro_lang": "a",
        "tts_piper_model": "en_US-lessac-high.onnx",
        "tts_piper_length_scale": None,
        "tts_chatterbox_variant": "turbo",
        "tts_chatterbox_device": "cpu",
        "tts_chatterbox_reference": None,
        "tts_chatterbox_language_id": "en",
        "tts_chatterbox_exaggeration": 0.5,
        "tts_chatterbox_cfg_weight": 0.5,
    },
    "agent": {
        "max_tool_rounds": 5,
        "fast_actions": True,
        "stream_tokens": True,
        "spoken_max_tokens": 96,
        "spoken_num_ctx": 4096,
        "spoken_temperature": 0.3,
    },
    "spotify": {
        "client_id": None,
        "client_secret": None,
        "market": "US",
        "redirect_uri": "http://127.0.0.1:18765/callback",
        "access_token": None,
        "refresh_token": None,
        "token_expires_at": 0,
        "playlists": {},
    },
}


def _deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = dict(base)
    for key, value in override.items():
        if isinstance(value, dict) and isinstance(merged.get(key), dict):
            merged[key] = _deep_merge(merged[key], value)
        else:
            merged[key] = value
    return merged


def _set_dotted(data: dict[str, Any], dotted_key: str, value: Any) -> None:
    current = data
    parts = dotted_key.split(".")
    for part in parts[:-1]:
        next_value = current.get(part)
        if not isinstance(next_value, dict):
            next_value = {}
            current[part] = next_value
        current = next_value
    current[parts[-1]] = value


def parse_config_value(raw: str) -> Any:
    try:
        return json.loads(raw)
    except json.JSONDecodeError:
        return raw


@dataclass
class JarvisConfig:
    path: Path = field(default_factory=default_config_path)
    data: dict[str, Any] = field(default_factory=lambda: deepcopy(DEFAULT_CONFIG))

    @classmethod
    def load(cls, path: Path | None = None) -> "JarvisConfig":
        config_path = path or default_config_path()
        data = deepcopy(DEFAULT_CONFIG)
        if config_path.exists():
            with config_path.open("r", encoding="utf-8") as file:
                loaded = json.load(file)
            if not isinstance(loaded, dict):
                raise ValueError(f"Config at {config_path} must contain a JSON object.")
            data = _deep_merge(DEFAULT_CONFIG, loaded)
        if not data.get("workspace"):
            data["workspace"] = default_workspace()
        data["ollama_host"] = os.environ.get("OLLAMA_HOST", data.get("ollama_host"))
        if os.environ.get("VOSK_MODEL_PATH"):
            data.setdefault("voice", {})["vosk_model_path"] = os.environ["VOSK_MODEL_PATH"]
        return cls(path=config_path, data=data)

    def save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("w", encoding="utf-8") as file:
            json.dump(self.data, file, indent=2, sort_keys=True)
            file.write("\n")

    def set(self, dotted_key: str, value: Any) -> None:
        _set_dotted(self.data, dotted_key, value)

    @property
    def ollama_host(self) -> str:
        return str(self.data.get("ollama_host") or DEFAULT_OLLAMA_HOST)

    @property
    def default_model(self) -> str | None:
        model = self.data.get("default_model")
        return str(model) if model else None

    @property
    def configured_models(self) -> list[str]:
        models = self.data.get("models") or []
        return [str(model) for model in models if model]

    @property
    def workspace(self) -> Path:
        return Path(str(self.data.get("workspace") or default_workspace())).expanduser().resolve()

    @property
    def voice(self) -> dict[str, Any]:
        voice = self.data.setdefault("voice", {})
        return voice if isinstance(voice, dict) else {}

    @property
    def agent(self) -> dict[str, Any]:
        agent = self.data.setdefault("agent", {})
        return agent if isinstance(agent, dict) else {}

    @property
    def profiles_dir(self) -> Path:
        return self.path.parent / "voice-profiles"

    def profile_path(self, name: str) -> Path:
        safe = "".join(char for char in name if char.isalnum() or char in ("-", "_")).strip()
        if not safe:
            safe = "default"
        return self.profiles_dir / f"{safe}.json"
