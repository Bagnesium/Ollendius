from __future__ import annotations

import re
from collections.abc import Iterable

from .config import JarvisConfig


CODE_KEYWORDS = {
    "app",
    "bug",
    "build",
    "cli",
    "code",
    "debug",
    "edit",
    "file",
    "fix",
    "implement",
    "project",
    "python",
    "refactor",
    "script",
    "test",
    "typescript",
    "write",
}

CODER_MODEL_HINTS = (
    "qwen",
    "coder",
    "codellama",
    "deepseek",
    "starcoder",
    "codegemma",
    "devstral",
)


def extract_model_selector(prompt: str) -> tuple[str | None, str]:
    match = re.match(r"^\s*@([^\s]+)\s+(.*)$", prompt, flags=re.DOTALL)
    if not match:
        return None, prompt
    return match.group(1), match.group(2).strip()


def looks_like_coding(prompt: str) -> bool:
    lowered = prompt.lower()
    return any(re.search(rf"\b{re.escape(keyword)}\b", lowered) for keyword in CODE_KEYWORDS)


def _first_matching(models: Iterable[str], hints: tuple[str, ...]) -> str | None:
    for model in models:
        lowered = model.lower()
        if any(hint in lowered for hint in hints):
            return model
    return None


def choose_model(
    prompt: str,
    config: JarvisConfig,
    available_models: list[str] | None = None,
    explicit_model: str | None = None,
) -> str:
    if explicit_model:
        return explicit_model

    configured = config.configured_models
    available = available_models or []
    candidates = configured + [model for model in available if model not in configured]

    if looks_like_coding(prompt):
        coder = _first_matching(candidates, CODER_MODEL_HINTS)
        if coder:
            return coder

    voice = config.voice
    if voice.get("_spoken_reply"):
        voice_model = voice.get("voice_model")
        if voice_model:
            return str(voice_model)

    if config.default_model:
        return config.default_model
    if candidates:
        return candidates[0]
    return "llama3.2"
