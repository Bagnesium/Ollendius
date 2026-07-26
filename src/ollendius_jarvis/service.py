from __future__ import annotations

import os
import plistlib
import platform
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from .config import JarvisConfig


LABEL = "com.ollendius.jarvis.voice"
OLLAMA_APP_HELPER_LABEL = "com.ollama.ollama"
OLLAMA_START_MODES = {"auto", "serve", "app", "none"}


def launch_agent_path() -> Path:
    return Path.home() / "Library" / "LaunchAgents" / f"{LABEL}.plist"


def log_dir() -> Path:
    return Path.home() / ".ollendius" / "logs"


def _domain() -> str:
    return f"gui/{os.getuid()}"


def _jarvis_executable() -> str:
    invoked = Path(sys.argv[0]).expanduser()
    if invoked.name in {"ollendius", "jarvis"} and invoked.exists():
        return str(invoked.resolve())
    for command in ("ollendius", "jarvis"):
        found = shutil.which(command)
        if found:
            return str(Path(found).resolve())
    return str(Path(sys.argv[0]).resolve())


def _ollama_api_tags_url(config: JarvisConfig) -> str:
    api_base = config.ollama_host.rstrip("/")
    if api_base.endswith("/api"):
        return f"{api_base}/tags"
    return f"{api_base}/api/tags"


def _normalise_start_mode(raw: Any) -> str:
    mode = str(raw or "serve").strip().lower()
    if mode not in OLLAMA_START_MODES:
        return "serve"
    return mode


def _normalise_start_timeout(raw: Any) -> int:
    try:
        timeout = int(raw)
    except (TypeError, ValueError):
        timeout = 20
    return max(1, min(timeout, 120))


def _ollama_startup_script(config: JarvisConfig, mode: str, timeout: int) -> str:
    mode = _normalise_start_mode(mode)
    timeout = _normalise_start_timeout(timeout)
    if mode == "none":
        return ""

    tags_url = shlex.quote(_ollama_api_tags_url(config))
    health = f"curl -fsS --max-time 2 {tags_url} >/dev/null 2>&1"
    log_path = shlex.quote(str(log_dir() / "ollama-serve.log"))
    wait = (
        f"i=0; while [ $i -lt {timeout} ]; do "
        f"{health} && break; "
        "i=$((i+1)); sleep 1; "
        "done"
    )

    if mode == "app":
        start = f"open -gj -a Ollama >/dev/null 2>&1 || true"
    elif mode == "auto":
        start = (
            f"command -v ollama >/dev/null 2>&1 && "
            f"(nohup ollama serve >{log_path} 2>&1 &)"
        )
    else:
        start = f"command -v ollama >/dev/null 2>&1 && (nohup ollama serve >{log_path} 2>&1 &)"

    return f"if ! {health}; then {start}; fi; {wait}; "


def build_launch_agent(
    config: JarvisConfig,
    *,
    model: str | None = None,
    wake_word: str = "ollendius",
    tts_backend: str | None = None,
    tts_command: str | None = None,
    tts_voice: str | None = None,
    reply_language: str | None = None,
    seconds: float = 5.0,
    speak: bool = False,
    auto_confirm: bool = False,
    allow_unsafe: bool = False,
    voice_lock: bool = False,
    speaker: str | None = None,
    stt_backend: str | None = None,
    whisper_model: str | None = None,
    language: str | None = None,
    input_device: str | None = None,
    ollama_start_mode: str | None = None,
    ollama_start_timeout: int | None = None,
) -> dict[str, Any]:
    logs = log_dir()
    selected_model = model or config.default_model or "llama3.2"
    program = [
        _jarvis_executable(),
        "--config",
        str(config.path),
        "--workspace",
        str(config.workspace),
    ]
    if auto_confirm:
        program.append("--yes")
    if allow_unsafe:
        program.append("--allow-unsafe")
    program.extend(
        [
        "voice",
        "--model",
        selected_model,
        "--wake-word",
        wake_word,
        "--seconds",
        str(seconds),
        ]
    )
    if speak:
        program.append("--speak")
    if speak and tts_backend:
        program.extend(["--tts-backend", tts_backend])
    if speak and tts_command:
        program.extend(["--tts-command", tts_command])
    if speak and tts_voice:
        program.extend(["--tts-voice", tts_voice])
    if speak and reply_language:
        program.extend(["--reply-language", reply_language])
    if stt_backend:
        program.extend(["--stt", stt_backend])
    if whisper_model:
        program.extend(["--whisper-model", whisper_model])
    if language:
        program.extend(["--language", language])
    if input_device:
        program.extend(["--input-device", input_device])
    if voice_lock:
        program.append("--voice-lock")
    if speaker:
        program.extend(["--speaker", speaker])

    program_arguments = program
    if platform.system() == "Darwin":
        start_mode = _normalise_start_mode(ollama_start_mode or config.data.get("ollama_start_mode"))
        start_timeout = _normalise_start_timeout(ollama_start_timeout or config.data.get("ollama_start_timeout"))
        startup = _ollama_startup_script(config, start_mode, start_timeout)
        program_arguments = [
            "/bin/zsh",
            "-lc",
            f"{startup}exec {shlex.join(program)}",
        ]

    return {
        "Label": LABEL,
        "ProgramArguments": program_arguments,
        "WorkingDirectory": str(config.workspace),
        "EnvironmentVariables": {
            "OLLAMA_HOST": config.ollama_host,
            "OLLENDIUS_CONFIG": str(config.path),
            "PYTHONUNBUFFERED": "1",
            "PATH": os.environ.get("PATH", "/usr/local/bin:/opt/homebrew/bin:/usr/bin:/bin"),
        },
        "RunAtLoad": True,
        "KeepAlive": True,
        "StandardOutPath": str(logs / "jarvis-voice.out.log"),
        "StandardErrorPath": str(logs / "jarvis-voice.err.log"),
    }


def install_launch_agent(config: JarvisConfig, **kwargs: Any) -> Path:
    path = launch_agent_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    log_dir().mkdir(parents=True, exist_ok=True)
    payload = build_launch_agent(config, **kwargs)
    with path.open("wb") as file:
        plistlib.dump(payload, file, sort_keys=False)
    return path


def start_launch_agent() -> subprocess.CompletedProcess[str]:
    path = launch_agent_path()
    if not path.exists():
        raise FileNotFoundError(f"LaunchAgent is not installed: {path}")
    bootstrap = _launchctl(["bootstrap", _domain(), str(path)])
    if bootstrap.returncode not in (0, 37):
        text = f"{bootstrap.stdout}\n{bootstrap.stderr}".lower()
        if "already bootstrapped" not in text and "service already loaded" not in text:
            return bootstrap
    _launchctl(["enable", f"{_domain()}/{LABEL}"])
    return _launchctl(["kickstart", "-k", f"{_domain()}/{LABEL}"])


def stop_launch_agent() -> subprocess.CompletedProcess[str]:
    path = launch_agent_path()
    if path.exists():
        return _launchctl(["bootout", _domain(), str(path)])
    return _launchctl(["bootout", f"{_domain()}/{LABEL}"])


def status_launch_agent() -> subprocess.CompletedProcess[str]:
    return _launchctl(["print", f"{_domain()}/{LABEL}"])


def disable_ollama_app_helper() -> subprocess.CompletedProcess[str]:
    return _launchctl(["disable", f"{_domain()}/{OLLAMA_APP_HELPER_LABEL}"])


def ollama_app_helper_status() -> str:
    if platform.system() != "Darwin":
        return "not available"

    disabled = False
    disabled_result = _launchctl(["print-disabled", _domain()])
    if disabled_result.returncode == 0:
        disabled = f'"{OLLAMA_APP_HELPER_LABEL}" => disabled' in disabled_result.stdout

    status = _launchctl(["print", f"{_domain()}/{OLLAMA_APP_HELPER_LABEL}"])
    if status.returncode != 0:
        return "not registered"
    running = "state = running" in status.stdout
    return f"{'disabled' if disabled else 'enabled'}, {'running' if running else 'not running'}"


def uninstall_launch_agent() -> Path:
    stop_launch_agent()
    path = launch_agent_path()
    if path.exists():
        path.unlink()
    return path


def _launchctl(args: list[str]) -> subprocess.CompletedProcess[str]:
    return subprocess.run(["launchctl", *args], text=True, capture_output=True, check=False)
