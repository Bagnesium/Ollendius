from __future__ import annotations

import argparse
import json
import re
import secrets
import shutil
import subprocess
import sys
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from .agent import ConversationResult, JarvisAgent
from .config import JarvisConfig, parse_config_value
from .model_router import choose_model
from .ollama_client import OllamaClient, OllamaError
from .tools import (
    ToolContext,
    ToolExecutionError,
    ToolRegistry,
    spotify_authorize_url,
    spotify_exchange_code,
)
from .ui import animation_style, animations_enabled, status
from .voice import VoiceError


TTS_BACKENDS = ["auto", "system", "kokoro", "piper", "chatterbox", "command", "none"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog=Path(sys.argv[0]).name or "ollendius",
        description="Local voice/action assistant powered by Ollama.",
    )
    parser.add_argument("--config", type=Path, help="Path to config JSON.")
    parser.add_argument("--workspace", type=Path, help="Workspace for file and shell tools.")
    parser.add_argument("--model", help="Force a specific Ollama model.")
    parser.add_argument("--yes", action="store_true", help="Auto-confirm file writes and shell commands.")
    parser.add_argument(
        "--allow-unsafe",
        action="store_true",
        help="Allow dangerous shell commands after normal confirmation.",
    )

    subparsers = parser.add_subparsers(dest="command")

    chat = subparsers.add_parser("chat", help="Start an interactive text session.")
    chat.add_argument("--model", help="Force a specific Ollama model for this chat.")
    chat.add_argument("--speak", action="store_true", help="Speak assistant replies aloud.")
    chat.add_argument("--tts-backend", choices=TTS_BACKENDS, help="Speech backend for --speak.")
    chat.add_argument("--tts-command", help="Command that accepts text on stdin and speaks it.")
    chat.add_argument("--tts-voice", help="Text-to-speech voice name, such as Samantha or Daniel.")
    chat.add_argument("--reply-language", help="Force spoken replies into a language code, such as kk or es.")
    chat.add_argument("--no-stream", action="store_true", help="Disable streaming token output.")
    chat.add_argument("--block-speech", action="store_true", help="Wait for speech to finish before prompting again.")

    ask = subparsers.add_parser("ask", help="Send one prompt.")
    ask.add_argument("prompt", nargs="+")
    ask.add_argument("--model", help="Force a specific Ollama model for this prompt.")
    ask.add_argument("--speak", action="store_true", help="Speak the reply aloud.")
    ask.add_argument("--tts-backend", choices=TTS_BACKENDS, help="Speech backend for --speak.")
    ask.add_argument("--tts-command", help="Command that accepts text on stdin and speaks it.")
    ask.add_argument("--tts-voice", help="Text-to-speech voice name, such as Samantha or Daniel.")
    ask.add_argument("--reply-language", help="Force spoken replies into a language code, such as kk or es.")
    ask.add_argument("--no-stream", action="store_true", help="Disable streaming token output.")
    ask.add_argument("--block-speech", action="store_true", help="Wait for speech to finish before exiting.")

    voice = subparsers.add_parser("voice", help="Start a microphone voice loop using local Whisper STT.")
    voice.add_argument("--model", help="Force a specific Ollama model for voice mode.")
    voice.add_argument("--speak", action="store_true", help="Speak assistant replies aloud.")
    voice.add_argument("--tts-backend", choices=TTS_BACKENDS, help="Speech backend for --speak.")
    voice.add_argument("--tts-command", help="Command that accepts text on stdin and speaks it.")
    voice.add_argument("--tts-voice", help="Text-to-speech voice name, such as Samantha or Daniel.")
    voice.add_argument("--reply-language", help="Force spoken replies into a language code, such as kk or es.")
    voice.add_argument("--block-speech", action="store_true", help="Wait for speech to finish before listening again.")
    voice.add_argument("--wake-word", help="Only respond when this word appears in the transcript.")
    voice.add_argument("--seconds", type=float, help="Seconds to record per command.")
    voice.add_argument("--stt", choices=["whisper", "vosk"], help="Speech-to-text backend.")
    voice.add_argument("--whisper-model", help="MLX Whisper model or Hugging Face repo.")
    voice.add_argument("--language", help="Speech language hint for Whisper, such as en.")
    voice.add_argument("--input-device", help="Input device id/name for the microphone.")
    voice.add_argument("--voice-lock", action="store_true", help="Require the enrolled speaker profile.")
    voice.add_argument("--speaker", default=None, help="Speaker profile name.")

    enroll = subparsers.add_parser("enroll-voice", help="Enroll a local speaker profile.")
    enroll.add_argument("--name", default="default")
    enroll.add_argument("--samples", type=int, default=3)
    enroll.add_argument("--seconds", type=float, default=4.0)

    subparsers.add_parser("models", help="List local Ollama models.")
    subparsers.add_parser("voices", help="List available local text-to-speech voices.")
    animations = subparsers.add_parser("animations", help="Preview terminal animations.")
    animations.add_argument(
        "--style",
        choices=["auto", "cinematic", "rich", "compact", "inline"],
        help="Preview a specific animation style.",
    )
    animations.add_argument("--theme", help="Animation theme, such as aurora, ember, ocean, mono, or violet.")
    animations.add_argument("--preset", help="Animation preset, such as sota, cinematic, minimal, ember, or stealth.")
    animations.add_argument("--fps", type=int, help="Animation frames per second, clamped to 8-30.")
    animations.add_argument("--list", action="store_true", dest="list_designs", help="List themes and presets.")
    animations.add_argument("--set-default", action="store_true", help="Save the selected style/theme/preset as default.")
    animations.add_argument("--save-preset", help="Save the selected style/theme/fps as a custom preset name.")
    animations.add_argument("--seconds", type=float, default=3.5, help="Seconds to run speech preview.")
    animations.add_argument("--text", help="Preview text shown in the speech HUD.")
    animations.add_argument(
        "--skip-status",
        action="store_true",
        help="Skip listening/transcribing/thinking status previews.",
    )
    subparsers.add_parser("stop-speech", help="Stop any current Ollendius speech.")

    tts = subparsers.add_parser("tts", help="Configure local text-to-speech voices.")
    tts_sub = tts.add_subparsers(dest="tts_command")
    install_voice = tts_sub.add_parser(
        "install",
        help="Download one or more Piper voices by language code.",
    )
    install_voice.add_argument("language", nargs="+", help="Language code or name, such as en, ru, spanish, hi.")
    install_voice.add_argument("--dir", type=Path, help="Directory for Piper voice files.")
    install_voice.add_argument("--set-default", help="Language to activate after installing.")
    install_voice.add_argument(
        "--no-set-default",
        action="store_true",
        help="Download only; do not switch voice.tts_backend to piper.",
    )
    set_voice = tts_sub.add_parser("set", help="Activate an already downloaded Piper voice.")
    set_voice.add_argument("language", help="Language code or name.")
    tts_sub.add_parser("list", help="List built-in Piper voice presets.")
    tts_sub.add_parser("status", help="Show local TTS backend status.")

    service = subparsers.add_parser("service", help="Install or control the always-on voice listener.")
    service_sub = service.add_subparsers(dest="service_command")
    install_service = service_sub.add_parser("install")
    install_service.add_argument("--model", default=None)
    install_service.add_argument("--wake-word", default="ollendius")
    install_service.add_argument("--tts-backend", choices=TTS_BACKENDS, default=None)
    install_service.add_argument("--tts-command", default=None)
    install_service.add_argument("--tts-voice", default=None)
    install_service.add_argument("--reply-language", default=None)
    install_service.add_argument("--seconds", type=float, default=5.0)
    install_service.add_argument("--stt", choices=["whisper", "vosk"], default=None)
    install_service.add_argument("--whisper-model", default=None)
    install_service.add_argument("--language", default=None)
    install_service.add_argument("--input-device", default=None)
    install_service.add_argument(
        "--ollama-start",
        choices=["serve", "app", "auto", "none"],
        default=None,
        help="How the background service starts Ollama when the API is down.",
    )
    install_service.add_argument(
        "--ollama-timeout",
        type=int,
        default=None,
        help="Seconds to wait for Ollama before starting voice mode.",
    )
    install_service.add_argument("--speak", action="store_true", help="Speak replies aloud from the background service.")
    install_service.add_argument(
        "--no-speak",
        action="store_true",
        help="Deprecated; the background service is silent unless --speak is set.",
    )
    install_service.add_argument("--voice-lock", action="store_true", help="Only respond to an enrolled speaker profile.")
    install_service.add_argument("--speaker", default=None, help="Speaker profile name for --voice-lock.")
    install_service.add_argument(
        "--yes-tools",
        action="store_true",
        help="Auto-confirm non-destructive shell/file tools for the background service.",
    )
    install_service.add_argument(
        "--allow-unsafe-tools",
        action="store_true",
        help="Allow dangerous shell commands in the background service. Not recommended.",
    )
    install_service.add_argument("--start", action="store_true", help="Start after installing.")
    service_sub.add_parser("start")
    service_sub.add_parser("stop")
    service_sub.add_parser("restart")
    service_sub.add_parser("status")
    service_sub.add_parser("disable-ollama-app", help="Disable Ollama.app's macOS background helper.")
    service_sub.add_parser("uninstall")

    spotify = subparsers.add_parser("spotify", help="Configure and control Spotify integrations.")
    spotify_sub = spotify.add_subparsers(dest="spotify_command")
    spotify_login = spotify_sub.add_parser("login", help="Authorize Spotify user access for exact playlist matching.")
    spotify_login.add_argument("--client-id")
    spotify_login.add_argument("--client-secret")
    spotify_login.add_argument("--redirect-uri")
    spotify_login.add_argument("--timeout", type=int, default=180)
    spotify_sub.add_parser("logout", help="Forget saved Spotify user tokens.")
    spotify_sub.add_parser("status", help="Show Spotify integration status.")
    spotify_playlist = spotify_sub.add_parser("playlist", help="Play a playlist by title, alias, or URI.")
    spotify_playlist.add_argument("name", nargs="+")
    spotify_playlist.add_argument("--no-shuffle", action="store_true")
    spotify_playlist.add_argument("--no-random", action="store_true")
    spotify_shuffle = spotify_sub.add_parser("shuffle", help="Turn Spotify shuffle on or off.")
    spotify_shuffle.add_argument("state", choices=["on", "off"])
    spotify_volume = spotify_sub.add_parser("volume", help="Set Spotify volume from 0 to 100.")
    spotify_volume.add_argument("level", type=int)
    spotify_sub.add_parser("current", help="Show the current Spotify track.")

    pull = subparsers.add_parser("pull", help="Pull an Ollama model.")
    pull.add_argument("model")

    config = subparsers.add_parser("config", help="Show or edit config.")
    config_sub = config.add_subparsers(dest="config_command")
    config_sub.add_parser("show")
    set_config = config_sub.add_parser("set")
    set_config.add_argument("key")
    set_config.add_argument("value")

    subparsers.add_parser("doctor", help="Check Ollama and optional voice setup.")
    return parser


def load_runtime(args: argparse.Namespace) -> tuple[JarvisConfig, OllamaClient, ToolRegistry]:
    config = JarvisConfig.load(args.config)
    if args.workspace:
        config.data["workspace"] = str(args.workspace.expanduser().resolve())
    context = ToolContext(
        workspace=config.workspace,
        auto_confirm=bool(args.yes),
        allow_unsafe=bool(args.allow_unsafe),
        settings=config.data,
        settings_path=config.path,
    )
    client = OllamaClient(config.ollama_host)
    tools = ToolRegistry(context)
    return config, client, tools


def main(argv: list[str] | None = None) -> None:
    parser = build_parser()
    args = parser.parse_args(argv)
    if args.command is None:
        args.command = "chat"
        args.speak = False

    try:
        config, client, tools = load_runtime(args)
        command = args.command

        if command == "chat":
            run_chat(args, config, client, tools)
        elif command == "ask":
            run_ask(args, config, client, tools)
        elif command == "voice":
            run_voice(args, config, client, tools)
        elif command == "enroll-voice":
            run_enroll_voice(args, config)
        elif command == "models":
            run_models(client)
        elif command == "voices":
            run_voices()
        elif command == "animations":
            run_animations(args, config)
        elif command == "stop-speech":
            run_stop_speech()
        elif command == "tts":
            run_tts(args, config)
        elif command == "service":
            run_service(args, config)
        elif command == "spotify":
            run_spotify(args, config, tools)
        elif command == "pull":
            run_pull(client, args.model)
        elif command == "config":
            run_config(args, config)
        elif command == "doctor":
            run_doctor(config, client)
        else:
            parser.error(f"Unknown command: {command}")
    except (OllamaError, ToolExecutionError, VoiceError, KeyboardInterrupt) as exc:
        if isinstance(exc, KeyboardInterrupt):
            stop_speech_quietly()
            print("\nBye.")
        else:
            print(f"Error: {exc}", file=sys.stderr)
            sys.exit(1)


def make_agent(
    args: argparse.Namespace,
    config: JarvisConfig,
    client: OllamaClient,
    tools: ToolRegistry,
) -> JarvisAgent:
    apply_runtime_voice_overrides(args, config)
    return JarvisAgent(config, client, tools, model=args.model)


def apply_runtime_voice_overrides(args: argparse.Namespace, config: JarvisConfig) -> None:
    voice = config.voice
    reply_language = getattr(args, "reply_language", None)
    if reply_language:
        voice["_reply_language_override"] = reply_language
        voice["_spoken_reply"] = True
    if getattr(args, "speak", False):
        voice["_spoken_reply"] = True
    if getattr(args, "tts_backend", None):
        voice["_tts_backend_override"] = args.tts_backend


def run_chat(
    args: argparse.Namespace,
    config: JarvisConfig,
    client: OllamaClient,
    tools: ToolRegistry,
) -> None:
    agent = make_agent(args, config, client, tools)
    print("Ollendius is online. Type /help for commands, /exit to quit.")
    print(f"Workspace: {config.workspace}")
    while True:
        try:
            user_text = input("you> ").strip()
        except EOFError:
            print()
            return
        if not user_text:
            continue
        if user_text.startswith("/"):
            should_continue = handle_slash_command(user_text, agent, tools, client, config)
            if not should_continue:
                return
            continue
        result, streamed = ask_with_optional_stream(agent, user_text, args, config)
        if not streamed:
            print_result(result)
        if getattr(args, "speak", False):
            speak_reply(result.reply, args, config)


def run_ask(
    args: argparse.Namespace,
    config: JarvisConfig,
    client: OllamaClient,
    tools: ToolRegistry,
) -> None:
    prompt = " ".join(args.prompt)
    agent = make_agent(args, config, client, tools)
    result, streamed = ask_with_optional_stream(agent, prompt, args, config)
    if not streamed:
        print_result(result)
    if args.speak:
        speak_reply(result.reply, args, config)


def ask_with_optional_stream(
    agent: JarvisAgent,
    prompt: str,
    args: argparse.Namespace,
    config: JarvisConfig,
) -> tuple[ConversationResult, bool]:
    if getattr(args, "no_stream", False) or not bool(config.agent.get("stream_tokens", True)):
        with status("thinking"):
            return agent.ask(prompt), False

    from .ui import TokenStreamRenderer, resolve_animation_design

    renderer: TokenStreamRenderer | None = None
    design = resolve_animation_design(
        style=config.voice.get("tts_animation_style"),
        theme=config.voice.get("tts_animation_theme"),
        preset=config.voice.get("tts_animation_preset"),
        fps=config.voice.get("tts_animation_fps"),
        custom_presets=config.voice.get("tts_animation_presets"),
    )

    def on_start(model: str) -> None:
        nonlocal renderer
        renderer = TokenStreamRenderer(model=model, design=design)
        renderer.start()

    def on_token(token: str) -> None:
        if renderer:
            renderer.write(token)

    def on_end() -> None:
        if renderer:
            renderer.finish()

    return agent.ask_stream(
        prompt,
        on_start=on_start,
        on_token=on_token,
        on_end=on_end,
    )


def handle_slash_command(
    line: str,
    agent: JarvisAgent,
    tools: ToolRegistry,
    client: OllamaClient,
    config: JarvisConfig,
) -> bool:
    parts = line.split(maxsplit=1)
    command = parts[0].lower()
    arg = parts[1] if len(parts) > 1 else ""

    if command in {"/exit", "/quit", "/q"}:
        return False
    if command == "/help":
        print(
            "\n".join(
                [
                    "/help                         Show this help",
                    "/models                       List local Ollama models",
                    "/model MODEL                  Use a model for the session",
                    "/open APP                     Open a desktop app",
                    "/play QUERY                   Search/play in Spotify",
                    "/playlist NAME                Play a Spotify playlist with shuffle",
                    "/shuffle on|off               Toggle Spotify shuffle",
                    "/current                      Show current Spotify track",
                    "/volume 0-100                 Set Spotify volume",
                    "/run COMMAND                  Run a shell command in the workspace",
                    "/read PATH                    Read a workspace file",
                    "/voices                       List local TTS voices",
                    "/voice NAME                   Set and save the TTS voice",
                    "/stop                         Stop current speech",
                    "/reset                        Clear conversation history",
                    "/exit                         Quit",
                ]
            )
        )
        return True
    if command == "/models":
        run_models(client)
        return True
    if command == "/model":
        if not arg:
            available = client.list_models()
            selected = choose_model("", config, available, explicit_model=agent.model_override)
            print(f"Current model: {selected}")
        else:
            agent.model_override = arg
            print(f"Using model: {arg}")
        return True
    if command == "/open":
        print(tools.run_for_cli("open_app", app_name=arg).get("output"))
        return True
    if command == "/play":
        print(tools.run_for_cli("spotify_play", query=arg).get("output"))
        return True
    if command == "/playlist":
        print(tools.run_for_cli("spotify_play_playlist", playlist_name=arg, shuffle=True, random_track=True).get("output"))
        return True
    if command == "/shuffle":
        enabled = arg.strip().lower() not in {"off", "false", "0", "no"}
        print(tools.run_for_cli("spotify_shuffle", enabled=enabled).get("output"))
        return True
    if command == "/current":
        print(tools.run_for_cli("spotify_current_track").get("output"))
        return True
    if command == "/volume":
        if not arg.strip().isdigit():
            print("Usage: /volume 0-100")
        else:
            print(tools.run_for_cli("spotify_volume", level=int(arg)).get("output"))
        return True
    if command == "/run":
        print(tools.run_for_cli("run_shell", command=arg).get("output"))
        return True
    if command == "/read":
        print(tools.run_for_cli("read_file", path=arg).get("output"))
        return True
    if command == "/voices":
        run_voices()
        return True
    if command == "/voice":
        if not arg:
            current = config.voice.get("tts_voice") or "system default"
            print(f"Current TTS voice: {current}")
        else:
            config.set("voice.tts_voice", arg)
            config.save()
            print(f"TTS voice set to: {arg}")
        return True
    if command in {"/stop", "/shutup", "/quiet"}:
        run_stop_speech()
        return True
    if command == "/reset":
        agent.reset()
        print("Conversation reset.")
        return True
    print(f"Unknown slash command: {command}")
    return True


def print_result(result: ConversationResult) -> None:
    print(f"ollendius[{result.model}]> {result.reply}")
    for call in result.tool_calls:
        status = "ok" if call.ok else "failed"
        print(f"  tool {call.name}: {status} - {call.output}")


def speak_reply(text: str, args: argparse.Namespace, config: JarvisConfig) -> None:
    from .voice import speak

    settings = dict(config.voice)
    if getattr(args, "tts_command", None):
        settings["tts_command"] = args.tts_command
    if getattr(args, "reply_language", None):
        settings["_reply_language_override"] = args.reply_language
    backend = getattr(args, "tts_backend", None) or settings.get("tts_backend")
    voice_name = getattr(args, "tts_voice", None) or config.voice.get("tts_voice")
    block = bool(getattr(args, "block_speech", False) or config.voice.get("tts_block", False))
    speak(
        text,
        voice=str(voice_name) if voice_name else None,
        backend=str(backend) if backend else None,
        settings=settings,
        block=block,
    )


def stop_speech_quietly() -> None:
    try:
        from .voice import stop_speaking

        stop_speaking()
    except VoiceError:
        pass


def run_voice(
    args: argparse.Namespace,
    config: JarvisConfig,
    client: OllamaClient,
    tools: ToolRegistry,
) -> None:
    from .voice import record_audio, transcribe_audio, verify_voice

    agent = make_agent(args, config, client, tools)
    voice_config = config.voice
    seconds = args.seconds or float(voice_config.get("listen_seconds", 7.0))
    sample_rate = int(voice_config.get("sample_rate", 16000))
    input_device = args.input_device or voice_config.get("input_device")
    stt_backend = args.stt or str(voice_config.get("stt_backend") or "whisper")
    whisper_model = args.whisper_model or str(
        voice_config.get("whisper_model") or "mlx-community/whisper-large-v3-turbo-q4"
    )
    speaker = args.speaker or str(voice_config.get("speaker_profile") or "default")
    threshold = float(voice_config.get("speaker_threshold", 0.72))

    print("Voice mode is online. Press Ctrl+C to quit.", flush=True)
    print(f"STT backend: {stt_backend}", flush=True)
    if stt_backend == "whisper":
        print(f"Whisper model: {whisper_model}", flush=True)
    if args.wake_word:
        print(f"Wake word: {args.wake_word}", flush=True)
    if input_device is not None:
        print(f"Input device: {input_device}", flush=True)

    while True:
        if not animations_enabled():
            print(f"Listening for {seconds:g}s...", flush=True)
        with status(f"listening for {seconds:g}s"):
            chunk = record_audio(seconds=seconds, sample_rate=sample_rate, input_device=input_device)
        if args.voice_lock:
            ok, score = verify_voice(config.profile_path(speaker), chunk, threshold)
            print(f"Speaker score: {score:.3f}", flush=True)
            if not ok:
                print("Voice did not match enrolled profile.", flush=True)
                continue

        with status(f"transcribing with {stt_backend}"):
            transcript = transcribe_audio(
                chunk,
                voice_config,
                backend=stt_backend,
                whisper_model=whisper_model,
                language=args.language,
            )
        if not transcript:
            print("Heard silence.", flush=True)
            continue
        print(f"you said> {transcript}", flush=True)

        if args.wake_word:
            transcript = strip_wake_word(transcript, args.wake_word)
            if not transcript:
                print("Wake word not heard.", flush=True)
                continue
            print(f"command> {transcript}", flush=True)

        if transcript.lower() in {"exit", "quit", "stop listening", "goodbye"}:
            print("Bye.", flush=True)
            return

        with status("thinking"):
            result = agent.ask(transcript)
        print_result(result)
        if args.speak:
            speak_reply(result.reply, args, config)


def run_enroll_voice(args: argparse.Namespace, config: JarvisConfig) -> None:
    from .voice import enroll_voice

    profile_path = config.profile_path(args.name)
    sample_rate = int(config.voice.get("sample_rate", 16000))
    enroll_voice(
        profile_path,
        samples=args.samples,
        seconds=args.seconds,
        sample_rate=sample_rate,
    )
    config.set("voice.speaker_profile", args.name)
    config.save()
    print(f"Saved voice profile: {profile_path}")


def strip_wake_word(transcript: str, wake_word: str) -> str:
    text = transcript.strip()
    wake = wake_word.strip()
    if not text or not wake:
        return text
    pattern = re.compile(rf"\b{re.escape(wake)}\b", flags=re.IGNORECASE)
    match = pattern.search(text)
    if not match:
        return ""
    command = text[match.end() :].strip(" ,.;:-")
    command = re.sub(r"^(?:please|can you|could you)\s+", "", command, flags=re.IGNORECASE).strip()
    return normalize_spoken_command(command)


def normalize_spoken_command(command: str) -> str:
    replacements = {
        r"\bspot\s+a\s+fireplace\b": "Spotify",
        r"\bspot\s+a\s+fi\b": "Spotify",
        r"\bspot\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspot\s+of\s+i\b": "Spotify",
        r"\bspots\s+if\s+i(?:\s+am)?\b": "Spotify",
        r"\bspelled\s+a\s+fireplace\b": "Spotify",
        r"\bspotifi\b": "Spotify",
        r"\bv\s+s\s+code\b": "VS Code",
        r"\bplay\s+with\s+(?:hurry|harry)\b": "Playboi Carti",
        r"\bplayboy\s+(?:party|card|cardi|cart|carty|carti)\b": "Playboi Carti",
        r"\bplay\s+by\s+(?:card|cardi|cart|carty|carti)\b": "Playboi Carti",
    }
    text = command.strip()
    for pattern, replacement in replacements.items():
        text = re.sub(pattern, replacement, text, flags=re.IGNORECASE)
    text = re.sub(
        r"^(play|open|pause|resume|next|previous|skip|shuffle),\s+",
        r"\1 ",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\bsky,\s+by\b", "Sky by", text, flags=re.IGNORECASE)
    return " ".join(text.split())


def run_models(client: OllamaClient) -> None:
    models = client.list_models()
    if not models:
        print("No local Ollama models found. Try: ollama pull qwen3.5:9b")
        return
    for model in models:
        print(model)


def run_voices() -> None:
    from .voice import list_tts_voices

    voices = list_tts_voices()
    if not voices:
        print("No local text-to-speech voices found.")
        return
    for voice in voices:
        print(voice)


def run_animations(args: argparse.Namespace, config: JarvisConfig) -> None:
    from .ui import ANIMATION_PRESETS, animation_design_summary, preview_animations

    custom_presets = config.voice.get("tts_animation_presets")
    if not isinstance(custom_presets, dict):
        custom_presets = {}

    if getattr(args, "list_designs", False):
        print(animation_design_summary(custom_presets))
        return

    if getattr(args, "save_preset", None):
        name = re.sub(r"[^A-Za-z0-9_-]+", "-", str(args.save_preset).strip()).strip("-").lower()
        if not name:
            raise ToolExecutionError("Preset name must contain letters or numbers.")
        custom_presets[name] = {
            "style": args.style or "auto",
            "theme": args.theme or config.voice.get("tts_animation_theme", "aurora"),
            "fps": int(args.fps or config.voice.get("tts_animation_fps", 20)),
        }
        config.set("voice.tts_animation_presets", custom_presets)
        config.save()
        print(f"Saved animation preset `{name}` in {config.path}")
        return

    if getattr(args, "set_default", False):
        if args.preset:
            config.set("voice.tts_animation_preset", args.preset)
            preset_data = custom_presets.get(args.preset) if isinstance(custom_presets.get(args.preset), dict) else None
            builtin = ANIMATION_PRESETS.get(str(args.preset).lower())
            if preset_data:
                config.set("voice.tts_animation_style", preset_data.get("style", "auto"))
                config.set("voice.tts_animation_theme", preset_data.get("theme", "aurora"))
                config.set("voice.tts_animation_fps", int(preset_data.get("fps", 20)))
            elif builtin:
                config.set("voice.tts_animation_style", builtin.style)
                config.set("voice.tts_animation_theme", builtin.theme)
                config.set("voice.tts_animation_fps", builtin.fps)
        if args.style:
            config.set("voice.tts_animation_style", args.style)
        if args.theme:
            config.set("voice.tts_animation_theme", args.theme)
        if args.fps:
            config.set("voice.tts_animation_fps", int(args.fps))
        config.save()
        print(f"Saved animation defaults in {config.path}")
        return

    selected_preset = getattr(args, "preset", None)
    preview_style = getattr(args, "style", None)
    preview_theme = getattr(args, "theme", None)
    preview_fps = getattr(args, "fps", None)
    if not selected_preset:
        preview_style = preview_style or config.voice.get("tts_animation_style")
        preview_theme = preview_theme or config.voice.get("tts_animation_theme")
        preview_fps = preview_fps or config.voice.get("tts_animation_fps")

    preview_animations(
        style=preview_style,
        theme=preview_theme,
        preset=selected_preset or config.voice.get("tts_animation_preset"),
        fps=preview_fps,
        custom_presets=custom_presets,
        seconds=max(0.5, float(getattr(args, "seconds", 3.5) or 3.5)),
        text=getattr(args, "text", None),
        include_status=not bool(getattr(args, "skip_status", False)),
        voice_settings=dict(config.voice),
    )


def run_stop_speech() -> None:
    from .voice import stop_speaking

    print("Stopped speech." if stop_speaking() else "No speech was running.")


def run_tts(args: argparse.Namespace, config: JarvisConfig) -> None:
    from .voice import (
        PIPER_UNAVAILABLE_LANGUAGES,
        PIPER_VOICE_PRESETS,
        available_tts_backends,
        infer_tts_language,
        install_piper_voice,
        installed_piper_voice_presets,
        piper_voice_paths,
        piper_voice_preset,
        whisper_initial_prompt_for_language,
    )

    command = args.tts_command or "status"
    if command == "list":
        for preset in PIPER_VOICE_PRESETS.values():
            print(f"{preset.key:>2}  {preset.label:<22} {preset.voice_id}")
        unavailable = ", ".join(sorted({"ur", "ja", "ko"}))
        print(f"\nUnavailable in built-in Piper presets: {unavailable}")
        return
    if command == "status":
        installed = installed_piper_voice_presets()
        current_model = config.voice.get("tts_piper_model") or "not set"
        print(f"TTS backend: {config.voice.get('tts_backend', 'kokoro')}")
        print(f"TTS ready backends: {', '.join(available_tts_backends(config.voice))}")
        print(
            "Kokoro voice: "
            f"{config.voice.get('tts_kokoro_voice', 'am_adam')} "
            f"(lang={config.voice.get('tts_kokoro_lang', 'a')})"
        )
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        print(f"espeak-ng: {espeak or 'missing (brew install espeak-ng for Kokoro)'}")
        print(f"Current Piper model: {current_model}")
        print(f"Reply language: {config.voice.get('reply_language', 'auto')} (active: {infer_tts_language(config.voice) or 'none'})")
        print(f"Whisper language: {config.voice.get('whisper_language', 'auto')}")
        configured_style = str(config.voice.get("tts_animation_style") or "auto")
        print(f"Animation style: {configured_style} (active: {animation_style(configured_style)})")
        print(f"Animation theme: {config.voice.get('tts_animation_theme', 'aurora')}")
        print(f"Animation preset: {config.voice.get('tts_animation_preset', 'sota')}")
        print(f"Animation FPS: {config.voice.get('tts_animation_fps', 20)}")
        if installed:
            print("Installed Piper presets:")
            for preset in installed:
                print(f"  {preset.key:>2}  {preset.label:<22} {preset.voice_id}")
        else:
            print("Installed Piper presets: none")
        return
    if command == "install":
        installed: list[tuple[Any, dict[str, Path]]] = []
        for language in args.language:
            preset, paths = install_piper_voice(language, args.dir)
            installed.append((preset, paths))
            print(f"Installed {preset.label} Piper voice: {paths['model']}")

        selected_language = args.set_default
        if not selected_language and len(installed) == 1 and not args.no_set_default:
            selected_language = installed[0][0].key
        if selected_language and not args.no_set_default:
            selected = piper_voice_preset(selected_language)
            paths = piper_voice_paths(selected.key, args.dir)
            config.set("voice.tts_backend", "piper")
            config.set("voice.tts_piper_model", str(paths["model"]))
            config.set("voice.tts_animation", True)
            config.set("voice.tts_animation_style", config.voice.get("tts_animation_style", "auto"))
            config.set("voice.tts_animation_label", "Ollendius")
            config.set("voice.reply_language", selected.key)
            config.set("voice.whisper_language", selected.key)
            prompt = whisper_initial_prompt_for_language(selected.key)
            if prompt:
                config.set("voice.whisper_initial_prompt", prompt)
            config.save()
            print(f"Set default Piper voice and spoken language to {selected.label} in {config.path}")
        elif len(installed) > 1 and not args.no_set_default:
            print("Downloaded multiple voices. Use `ollendius tts set LANGUAGE` to activate one.")
        return
    if command == "set":
        selected = piper_voice_preset(args.language)
        paths = piper_voice_paths(selected.key)
        if not paths["model"].exists() or not paths["config"].exists():
            raise ToolExecutionError(
                f"{selected.label} is not installed. Run: ollendius tts install {selected.key}"
            )
        config.set("voice.tts_backend", "piper")
        config.set("voice.tts_piper_model", str(paths["model"]))
        config.set("voice.tts_animation", True)
        config.set("voice.tts_animation_style", config.voice.get("tts_animation_style", "auto"))
        config.set("voice.tts_animation_label", "Ollendius")
        config.set("voice.reply_language", selected.key)
        config.set("voice.whisper_language", selected.key)
        prompt = whisper_initial_prompt_for_language(selected.key)
        if prompt:
            config.set("voice.whisper_initial_prompt", prompt)
        config.save()
        print(f"Set default Piper voice and spoken language to {selected.label} in {config.path}")
        return
    if command in PIPER_UNAVAILABLE_LANGUAGES:
        raise ToolExecutionError(PIPER_UNAVAILABLE_LANGUAGES[command])
    raise ToolExecutionError(f"Unknown TTS command: {command}")


def run_service(args: argparse.Namespace, config: JarvisConfig) -> None:
    from .service import (
        disable_ollama_app_helper,
        install_launch_agent,
        launch_agent_path,
        log_dir,
        ollama_app_helper_status,
        start_launch_agent,
        status_launch_agent,
        stop_launch_agent,
        uninstall_launch_agent,
    )

    command = args.service_command or "status"
    if command == "install":
        path = install_launch_agent(
            config,
            model=args.model,
            wake_word=args.wake_word,
            tts_backend=args.tts_backend or config.voice.get("tts_backend"),
            tts_command=args.tts_command or config.voice.get("tts_command"),
            tts_voice=args.tts_voice or config.voice.get("tts_voice"),
            reply_language=args.reply_language or config.voice.get("reply_language"),
            seconds=args.seconds,
            speak=bool(args.speak and not args.no_speak),
            auto_confirm=args.yes_tools,
            allow_unsafe=args.allow_unsafe_tools,
            voice_lock=args.voice_lock,
            speaker=args.speaker,
            stt_backend=args.stt,
            whisper_model=args.whisper_model,
            language=args.language,
            input_device=args.input_device,
            ollama_start_mode=args.ollama_start,
            ollama_start_timeout=args.ollama_timeout,
        )
        print(f"Installed LaunchAgent: {path}")
        print(f"Ollama start mode: {args.ollama_start or config.data.get('ollama_start_mode', 'serve')}")
        print(f"Logs: {log_dir()}")
        if args.start:
            completed = start_launch_agent()
            _print_process_result(completed, "Started always-on Ollendius voice listener.")
        return
    if command == "start":
        completed = start_launch_agent()
        _print_process_result(completed, "Started always-on Ollendius voice listener.")
        return
    if command == "stop":
        completed = stop_launch_agent()
        _print_process_result(completed, "Stopped always-on Ollendius voice listener.", allow_failure=True)
        return
    if command == "restart":
        stop_launch_agent()
        completed = start_launch_agent()
        _print_process_result(completed, "Restarted always-on Ollendius voice listener.")
        return
    if command == "status":
        completed = status_launch_agent()
        if completed.returncode == 0:
            print(completed.stdout.strip())
        else:
            print(f"Not running or not installed: {launch_agent_path()}")
        return
    if command == "disable-ollama-app":
        completed = disable_ollama_app_helper()
        _print_process_result(completed, "Disabled Ollama.app background helper.", allow_failure=True)
        print(f"Ollama.app helper: {ollama_app_helper_status()}")
        return
    if command == "uninstall":
        path = uninstall_launch_agent()
        print(f"Uninstalled LaunchAgent: {path}")
        return
    raise ToolExecutionError(f"Unknown service command: {command}")


def run_spotify(args: argparse.Namespace, config: JarvisConfig, tools: ToolRegistry) -> None:
    command = args.spotify_command or "status"
    spotify = config.data.setdefault("spotify", {})
    if not isinstance(spotify, dict):
        spotify = {}
        config.data["spotify"] = spotify

    if command == "status":
        has_client = bool(spotify.get("client_id") and spotify.get("client_secret"))
        has_user = bool(spotify.get("access_token") and spotify.get("refresh_token"))
        playlists = spotify.get("playlists") if isinstance(spotify.get("playlists"), dict) else {}
        print(f"Client credentials: {'configured' if has_client else 'missing'}")
        print(f"User login: {'configured' if has_user else 'missing'}")
        print(f"Saved playlist aliases: {len(playlists or {})}")
        return

    if command == "logout":
        for key in ("access_token", "refresh_token", "token_expires_at"):
            spotify[key] = None if key != "token_expires_at" else 0
        config.save()
        print("Spotify user tokens removed.")
        return

    if command == "login":
        run_spotify_login(args, config, spotify)
        return

    if command == "playlist":
        name = " ".join(args.name)
        result = tools.run_for_cli(
            "spotify_play_playlist",
            playlist_name=name,
            shuffle=not args.no_shuffle,
            random_track=not args.no_random,
        )
        print(result.get("output"))
        return

    if command == "shuffle":
        print(tools.run_for_cli("spotify_shuffle", enabled=args.state == "on").get("output"))
        return

    if command == "volume":
        print(tools.run_for_cli("spotify_volume", level=args.level).get("output"))
        return

    if command == "current":
        print(tools.run_for_cli("spotify_current_track").get("output"))
        return

    raise ToolExecutionError(f"Unknown Spotify command: {command}")


def run_spotify_login(args: argparse.Namespace, config: JarvisConfig, spotify: dict[str, Any]) -> None:
    client_id = args.client_id or spotify.get("client_id")
    client_secret = args.client_secret or spotify.get("client_secret")
    redirect_uri = args.redirect_uri or spotify.get("redirect_uri") or "http://127.0.0.1:18765/callback"
    if not client_id or not client_secret:
        raise ToolExecutionError(
            "Spotify login needs --client-id and --client-secret, or saved spotify.client_id/client_secret."
        )

    parsed = urlparse(str(redirect_uri))
    if parsed.hostname not in {"127.0.0.1", "localhost"}:
        raise ToolExecutionError("Spotify redirect_uri must point to localhost.")
    port = parsed.port or 80
    callback_path = parsed.path or "/callback"
    state = secrets.token_urlsafe(24)
    received: dict[str, str] = {}

    class CallbackHandler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:  # noqa: N802
            request = urlparse(self.path)
            values = parse_qs(request.query)
            if request.path != callback_path:
                self.send_response(404)
                self.end_headers()
                return
            received["state"] = values.get("state", [""])[0]
            received["code"] = values.get("code", [""])[0]
            received["error"] = values.get("error", [""])[0]
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"<h1>Ollendius Spotify login complete.</h1><p>You can close this tab.</p>")

        def log_message(self, format: str, *args: Any) -> None:
            return

    url = spotify_authorize_url(str(client_id), str(redirect_uri), state)
    print("Opening Spotify authorization in your browser...")
    if sys.platform == "darwin":
        subprocess.run(["open", url], check=False)
    else:
        import webbrowser

        webbrowser.open(url)

    server = HTTPServer(("127.0.0.1", port), CallbackHandler)
    server.timeout = 1.0
    deadline = time.time() + int(args.timeout)
    try:
        while time.time() < deadline and not received:
            server.handle_request()
    finally:
        server.server_close()

    if not received:
        raise ToolExecutionError("Timed out waiting for Spotify login callback.")
    if received.get("error"):
        raise ToolExecutionError(f"Spotify login failed: {received['error']}")
    if received.get("state") != state:
        raise ToolExecutionError("Spotify login state did not match.")
    code = received.get("code")
    if not code:
        raise ToolExecutionError("Spotify did not return an authorization code.")

    token = spotify_exchange_code(str(client_id), str(client_secret), code, str(redirect_uri))
    spotify["client_id"] = str(client_id)
    spotify["client_secret"] = str(client_secret)
    spotify["redirect_uri"] = str(redirect_uri)
    spotify["access_token"] = token.get("access_token")
    spotify["refresh_token"] = token.get("refresh_token")
    spotify["token_expires_at"] = int(time.time() + int(token.get("expires_in", 3600)))
    config.save()
    print("Spotify login saved. Playlist title matching can now use your library.")


def _print_process_result(
    completed: Any,
    success_message: str,
    *,
    allow_failure: bool = False,
) -> None:
    if completed.returncode == 0:
        print(success_message)
        if completed.stdout.strip():
            print(completed.stdout.strip())
        return
    if allow_failure:
        detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
        print(f"No running service to stop cleanly: {detail}")
        return
    detail = completed.stderr.strip() or completed.stdout.strip() or f"exit code {completed.returncode}"
    raise ToolExecutionError(detail)


def run_pull(client: OllamaClient, model: str) -> None:
    for event in client.pull_model(model):
        status = event.get("status")
        digest = event.get("digest")
        total = event.get("total")
        completed = event.get("completed")
        if completed and total:
            percent = (completed / total) * 100
            print(f"{status}: {percent:.1f}% {digest or ''}".strip())
        elif status:
            print(status)


def run_config(args: argparse.Namespace, config: JarvisConfig) -> None:
    if args.config_command in {None, "show"}:
        print(json.dumps(config.data, indent=2, sort_keys=True))
        print(f"\nConfig path: {config.path}")
        return
    if args.config_command == "set":
        config.set(args.key, parse_config_value(args.value))
        config.save()
        print(f"Set {args.key} in {config.path}")


def run_doctor(config: JarvisConfig, client: OllamaClient) -> None:
    print(f"Config: {config.path}")
    print(f"Workspace: {config.workspace}")
    print(f"Ollama: {client.api_base}")
    print(f"Ollama service start mode: {config.data.get('ollama_start_mode', 'serve')}")
    print(f"Ollama service start timeout: {config.data.get('ollama_start_timeout', 20)}s")
    try:
        from .service import ollama_app_helper_status

        print(f"Ollama.app helper: {ollama_app_helper_status()}")
    except Exception:
        pass
    try:
        models = client.list_models()
        print(f"Ollama models: {len(models)} found")
        if models:
            print(f"Default route: {choose_model('code a thing', config, models)}")
    except OllamaError as exc:
        print(f"Ollama check failed: {exc}")

    try:
        import mlx_whisper  # noqa: F401

        print("Whisper STT: installed")
    except ImportError:
        print("Whisper STT: missing. Install with: pip install -e '.[voice]'")

    try:
        from .voice import ensure_ffmpeg_on_path

        ffmpeg = shutil.which("ffmpeg") or ensure_ffmpeg_on_path()
    except VoiceError:
        ffmpeg = shutil.which("ffmpeg")
    print(f"ffmpeg: {ffmpeg or 'missing'}")

    try:
        import numpy  # noqa: F401
        import sounddevice  # noqa: F401

        print("Voice I/O deps: installed")
    except ImportError:
        print("Voice I/O deps: missing. Install with: pip install -e '.[voice]'")

    try:
        import vosk  # noqa: F401

        print("Vosk STT fallback: installed")
    except ImportError:
        print("Vosk STT fallback: missing. Needed only when --stt vosk is used.")

    model_path = config.voice.get("vosk_model_path")
    if model_path and Path(str(model_path)).expanduser().exists():
        print(f"Vosk model: {model_path}")
    else:
        print("Vosk model: not configured. Needed only when --stt vosk is used.")

    print(f"Default STT backend: {config.voice.get('stt_backend', 'whisper')}")
    print(f"Whisper model: {config.voice.get('whisper_model', 'mlx-community/whisper-large-v3-turbo-q4')}")
    print(f"Voice command model: {config.voice.get('voice_model') or 'default routing'}")
    print(f"Silence RMS threshold: {config.voice.get('silence_rms_threshold', 0.003)}")
    print(f"Configured input device: {config.voice.get('input_device') or 'system default'}")
    try:
        import sounddevice as sd

        default_input = sd.default.device[0] if isinstance(sd.default.device, (list, tuple)) else sd.default.device
        devices = sd.query_devices()
        device_name = devices[default_input]["name"] if default_input is not None and default_input >= 0 else "none"
        print(f"Default input device: {default_input} ({device_name})")
    except Exception as exc:
        print(f"Default input device: unavailable ({exc})")

    try:
        from .voice import (
            auto_tts_candidates,
            available_tts_backends,
            infer_tts_language,
            installed_piper_voice_presets,
        )

        print(f"TTS backend: {config.voice.get('tts_backend', 'auto')}")
        print(f"Reply language: {config.voice.get('reply_language', 'auto')} (active: {infer_tts_language(config.voice) or 'none'})")
        print(f"TTS auto order: {', '.join(auto_tts_candidates(config.voice))}")
        print(f"TTS ready backends: {', '.join(available_tts_backends(config.voice))}")
        kokoro_voice = config.voice.get("tts_kokoro_voice", "am_adam")
        kokoro_lang = config.voice.get("tts_kokoro_lang", "a")
        print(f"Kokoro voice: {kokoro_voice} (lang={kokoro_lang})")
        espeak = shutil.which("espeak-ng") or shutil.which("espeak")
        print(f"espeak-ng: {espeak or 'missing (brew install espeak-ng for Kokoro)'}")
        print(f"TTS animation: {config.voice.get('tts_animation', True)}")
        configured_style = str(config.voice.get("tts_animation_style") or "auto")
        print(f"TTS animation style: {configured_style} (active: {animation_style(configured_style)})")
        print(f"TTS animation theme: {config.voice.get('tts_animation_theme', 'aurora')}")
        print(f"TTS animation preset: {config.voice.get('tts_animation_preset', 'sota')}")
        print(f"TTS animation FPS: {config.voice.get('tts_animation_fps', 20)}")
        installed = installed_piper_voice_presets()
        labels = ", ".join(preset.key for preset in installed) if installed else "none"
        print(f"Installed Piper presets: {labels}")
    except VoiceError as exc:
        print(f"TTS check failed: {exc}")
