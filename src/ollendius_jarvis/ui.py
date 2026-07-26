from __future__ import annotations

import contextlib
import math
import os
import shutil
import sys
import textwrap
import threading
import time
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any


def animations_enabled() -> bool:
    if os.environ.get("OLLENDIUS_NO_ANIMATION"):
        return False
    if os.environ.get("CI"):
        return False
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    return bool(sys.stderr.isatty())


@dataclass(frozen=True)
class AnimationTheme:
    name: str
    primary: tuple[int, ...]
    secondary: tuple[int, ...]
    dim: int
    description: str


@dataclass(frozen=True)
class AnimationPreset:
    name: str
    style: str
    theme: str
    fps: int
    description: str


@dataclass(frozen=True)
class AnimationDesign:
    style: str
    theme: AnimationTheme
    fps: int
    preset: str


ANIMATION_THEMES: dict[str, AnimationTheme] = {
    "aurora": AnimationTheme(
        "aurora",
        (45, 51, 87, 123, 159, 195, 159, 123, 87),
        (201, 207, 213, 219, 225, 219, 213, 207),
        245,
        "cyan/pink high-contrast terminal glow",
    ),
    "ember": AnimationTheme(
        "ember",
        (166, 172, 178, 214, 220, 214, 178, 172),
        (88, 124, 160, 196, 202, 196, 160, 124),
        240,
        "orange/red warm command-center glow",
    ),
    "ocean": AnimationTheme(
        "ocean",
        (24, 31, 38, 44, 81, 117, 81, 44),
        (17, 18, 19, 20, 21, 57, 93, 57),
        244,
        "blue/teal low-noise deep terminal palette",
    ),
    "mono": AnimationTheme(
        "mono",
        (250, 251, 252, 253, 254, 253, 252, 251),
        (240, 242, 244, 246, 248, 246, 244, 242),
        242,
        "monochrome for readable recordings",
    ),
    "violet": AnimationTheme(
        "violet",
        (93, 99, 135, 171, 207, 213, 207, 171),
        (54, 91, 128, 165, 201, 207, 201, 165),
        244,
        "purple/magenta neon terminal palette",
    ),
}


ANIMATION_PRESETS: dict[str, AnimationPreset] = {
    "sota": AnimationPreset("sota", "auto", "aurora", 24, "adaptive cinematic HUD with compact fallback"),
    "cinematic": AnimationPreset("cinematic", "cinematic", "aurora", 24, "full-screen animated HUD"),
    "minimal": AnimationPreset("minimal", "compact", "mono", 14, "single-line readable waveform"),
    "ember": AnimationPreset("ember", "auto", "ember", 22, "warm high-energy HUD"),
    "stealth": AnimationPreset("stealth", "compact", "ocean", 16, "quiet low-noise terminal mode"),
}


def animation_style(default: str | None = None) -> str:
    style = _normalize_animation_style(os.environ.get("OLLENDIUS_ANIMATION_STYLE") or default or "auto")
    if style == "auto":
        return _auto_animation_style()
    return style


def resolve_animation_design(
    *,
    style: str | None = None,
    theme: str | None = None,
    preset: str | None = None,
    fps: int | None = None,
    custom_presets: dict[str, Any] | None = None,
) -> AnimationDesign:
    preset_name = str(preset or os.environ.get("OLLENDIUS_ANIMATION_PRESET") or "sota").strip().lower()
    preset_data = _preset_data(preset_name, custom_presets)
    selected_style = _normalize_animation_style(
        os.environ.get("OLLENDIUS_ANIMATION_STYLE")
        or style
        or str(preset_data.get("style") or "auto")
    )
    if selected_style == "auto":
        selected_style = _auto_animation_style()
    selected_theme = animation_theme(
        os.environ.get("OLLENDIUS_ANIMATION_THEME")
        or theme
        or str(preset_data.get("theme") or "aurora")
    )
    selected_fps = _clamp_fps(fps if fps is not None else preset_data.get("fps"))
    return AnimationDesign(
        style=selected_style,
        theme=selected_theme,
        fps=selected_fps,
        preset=preset_name,
    )


def animation_theme(name: str | None) -> AnimationTheme:
    key = str(name or "aurora").strip().lower()
    return ANIMATION_THEMES.get(key, ANIMATION_THEMES["aurora"])


def animation_design_summary(custom_presets: dict[str, Any] | None = None) -> str:
    lines = ["Themes:"]
    for theme in ANIMATION_THEMES.values():
        lines.append(f"  {theme.name:<8} {theme.description}")
    lines.append("Presets:")
    for preset in ANIMATION_PRESETS.values():
        lines.append(
            f"  {preset.name:<10} style={preset.style:<10} theme={preset.theme:<7} fps={preset.fps:<2} {preset.description}"
        )
    if custom_presets:
        lines.append("Custom presets:")
        for name, data in sorted(custom_presets.items()):
            if isinstance(data, dict):
                style = data.get("style", "auto")
                theme = data.get("theme", "aurora")
                fps = data.get("fps", "")
                lines.append(f"  {name:<10} style={style:<10} theme={theme:<7} fps={fps}")
    return "\n".join(lines)


def _normalize_animation_style(raw: str | None) -> str:
    style = str(raw or "auto").strip().lower()
    if style in {"0", "false", "no", "none", "off"}:
        return "off"
    if style in {"auto", "cinematic", "rich", "compact", "inline"}:
        return style
    return "auto"


def _auto_animation_style() -> str:
    terminal = shutil.get_terminal_size((88, 24))
    if terminal.columns >= 82 and terminal.lines >= 24:
        return "cinematic"
    return "compact"


def _preset_data(name: str, custom_presets: dict[str, Any] | None) -> dict[str, Any]:
    if custom_presets and isinstance(custom_presets.get(name), dict):
        return dict(custom_presets[name])
    preset = ANIMATION_PRESETS.get(name, ANIMATION_PRESETS["sota"])
    return {"style": preset.style, "theme": preset.theme, "fps": preset.fps}


def _clamp_fps(value: Any) -> int:
    try:
        fps = int(value)
    except (TypeError, ValueError):
        fps = 20
    return max(8, min(30, fps))


class Spinner:
    def __init__(self, message: str, *, enabled: bool | None = None) -> None:
        self.message = message
        self.enabled = animations_enabled() if enabled is None else enabled
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        if not self.enabled:
            return
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def stop(self) -> None:
        if not self.enabled:
            return
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=0.5)
        sys.stderr.write("\r\033[K")
        sys.stderr.flush()

    def _run(self) -> None:
        frames = _status_frames(self.message)
        index = 0
        started = time.time()
        while not self._stop.is_set():
            elapsed = time.time() - started
            frame = frames[index % len(frames)]
            color = _cycle((45, 51, 87, 123, 159, 123, 87), elapsed, speed=5.0)
            meter = _mini_equalizer(elapsed, index)
            phase = _phase_label(self.message)
            sys.stderr.write(
                f"\r\033[38;5;{color}m{frame}\033[0m "
                f"\033[1m{phase}\033[0m "
                f"\033[2m{self.message}\033[0m "
                f"\033[38;5;{color}m{meter}\033[0m"
            )
            sys.stderr.flush()
            index += 1
            time.sleep(0.08)


@contextlib.contextmanager
def status(message: str, *, enabled: bool | None = None) -> Iterator[None]:
    spinner = Spinner(message, enabled=enabled)
    spinner.start()
    try:
        yield
    finally:
        spinner.stop()


def animate_speech_process(
    process: Any,
    text: str,
    *,
    label: str = "Ollendius",
    style: str | None = None,
    theme: str | None = None,
    preset: str | None = None,
    fps: int | None = None,
    custom_presets: dict[str, Any] | None = None,
    enabled: bool | None = None,
) -> None:
    if not (animations_enabled() if enabled is None else enabled):
        process.wait()
        return
    design = resolve_animation_design(
        style=style,
        theme=theme,
        preset=preset,
        fps=fps,
        custom_presets=custom_presets,
    )
    if design.style == "off":
        process.wait()
        return

    started = time.time()
    preview = " ".join(text.strip().split())
    frame_delay = 1.0 / design.fps
    with _SpeechCanvas(design.style) as canvas:
        while process.poll() is None:
            elapsed = time.time() - started
            canvas.draw(_speech_frame(elapsed, label=label, preview=preview, design=design))
            time.sleep(frame_delay)
        process.wait()


def preview_animations(
    *,
    style: str | None = None,
    theme: str | None = None,
    preset: str | None = None,
    fps: int | None = None,
    custom_presets: dict[str, Any] | None = None,
    seconds: float = 3.5,
    text: str | None = None,
    include_status: bool = True,
    voice_settings: dict[str, Any] | None = None,
) -> None:
    if not animations_enabled():
        print("Animations need an interactive terminal. OLLENDIUS_NO_ANIMATION or CI disables them.")
        return
    if include_status:
        for message in ("listening for 5s", "transcribing with whisper", "thinking"):
            with status(message):
                time.sleep(1.1)

    preview_text = text or "Local AI with clean terminal output."
    settings = dict(voice_settings or {})
    if style:
        settings["tts_animation_style"] = style
    if theme:
        settings["tts_animation_theme"] = theme
    if preset:
        settings["tts_animation_preset"] = preset
    if fps is not None:
        settings["tts_animation_fps"] = int(fps)
    if custom_presets:
        settings["tts_animation_presets"] = custom_presets
    settings.setdefault("tts_animation", True)
    settings.setdefault("tts_block", True)

    backend = str(settings.get("tts_backend") or "piper").strip().lower()
    if backend in {"none", "off", "silent"}:
        animate_speech_preview(
            preview_text,
            label=str(settings.get("tts_animation_label") or "Ollendius"),
            seconds=seconds,
            style=style,
            theme=theme,
            preset=preset,
            fps=fps,
            custom_presets=custom_presets,
        )
        return

    from .voice import VoiceError, speak

    try:
        speak(
            preview_text,
            voice=str(settings.get("tts_voice")) if settings.get("tts_voice") else None,
            backend=backend,
            settings=settings,
            block=True,
        )
    except VoiceError as exc:
        print(f"TTS unavailable ({exc}). Showing visual-only preview.", file=sys.stderr)
        animate_speech_preview(
            preview_text,
            label=str(settings.get("tts_animation_label") or "Ollendius"),
            seconds=seconds,
            style=style,
            theme=theme,
            preset=preset,
            fps=fps,
            custom_presets=custom_presets,
        )


def animate_speech_preview(
    text: str,
    *,
    label: str = "Ollendius",
    seconds: float = 3.0,
    style: str | None = None,
    theme: str | None = None,
    preset: str | None = None,
    fps: int | None = None,
    custom_presets: dict[str, Any] | None = None,
) -> None:
    if not animations_enabled():
        print("Animations need an interactive terminal. OLLENDIUS_NO_ANIMATION or CI disables them.")
        return
    design = resolve_animation_design(
        style=style,
        theme=theme,
        preset=preset,
        fps=fps,
        custom_presets=custom_presets,
    )
    if design.style == "off":
        return
    preview = " ".join(text.strip().split())
    started = time.time()
    frame_delay = 1.0 / design.fps
    with _SpeechCanvas(design.style) as canvas:
        while time.time() - started < seconds:
            elapsed = time.time() - started
            canvas.draw(_speech_frame(elapsed, label=label, preview=preview, design=design))
            time.sleep(frame_delay)


class _SpeechCanvas:
    def __init__(self, style: str) -> None:
        self.style = style

    def __enter__(self) -> "_SpeechCanvas":
        if self.style in {"cinematic", "rich"}:
            sys.stderr.write("\033[?1049h\033[?25l\033[2J\033[H")
        elif self.style == "inline":
            sys.stderr.write("\033[s\033[?25l")
        else:
            sys.stderr.write("\033[?25l")
        sys.stderr.flush()
        return self

    def __exit__(self, *_exc: object) -> None:
        if self.style in {"cinematic", "rich"}:
            sys.stderr.write("\033[?25h\033[?1049l")
        elif self.style == "inline":
            sys.stderr.write("\033[u\033[J\033[?25h")
        else:
            sys.stderr.write("\r\033[K\033[?25h")
        sys.stderr.flush()

    def draw(self, content: str) -> None:
        if self.style in {"cinematic", "rich"}:
            sys.stderr.write("\033[H\033[2J")
        elif self.style == "inline":
            sys.stderr.write("\033[u\033[J")
        else:
            sys.stderr.write("\r\033[K")
        sys.stderr.write(content)
        sys.stderr.flush()


class TokenStreamRenderer:
    def __init__(
        self,
        *,
        model: str,
        design: AnimationDesign | None = None,
        enabled: bool | None = None,
    ) -> None:
        self.model = model
        self.design = design or resolve_animation_design()
        self.enabled = animations_enabled() if enabled is None else enabled
        self.started = 0.0
        self.characters = 0
        self.tokens = 0
        self._last_status = 0.0

    def start(self) -> None:
        self.started = time.time()
        sys.stdout.write(f"ollendius[{self.model}]> ")
        sys.stdout.flush()

    def write(self, token: str) -> None:
        if not token:
            return
        sys.stdout.write(token)
        sys.stdout.flush()
        self.characters += len(token)
        self.tokens += max(1, len(token.split()))
        if self.enabled:
            self._draw_status()

    def finish(self) -> None:
        if self.enabled:
            sys.stderr.write("\r\033[K")
            sys.stderr.flush()
        sys.stdout.write("\n")
        sys.stdout.flush()

    def _draw_status(self) -> None:
        now = time.time()
        if now - self._last_status < 0.05:
            return
        self._last_status = now
        elapsed = now - self.started
        color = _cycle(self.design.theme.primary, elapsed, speed=4.0)
        rail = _wide_waveform(elapsed, 18)
        sys.stderr.write(
            "\r\033[K"
            f"\033[38;5;{color}mSTREAM\033[0m "
            f"\033[2m{self.model} {elapsed:04.1f}s {self.characters} chars\033[0m "
            f"\033[38;5;{color}m{rail}\033[0m"
        )
        sys.stderr.flush()


def _status_frames(message: str) -> tuple[str, ...]:
    lowered = message.lower()
    if "listen" in lowered:
        return ("▁▃▅▇▅▃", "▂▄▆█▆▄", "▃▅▇█▇▅", "▂▄▆█▆▄")
    if "transcrib" in lowered:
        return ("[=     ]", "[==    ]", "[ ===  ]", "[  === ]", "[    ==]", "[     =]")
    if "think" in lowered:
        return ("◜", "◝", "◞", "◟")
    return ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")


def _phase_label(message: str) -> str:
    lowered = message.lower()
    if "listen" in lowered:
        return "LISTEN"
    if "transcrib" in lowered:
        return "DECODE"
    if "think" in lowered:
        return "THINK"
    return "OLLENDIUS"


def _mini_equalizer(elapsed: float, index: int, *, width: int = 16) -> str:
    levels = "▁▂▃▄▅▆▇█"
    bars = []
    for column in range(width):
        value = (
            math.sin(elapsed * 8.0 + column * 0.85)
            + 0.55 * math.sin(elapsed * 15.0 + column * 1.7)
            + 0.25 * math.cos(index * 0.45 + column)
        )
        normalized = (value + 1.8) / 3.6
        bars.append(levels[max(0, min(len(levels) - 1, int(normalized * len(levels))))])
    return "".join(bars)


def _speech_frame(
    elapsed: float,
    *,
    label: str,
    preview: str,
    style: str = "rich",
    design: AnimationDesign | None = None,
) -> str:
    design = design or resolve_animation_design(style=style)
    terminal = shutil.get_terminal_size((88, 24))
    width = min(max(terminal.columns, 64), 110)
    if design.style == "compact" or terminal.lines < 22:
        return _compact_speech_frame(
            elapsed,
            label=label,
            preview=preview,
            width=width,
            theme=design.theme,
        )
    if design.style == "cinematic":
        return _cinematic_speech_frame(
            elapsed,
            label=label,
            preview=preview,
            width=width,
            theme=design.theme,
        )
    color = _cycle(design.theme.primary, elapsed, speed=4.0)
    dim = "\033[2m"
    reset = "\033[0m"
    accent = f"\033[38;5;{color}m"
    title = f"{label.upper()} SPEAKING"
    waveform = _wide_waveform(elapsed, max(24, width - 16))
    scanner = _scanner(width - 16, elapsed)
    body = _speech_orb(elapsed)
    wrapped = textwrap.wrap(preview, width=max(28, width - 10))[:2]
    if not wrapped:
        wrapped = [""]

    horizontal = "─" * (width - 2)
    lines = [f"{accent}╭{horizontal}╮{reset}"]
    lines.append(f"{accent}│{reset} \033[1m{title:<{width - 4}}\033[0m {accent}│{reset}")
    lines.append(f"{accent}│{reset} {dim}{scanner:<{width - 4}}{reset} {accent}│{reset}")
    for line in body.splitlines():
        lines.append(f"{accent}│{reset} {line.center(width - 4)} {accent}│{reset}")
    lines.append(f"{accent}│{reset} {accent}{waveform:<{width - 4}}{reset} {accent}│{reset}")
    for line in wrapped:
        lines.append(f"{accent}│{reset} {line:<{width - 4}} {accent}│{reset}")
    lines.append(f"{accent}╰{horizontal}╯{reset}\n")
    return "\n".join(lines)


def _cinematic_speech_frame(
    elapsed: float,
    *,
    label: str,
    preview: str,
    width: int,
    theme: AnimationTheme,
) -> str:
    color = _cycle(theme.primary, elapsed, speed=4.0)
    secondary = _cycle(theme.secondary, elapsed, speed=2.8)
    accent = f"\033[38;5;{color}m"
    glow = f"\033[38;5;{secondary}m"
    dim = "\033[2m"
    reset = "\033[0m"
    title = f"{label.upper()} // VOICE CORE"
    clock = f"{elapsed:05.1f}s"
    inner_width = width - 4
    particles = _particle_field(elapsed, inner_width, 5)
    core = _holo_core(elapsed)
    waveform = _wide_waveform(elapsed, max(24, inner_width - 6))
    scanner = _scanner(inner_width - 2, elapsed)
    wrapped = textwrap.wrap(preview, width=max(28, inner_width - 4))[:2] or [""]
    divider = "═" * (width - 2)
    thin = "─" * (width - 2)

    lines = [f"{accent}╔{divider}╗{reset}"]
    header_gap = max(1, inner_width - len(title) - len(clock) - 2)
    lines.append(f"{accent}║{reset} \033[1m{title}{' ' * header_gap}{clock}\033[0m {accent}║{reset}")
    lines.append(f"{accent}╟{thin}╢{reset}")
    for row in particles:
        lines.append(f"{accent}║{reset} {dim}{row:<{inner_width}}{reset} {accent}║{reset}")
    lines.append(f"{accent}║{reset} {glow}{scanner:<{inner_width}}{reset} {accent}║{reset}")
    for row in core.splitlines():
        lines.append(f"{accent}║{reset} {glow}{row.center(inner_width)}{reset} {accent}║{reset}")
    lines.append(f"{accent}║{reset} {accent}{waveform.center(inner_width)}{reset} {accent}║{reset}")
    lines.append(f"{accent}╟{thin}╢{reset}")
    for row in wrapped:
        lines.append(f"{accent}║{reset} {row:<{inner_width}} {accent}║{reset}")
    lines.append(f"{accent}╚{divider}╝{reset}\n")
    return "\n".join(lines)


def _compact_speech_frame(
    elapsed: float,
    *,
    label: str,
    preview: str,
    width: int,
    theme: AnimationTheme,
) -> str:
    color = _cycle(theme.primary, elapsed, speed=4.0)
    accent = f"\033[38;5;{color}m"
    reset = "\033[0m"
    label_text = f"{label} speaking"
    available = max(20, width - len(label_text) - 10)
    waveform_width = min(34, max(12, available // 2))
    preview_width = max(10, available - waveform_width - 3)
    clean_preview = preview if len(preview) <= preview_width else f"{preview[: preview_width - 1]}…"
    return (
        f"{accent}▌{reset} \033[1m{label_text}\033[0m "
        f"{accent}{_wide_waveform(elapsed, waveform_width)}{reset} "
        f"\033[2m{clean_preview}\033[0m"
    )


def _speech_orb(elapsed: float) -> str:
    radius = 8.0 + 1.6 * math.sin(elapsed * 10)
    rotation = elapsed * 2.3
    shades = " ·░▒▓█"
    lines: list[str] = []
    for y in range(-7, 8):
        row = []
        for x in range(-20, 21):
            wobble_x = x + 1.7 * math.sin(rotation + y * 0.45)
            wobble_y = y * 2.1 + 1.2 * math.cos(rotation + x * 0.2)
            distance = math.sqrt((wobble_x * wobble_x) + (wobble_y * wobble_y))
            ripple = math.sin(distance * 0.95 - elapsed * 14)
            intensity = 1.0 - distance / radius + ripple * 0.22
            shade_index = max(0, min(len(shades) - 1, int(intensity * (len(shades) - 1))))
            row.append(shades[shade_index])
        lines.append("".join(row).rstrip())
    width = max((len(line) for line in lines), default=0)
    return "\n".join(line.center(width) for line in lines)


def _holo_core(elapsed: float) -> str:
    shades = " ·░▒▓█"
    rotation = elapsed * 2.8
    pulse = 1.0 + 0.11 * math.sin(elapsed * 9.0)
    lines: list[str] = []
    for y in range(-6, 7):
        row = []
        for x in range(-18, 19):
            angle = math.atan2(y * 2.0, x)
            ring = math.sqrt((x / 1.9) ** 2 + (y * 1.25) ** 2)
            spiral = math.sin(angle * 4.0 + rotation + ring * 0.85)
            scan = math.sin((x * 0.33) - elapsed * 8.0)
            distance = ring / (5.9 * pulse)
            intensity = 1.12 - distance + spiral * 0.18 + scan * 0.08
            if 3.7 < ring < 4.35:
                intensity += 0.32 * (1.0 + math.sin(elapsed * 12.0 + angle * 5.0))
            shade_index = max(0, min(len(shades) - 1, int(intensity * (len(shades) - 1))))
            row.append(shades[shade_index])
        lines.append("".join(row).rstrip())
    width = max((len(line) for line in lines), default=0)
    return "\n".join(line.center(width) for line in lines)


def _particle_field(elapsed: float, width: int, height: int) -> list[str]:
    chars = (" ", " ", " ", "·", "·", "∙", "•")
    rows: list[str] = []
    for y in range(height):
        row = []
        for x in range(width):
            seed = (x * 37 + y * 91 + 17) % 101
            wave = math.sin(seed * 0.37 + elapsed * (1.3 + (seed % 7) * 0.08))
            drift = math.sin((x * 0.11) - elapsed * 2.0 + y)
            if wave + drift * 0.35 > 1.05:
                row.append(chars[seed % len(chars)])
            else:
                row.append(" ")
        rows.append("".join(row).rstrip())
    return rows


def _wide_waveform(elapsed: float, width: int) -> str:
    levels = "▁▂▃▄▅▆▇█"
    chars = []
    for index in range(width):
        value = (
            math.sin(index * 0.38 + elapsed * 8.0)
            + 0.65 * math.sin(index * 0.93 - elapsed * 5.0)
            + 0.35 * math.cos(index * 0.17 + elapsed * 13.0)
        )
        normalized = (value + 2.0) / 4.0
        chars.append(levels[max(0, min(len(levels) - 1, int(normalized * len(levels))))])
    return "".join(chars)


def _scanner(width: int, elapsed: float) -> str:
    width = max(10, width)
    position = int((math.sin(elapsed * 2.4) + 1.0) * 0.5 * (width - 1))
    chars = [" "] * width
    for offset, char in ((-2, "░"), (-1, "▒"), (0, "█"), (1, "▒"), (2, "░")):
        idx = position + offset
        if 0 <= idx < width:
            chars[idx] = char
    return "".join(chars)


def _cycle(values: tuple[int, ...], elapsed: float, *, speed: float) -> int:
    return values[int(elapsed * speed) % len(values)]
