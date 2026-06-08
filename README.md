# Ollendius

Ollendius is a dependency-free terminal animation system for local AI assistants. It brings SOTA (state-of-the-art), zero-dependency, Jarvis-style voice orbs and HUDs directly to your command line.

The core design philosophy is simple: terminal output should look cinematic while it generates, but leave your logs and scrollback perfectly clean when it finishes.

## Features

### The Three-Layer Animation System

The terminal renderer is broken down into three composable layers:

- **Style (Renderer shape)**
  - `auto`: Chooses the best renderer for your current terminal capabilities.
  - `cinematic`: Full-screen alternate-screen HUD. Clears every frame to prevent scrollback spam.
  - `rich`: A simpler full-screen voice orb.
  - `compact`: A clean, one-line waveform fallback.
  - `inline`: Standard inline clearing mode.

- **Theme (Color/design palette)**
  - `aurora`: Cyan/pink high-contrast default.
  - `ember`: Warm red/orange.
  - `ocean`: Blue/teal low-noise.
  - `mono`: Recording-friendly monochrome.
  - `violet`: Purple/magenta neon.

- **Preset (Saved bundles)**
  - Built-ins include: `sota`, `cinematic`, `minimal`, `ember`, and `stealth`.
  - You can easily save your own custom combination of style, theme, and frame rate.

### Clean Streaming (stdout / stderr split)

Ollendius streams model tokens by default for normal chat and ask replies.

To keep your logs clean and copy-pasting easy, **the animated stream rail renders entirely on stderr (and clears itself), while the actual model text answer streams exclusively on stdout.**

## Usage

### Managing Animations

List all available styles, themes, and presets:

```bash
ollendius animations --list
```

Run a specific style or preset:

```bash
ollendius animations --style auto
ollendius animations --preset ember
```

Test a specific combination for 5 seconds:

```bash
ollendius animations --theme violet --style cinematic --seconds 5
```

Save your own preset and set it as the default:

```bash
ollendius animations --save-preset my-style --style compact --theme mono --fps 14
ollendius animations --preset my-style --set-default
```

### Chat & Streaming Commands

Ask a question with default streaming:

```bash
ollendius ask "Say hello"
```

Disable streaming if needed:

```bash
ollendius ask --no-stream "Say hello"
```

## Status

- **Dependencies:** Zero external dependencies for the animation layer.
- **Tests:** 56/56 passing.
- **Backend:** Ollama reachable.
