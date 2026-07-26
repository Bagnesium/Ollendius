# Ollendius

Ollendius is a terminal animation system for local AI assistants. It gives you cinematic voice orbs and HUDs in your terminal without any dependencies. The output looks cool while it generates, but your logs stay clean when it finishes.

## Features

### Three-Layer Animation System

The renderer splits into three parts:

- **Style** - How it looks
  - `auto`: Picks the best renderer for your terminal
  - `cinematic`: Full-screen HUD that clears every frame
  - `rich`: Simple full-screen voice orb
  - `compact`: Clean one-line waveform
  - `inline`: Standard inline clearing

- **Theme** - Colors
  - `aurora`: Cyan/pink (default)
  - `ember`: Red/orange
  - `ocean`: Blue/teal
  - `mono`: Monochrome for recording
  - `violet`: Purple/magenta

- **Preset** - Saved combinations
  - Built-ins: `sota`, `cinematic`, `minimal`, `ember`, `stealth`
  - Save your own combos of style, theme, and frame rate

### Clean Streaming

Ollendius streams model tokens by default. The animation renders on stderr and clears itself, while the actual text streams on stdout. This keeps your logs clean and easy to copy-paste.

## Usage

### Animations

List available styles and themes:

```bash
ollendius animations --list
```

Run a specific style:

```bash
ollendius animations --style auto
ollendius animations --preset ember
```

Test a combo for 5 seconds:

```bash
ollendius animations --theme violet --style cinematic --seconds 5
```

Save your own preset:

```bash
ollendius animations --save-preset my-style --style compact --theme mono --fps 14
ollendius animations --preset my-style --set-default
```

### Chat

Ask a question:

```bash
ollendius ask "Say hello"
```

Disable streaming:

```bash
ollendius ask --no-stream "Say hello"
```

### Voice

Ollendius uses Piper TTS for multilingual voice synthesis. It supports English, Russian, Spanish, Chinese, Portuguese, French, German, Hindi, and more.

Install a voice:

```bash
ollendius tts install en
ollendius tts install russian
ollendius tts install spanish
```

Speak responses:

```bash
ollendius ask --speak "What's the weather?"
```

## Status

- **Dependencies:** Zero for animations
- **Tests:** 56/56 passing
- **Backend:** Ollama
