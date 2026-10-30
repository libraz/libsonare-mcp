# libsonare-mcp

[![License](https://img.shields.io/badge/license-MIT-blue)](https://github.com/libraz/libsonare-mcp/blob/main/LICENSE)
[![Python](https://img.shields.io/badge/python-3.11%2B-blue?logo=python&logoColor=white)](https://www.python.org/)
[![Platform](https://img.shields.io/badge/platform-Linux%20%7C%20macOS-lightgrey)](https://github.com/libraz/libsonare-mcp)

**libsonare-mcp gives an AI agent the everyday music and audio jobs: tempo and key, loudness and mastering, format conversion and edits, MIDI, theory and generation.** It is an [MCP](https://modelcontextprotocol.io/) server over [libsonare](https://github.com/libraz/libsonare) (audio) and [libcantus](https://github.com/libraz/libcantus) (music theory), with 32 tools cut by task. The agent cannot hear, so every result comes back as numbers, text or an image, and the person listens to the files it writes. Everything runs locally on files; there are no model weights and nothing is uploaded.

📖 **[Documentation](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/introduction.md)** &nbsp;·&nbsp; **[Getting started](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/getting-started.md)** &nbsp;·&nbsp; **[Tool reference](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md)**

> Pre-1.0 and not yet on PyPI: install from source. Tool names, arguments and the score JSON format may still change.

## What it does

- **Analysis** — BPM with alternatives, beats, meter, key candidates, chords with bar and beat, sections, melody, pitch and intonation. [Tools and how to choose](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools.md)
- **Loudness and diagnosis** — LUFS, true peak, LRA, streaming-platform previews, and detection of clipping, clicks, hum, noise and band limits. [Tools and how to choose](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools.md)
- **Conversion and editing** — WAV, FLAC, Ogg, Opus, MP3, AIFF and M4A; trim, cut, fade, normalize, pitch shift, time stretch, split. [Audio formats](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/audio-formats.md)
- **Effects, mastering and repair** — 95 catalog processors, mastering to a LUFS target, platform or reference, denoise, declick and dehum. [Tools and how to choose](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools.md)
- **Seeing and hearing** — spectrograms, chroma, piano rolls and other PNGs for the agent; playback on the local speakers for the person. [Tool reference](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md)
- **MIDI and score JSON** — read, write, transpose, quantize, humanize, render with General MIDI, synth presets or a SoundFont, transcribe from audio. [Score JSON](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/score-json.md)
- **Theory and generation** — key and Roman-numeral analysis, cadences, part-writing and playability checks, and seeded generation of progressions, bass, drums and melodies. [Tools and how to choose](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools.md)
- **Safe file handling** — outputs are new, atomically written files; nothing is overwritten without `overwrite: true`, and `dry_run` shows the plan first. [Files and the output directory](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/files-and-output.md)

## Installation

macOS or Linux, Python 3.11 or later, [rye](https://rye.astral.sh/), and CMake with a C++ compiler for libcantus. Clone the two repositories side by side:

```sh
git clone https://github.com/libraz/libcantus.git
git clone https://github.com/libraz/libsonare-mcp.git
(cd libcantus && make build-shared)
cd libsonare-mcp && rye sync
.venv/bin/python -m libsonare_mcp init     # register with Claude Code, Claude Desktop and Codex
```

`init` writes the absolute path of `.venv/bin/python` with `-m libsonare_mcp` into every client configuration it finds; `--client claude-code|claude-desktop|codex` picks one, and `uninstall` removes the entry. Optional: `ffmpeg` on `PATH` reads M4A, AAC and other formats and writes M4A.

Once libsonare-mcp and libcantus are on PyPI, `uvx libsonare-mcp` is planned to replace the source install.

## Getting started

Restart the client and ask in plain words:

| Ask | Tool |
| --- | --- |
| "What tempo and key is `~/Music/song.wav`?" | `audio_analyze` |
| "Is it ready for Spotify?" | `audio_loudness` |
| "Master it to −14 LUFS with a −1 dBTP ceiling." | `audio_master` |
| "Convert it to MP3 and fade out the last 3 seconds." | `audio_edit` |
| "Show me a spectrogram of the chorus." | `audio_visualize` |
| "Make an 8-bar backing in A minor and play it." | `midi_compose`, `midi_render`, `audio_play` |

Written files land in `./sonare-out/` under the client's working directory, or in `$SONARE_MCP_OUTPUT_DIR`. → [Getting started](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/getting-started.md)

## Build from source

```sh
make format         # ruff format and safe lint fixes
make lint           # ruff check and pyright
make test           # pytest
make docs           # regenerate the tool reference from the tool definitions
make format-check lint test docs-check   # the full gate
```

The environment variables that change limits and the output directory are listed in [Configuration](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/configuration.md).

## Documentation

The documentation is Markdown under [`docs/`](https://github.com/libraz/libsonare-mcp/tree/main/docs), in English and Japanese.

- **Learn** — [Introduction](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/introduction.md) · [Getting started](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/getting-started.md) · [Tools and how to choose](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools.md)
- **Guides** — [Time units](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/time-units.md) · [Files and the output directory](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/files-and-output.md) · [Audio formats](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/audio-formats.md) · [Score JSON](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/score-json.md) · [Limits and response size](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/limits-and-budget.md)
- **Reference** — [Tool reference](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/tools/index.md) · [Configuration](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/configuration.md) · [Questions and limitations](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/faq.md)

## Non-goals

The server measures, edits and generates; it does not judge mood or genre, separate vocals or instruments with learned models, synthesize speech or singing, process audio in real time, edit DAW projects interactively, read or write notation (MusicXML, ABC, LilyPond), handle MP3 ID3 tags or cover art, or fetch audio from URLs. See the [Introduction](https://github.com/libraz/libsonare-mcp/blob/main/docs/en/introduction.md#what-the-server-does-not-do) for the reasons.

## License

[MIT](LICENSE)
