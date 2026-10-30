# Getting started

The server is installed from source. Its theory engine, libcantus, is taken from a sibling checkout until its Python package is published, so the two repositories sit side by side and libcantus's shared library is built first.

## Requirements

- macOS or Linux.
- Python 3.11 or later (see `requires-python` in `pyproject.toml`).
- [rye](https://rye.astral.sh/) to create the virtual environment.
- CMake and a C++ compiler, to build the libcantus shared library.
- Optional: `ffmpeg` on `PATH`, to read formats beyond WAV, MP3, FLAC, Ogg, Opus and AIFF and to write M4A ([Audio formats](audio-formats.md)).

libsonare comes from PyPI as a wheel and needs no build.

## Install

```sh
git clone https://github.com/libraz/libcantus.git
git clone https://github.com/libraz/libsonare-mcp.git

cd libcantus
make build-shared        # builds build-shared/libcantus.{dylib,so}
cd ../libsonare-mcp
rye sync                 # creates .venv with libsonare, libcantus and the server
```

Check the install:

```sh
.venv/bin/python -m libsonare_mcp --version
```

The engines load on first use. Once the server is registered, `music_capabilities` reports the libsonare and libcantus versions, or the reason libcantus could not be loaded.

The server runs from this virtual environment. The launch command a client needs is the absolute path of `.venv/bin/python` with `-m libsonare_mcp`; `init` below writes exactly that.

## Register the server with a client

```sh
.venv/bin/python -m libsonare_mcp init
```

`init` registers the server under the name `libsonare-mcp` in every client it finds on the machine, and prints one line per client. Pass `--client` to choose; it can be repeated, and naming a client creates its configuration file if it does not exist yet.

| Client | `--client` | File written |
| --- | --- | --- |
| Claude Code | `claude-code` | `~/.claude.json` |
| Claude Desktop | `claude-desktop` | `~/Library/Application Support/Claude/claude_desktop_config.json` (macOS), `~/.config/Claude/claude_desktop_config.json` (Linux) |
| Codex | `codex` | `~/.codex/config.toml` |

Every other key in those files is kept. Before a file is changed, its previous content is saved once as `<file>.libsonare-mcp.bak`. Restart the client afterwards so it starts the server.

To remove the entry again:

```sh
.venv/bin/python -m libsonare_mcp uninstall            # every client found
.venv/bin/python -m libsonare_mcp uninstall --client codex
```

`uninstall` deletes only the `libsonare-mcp` entry.

### Writing the entry by hand

For Claude Code (`~/.claude.json`), with the path of your checkout:

```json
{
  "mcpServers": {
    "libsonare-mcp": {
      "type": "stdio",
      "command": "/path/to/libsonare-mcp/.venv/bin/python",
      "args": ["-m", "libsonare_mcp"]
    }
  }
}
```

Claude Desktop uses the same entry without `"type"`. For Codex (`~/.codex/config.toml`):

```toml
[mcp_servers.libsonare-mcp]
command = "/path/to/libsonare-mcp/.venv/bin/python"
args = ["-m", "libsonare_mcp"]
```

## A first session

Ask the client in plain words; the tool descriptions tell the model which tool fits.

| Ask | Tool the model calls |
| --- | --- |
| "What tempo and key is `~/Music/song.wav`?" | `audio_analyze` |
| "How loud is it, and what will Spotify do to it?" | `audio_loudness` |
| "Show me a spectrogram of the first 30 seconds." | `audio_visualize` |
| "Master it to −14 LUFS with a −1 dBTP ceiling." | `audio_master` |
| "Play the result from 0:30 to 1:00." | `audio_play` |
| "Make an 8-bar backing in A minor and render it." | `midi_compose`, then `midi_render` |

Written files go to `./sonare-out/` under the directory the client started the server in, unless `SONARE_MCP_OUTPUT_DIR` says otherwise ([Files and the output directory](files-and-output.md)). When something does not open or a format is refused, `music_capabilities` reports the versions, the readable and writable formats, whether ffmpeg was found, the output directory and the limits in effect.

A call and its result, as the model sees them:

```json
{"path": "click.wav", "ops": [{"op": "trim", "start": 0, "end": "0:04"}, {"op": "fade_out", "seconds": 1}], "format": "mp3"}
```

```json
{
  "summary": "Applied trim, fade_out; wrote /home/me/sonare-out/click.edit.trim-fade.mp3 (4.000 s, 1 ch, 48000 Hz).",
  "input": {"format": "wav", "duration": 16.0, "sample_rate": 48000, "channels": 1},
  "applied": [
    {"op": "trim", "start": 0.0, "end": 4.0},
    {"op": "fade_out", "seconds": 1.0, "curve": "equal_power"}
  ],
  "files": [{"path": "/home/me/sonare-out/click.edit.trim-fade.mp3", "kind": "audio", "format": "mp3", "duration": 4.0, "sample_rate": 48000, "channels": 1}],
  "warnings": []
}
```

## Next

- [Tools and how to choose](tools.md) — which tool does what, and the usual chains.
- [Tool reference](tools/index.md) — every parameter of every tool.
- [Configuration](configuration.md) — the environment variables.

Once libsonare-mcp and libcantus are on PyPI, `uvx libsonare-mcp` is planned to replace the source install.
