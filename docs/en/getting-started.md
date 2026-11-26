# Getting started

The server is a Python package. It is not on PyPI yet, so it installs from a checkout of its repository. It depends on libsonare 2.x for audio and on libcantus for music theory, and pip installs both from PyPI.

## Requirements

- macOS 26 or later on Apple silicon or Linux on x86-64 or arm64 with glibc 2.27 or later.
- Python 3.11 or later (see `requires-python` in `pyproject.toml`).
- Optional: `ffmpeg` on `PATH`, to read formats beyond WAV, MP3, FLAC, Ogg, Opus and AIFF and to write M4A ([Audio formats](audio-formats.md)).

Both libraries ship as wheels with their native code, so nothing is compiled.

## Install

```sh
git clone https://github.com/libraz/libsonare-mcp && cd libsonare-mcp
python -m venv .venv
.venv/bin/pip install .
```

Check the install:

```sh
.venv/bin/python -m libsonare_mcp --version
```

The engines load on first use. Once the server is registered, `music_capabilities` reports the libsonare and libcantus versions, or the reason libcantus could not be loaded.

## Run the server

The server speaks MCP over stdio, so a client starts it; there is nothing to leave running. The launch command is the absolute path of `.venv/bin/python` with `-m libsonare_mcp`, and the registration below writes exactly that. `uvx --from git+https://github.com/libraz/libsonare-mcp libsonare-mcp` starts the same server without a checkout, for a client entry that runs `uvx` with those arguments.

To work on the server itself, run `uv sync` in the checkout; it installs libsonare and libcantus from PyPI.

## Register the server with a client

```sh
.venv/bin/python -m libsonare_mcp init
```

`init` checks that libsonare and libcantus both load, then registers the server under the name `libsonare-mcp` in every client it finds on the machine, and prints one line per client. Pass `--client` to choose; it can be repeated, and naming a client creates its configuration file if it does not exist yet.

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
| "Make an 8-bar backing in A minor and render it." | `midi_compose`, then `project_render` |

Written files go to `./sonare-out/` under the directory the client started the server in, unless `SONARE_MCP_OUTPUT_DIR` says otherwise ([Files and the output directory](files-and-output.md)). The same environment holds the input limits, such as `SONARE_MCP_MAX_SECONDS` ([Configuration](configuration.md)). When something does not open or a format is refused, `music_capabilities` reports the versions, the readable and writable formats, whether ffmpeg was found, the output directory and the limits in effect.

A call and its result, as the model sees them:

```json
{"path": "click.wav", "ops": [{"op": "trim", "start_sec": 0, "end_sec": 4}, {"op": "fadeOut", "duration_sec": 1}], "format": "mp3"}
```

```json
{
  "summary": "Applied trim, fadeOut; wrote /path/to/sonare-out/click.edit.trim-fade.mp3 (4.000 s, 1 ch, 48000 Hz).",
  "applied": [
    {"op": "trim", "start_sec": 0.0, "end_sec": 4.0},
    {"op": "fadeOut", "duration_sec": 1.0, "curve": "equalPower"}
  ],
  "files": [{"path": "/path/to/sonare-out/click.edit.trim-fade.mp3", "kind": "audio", "format": "mp3", "duration": 4.0, "sample_rate": 48000, "channels": 1}],
  "warnings": []
}
```

## Next

- [Tools and how to choose](tools.md) — which tool does what, and the usual chains.
- [Tool reference](tools/index.md) — every parameter of every tool.
- [Configuration](configuration.md) — the environment variables.
