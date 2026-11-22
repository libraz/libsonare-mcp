# Configuration

The server has no configuration file. Its behavior is set by environment variables, read when the value is needed. Set them in the client's server entry (`env` in the JSON configurations, `env` in the Codex TOML table) or in the environment the client is started from.

| Variable | Default | Effect |
| --- | --- | --- |
| `SONARE_MCP_OUTPUT_DIR` | `./sonare-out/`, else `~/Music/libsonare-mcp/` | Where auto-named outputs are written ([Files and the output directory](files-and-output.md)). |
| `SONARE_MCP_MAX_SECONDS` | `3600` | Longest audio input accepted, in seconds. |
| `SONARE_MCP_MAX_HEAVY_SECONDS` | `900` | Longest input the heavy operations accept, in seconds ([Limits](limits-and-budget.md#input-limits)). |
| `SONARE_MCP_MAX_OUTPUT_SAMPLES` | `691200000` | Largest audio buffer a tool produces, in samples (frames x channels) ([Output size](limits-and-budget.md#output-size)). |
| `SONARE_MCP_MAX_RESPONSE_CHARS` | `20000` | Size of a reply's JSON before lists are cut ([Response budget](limits-and-budget.md#the-response-budget)). |
| `SONARE_MCP_CACHE_MB` | `1024` | Memory for decoded audio, in MiB. |
| `SONARE_MCP_MAX_CONCURRENCY` | `2` | Library calls running at once. |
| `SONARE_MCP_FFMPEG_TIMEOUT` | `120` | Seconds an ffmpeg conversion may take. |

`music_capabilities` reports the value in effect for each of them.

Two variables belong to the libraries rather than the server. `CANTUS_LIB` points libcantus at a specific shared library file instead of the one in its wheel. `PATH` decides whether `ffmpeg` is found, and on Linux which audio player `audio_play` uses.

An entry with variables, for Claude Code:

```json
{
  "mcpServers": {
    "libsonare-mcp": {
      "type": "stdio",
      "command": "/path/to/libsonare-mcp/.venv/bin/python",
      "args": ["-m", "libsonare_mcp"],
      "env": {"SONARE_MCP_OUTPUT_DIR": "/Users/me/Music/agent-out"}
    }
  }
}
```

## Audio playback

`audio_play` uses `afplay` on macOS. Elsewhere it uses `ffplay` when it is on `PATH`, and `aplay` otherwise. Without any of them the call fails with the path to open by hand; for a `range`, that is a WAV of the window written to the output directory.
