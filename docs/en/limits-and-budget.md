# Limits and response size

## Input limits

| Limit | Default | Set with |
| --- | --- | --- |
| Input file size | 500 MiB | fixed |
| Decoded length | 3600 s | `SONARE_MCP_MAX_SECONDS` |
| Length for heavy operations | 900 s | `SONARE_MCP_MAX_HEAVY_SECONDS` |
| Sample rate | 8000 to 384000 Hz | fixed |

The heavy limit applies to:

- `audio_pitch` with `method: "pyin"`;
- `audio_acoustics` with `mode: "estimate"`;
- `audio_analyze`, `audio_separate` and `audio_vocal`;
- `audio_transcribe`, which counts the audio from the start of the file to the end of the `range`;
- `audio_split` with `by` set to `sections`, `bars` or `beats`;
- `audio_visualize` with `kind` set to `cqt`, `pitch` or `selfSimilarity`;
- `audio_compare` with `mode` set to `align` or `similarity`;
- `audio_generate` with `kind: "roomIr"` and `like`.

A file over a limit is refused with its actual length and the limit. For the length limits, pass a `range` that fits, or raise the environment variable.

## Output size

Every audio buffer a tool produces is checked against one budget before it is allocated: `SONARE_MCP_MAX_OUTPUT_SAMPLES`, in samples (frames x channels). The default, 691,200,000, is `SONARE_MCP_MAX_SECONDS` of stereo at 96 kHz, so an hour of high-resolution audio fits and an hour at 384 kHz does not. It covers the written file at its final sample rate, and the steps whose size the call decides: `audio_edit` pad, repeat, resample, time stretches, rearrange and mono-to-stereo, `audio_generate` signals, `audio_device` recordings, `audio_process` playback renders and `project_render`. A refusal names the step, the size it would make and the budget. Ask for less, or raise the variable.

## The response budget

A tool's reply is one JSON text block of at most `SONARE_MCP_MAX_RESPONSE_CHARS` characters (default 20000). Numeric JSON runs at roughly 2.5 to 3 characters per token, so the default is about 7000 to 8000 tokens, inside the size at which Claude Code starts warning about a tool result.

A result that would be larger is cut down in two steps.

**Long lists are cut first.** Each tool declares which of its lists may be shortened and in what order. Each list is cut to the longest leading part that fits, and one entry per cut list is added to `truncated`:

```json
"truncated": [{"field": "chords", "returned": 200, "total": 412, "next_offset": 200}]
```

Call again with `offset` set to `next_offset` to read on. When the items carry times, the entry also has `next_start`, the time of the first item left out.

**If the rest is still too large**, the full result is written to `<stem>.<tool>.json` in the output directory, and the reply carries only the summary, that file, and a warning that says so.

Tools with paging take `offset` (0 or more) and `limit` (1 to 1000). `detail: "concise"`, the default, returns the summary and the most useful fields; `detail: "full"` returns everything, and changes only how much is returned, not what is computed.

## Time series

Values over time (loudness, f0, spectral features) come back as summary statistics by default. `resolution` asks for the points as `[{time_sec, value}]`, where `value` is named for its unit in some tools (`loudness_lufs`, `f0_hz`, `frequency_hz`):

| `resolution` | Points per second |
| --- | --- |
| `none` | statistics only |
| `coarse` | 0.5 |
| `medium` | 1 |
| `fine` | 4 |

Matrices (spectrograms, MFCC frames, chroma) are never returned as JSON. Look at them with `audio_visualize`, or write them to `.npy` or `.csv` with `audio_features` `aggregate: "export"`.

## Images

A tool returns at most one PNG, with its longest side at most 1400 pixels and at most 400 KB. The default size is 1200 × 480. The JSON next to the image carries the axis ranges, the dB range and the seconds per pixel, so an exact value can be fetched from a numeric tool rather than read off the picture.

## Concurrency, progress and cancellation

Library calls run on worker threads, `SONARE_MCP_MAX_CONCURRENCY` at a time (default 2); further calls wait for a free slot. When the client sends a progress token, long calls report progress.

A canceled call returns at once. Operations that support cancellation stop early; the others run to the end on their thread and the result is discarded, keeping their slot until then. `music_capabilities` reports how many canceled threads are still running.

`audio_device` calls are bounded by `duration_sec`, at most 600 seconds.

## Caches

Decoded audio is kept in memory, up to `SONARE_MCP_CACHE_MB` (default 1024 MiB), and up to 512 analysis results are kept beside it. Both are keyed by the file's path, modification time and size, so a changed file is decoded again. Nothing persists after the server exits.
