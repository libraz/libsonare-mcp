# Introduction

libsonare-mcp is an [MCP](https://modelcontextprotocol.io/) server that gives an AI agent the everyday music and audio jobs: find the key and tempo of a song, master it to −14 LUFS, convert it to MP3, cut 0:30 to 1:00, add a bass line under a chord progression, show a spectrogram. It runs over stdio, is written in Python, and puts two engines behind one set of tools:

- [libsonare](https://github.com/libraz/libsonare) for audio: analysis, loudness metering, DSP, mastering, repair, project mixing and rendering, synthesis and Standard MIDI File I/O.
- [libcantus](https://github.com/libraz/libcantus) for symbolic music: chords, keys, scales, harmonic analysis, rule checks and generation over MIDI notes.

The 34 tools are cut by task rather than by library function. `audio_edit` converts and edits, `audio_master` masters, `midi_compose` writes a part, `project_render` turns an arrangement into audio; none of them is a thin wrapper over one call.

The server is alpha software on the 0.x line: tool names, arguments and the project file format may change between 0.x releases.

To install the server and make a first call, see [Getting started](getting-started.md); common questions and the known limits are in [Questions and limitations](faq.md).

## The model

**Files in, new files out.** Tools take file paths and write new files. A path is the identifier that moves from one tool to the next, so a chain such as `audio_diagnose` → `audio_repair` → `audio_master` → `audio_loudness` passes paths along. Decoded audio and analysis results are cached by file identity, so a second tool on the same file does not decode it again. An existing file is never replaced unless the call says `overwrite: true`; the rules are in [Files and the output directory](files-and-output.md).

**The agent cannot hear.** Every result is numbers and text, and the visual tools return a PNG the model can look at. The human listens: `audio_play` plays a file or a window of it on the machine running the server, and every written file is reported with its path.

**Estimates come with their uncertainty.** Tempo, key, chords and meter are estimates. Each carries a confidence, the runner-up readings, and a warning where the estimator is known to be weak (a half-time tempo, a relative minor, a 3/4 reading of a 4/4 song).

**Two time units.** Audio is addressed in seconds (`_sec`), musical material in quarter notes (`_ppq`), and the argument names say which. See [Time units](time-units.md).

## How a call is handled

1. The client calls a tool with JSON arguments.
2. The server validates them against the tool's schema. Unknown keys, wrong types and out-of-range values are refused, never coerced or clamped, and an unknown name comes back with the closest valid names.
3. The library work runs on worker threads, at most two at a time by default. Long calls report progress and can be canceled.
4. The result is one JSON text block, plus one PNG for the tools that draw. The JSON is kept inside a size budget; long lists are cut with a cursor to continue from ([Limits and response size](limits-and-budget.md)).
5. Every failure, including an unexpected one, comes back as a tool error whose message names what was wrong and how to fix the call. No failure surfaces as a protocol error.

A result's JSON has the same top-level shape for every tool:

```json
{
  "summary": "One to three sentences a person can read.",
  "...": "tool-specific data",
  "files": [{"path": "/abs/out.wav", "kind": "audio", "format": "wav", "duration": 182.4}],
  "warnings": ["limits of an estimate, rounding, or a substitution the tool made"],
  "truncated": [{"field": "chords", "returned": 200, "total": 412, "next_offset": 200}]
}
```

`files` and `truncated` appear only when there is something to report. Tables are always arrays of objects. A number field has three states: a number; `null`, a level at its infinite end (−∞ dB: digital silence, an empty band, a mono fold that cancels out); and an absent key, a value that was not measured (input too short for the window, a measure that does not apply). Summaries word the same two cases as "silent" and "not measured".

## What the server does not do

- **No learned stem separation.** `audio_separate` splits into harmonic and percussive parts (HPSS) or NMF components; it cannot isolate a vocal, drums or bass from a mix. No model weights ship with either library.
- **No speech or singing synthesis.**
- **No open-ended real-time sessions.** `audio_device` is shaped to record, capture MIDI and process live input for a stated number of seconds and return, with no start and stop and no streaming engine that outlives a call; until libsonare has a device backend it refuses every operation with an explanation.
- **No live DAW session.** A [project file](project-files.md) holds the tracks, clips and automation, but nothing is held in memory between calls; each call reads files and writes files.
- **No notation.** MusicXML, ABC and LilyPond are neither read nor written, and scores are not engraved. Symbolic music is exchanged as Standard MIDI Files and [project files](project-files.md), and drawn as a piano roll.
- **No MP3 ID3 tags, cover art or ReplayGain.** Text tags of WAV, FLAC, Ogg, Opus and AIFF are read and carried over on conversion.
- **No fingerprinting or cover-song matching.**
- **No audio sent to the model.** Claude clients do not pass MCP audio content to the model, so audio stays in files.
- **No downloads.** Inputs are local files; URLs and streaming services are not fetched.
- **No MCP prompts, resources, tasks or elicitation.** Tool descriptions and the server instructions carry the guidance.
- **No subjective judgments.** Mood, genre and quality verdicts are not produced; the tools return measurements.
