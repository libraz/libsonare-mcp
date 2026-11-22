# Tools and how to choose

The tool name's prefix says what it works on:

| Prefix | Works on | Tools |
| --- | --- | --- |
| `music_` | the server itself | `music_capabilities`, `music_catalog` |
| `audio_` | audio files and the audio hardware | 20 tools: measure, look, change, generate, transcribe, play, record |
| `midi_` | notes in MIDI files and projects | `midi_read`, `midi_write`, `midi_edit`, `midi_compose`, `midi_visualize` |
| `project_` | project files (`.sonare.json`) | `project_create`, `project_read`, `project_edit`, `project_render` |
| `theory_` | music theory | `theory_lookup`, `theory_analyze`, `theory_check` |

Every parameter is listed in the [tool reference](tools/index.md). This page is about which tool to reach for.

## Read-only and writing tools

Read-only tools measure and describe; they never change an existing file. A few of them may add a new derived file to the output directory: a JSON file holding a result too large for the response, the matrices `audio_features` exports, and the PNG `audio_visualize` and `midi_visualize` keep with `save: true`.

Writing tools take the write arguments described in [Files and the output directory](files-and-output.md): an output path or an auto-name, `overwrite`, and `dry_run`, which returns the plan and the paths without writing anything. `audio_play` and `audio_device` are the tools that act outside the filesystem: they use the machine's speakers, microphones and MIDI ports. Every `audio_device` call is bounded by a required `duration_sec` and returns when it has passed; there are no sessions to start or stop. While the installed libsonare has no device sessions, `audio_device` refuses every operation and says so, and `dry_run` still shows the planned file.

## Start here

| Situation | First call |
| --- | --- |
| Anything about an audio file | `audio_info`, then `audio_analyze` |
| Anything about a MIDI file | `midi_read` |
| Anything about a project file | `project_read` |
| A file does not open, a format is refused, or you need the output directory | `music_capabilities` |
| You need a processor, preset, style or scale name | `music_catalog` |

## Audio: measure

| Task | Tool |
| --- | --- |
| Format, duration, channels, tags, peak, RMS, LUFS, clipping | [`audio_info`](tools/audio_info.md) |
| Tempo, beats, meter, key, chords, sections, melody, tuning | [`audio_analyze`](tools/audio_analyze.md) |
| Loudness to delivery standards, loudness over time, streaming previews | [`audio_loudness`](tools/audio_loudness.md) |
| Pitch of a single voice, intonation in cents, tuning | [`audio_pitch`](tools/audio_pitch.md) |
| MIR features (MFCC, chroma, spectral) as statistics, series or exported files | [`audio_features`](tools/audio_features.md) |
| Two to eight files side by side, or a mix against a reference | [`audio_compare`](tools/audio_compare.md) |
| Clipping, clicks, hum, noise, band limit, phase, silence | [`audio_diagnose`](tools/audio_diagnose.md) |
| RT60, clarity and room size from an impulse response or a recording | [`audio_acoustics`](tools/audio_acoustics.md) |
| A waveform, spectrogram, chroma, pitch or structure image | [`audio_visualize`](tools/audio_visualize.md) |

## Audio: change and make

| Task | Tool |
| --- | --- |
| Convert format; trim, cut, fade, gain, normalize, resample, pitch shift, time stretch | [`audio_edit`](tools/audio_edit.md) |
| Cut one file into several at times, silences, sections, bars or beats | [`audio_split`](tools/audio_split.md) |
| Tone, sweep, noise, click track, silence, room impulse response | [`audio_generate`](tools/audio_generate.md) |
| EQ, compression, reverb, delay and the other catalog processors | [`audio_process`](tools/audio_process.md) |
| Master to a LUFS target, a platform, a preset or a reference track | [`audio_master`](tools/audio_master.md) |
| Remove noise, clicks, crackle, hum, clipping, reverb | [`audio_repair`](tools/audio_repair.md) |
| Harmonic/percussive split or NMF components | [`audio_separate`](tools/audio_separate.md) |
| Pitch correction, tune a vocal to a MIDI melody, change a voice | [`audio_vocal`](tools/audio_vocal.md) |
| Turn pitched audio into a MIDI file | [`audio_transcribe`](tools/audio_transcribe.md) |
| Let the person listen | [`audio_play`](tools/audio_play.md) |
| List devices, record from an input, capture MIDI, or process live for a set time | [`audio_device`](tools/audio_device.md) |

`audio_edit` with `ops: []` is a pure format conversion. Effects go to `audio_process`, loudness targets with a true-peak ceiling to `audio_master`, and defect removal to `audio_repair`; `audio_edit` does none of the three.

## Notes and theory

| Task | Tool |
| --- | --- |
| Tracks, instruments, tempo map, time signatures, a paged note table of a `.mid` file or a project | [`midi_read`](tools/midi_read.md) |
| Write inline notes, or a project's tracks, as a `.mid` file | [`midi_write`](tools/midi_write.md) |
| Transpose, quantize, humanize, retime, filter, merge, split, arpeggiate, groove | [`midi_edit`](tools/midi_edit.md) |
| Generate a progression, bass, drums, melody, motif, voicing or a full backing, optionally in the key and tempo of a song | [`midi_compose`](tools/midi_compose.md) |
| A piano-roll image | [`midi_visualize`](tools/midi_visualize.md) |
| Key, modulations, chords, Roman numerals, cadences, phrases, motifs | [`theory_analyze`](tools/theory_analyze.md) |
| One fact or any other libcantus operation: spell a chord, name an interval, a scale, related keys, a note's frequency | [`theory_lookup`](tools/theory_lookup.md) |
| Part writing, species counterpoint, playability, voice-leading cost | [`theory_check`](tools/theory_check.md) |

`theory_lookup` takes a libcantus operation by name; `music_catalog` with kind `theoryOps` lists the names, their arguments and a one-line description. Chord timelines, cadences and generation are better served by `theory_analyze` and `midi_compose`.

## Projects: arrange, mix and render

A project file carries one song between tools ([Project files](project-files.md)). Notes are written only by the `midi_` tools; the `project_` tools arrange and render them.

| Task | Tool |
| --- | --- |
| Start a project from audio and MIDI files, layered or in sequence, optionally with the tempo, key and chords of an audio input | [`project_create`](tools/project_create.md) |
| List tracks, clips, sources, tempo map and annotations with their positions in quarter notes and seconds | [`project_read`](tools/project_read.md) |
| Add and remove tracks and clips, move, trim and split clips, set gain, pan, instruments, the mixer scene, tempo and automation | [`project_edit`](tools/project_edit.md) |
| Render a project, or a `.mid` file, to audio | [`project_render`](tools/project_render.md) |

## Chains that come up often

- **Check and finish a master**: `audio_diagnose` → `audio_repair` (pass its `suggested_stages` unchanged) → `audio_master` → `audio_loudness`.
- **Match a reference**: `audio_compare` with `mode: "reference"` to see the difference, then `audio_master` with `reference`.
- **Audio to harmony**: `audio_transcribe` → `theory_analyze` on the written `.mid`.
- **Arrange a part for a song**: `audio_analyze` → `midi_compose` with `context` set to the song → `project_create` with the song and the `.mid` → `project_render` → `audio_master`.
- **A quick accompaniment**: `midi_compose` with `part: "backing"` → `project_render` → `audio_play`.
- **Look before changing**: `audio_visualize` or `midi_visualize`, then the writing tool with `dry_run: true`, then without.
