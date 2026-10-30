# Tools and how to choose

The tool name's prefix says what it works on:

| Prefix | Works on | Tools |
| --- | --- | --- |
| `music_` | the server itself | `music_capabilities`, `music_catalog` |
| `audio_` | audio files | 20 tools: measure, look, change, generate, transcribe, play |
| `midi_` | MIDI files and score JSON | `midi_read`, `midi_write`, `midi_edit`, `midi_render`, `midi_compose`, `midi_visualize` |
| `theory_` | music theory | `theory_lookup`, `theory_analyze`, `theory_check`, `theory_call` |

Every parameter is listed in the [tool reference](tools/index.md). This page is about which tool to reach for.

## Read-only and writing tools

Read-only tools measure and describe; they never change an existing file. A few of them may add a new derived file to the output directory: a JSON file holding a result too large for the response, the matrices `audio_features` exports, and the PNG `audio_visualize` and `midi_visualize` keep with `save: true`.

Writing tools take the write arguments described in [Files and the output directory](files-and-output.md): an output path or an auto-name, `overwrite`, and `dry_run`, which returns the plan and the paths without writing anything. `audio_play` is the one tool that acts outside the filesystem.

## Start here

| Situation | First call |
| --- | --- |
| Anything about an audio file | `audio_info`, then `audio_analyze` |
| Anything about a MIDI file | `midi_read` |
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
| Layer files, or join them end to end with a crossfade | [`audio_mix`](tools/audio_mix.md) |
| Harmonic/percussive split or NMF components | [`audio_separate`](tools/audio_separate.md) |
| Auto-tune, tune a vocal to a MIDI melody, change a voice | [`audio_vocal`](tools/audio_vocal.md) |
| Turn pitched audio into MIDI and score JSON | [`audio_transcribe`](tools/audio_transcribe.md) |
| Let the person listen | [`audio_play`](tools/audio_play.md) |

`audio_edit` with `ops: []` is a pure format conversion. Effects go to `audio_process`, loudness targets with a true-peak ceiling to `audio_master`, and defect removal to `audio_repair`; `audio_edit` does none of the three.

## Symbolic music

| Task | Tool |
| --- | --- |
| Tracks, instruments, tempo map, time signatures, a paged note table | [`midi_read`](tools/midi_read.md) |
| Turn score JSON into a `.mid` file, or normalize it | [`midi_write`](tools/midi_write.md) |
| Transpose, quantize, humanize, retime, filter, merge, split, arpeggiate, groove | [`midi_edit`](tools/midi_edit.md) |
| Render to audio with the General MIDI synth, synth presets or a SoundFont | [`midi_render`](tools/midi_render.md) |
| Generate a progression, bass, drums, melody, motif, voicing or a full backing | [`midi_compose`](tools/midi_compose.md) |
| A piano-roll image | [`midi_visualize`](tools/midi_visualize.md) |
| Key, modulations, chords, Roman numerals, cadences, phrases, motifs | [`theory_analyze`](tools/theory_analyze.md) |
| One fact: spell a chord, name an interval, a scale, related keys, a note's frequency | [`theory_lookup`](tools/theory_lookup.md) |
| Part writing, species counterpoint, playability, voice-leading cost | [`theory_check`](tools/theory_check.md) |
| A libcantus operation no other tool exposes | [`theory_call`](tools/theory_call.md) |

`theory_call` takes a libcantus operation by name with positional arguments; find the name with `music_catalog` kind `theory_ops`. Operations that need callbacks or retained handles are refused, and chord timelines, cadences and generation are better served by `theory_analyze` and `midi_compose`.

## Chains that come up often

- **Check and finish a master**: `audio_diagnose` → `audio_repair` (pass its `suggested_stages` unchanged) → `audio_master` → `audio_loudness`.
- **Match a reference**: `audio_compare` with `mode: "reference"` to see the difference, then `audio_master` with `reference`.
- **Audio to harmony**: `audio_transcribe` → `theory_analyze` on the written `.mid`.
- **A quick accompaniment**: `midi_compose` with `part: "backing"` → `midi_render` → `audio_mix` with a recorded part → `audio_play`.
- **Look before changing**: `audio_visualize` or `midi_visualize`, then the writing tool with `dry_run: true`, then without.
