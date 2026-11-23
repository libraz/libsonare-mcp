# Time units

Audio is addressed in seconds and musical material in quarter notes. The unit is the suffix of the argument name, so a call cannot mix the two up by accident.

| | Audio tools | MIDI, project and theory tools |
| --- | --- | --- |
| Unit | seconds, suffix `_sec` | quarter notes (PPQ), suffix `_ppq` |
| Window argument | `range: {start_sec, end_sec}` | `range: {start_ppq, end_ppq}` |
| Other names | `start_sec`, `end_sec`, `duration_sec`, `before_sec`, `after_sec` | `start_ppq`, `length_ppq`, `new_start_ppq`, `split_ppq`, `quantize_ppq` |
| Origin | 0 = the first sample of the file | 0 = the start of the song or score |

Other quantities follow the same rule: `_hz`, `_db`, `_lufs`, `_dbtp`, `_bpm`, `_ms`, `_semitones`, `_cents`. A bare `gain` is a linear factor, never decibels.

## Seconds

An audio time is a non-negative number of seconds, such as `90.5`. Clock strings such as `"1:30"` are not accepted. Negative, non-finite and non-numeric values are refused.

A `range` is the half-open window `[start_sec, end_sec)`: `end_sec` must be after `start_sec`.

- A window that starts at or past the end of the file is refused, and the message gives the file's real length.
- A window that starts inside the file and ends past it is clipped to the length, and the reply carries a warning.

What `range` does depends on the tool:

- **Read-only tools** analyze only the window, and the times in the result stay on the file's own timeline. A chord found at 42 s in `range: {"start_sec": 30, "end_sec": 60}` is reported at 42, not 12.
- **Writing tools** that take `range` (`audio_process`, `audio_master`, `audio_repair`, `audio_vocal`, `audio_separate`, `audio_transcribe`) cut the window out first and write only the window.
- **`audio_edit`** has no `range`. Its ops carry their own `_sec` arguments, and each op's times refer to the audio as it is when that op runs, after the ops before it.
- **`audio_play`** plays only the window.

## Bars and beats in audio results

The time-stamped results of `audio_analyze` (beats, onsets, chords, sections) carry `bar` and `beat` next to the seconds. `beat` is the position within the bar on the detected beat grid, counted from 1. Bars are numbered by extending the bar phase back from the first detected downbeat to the start of the audio: every whole bar that fits is a numbered bar, the earliest being bar 1, and what remains before it, shorter than a bar, is bar 0, the incomplete opening bar. There is no bar 0 when whole bars fill the lead-in. In bar 0, `beat` is the position the beat would have in a whole bar, so a one-beat pickup in 4/4 is beat 4. With a `range`, bars are counted from the start of the window. They are present even when the meter estimate is weak, and a meter confidence below 0.5 adds a warning, because a 4/4 song read as 3/4 shifts every bar number after the first. Only when no beat grid is found at all are both left out, because nothing was measured.

`audio_split` with `by: "bars"` or `by: "beats"` cuts on the same grid, and its `from_bar` uses the same numbering: `from_bar: 0` names bar 0 when the audio has one and is refused when it does not.

## Quarter notes

Musical time is measured in quarter notes from the start, whatever the time signature: in 6/8 a bar is 3 quarter notes long, in 4/4 it is 4. Fractions are exact positions, so `0.5` is an eighth note after the start.

The tempo map turns quarter notes into seconds. `project_read` and `midi_read` return `_sec` next to every `_ppq` position, so a section's place in the audio can be read without computing it. Audio clips on a project keep their position in seconds when the tempo map changes, and MIDI clips keep their position in quarter notes; the reply lists any clip that moved.

Rhythmic grids are written as fractions of a whole note:

| Grid | Quarter notes |
| --- | --- |
| `"1/4"` | 1 |
| `"1/8"` | 0.5 |
| `"1/16"` | 0.25 |
| `"1/8t"` (triplet) | 1/3 |
| `"1/4."` (dotted) | 1.5 |

`N` may be 1, 2, 4, 8, 16, 32 or 64. `midi_edit` `quantize`, `arpeggiate` and `groove` use these grid strings; `audio_transcribe` takes the grid as the number `quantize_ppq`.

## Argument and field names

Tool arguments and response keys are `snake_case` (`start_ppq`, `tempo_bpm`). Closed sets of values, such as op names, are `lowerCamel` (`addMidiClip`, `listDevices`). See [Project files](project-files.md) for how positions and ids are used in a project.
