# Time units

Audio is addressed in seconds and symbolic music in quarter-note beats. The two never share an argument name, so a call cannot mix them up by accident.

| | Audio tools | Symbolic tools and score JSON |
| --- | --- | --- |
| Unit | seconds | quarter-note beats |
| Window argument | `range: {start, end}` | `range_beats: {start_beat, end_beat}` |
| Other names | `start`, `end`, `times`, `seconds`, `duration` | `start_beat`, `end_beat`; in score JSON `startBeat`, `durationBeat`, `endBeat` |
| Origin | 0 = the first sample of the file | 0 = the start of the score |

## Seconds

An audio time is a non-negative number of seconds, or a clock string:

| Form | Example | Seconds |
| --- | --- | --- |
| number | `90.5` | 90.5 |
| `m:ss` | `"1:30"` | 90 |
| `m:ss.fff` | `"1:30.250"` | 90.25 |
| `h:mm:ss` | `"1:02:03"` | 3723 |

The seconds field must be below 60, and so must the minutes field when hours are given. Negative, non-finite and malformed values are refused.

A `range` is the half-open window `[start, end)`: `end` must be after `start` and must not pass the end of the file. A window that does not fit is refused with the file's real length in the message; it is never clamped, because a clamped window is a silently wrong answer.

What `range` does depends on the tool:

- **Read-only tools** analyse only the window, and the times in the result stay on the file's own timeline. A chord found at 0:42 in `range: {"start": 30, "end": 60}` is reported at 42, not 12.
- **Writing tools** that take `range` (`audio_process`, `audio_master`, `audio_repair`, `audio_vocal`, `audio_separate`, `audio_transcribe`) cut the window out first and write only the window.
- **`audio_edit`** has no `range`. Its `trim` and `cut` ops take `start` and `end`, and each op's times refer to the audio as it is when that op runs, after the ops before it.
- **`audio_play`** plays only the window.

## Bars and beats in audio results

The time-stamped results of `audio_analyze` (beats, onsets, chords, sections) carry `bar` and `beat` next to the seconds. Both count from 1, and `beat` is the position within the bar on the detected beat grid. With a `range`, bar 1 is the bar at the start of the window. They are present even when the meter estimate is weak, and a meter confidence below 0.5 adds a warning, because a 4/4 song read as 3/4 shifts every bar number after the first. Only when no beat grid is found at all are both `null`.

`audio_split` with `by: "bars"` or `by: "beats"` cuts on the same grid.

## Beats

Symbolic time is measured in quarter notes from the start of the score, whatever the time signature: in 6/8 a bar is 3 beats long, in 4/4 it is 4. Fractions are exact positions, so `0.5` is an eighth note after the start.

Seconds are derived from the score's tempo map. `midi_read` reports lengths in beats and in seconds, `midi_render` renders through the tempo map, and `audio_transcribe` places notes using the detected tempo or `tempo_bpm`.

Rhythmic grids are written as fractions of a whole note:

| Grid | Beats |
| --- | --- |
| `"1/4"` | 1 |
| `"1/8"` | 0.5 |
| `"1/16"` | 0.25 |
| `"1/8t"` (triplet) | 1/3 |
| `"1/4."` (dotted) | 1.5 |

`N` may be 1, 2, 4, 8, 16, 32 or 64. The same grid strings are used by `audio_transcribe` `quantize`, `midi_edit` `quantize`, `arpeggiate` and `groove`.

## Argument and field names

Tool arguments are `snake_case` (`range_beats`, `start_beat`). Score JSON, and the chord lists that share its shape, use `camelCase` (`startBeat`, `durationBeat`, `timeSignatures`) because the notes are libcantus note events unchanged. See [Score JSON](score-json.md).
