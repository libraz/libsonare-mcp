# Score JSON

Score JSON is the exchange format of every symbolic tool. `midi_read` and `midi_edit` accept it alongside Standard MIDI Files, `midi_write` turns it into a `.mid`, `audio_transcribe` and `midi_compose` write it beside their `.mid`, and `midi_render`, `midi_visualize`, `theory_analyze` and `theory_check` read it. Times are quarter-note beats ([Time units](time-units.md)), and the notes are libcantus note events unchanged, which is why the keys are `camelCase`.

```json
{
  "format": "libsonare-mcp/score@1",
  "tempo": [{"startBeat": 0, "bpm": 120}],
  "timeSignatures": [{"startBeat": 0, "numerator": 4, "denominator": 4}],
  "key": "C major",
  "tracks": [
    {"name": "bass", "channel": 2, "program": 33, "isDrum": false,
     "notes": [{"pitch": 36, "startBeat": 0, "durationBeat": 1, "velocity": 96}]}
  ],
  "chords": [{"symbol": "C", "startBeat": 0, "endBeat": 4}]
}
```

## Fields

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `format` | `"libsonare-mcp/score@1"` | that value | Version tag; a future change to the format gets a new tag. |
| `tempo` | array of `{startBeat, bpm}` | `[{"startBeat": 0, "bpm": 120}]` | Tempo map. Each tempo holds until the next point. |
| `timeSignatures` | array of `{startBeat, numerator, denominator}` | 4/4 from beat 0 | Meter changes. `numerator` 1–64, `denominator` a power of two from 1 to 64. |
| `key` | string | none | Optional key label such as `"C major"` or `"F# minor"`. |
| `tracks` | array of tracks | `[]` | The parts. |
| `chords` | array of `{symbol, startBeat, endBeat}` | none | Optional chord labels over beat spans, such as `"Am7"` or `"G7/B"`. |

`tempo` and `timeSignatures` must start at beat 0 and be strictly ascending. `bpm` is above 0 and at most 1000.

### Tracks

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `name` | string | required | Track name, kept as the SMF track name. |
| `channel` | integer 1–16 | see below | MIDI channel; 10 is drums. |
| `program` | integer 0–127 | `0` | General MIDI program, counted from 0 (0 is acoustic grand piano, 33 fingered bass). |
| `isDrum` | boolean | see below | Drum part. |
| `notes` | array of notes | `[]` | The notes. |

`isDrum: true` and `channel: 10` mean the same thing. Give either and the other is derived; give both and they must agree. A non-drum track without a channel gets the lowest channel no other track uses, skipping 10.

### Notes

| Field | Type | Default | Meaning |
| --- | --- | --- | --- |
| `pitch` | integer 0–127 | required | MIDI note number; 60 is middle C. |
| `startBeat` | number ≥ 0 | required | Onset in beats from the start. |
| `durationBeat` | number > 0 | required | Length in beats. |
| `velocity` | integer 1–127 | `96` | Loudness. |

Every object is strict: an unknown key, a fraction in an integer field (`60.5`, `33.0`) or a boolean in a number field is refused with the path of the offending value.

## Where a score can come from

Tools that take a `source` (or `score`) accept any of:

- a `.mid` or `.midi` path;
- a `.json` path holding score JSON;
- a score JSON object inline in the call;
- an inline array of notes, which becomes one track named `notes`.

```json
{"source": [{"pitch": 60, "startBeat": 0, "durationBeat": 1}, {"pitch": 64, "startBeat": 1, "durationBeat": 1}]}
```

## Standard MIDI File conversion

Writing a `.mid` produces one track per score track, with its name, program change, notes, the tempo map and the time signatures. Times are rounded to 480 ticks per quarter note, so beat positions on that grid survive a round trip exactly and others move by less than 1/960 beat.

Reading a `.mid` keeps notes, program changes, track names, tempo changes and time signatures. Other events (controllers, pitch bend, aftertouch, system exclusive, lyrics) are not carried into the score. Specifically:

- A file track that uses several channels becomes one score track per channel, named `<name> ch<N>`.
- A note without a note-off ends where the track's MIDI data ends.
- Tempo is rounded to 0.001 BPM, which hides the rounding of the file's integer microseconds per quarter note (90 BPM is stored as 89.99995).
- A file with no tempo or meter at beat 0 gets 120 BPM and 4/4 there.

To convert a `.mid` to score JSON, call `midi_edit` with `ops: []` and an `output` ending in `.json`.
