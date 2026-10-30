"""Score JSON (``libsonare-mcp/score@1``), its SMF and audio conversions, and note transforms.

Score JSON is the exchange format of every MIDI tool: tracks of libcantus NoteEvents in
quarter-note beats plus a tempo map, time signatures and optional key and chord labels.
SMF I/O goes through libsonare ``Project``: writing builds one MIDI clip per track and
exports; reading imports and decodes the clips' UMP words (MIDI 1.0 channel voice only).
Exported times are rounded to the 480-tick-per-quarter grid libsonare writes, so beat
values on that grid survive a round trip exactly and others move by under 1/960 beat.
Imported tempi are rounded to 0.001 BPM to hide SMF's integer microseconds-per-quarter.

The note transforms are pure: they return new notes or a new Score and never mutate input.
Grid strings are ``1/N`` (N in 1, 2, 4, ..., 64) with an optional ``t`` (triplet, x2/3) or
``.`` (dotted, x1.5) suffix; ``1/4`` is one beat, ``1/16`` a quarter beat, ``1/8t`` 1/3 beat.
"""

from __future__ import annotations

import itertools
import json
import math
import re
from collections import defaultdict, deque
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, overload

import libcantus
import libsonare
import numpy as np
from pydantic import ConfigDict, Field, ValidationError, model_validator
from pydantic.alias_generators import to_camel

from .errors import ToolError, is_library_error, unknown_name_message
from .paths import OutputPath, atomic_write, atomic_write_many, resolve_input, resolve_output
from .schema import StrictModel

FORMAT_ID = "libsonare-mcp/score@1"
DRUM_CHANNEL = 10
DEFAULT_BPM = 120.0
DEFAULT_VELOCITY = 96
SMF_TICKS_PER_BEAT = 480

SOURCE_HELP = (
    "A .mid/.midi file path, a score JSON file path (.json), an inline score JSON object "
    f"(format '{FORMAT_ID}'), or an inline array of notes "
    "{pitch, startBeat, durationBeat, velocity} treated as one track."
)
GRID_HELP = (
    "note grid as '1/N' (N = 1, 2, 4, 8, 16, 32 or 64) with an optional 't' (triplet) or "
    "'.' (dotted) suffix; '1/4' is one beat, '1/16' a quarter beat, '1/8t' a third of a beat"
)


class _ScoreModel(StrictModel):
    """Score JSON nodes: camelCase on the wire, snake_case attributes in Python."""

    model_config = ConfigDict(alias_generator=to_camel, validate_by_name=True)


class Note(_ScoreModel):
    """One note; the libcantus NoteEvent shape."""

    pitch: int = Field(ge=0, le=127, description="MIDI note number (60 = middle C).")
    start_beat: float = Field(
        ge=0, allow_inf_nan=False, description="Onset in quarter-note beats from the start."
    )
    duration_beat: float = Field(
        gt=0, allow_inf_nan=False, description="Length in quarter-note beats; must be > 0."
    )
    velocity: int = Field(
        default=DEFAULT_VELOCITY, ge=1, le=127, description="MIDI velocity 1-127 (default 96)."
    )

    @property
    def end_beat(self) -> float:
        return self.start_beat + self.duration_beat


class Track(_ScoreModel):
    """One instrument part. ``isDrum`` and channel 10 imply each other."""

    name: str = Field(min_length=1, description="Track name, kept in the SMF track name.")
    channel: int = Field(
        default=1,
        ge=1,
        le=16,
        description="MIDI channel 1-16; 10 is drums. Derived from isDrum when omitted "
        "(otherwise the lowest channel no other track uses).",
    )
    program: int = Field(
        default=0, ge=0, le=127, description="General MIDI program 0-127 (0 = acoustic piano)."
    )
    is_drum: bool = Field(
        default=False,
        description="Whether this is a drum part; equivalent to channel 10, derived from it "
        "when omitted.",
    )
    notes: list[Note] = Field(default_factory=list, description="The track's notes.")

    @model_validator(mode="before")
    @classmethod
    def _derive_drum(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        channel_key = "channel"
        drum_key = "is_drum" if "is_drum" in data else "isDrum"
        channel = data.get(channel_key)
        drum = data.get(drum_key)
        has_channel = isinstance(channel, int) and not isinstance(channel, bool)
        has_drum = isinstance(drum, bool)
        if has_channel and has_drum and (channel == DRUM_CHANNEL) != drum:
            raise ValueError(
                f"isDrum is {str(drum).lower()} but channel is {channel}; drums are exactly "
                f"channel {DRUM_CHANNEL}. Omit one of the two or make them agree"
            )
        if has_channel and drum is None:
            data[drum_key] = channel == DRUM_CHANNEL
        elif has_drum and channel is None:
            data[channel_key] = DRUM_CHANNEL if drum else 1
        elif channel is None and drum is None:
            data[channel_key] = 1
            data[drum_key] = False
        return data


class TempoPoint(_ScoreModel):
    """A constant tempo from ``startBeat`` until the next point."""

    start_beat: float = Field(
        ge=0, allow_inf_nan=False, description="Beat where this tempo starts."
    )
    bpm: float = Field(gt=0, le=1000, description="Quarter notes per minute.")


class TimeSignature(_ScoreModel):
    """A meter from ``startBeat`` until the next one."""

    start_beat: float = Field(
        ge=0, allow_inf_nan=False, description="Beat where this time signature starts."
    )
    numerator: int = Field(ge=1, le=64, description="Beats per bar (the 3 of 3/4).")
    denominator: Literal[1, 2, 4, 8, 16, 32, 64] = Field(
        description="Beat unit as a power of two (the 4 of 3/4)."
    )


class ChordLabel(_ScoreModel):
    """A chord symbol over a beat span."""

    symbol: str = Field(min_length=1, description="Chord symbol such as 'C', 'Am7' or 'G7/B'.")
    start_beat: float = Field(ge=0, allow_inf_nan=False, description="Span start in beats.")
    end_beat: float = Field(
        gt=0, allow_inf_nan=False, description="Span end in beats; after startBeat."
    )

    @model_validator(mode="after")
    def _ordered(self) -> ChordLabel:
        if self.end_beat <= self.start_beat:
            raise ValueError(
                f"chord '{self.symbol}' ends at {self.end_beat}, not after its start "
                f"{self.start_beat}"
            )
        return self


def _first_free_channel(used: set[int]) -> int | None:
    return next((c for c in range(1, 17) if c != DRUM_CHANNEL and c not in used), None)


class Score(_ScoreModel):
    """A symbolic piece in score JSON form (``libsonare-mcp/score@1``)."""

    format: Literal["libsonare-mcp/score@1"] = Field(
        default=FORMAT_ID, description=f"Format identifier; always '{FORMAT_ID}'."
    )
    tempo: list[TempoPoint] = Field(
        default_factory=lambda: [TempoPoint(start_beat=0.0, bpm=DEFAULT_BPM)],
        min_length=1,
        description="Tempo map, first point at beat 0, ascending (default 120 BPM).",
    )
    time_signatures: list[TimeSignature] = Field(
        default_factory=lambda: [TimeSignature(start_beat=0.0, numerator=4, denominator=4)],
        min_length=1,
        description="Time signatures, first at beat 0, ascending (default 4/4).",
    )
    key: str | None = Field(default=None, description="Optional key such as 'C major'.")
    tracks: list[Track] = Field(default_factory=list, description="The parts.")
    chords: list[ChordLabel] | None = Field(
        default=None, description="Optional chord labels over beat spans."
    )

    @model_validator(mode="before")
    @classmethod
    def _assign_channels(cls, data: Any) -> Any:
        if not isinstance(data, dict) or not isinstance(data.get("tracks"), list):
            return data
        tracks = data["tracks"]
        used: set[int] = {t.channel for t in tracks if isinstance(t, Track)}
        used |= {
            t["channel"]
            for t in tracks
            if isinstance(t, dict) and isinstance(t.get("channel"), int)
        }
        filled: list[Any] = []
        for t in tracks:
            drum = t.get("isDrum", t.get("is_drum")) if isinstance(t, dict) else None
            if isinstance(t, dict) and "channel" not in t and drum in (None, False):
                channel = _first_free_channel(used)
                if channel is not None:
                    used.add(channel)
                    t = {**t, "channel": channel}
            filled.append(t)
        return {**data, "tracks": filled}

    @model_validator(mode="after")
    def _maps_ordered(self) -> Score:
        for label, points in (("tempo", self.tempo), ("timeSignatures", self.time_signatures)):
            starts = [p.start_beat for p in points]
            if starts[0] != 0:
                raise ValueError(f"{label}[0].startBeat must be 0 (received {starts[0]})")
            if any(b <= a for a, b in itertools.pairwise(starts)):
                raise ValueError(f"{label} startBeat values must be strictly ascending")
        return self

    @property
    def end_beat(self) -> float:
        """End of the last note in beats (0 for a score without notes)."""
        return max((n.end_beat for t in self.tracks for n in t.notes), default=0.0)

    def to_json(self) -> dict[str, Any]:
        """The score as a JSON-able dict with wire (camelCase) keys; absent options omitted."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


# --- tempo map -----------------------------------------------------------------------


def _tempo_table(tempo: Sequence[TempoPoint]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    starts = np.array([p.start_beat for p in tempo], dtype=np.float64)
    spb = 60.0 / np.array([p.bpm for p in tempo], dtype=np.float64)
    secs = np.concatenate([[0.0], np.cumsum(np.diff(starts) * spb[:-1])])
    return starts, spb, secs


@overload
def beats_to_seconds(tempo: Sequence[TempoPoint], beats: float) -> float: ...
@overload
def beats_to_seconds(tempo: Sequence[TempoPoint], beats: np.ndarray) -> np.ndarray: ...
def beats_to_seconds(tempo: Sequence[TempoPoint], beats: float | np.ndarray) -> float | np.ndarray:
    """Convert beat positions to seconds over a piecewise-constant tempo map."""
    starts, spb, secs = _tempo_table(tempo)
    b = np.asarray(beats, dtype=np.float64)
    i = np.clip(np.searchsorted(starts, b, side="right") - 1, 0, None)
    out = secs[i] + (b - starts[i]) * spb[i]
    return float(out) if np.ndim(out) == 0 else out


@overload
def seconds_to_beats(tempo: Sequence[TempoPoint], seconds: float) -> float: ...
@overload
def seconds_to_beats(tempo: Sequence[TempoPoint], seconds: np.ndarray) -> np.ndarray: ...
def seconds_to_beats(
    tempo: Sequence[TempoPoint], seconds: float | np.ndarray
) -> float | np.ndarray:
    """Convert times in seconds to beat positions over a piecewise-constant tempo map."""
    starts, spb, secs = _tempo_table(tempo)
    s = np.asarray(seconds, dtype=np.float64)
    i = np.clip(np.searchsorted(secs, s, side="right") - 1, 0, None)
    out = starts[i] + (s - secs[i]) / spb[i]
    return float(out) if np.ndim(out) == 0 else out


# --- SMF -----------------------------------------------------------------------------

_UMP_MIDI1 = 0x2
_NOTE_OFF, _NOTE_ON, _PROGRAM = 0x8, 0x9, 0xC
_TIME_DIGITS = 9


def _tick(beat: float) -> int:
    return round(beat * SMF_TICKS_PER_BEAT)


def _build_project(score: Score) -> tuple[libsonare.Project, list[int]]:
    """A Project holding one MIDI clip per track, plus the tempo and meter maps."""
    project = libsonare.Project()
    proj = libsonare.Project
    track_ids: list[int] = []
    for track in score.tracks:
        ch = track.channel - 1
        events: list[tuple[int, int, tuple[float, int, int]]] = [
            (0, 0, proj.midi_program(0.0, 0, ch, track.program))
        ]
        last_tick = 0
        for note in track.notes:
            on = _tick(note.start_beat)
            off = max(on + 1, _tick(note.end_beat))
            last_tick = max(last_tick, off)
            events.append(
                (
                    on,
                    2,
                    proj.midi_note_on(on / SMF_TICKS_PER_BEAT, 0, ch, note.pitch, note.velocity),
                )
            )
            events.append((off, 1, proj.midi_note_off(off / SMF_TICKS_PER_BEAT, 0, ch, note.pitch)))
        # Program first, then note-offs before note-ons at the same tick.
        events.sort(key=lambda e: (e[0], e[1]))
        track_id, clip_id = project.add_midi_clip(0.0, (last_tick + 1) / SMF_TICKS_PER_BEAT)
        project.rename_track(track_id, track.name)
        project.set_midi_events(clip_id, [e[2] for e in events])
        track_ids.append(track_id)
    project.set_tempo_segments([{"start_ppq": p.start_beat, "bpm": p.bpm} for p in score.tempo])
    project.set_time_signatures(
        [
            {"start_ppq": t.start_beat, "numerator": t.numerator, "denominator": t.denominator}
            for t in score.time_signatures
        ]
    )
    return project, track_ids


def write_smf(score: Score) -> bytes:
    """Encode a score as a Standard MIDI File (480 ticks per quarter note)."""
    project, _ = _build_project(score)
    return project.export_smf()


def _decode_channel_voice(word: int) -> tuple[int, int, int, int] | None:
    """``(status, channel 0-15, data1, data2)`` of a MIDI 1.0 channel-voice UMP word."""
    if (word >> 28) & 0xF != _UMP_MIDI1:
        return None
    return (word >> 20) & 0xF, (word >> 16) & 0xF, (word >> 8) & 0x7F, word & 0x7F


def read_smf(data: bytes) -> Score:
    """Decode a Standard MIDI File into a score.

    A file track carrying several channels becomes one score track per channel, named
    ``<name> ch<N>``. Unterminated notes end at their clip's end; notes shorter than one
    tick get one 480th of a beat; a tempo ramp keeps its start tempo. Raises libsonare's
    ``SonareError`` on a malformed file and ``ValidationError`` on out-of-range content.
    """
    project = libsonare.Project()
    project.import_smf(bytes(data))
    doc = json.loads(project.to_json())
    content: dict[str, list[dict[str, Any]]] = doc.get("midi_content", {})
    clips_by_track: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for clip in doc.get("clips", []):
        clips_by_track[int(clip["track_id"])].append(clip)

    tracks: list[dict[str, Any]] = []
    for index, info in enumerate(doc.get("tracks", []), start=1):
        name = str(info.get("name") or f"track {index}")
        programs: dict[int, int] = {}
        notes: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for clip in clips_by_track.get(int(info["id"]), []):
            offset = float(clip["start_ppq"]) - float(clip.get("source_offset_ppq", 0.0))
            clip_end = float(clip["start_ppq"]) + float(clip["length_ppq"])
            pending: dict[tuple[int, int], deque[tuple[float, int]]] = defaultdict(deque)
            events = sorted(content.get(str(clip["source_id"]), []), key=lambda e: e["ppq"])
            for event in events:
                decoded = _decode_channel_voice(int(event["data0"]))
                if decoded is None:
                    continue
                status, ch, d1, d2 = decoded
                at = offset + float(event["ppq"])
                if status == _PROGRAM:
                    programs.setdefault(ch, d1)
                elif status == _NOTE_ON and d2 > 0:
                    pending[(ch, d1)].append((at, d2))
                elif status in (_NOTE_OFF, _NOTE_ON) and pending[(ch, d1)]:
                    start, vel = pending[(ch, d1)].popleft()
                    notes[ch].append(_note_dict(d1, start, at, vel))
            for (ch, pitch), opened in pending.items():
                notes[ch].extend(_note_dict(pitch, s, clip_end, v) for s, v in opened)
        channels = sorted(set(notes) | set(programs))
        for ch in channels:
            ordered = sorted(notes[ch], key=lambda n: (n["start_beat"], n["pitch"]))
            tracks.append(
                {
                    "name": name if len(channels) == 1 else f"{name} ch{ch + 1}",
                    "channel": ch + 1,
                    "program": programs.get(ch, 0),
                    "notes": ordered,
                }
            )

    tempo = [
        {"start_beat": _clean(float(t["start_ppq"])), "bpm": round(float(t["bpm"]), 3)}
        for t in doc.get("tempo_segments", [])
    ]
    meters = [
        {
            "start_beat": _clean(float(t["start_ppq"])),
            "numerator": int(t["numerator"]),
            "denominator": int(t["denominator"]),
        }
        for t in doc.get("time_signatures", [])
    ]
    # A file without a tempo or meter at beat 0 gets the defaults (120 BPM, 4/4) there.
    if not tempo or tempo[0]["start_beat"] != 0:
        tempo.insert(0, {"start_beat": 0.0, "bpm": DEFAULT_BPM})
    if not meters or meters[0]["start_beat"] != 0:
        meters.insert(0, {"start_beat": 0.0, "numerator": 4, "denominator": 4})
    return Score.model_validate({"tracks": tracks, "tempo": tempo, "time_signatures": meters})


def _clean(beat: float) -> float:
    return round(beat, _TIME_DIGITS) + 0.0


def _note_dict(pitch: int, start: float, end: float, velocity: int) -> dict[str, Any]:
    start = _clean(start)
    return {
        "pitch": pitch,
        "start_beat": start,
        "duration_beat": max(_clean(end - start), 1.0 / SMF_TICKS_PER_BEAT),
        "velocity": velocity,
    }


# --- loading -------------------------------------------------------------------------


def _invalid_score(tool: str, where: str, err: ValidationError) -> ToolError:
    parts = []
    for item in err.errors(include_url=False)[:8]:
        loc = ".".join(str(p) for p in item.get("loc", ())) or "(score)"
        parts.append(f"{loc}: {item.get('msg', 'invalid value')}")
    return ToolError(
        f"{tool}: {where} is not a valid score ({'; '.join(parts)}). Fix those fields; a score "
        f"is {{format: '{FORMAT_ID}', tempo, timeSignatures, tracks: [{{name, channel, "
        "program, notes: [{pitch, startBeat, durationBeat, velocity}]}]}."
    )


def _validate(tool: str, where: str, payload: Any) -> Score:
    try:
        return Score.model_validate(payload)
    except ValidationError as err:
        raise _invalid_score(tool, where, err) from err


def load_source(tool: str, source: str | Mapping[str, Any] | Sequence[Any] | Score) -> Score:
    """Load a score from a .mid/.midi or .json path, an inline score or an inline note array."""
    if isinstance(source, Score):
        return source
    if isinstance(source, str):
        path = resolve_input(tool, source)
        suffix = path.suffix.lower()
        if suffix in (".mid", ".midi"):
            try:
                return read_smf(path.read_bytes())
            except ValidationError as err:
                raise _invalid_score(tool, str(path), err) from err
            except Exception as exc:
                if not is_library_error(exc):
                    raise
                raise ToolError(
                    f"{tool}: {path} is not a readable Standard MIDI File ({exc}). Pass a valid "
                    ".mid/.midi file or a score JSON."
                ) from exc
        if suffix == ".json":
            try:
                payload = json.loads(path.read_text(encoding="utf-8"))
            except (json.JSONDecodeError, UnicodeDecodeError) as exc:
                raise ToolError(
                    f"{tool}: {path} is not valid JSON ({exc}). Pass a score JSON file."
                ) from exc
            return _validate(tool, str(path), payload)
        raise ToolError(
            f"{tool}: unsupported source file type '{suffix or path.name}'. Pass a .mid/.midi "
            "file, a score .json file, an inline score object or an inline note array."
        )
    if isinstance(source, Mapping):
        return _validate(tool, "the inline score", dict(source))
    if not source:
        raise ToolError(f"{tool}: the inline note array is empty. Pass at least one note.")
    return _validate(
        tool, "the inline note array", {"tracks": [{"name": "notes", "notes": list(source)}]}
    )


def select_tracks(tool: str, score: Score, selectors: Sequence[str | int] | None) -> list[int]:
    """Resolve track names or 0-based indices to indices; ``None`` selects every track."""
    if selectors is None:
        return list(range(len(score.tracks)))
    names = [t.name for t in score.tracks]
    picked: list[int] = []
    for sel in selectors:
        if isinstance(sel, int):
            if not 0 <= sel < len(names):
                raise ToolError(
                    f"{tool}: track index {sel} is out of range (the score has {len(names)} "
                    f"tracks, 0-{len(names) - 1}). Pass a valid index or a track name."
                )
            hits = [sel]
        else:
            hits = [i for i, n in enumerate(names) if n == sel]
            if not hits:
                raise ToolError(
                    f"{tool}: " + unknown_name_message("track", sel, names) + ". Pass a name "
                    "from the score or a 0-based index."
                )
        picked.extend(i for i in hits if i not in picked)
    return picked


# --- note transforms -----------------------------------------------------------------

_GRID = re.compile(r"^1/(1|2|4|8|16|32|64)([t.]?)$")


def parse_grid(tool: str, text: str) -> float:
    """Length in beats of a grid string such as ``1/16``, ``1/8t`` or ``1/4.``."""
    match = _GRID.match(text.strip())
    if match is None:
        raise ToolError(f"{tool}: '{text}' is not a grid. Use a {GRID_HELP}.")
    beats = 4.0 / int(match.group(1))
    return beats * {"": 1.0, "t": 2.0 / 3.0, ".": 1.5}[match.group(2)]


def _arrays(notes: Sequence[Note]) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return (
        np.array([n.pitch for n in notes], dtype=np.int64),
        np.array([n.start_beat for n in notes], dtype=np.float64),
        np.array([n.duration_beat for n in notes], dtype=np.float64),
        np.array([n.velocity for n in notes], dtype=np.int64),
    )


def _notes(pitch: np.ndarray, start: np.ndarray, dur: np.ndarray, vel: np.ndarray) -> list[Note]:
    order = np.lexsort((pitch, start))
    return [
        Note(
            pitch=int(pitch[i]),
            start_beat=_clean(float(start[i])),
            duration_beat=_clean(float(dur[i])),
            velocity=int(vel[i]),
        )
        for i in order
    ]


def quantize(
    notes: Sequence[Note], grid: float, strength: float = 1.0, swing: float = 0.0
) -> list[Note]:
    """Pull onsets and note ends toward a grid of ``grid`` beats.

    Each is moved ``strength`` (0-1) of the way to its nearest grid line; odd-numbered grid
    lines are delayed by ``swing * grid / 2``. A note whose length would drop to zero or
    below gets one grid length.
    """
    if not notes:
        return []
    pitch, start, dur, vel = _arrays(notes)

    def snap(x: np.ndarray) -> np.ndarray:
        idx = np.floor(x / grid + 0.5)
        target = idx * grid + np.where(idx % 2 == 1, swing * grid / 2.0, 0.0)
        return x + strength * (target - x)

    new_start = snap(start)
    new_dur = snap(start + dur) - new_start
    new_dur = np.where(new_dur <= 1e-9, grid, new_dur)
    return _notes(pitch, np.maximum(new_start, 0.0), new_dur, vel)


TransformKind = Literal["invert", "retrograde", "retrograde_invert"]


def transform(
    tool: str, notes: Sequence[Note], kind: TransformKind, pivot: int | None = None
) -> list[Note]:
    """Mirror pitches around ``pivot`` (default: the first note's pitch) and/or reverse time."""
    if not notes:
        return []
    pitch, start, dur, vel = _arrays(notes)
    if kind in ("invert", "retrograde_invert"):
        axis = pivot if pivot is not None else int(pitch[np.lexsort((pitch, start))[0]])
        pitch = 2 * axis - pitch
        if pitch.min() < 0 or pitch.max() > 127:
            raise ToolError(
                f"{tool}: inverting around pitch {axis} gives pitches {int(pitch.min())}.."
                f"{int(pitch.max())}, outside 0-127. Pass a 'pivot' nearer the middle of the "
                "notes' range."
            )
    if kind in ("retrograde", "retrograde_invert"):
        lo, hi = start.min(), (start + dur).max()
        start = lo + hi - (start + dur)
    return _notes(pitch, start, dur, vel)


ArpPattern = Literal["up", "down", "updown"]


def arpeggiate(notes: Sequence[Note], pattern: ArpPattern, rate: float) -> list[Note]:
    """Replace each chord (notes sharing an onset) with a ``rate``-beat arpeggio over its span."""
    groups: dict[float, list[Note]] = defaultdict(list)
    for n in notes:
        groups[_clean(n.start_beat)].append(n)
    out: list[Note] = []
    for start, group in groups.items():
        if len(group) < 2:
            out.extend(group)
            continue
        velocity = {n.pitch: n.velocity for n in group}
        up = sorted(velocity)
        seq = {"up": up, "down": up[::-1], "updown": up + up[-2:0:-1]}[pattern]
        end = start + max(n.duration_beat for n in group)
        steps = max(1, math.ceil((end - start) / rate - 1e-9))
        for k in range(steps):
            at = start + k * rate
            p = seq[k % len(seq)]
            out.append(
                Note(
                    pitch=p,
                    start_beat=_clean(at),
                    duration_beat=_clean(min(rate, end - at)),
                    velocity=velocity[p],
                )
            )
    return sorted(out, key=lambda n: (n.start_beat, n.pitch))


VelocityMode = Literal["scale", "set", "compress"]


def velocity(notes: Sequence[Note], mode: VelocityMode, value: float) -> list[Note]:
    """Scale velocities by ``value``, set them to ``value``, or compress them toward their mean
    by the fraction ``value`` (0 = unchanged, 1 = all equal); results are clipped to 1-127."""
    if not notes:
        return []
    pitch, start, dur, vel = _arrays(notes)
    v = vel.astype(np.float64)
    if mode == "scale":
        v = v * value
    elif mode == "set":
        v = np.full_like(v, value)
    else:
        v = v.mean() + (v - v.mean()) * (1.0 - value)
    return _notes(pitch, start, dur, np.clip(np.rint(v), 1, 127).astype(np.int64))


def retime(score: Score, factor: float) -> Score:
    """Multiply every beat position and length (notes, tempo map, meters, chords) by ``factor``."""

    def scaled(x: float) -> float:
        return _clean(x * factor)

    return score.model_copy(
        update={
            "tracks": [
                t.model_copy(
                    update={
                        "notes": [
                            n.model_copy(
                                update={
                                    "start_beat": scaled(n.start_beat),
                                    "duration_beat": scaled(n.duration_beat),
                                }
                            )
                            for n in t.notes
                        ]
                    }
                )
                for t in score.tracks
            ],
            "tempo": [
                p.model_copy(update={"start_beat": scaled(p.start_beat)}) for p in score.tempo
            ],
            "time_signatures": [
                m.model_copy(update={"start_beat": scaled(m.start_beat)})
                for m in score.time_signatures
            ],
            "chords": None
            if score.chords is None
            else [
                c.model_copy(
                    update={"start_beat": scaled(c.start_beat), "end_beat": scaled(c.end_beat)}
                )
                for c in score.chords
            ],
        }
    )


def split_by_pitch(tool: str, score: Score, track: int, split_pitch: int) -> Score:
    """Split one track into ``<name> high`` (pitch >= split) and ``<name> low``.

    The high part keeps the channel; the low part takes the lowest unused channel (drum
    tracks stay on channel 10).
    """
    src = score.tracks[track]
    if src.is_drum:
        low_channel: int | None = DRUM_CHANNEL
    else:
        low_channel = _first_free_channel({t.channel for t in score.tracks})
    if low_channel is None:
        raise ToolError(
            f"{tool}: no free MIDI channel is left for the low part of '{src.name}'. "
            "Merge or remove a track first."
        )
    high = src.model_copy(
        update={
            "name": f"{src.name} high",
            "notes": [n for n in src.notes if n.pitch >= split_pitch],
        }
    )
    low = src.model_copy(
        update={
            "name": f"{src.name} low",
            "channel": low_channel,
            "notes": [n for n in src.notes if n.pitch < split_pitch],
        }
    )
    tracks = [*score.tracks[:track], high, low, *score.tracks[track + 1 :]]
    return score.model_copy(update={"tracks": tracks})


def merge_tracks(tool: str, score: Score, indices: Sequence[int] | None = None) -> Score:
    """Merge tracks into the first selected one (default: every non-drum track).

    The merged track keeps the first track's name, channel and program. Drum and non-drum
    tracks cannot be merged together.
    """
    picked = (
        sorted(set(indices))
        if indices is not None
        else [i for i, t in enumerate(score.tracks) if not t.is_drum]
    )
    if len(picked) < 2:
        raise ToolError(
            f"{tool}: merging needs at least two tracks (selected {len(picked)}). Select two "
            "or more tracks."
        )
    drums = {score.tracks[i].is_drum for i in picked}
    if len(drums) > 1:
        raise ToolError(
            f"{tool}: cannot merge drum and non-drum tracks together. Select only drum tracks "
            "or only pitched tracks."
        )
    first = score.tracks[picked[0]]
    notes = sorted(
        (n for i in picked for n in score.tracks[i].notes),
        key=lambda n: (n.start_beat, n.pitch),
    )
    merged = first.model_copy(update={"notes": notes})
    tracks = [
        merged if i == picked[0] else t
        for i, t in enumerate(score.tracks)
        if i == picked[0] or i not in picked
    ]
    return score.model_copy(update={"tracks": tracks})


def notes_from_events(events: Sequence[Mapping[str, Any]]) -> list[Note]:
    """Notes from libcantus NoteEvents, dropping fields score JSON does not carry."""
    return [
        Note(
            pitch=int(e["pitch"]),
            start_beat=_clean(float(e["startBeat"])),
            duration_beat=_clean(float(e["durationBeat"])),
            velocity=int(e.get("velocity") or DEFAULT_VELOCITY),
        )
        for e in events
    ]


# --- libcantus glue ------------------------------------------------------------------


def spans_to_segments(spans: Sequence[Mapping[str, Any]], total_beats: float) -> list[dict]:
    """libcantus ChordSpans to ``{startBeat, endBeat, chord}`` segments.

    Each span ends where the next starts, the last at ``total_beats``; the chord gets its
    intervals from ``make_chord``.
    """
    ordered = sorted(spans, key=lambda s: s["startBeat"])
    out: list[dict] = []
    for i, span in enumerate(ordered):
        end = ordered[i + 1]["startBeat"] if i + 1 < len(ordered) else total_beats
        args = [span["rootPc"], span["quality"]]
        if span.get("bassPc") is not None:
            args.append(span["bassPc"])
        out.append(
            {"startBeat": span["startBeat"], "endBeat": end, "chord": libcantus.make_chord(*args)}
        )
    return out


def chords_to_segments(tool: str, chords: Sequence[ChordLabel]) -> list[dict]:
    """Score chord labels to ``{startBeat, endBeat, chord}`` segments via ``parse_chord_symbol``."""
    out: list[dict] = []
    for label in chords:
        try:
            chord = libcantus.parse_chord_symbol(label.symbol)
        except libcantus.CantusError as exc:
            raise ToolError(
                f"{tool}: chord symbol '{label.symbol}' at beat {label.start_beat} is not "
                f"recognised ({exc}). Use symbols such as 'C', 'Am7', 'F#m7b5' or 'G7/B'."
            ) from exc
        out.append({"startBeat": label.start_beat, "endBeat": label.end_beat, "chord": chord})
    return out


def timeline_to_json(result: Any) -> list[dict[str, Any]]:
    """Chord segments as ``{startBeat, endBeat, symbol, rootPc, quality}``.

    Accepts a ``chord_timeline_from_notes`` result, a ``ChordTimeline`` or a segment list,
    so no ChordTimeline object ever reaches a response.
    """
    if isinstance(result, Mapping) and "timeline" in result:
        result = result["timeline"]
    segments = getattr(result, "segments", result)
    return [
        {
            "startBeat": seg["startBeat"],
            "endBeat": seg["endBeat"],
            "symbol": libcantus.format_chord_symbol(seg["chord"]),
            "rootPc": seg["chord"]["rootPc"],
            "quality": seg["chord"]["quality"],
        }
        for seg in segments
    ]


# --- audio rendering -----------------------------------------------------------------

GM = "gm"


def render_audio(
    tool: str,
    score: Score,
    instruments: Mapping[str, str] | None = None,
    sample_rate: int = 48000,
    tail_seconds: float = 2.0,
    soundfont: Path | None = None,
) -> np.ndarray:
    """Render a score to float32 stereo audio shaped ``(2, frames)``.

    ``instruments`` maps a track name (or ``"*"`` for the rest) to ``"gm"`` (the track's GM
    program, GM drum kit on channel 10) or a libsonare synth preset name; unmapped tracks use
    ``"gm"``. With ``soundfont`` every track plays through that SF2 file instead. The length
    is the last note's end plus ``tail_seconds``.
    """
    if score.end_beat <= 0:
        raise ToolError(f"{tool}: the score has no notes to render. Pass a score with notes.")
    chosen = dict(instruments or {})
    names = [t.name for t in score.tracks]
    presets = libsonare.synth_preset_names()
    for key, value in chosen.items():
        if key != "*" and key not in names:
            raise ToolError(
                f"{tool}: instruments: "
                + unknown_name_message("track", key, [*names, "*"])
                + ". Key instruments by track name or '*'."
            )
        if value != GM and value not in presets:
            raise ToolError(
                f"{tool}: instruments['{key}']: "
                + unknown_name_message("instrument", value, [GM, *presets])
                + ". See music_catalog kind 'synth_presets'."
            )
    per_track = [chosen.get(n, chosen.get("*", GM)) for n in names]
    if soundfont is not None and any(v != GM for v in per_track):
        raise ToolError(
            f"{tool}: 'soundfont' plays every track through the SoundFont, so 'instruments' "
            "can only map tracks to 'gm'. Drop one of the two."
        )

    project, track_ids = _build_project(score)
    project.set_sample_rate(float(sample_rate))
    seconds = beats_to_seconds(score.tempo, score.end_beat) + tail_seconds
    frames = math.ceil(seconds * sample_rate)
    if soundfont is not None:
        try:
            project.load_soundfont(soundfont.read_bytes())
        except Exception as exc:
            if not is_library_error(exc):
                raise
            raise ToolError(
                f"{tool}: cannot load the SoundFont {soundfont} ({exc}). Pass a valid .sf2 file."
            ) from exc
        audio = project.bounce_with_sf2_instrument(num_channels=2, total_frames=frames)
    else:
        destinations = {v: i for i, v in enumerate(dict.fromkeys(per_track), start=1)}
        for track_id, value in zip(track_ids, per_track, strict=True):
            project.set_track_midi_destination(track_id, destinations[value])
        bindings: list[tuple[int, libsonare.SynthPatch | str]] = [
            (dest, libsonare.SynthPatch(use_gm_programs=True) if value == GM else value)
            for value, dest in destinations.items()
        ]
        audio = project.bounce_with_synth_instrument(
            instruments=bindings, num_channels=2, total_frames=frames
        )
    return np.ascontiguousarray(np.asarray(audio, dtype=np.float32).T)


# --- symbolic outputs ----------------------------------------------------------------


class SymbolicWriteArgs(StrictModel):
    """Write arguments shared by the tools that write a score (.mid or score JSON)."""

    output: str | None = Field(
        default=None,
        description="Output path; the extension selects the format: '.mid' (Standard MIDI "
        "File) or '.json' (score JSON). Omit to auto-name a file in the output directory.",
    )
    overwrite: bool = Field(
        default=False, description="Replace an existing file at 'output' (default false)."
    )
    dry_run: bool = Field(
        default=False,
        description="Return what would be written, with the planned paths, without writing.",
    )


ScoreKind = Literal["midi", "score"]


def _encode_json(score: Score) -> bytes:
    return (json.dumps(score.to_json(), indent=2, ensure_ascii=False) + "\n").encode("utf-8")


def _writer(data: bytes) -> Callable[[Path], None]:
    def write(path: Path) -> None:
        path.write_bytes(data)

    return write


def _entry(path: Path, kind: ScoreKind) -> dict[str, Any]:
    return {"path": str(path), "kind": kind, "format": "mid" if kind == "midi" else "json"}


def write_score_outputs(
    tool: str,
    score: Score,
    args: SymbolicWriteArgs,
    *,
    stem: str,
    tag: str,
    both: bool = False,
    default_kind: ScoreKind = "midi",
) -> list[dict[str, Any]]:
    """Write a score as .mid or score JSON (or both) and return the ``files`` entries.

    The ``output`` extension picks the format, else ``default_kind``. With ``both`` the .mid
    goes to ``output`` (or an auto-name) and the JSON beside it as ``<name>.score.json``.
    Auto-names are ``<stem>.<tag>.mid`` / ``<stem>.<tag>.score.json``. ``dry_run`` reserves
    and writes nothing.
    """
    kind: ScoreKind = default_kind
    if args.output is not None:
        suffix = Path(args.output).suffix.lower()
        if suffix in (".mid", ".midi"):
            kind = "midi"
        elif suffix == ".json" and not both:
            kind = "score"
        else:
            allowed = "'.mid'" if both else "'.mid' or '.json'"
            raise ToolError(
                f"{tool}: output '{args.output}' must end in {allowed}"
                + (" (the score JSON is written beside it as <name>.score.json)" if both else "")
                + ". Change the extension or omit 'output'."
            )
    if both:
        kind = "midi"
    ext = "mid" if kind == "midi" else "score.json"
    target = resolve_output(
        tool,
        args.output,
        stem=stem,
        tag=tag,
        ext=ext,
        overwrite=args.overwrite,
        reserve=not args.dry_run,
    )
    sidecar = target.path.with_name(target.path.stem + ".score.json") if both else None
    if sidecar is not None and sidecar.exists() and not args.overwrite:
        target.release()
        raise ToolError(
            f"{tool}: {sidecar} already exists. Pass overwrite: true, or pass an 'output' path "
            "whose .score.json sibling is free."
        )
    entries = [_entry(target.path, kind)]
    if sidecar is not None:
        entries.append(_entry(sidecar, "score"))
    if args.dry_run:
        return entries

    try:
        payload = write_smf(score) if kind == "midi" else _encode_json(score)
    except BaseException:
        target.release()
        raise
    if sidecar is None:
        atomic_write(tool, target, _writer(payload))
        return entries
    json_payload = _encode_json(score)
    _write_pair(tool, target, sidecar, payload, json_payload)
    return entries


def _write_pair(
    tool: str, target: OutputPath, sidecar: Path, midi: bytes, score_json: bytes
) -> None:
    try:
        atomic_write_many(
            tool,
            target.path.parent,
            {
                target.path.name: _writer(midi),
                sidecar.name: _writer(score_json),
            },
            overwrite=True,
        )
    except BaseException:
        target.release()
        raise
