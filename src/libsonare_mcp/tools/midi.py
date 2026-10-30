"""MIDI tools: midi_read, midi_write, midi_edit and midi_render.

Thin tool surface over ``core.score``: sources load through ``load_source``, edits are
the pure note transforms there plus libcantus (humanize, groove, key-aware shifts, range
folding), and writing goes through ``write_score_outputs`` / ``write_audio_output``.
Times are quarter-note beats. A track selector (``tracks``) takes names or 0-based
indices; an op without one applies to every track, and drum tracks are left alone by the
ops that make no sense on them. Libcantus and libsonare calls run in worker threads.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import jobs
from ..core.audio_io import (
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    AudioWriteArgs,
    max_heavy_seconds,
    output_tag,
    plan_audio_output,
    write_audio_output,
)
from ..core.catalog import PLAYABILITY_PROFILES, cantus, instrument_profile
from ..core.errors import ToolError, is_library_error
from ..core.paths import resolve_input
from ..core.schema import (
    DETAIL_FIELD,
    Detail,
    Fixtures,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.score import (
    GM,
    GRID_HELP,
    SOURCE_HELP,
    Note,
    Score,
    SymbolicWriteArgs,
    Track,
    arpeggiate,
    beats_to_seconds,
    load_source,
    merge_tracks,
    parse_grid,
    quantize,
    render_audio,
    retime,
    select_tracks,
    split_by_pitch,
    transform,
    velocity,
    write_score_outputs,
)

SourceArg = str | dict[str, Any] | list[dict[str, Any]]
TrackRef = str | int

MAX_OFFSET = 2**31 - 1
MAX_LIMIT = 1000
MAX_SEED = 0xFFFFFFFF
MAX_TAIL_SECONDS = 60.0
GRID_PATTERN = r"^1/(1|2|4|8|16|32|64)[t.]?$"
GROOVE_PATTERN = r"^1/(4|8|16|32|64)$|^1/(8|16|32)t$"
INTERVAL_PATTERN = r"^-?(?:P|M|m|AA|A|dd|d)[1-9][0-9]*$"
FOLD_INSTRUMENTS = tuple(n for n in PLAYABILITY_PROFILES if n != "drums")
_PC_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_LETTER_PC = (0, 2, 4, 5, 7, 9, 11)

_SOURCE_FIELD = Field(description=SOURCE_HELP)
_TRACKS_READ_HELP = (
    "Track names or 0-based indices to include (default: every track); an unknown name "
    "is an error with suggestions."
)


def _pitch_name(pitch: int) -> str:
    return f"{_PC_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _stem(source: Any) -> str:
    return Path(source).stem if isinstance(source, str) and source else "score"


def _is_midi_path(source: Any) -> bool:
    return isinstance(source, str) and Path(source).suffix.lower() in (".mid", ".midi")


def _fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


class BeatRange(StrictModel):
    """A half-open window in quarter-note beats."""

    start_beat: float = Field(
        ge=0, allow_inf_nan=False, description="Window start in quarter-note beats."
    )
    end_beat: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Window end in quarter-note beats; must be after start_beat.",
    )

    @model_validator(mode="after")
    def _ordered(self) -> BeatRange:
        if self.end_beat <= self.start_beat:
            raise ValueError(
                f"end_beat ({self.end_beat}) must be greater than start_beat ({self.start_beat})"
            )
        return self


def _tracks_field(what: str = "the op applies to") -> Any:
    return Field(
        default=None,
        min_length=1,
        description=f"Track names or 0-based indices {what} (default: every track).",
    )


# --- shared score summaries ------------------------------------------------------------


def _gm_name(track: Track) -> str:
    if track.is_drum:
        return "GM drum kit"
    return libsonare.Project.gm_instrument_name(track.program) or f"program {track.program}"


def _track_rows(score: Score, indices: list[int], detail: Detail) -> list[dict[str, Any]]:
    rows = []
    for i in indices:
        t = score.tracks[i]
        row: dict[str, Any] = {
            "index": i,
            "name": t.name,
            "channel": t.channel,
            "program": t.program,
            "program_name": _gm_name(t),
            "is_drum": t.is_drum,
            "note_count": len(t.notes),
        }
        if t.notes:
            pitches = [n.pitch for n in t.notes]
            row["pitch_range"] = {
                "low": min(pitches),
                "high": max(pitches),
                "low_name": _pitch_name(min(pitches)),
                "high_name": _pitch_name(max(pitches)),
            }
            row["start_beat"] = min(n.start_beat for n in t.notes)
            row["end_beat"] = max(n.end_beat for n in t.notes)
            if detail == "full":
                vel = [n.velocity for n in t.notes]
                row["velocity"] = {
                    "min": min(vel),
                    "max": max(vel),
                    "mean": round(sum(vel) / len(vel), 1),
                }
        rows.append(row)
    return rows


def _tempo_rows(score: Score) -> list[dict[str, Any]]:
    return [
        {
            "start_beat": p.start_beat,
            "start_seconds": round(float(beats_to_seconds(score.tempo, p.start_beat)), 4),
            "bpm": p.bpm,
        }
        for p in score.tempo
    ]


def _meter_rows(score: Score) -> list[dict[str, Any]]:
    return [
        {"start_beat": m.start_beat, "numerator": m.numerator, "denominator": m.denominator}
        for m in score.time_signatures
    ]


def _bar_beat(score: Score, beat: float) -> tuple[int, float]:
    """1-based bar and 1-based beat in the meter's own unit (the 3 of 6/8 is an eighth)."""
    bars_before = 0.0
    sigs = score.time_signatures
    for k, m in enumerate(sigs):
        bar_len = m.numerator * 4.0 / m.denominator
        nxt = sigs[k + 1].start_beat if k + 1 < len(sigs) else math.inf
        if beat < nxt - 1e-9:
            into = (beat - m.start_beat) / bar_len
            whole = math.floor(into + 1e-9)
            rem = (into - whole) * bar_len
            return int(bars_before + whole) + 1, round(1.0 + rem * m.denominator / 4.0, 4)
        bars_before += (nxt - m.start_beat) / bar_len
    return 1, 1.0


def _length(score: Score) -> tuple[float, float]:
    beats = score.end_beat
    return beats, float(beats_to_seconds(score.tempo, beats))


def _describe(score: Score) -> str:
    beats, seconds = _length(score)
    notes = sum(len(t.notes) for t in score.tracks)
    return f"{len(score.tracks)} tracks, {notes} notes, {_fmt(beats)} beats ({seconds:.2f} s)"


# --- midi_read -------------------------------------------------------------------------


class MidiReadInput(StrictModel):
    """Arguments of midi_read."""

    source: SourceArg = _SOURCE_FIELD
    tracks: list[TrackRef] | None = Field(default=None, min_length=1, description=_TRACKS_READ_HELP)
    range_beats: BeatRange | None = Field(
        default=None,
        description="Only list notes starting inside this beat window (default: all notes).",
    )
    offset: int = Field(
        default=0, ge=0, le=MAX_OFFSET, description="Index of the first note row to return."
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum number of note rows to return (1-1000, default 200).",
    )
    detail: Detail = DETAIL_FIELD


async def _read(args: MidiReadInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(args.source)
    score = await jobs.run_blocking(load_source, ctx.tool, args.source, ctx=ctx)
    picked = select_tracks(ctx.tool, score, args.tracks)
    full = args.detail == "full"
    lo, hi = (
        (args.range_beats.start_beat, args.range_beats.end_beat)
        if args.range_beats
        else (0.0, math.inf)
    )
    rows = sorted(
        (
            (n.start_beat, i, n.pitch, n)
            for i in picked
            for n in score.tracks[i].notes
            if lo <= n.start_beat < hi
        ),
        key=lambda r: r[:3],
    )
    page = rows[args.offset : args.offset + args.limit]
    seconds = (
        beats_to_seconds(score.tempo, np.array([r[0] for r in page], dtype=np.float64))
        if page and full
        else []
    )
    notes: list[dict[str, Any]] = []
    for k, (start, i, pitch, n) in enumerate(page):
        row: dict[str, Any] = {
            "track": i,
            "pitch": pitch,
            "start_beat": start,
            "duration_beat": n.duration_beat,
            "velocity": n.velocity,
        }
        if full:
            track = score.tracks[i]
            bar, beat = _bar_beat(score, start)
            row["name"] = (
                libsonare.Project.gm_drum_name(pitch) if track.is_drum else None
            ) or _pitch_name(pitch)
            row["bar"] = bar
            row["beat"] = beat
            row["start_seconds"] = round(float(seconds[k]), 4)
        notes.append(row)

    beats, secs = _length(score)
    parts = [f"Score with {_describe(score)}"]
    if score.key:
        parts.append(f"key {score.key}")
    bpms = sorted({p.bpm for p in score.tempo})
    parts.append(
        "tempo " + (_fmt(bpms[0]) if len(bpms) == 1 else f"{_fmt(bpms[0])}-{_fmt(bpms[-1])}")
    )
    parts.append(
        "meter " + ", ".join(f"{m.numerator}/{m.denominator}" for m in score.time_signatures)
    )
    summary = ", ".join(parts) + "."
    if args.range_beats or args.offset or len(rows) > len(page):
        summary += f" Listing {len(page)} of {len(rows)} matching notes from row {args.offset}."
    data: dict[str, Any] = {
        "summary": summary,
        "length_beats": beats,
        "length_seconds": round(secs, 4),
        "key": score.key,
        "tracks": _track_rows(score, picked, args.detail),
        "tempo": _tempo_rows(score),
        "time_signatures": _meter_rows(score),
        "notes_total": len(rows),
        "offset": args.offset,
        "notes": notes,
    }
    if args.offset + len(page) < len(rows):
        data["next_offset"] = args.offset + len(page)
    if full and score.chords:
        data["chords"] = [c.model_dump(by_alias=True) for c in score.chords]
    return ToolResult(data)


def _probe_notes(count: int) -> list[dict[str, Any]]:
    return [
        {
            "pitch": 36 + (i * 7) % 48,
            "startBeat": i * 0.25,
            "durationBeat": 0.25,
            "velocity": 60 + i % 60,
        }
        for i in range(count)
    ]


# --- midi_write ------------------------------------------------------------------------


class MidiWriteInput(SymbolicWriteArgs):
    """Arguments of midi_write."""

    score: str | dict[str, Any] = Field(
        description="The score to write: an inline score JSON object, or the path of a score "
        "'.json' file. The output extension ('.mid' or '.json') picks the format."
    )


async def _write(args: MidiWriteInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(args.score)
    if isinstance(args.score, str) and Path(args.score).suffix.lower() != ".json":
        raise ToolError(
            f"{ctx.tool}: 'score' path '{args.score}' is not a score .json file. Pass an inline "
            "score object or a .json path; use midi_edit with ops [] to convert a .mid file."
        )
    score = await jobs.run_blocking(load_source, ctx.tool, args.score, ctx=ctx)
    files = await jobs.run_blocking(
        write_score_outputs, ctx.tool, score, args, stem=ctx.stem, tag="write", ctx=ctx
    )
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {files[0]['path']} ({files[0]['format']}): {_describe(score)}.",
            "files": files,
            "tracks": _track_rows(score, list(range(len(score.tracks))), "concise"),
        }
    )


# --- midi_edit -------------------------------------------------------------------------


class TransposeOp(StrictModel):
    """Shift pitches by semitones, a named interval, or to a target key."""

    op: Literal["transpose"] = Field(description="Operation name: 'transpose'.")
    semitones: int | None = Field(
        default=None, ge=-96, le=96, description="Shift by this many semitones (negative = down)."
    )
    interval: str | None = Field(
        default=None,
        pattern=INTERVAL_PATTERN,
        description="Shift by a named interval such as 'M3', 'P5' or '-m6' (leading '-' = down).",
    )
    to_key: str | None = Field(
        default=None,
        description="Move the score's key to this key name (e.g. 'D major', 'F# minor') by the "
        "shortest distance, at most a tritone. A score without a key is detected first.",
    )
    diatonic: bool = Field(
        default=False,
        description="With 'interval': move by scale degrees inside the score's key (a 'M3' "
        "becomes two degrees up) instead of by fixed semitones.",
    )
    tracks: list[TrackRef] | None = _tracks_field()

    @model_validator(mode="after")
    def _one_amount(self) -> TransposeOp:
        given = [k for k in ("semitones", "interval", "to_key") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of semitones, interval, to_key (received "
                f"{', '.join(given) if given else 'none'})"
            )
        if self.diatonic and self.interval is None:
            raise ValueError(
                "diatonic needs 'interval' (e.g. 'M3'); semitones and to_key are fixed"
            )
        return self


class QuantizeOp(StrictModel):
    """Pull note starts and ends toward a grid."""

    op: Literal["quantize"] = Field(description="Operation name: 'quantize'.")
    grid: str = Field(default="1/16", pattern=GRID_PATTERN, description=f"The {GRID_HELP}.")
    strength: float = Field(
        default=1.0,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="How far notes move to the grid, 0 (not at all) to 1 (exactly; default).",
    )
    swing: float = Field(
        default=0.0,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Delay of odd grid lines as a fraction of half a grid step, 0-1 (default 0).",
    )
    tracks: list[TrackRef] | None = _tracks_field()


class HumanizeOp(StrictModel):
    """Add small random timing and velocity deviations (libcantus humanize)."""

    op: Literal["humanize"] = Field(description="Operation name: 'humanize'.")
    timing: float = Field(
        default=0.02,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Maximum onset jitter in beats, applied as plus or minus (default 0.02).",
    )
    velocity: int = Field(
        default=8, ge=0, le=127, description="Maximum velocity jitter, plus or minus (default 8)."
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Random seed; the same seed gives the same result.",
    )
    tracks: list[TrackRef] | None = _tracks_field()


class RetimeOp(StrictModel):
    """Stretch the whole score in time (notes, tempo map, meters and chords)."""

    op: Literal["retime"] = Field(description="Operation name: 'retime'.")
    factor: float = Field(
        ge=0.0625,
        le=16,
        allow_inf_nan=False,
        description="Multiplier for every beat position and length: 2 doubles them (twice as "
        "long in beats), 0.5 halves them.",
    )


class SetTempoOp(StrictModel):
    """Replace the tempo map with one constant tempo."""

    op: Literal["set_tempo"] = Field(description="Operation name: 'set_tempo'.")
    bpm: float = Field(
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Quarter notes per minute for the whole score.",
    )


class VelocityOp(StrictModel):
    """Scale, set or compress note velocities."""

    op: Literal["velocity"] = Field(description="Operation name: 'velocity'.")
    scale: float | None = Field(
        default=None, gt=0, le=4, allow_inf_nan=False, description="Multiply every velocity."
    )
    set: int | None = Field(
        default=None, ge=1, le=127, description="Give every note this velocity (1-127)."
    )
    compress: float | None = Field(
        default=None,
        ge=0,
        le=1,
        allow_inf_nan=False,
        description="Pull velocities toward their mean: 0 = unchanged, 1 = all equal.",
    )
    tracks: list[TrackRef] | None = _tracks_field()

    @model_validator(mode="after")
    def _one_mode(self) -> VelocityOp:
        given = [k for k in ("scale", "set", "compress") if getattr(self, k) is not None]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of scale, set, compress (received "
                f"{', '.join(given) if given else 'none'})"
            )
        return self


class FilterOp(StrictModel):
    """Keep only notes inside a pitch and/or beat window, and optionally only some tracks."""

    op: Literal["filter"] = Field(description="Operation name: 'filter'.")
    pitch_min: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes below this MIDI pitch."
    )
    pitch_max: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes above this MIDI pitch."
    )
    range_beats: BeatRange | None = Field(
        default=None, description="Keep only notes starting inside this beat window."
    )
    tracks: list[TrackRef] | None = Field(
        default=None,
        min_length=1,
        description="Keep only these tracks (names or 0-based indices); the others are removed "
        "(default: keep every track and only filter notes).",
    )

    @model_validator(mode="after")
    def _something(self) -> FilterOp:
        if (
            self.pitch_min is not None
            and self.pitch_max is not None
            and self.pitch_min > self.pitch_max
        ):
            raise ValueError(f"pitch_min ({self.pitch_min}) is above pitch_max ({self.pitch_max})")
        if (
            self.pitch_min is None
            and self.pitch_max is None
            and self.range_beats is None
            and self.tracks is None
        ):
            raise ValueError("pass at least one of pitch_min, pitch_max, range_beats, tracks")
        return self


class FoldToRangeOp(StrictModel):
    """Move notes by octaves into an instrument's playable range (libcantus fold_into_range)."""

    op: Literal["fold_to_range"] = Field(description="Operation name: 'fold_to_range'.")
    instrument: str = Field(
        json_schema_extra={"enum": list(FOLD_INSTRUMENTS)},
        description="Instrument whose range to fold into: " + ", ".join(FOLD_INSTRUMENTS) + ".",
    )
    tracks: list[TrackRef] | None = _tracks_field()


class MergeTracksOp(StrictModel):
    """Merge tracks into the first selected one."""

    op: Literal["merge_tracks"] = Field(description="Operation name: 'merge_tracks'.")
    tracks: list[TrackRef] | None = Field(
        default=None,
        min_length=2,
        description="Tracks to merge, at least two, all drum or all pitched; the result keeps the "
        "first one's name, channel and program (default: every pitched track).",
    )


class SplitByPitchOp(StrictModel):
    """Split one track into '<name> high' and '<name> low' at a pitch."""

    op: Literal["split_by_pitch"] = Field(description="Operation name: 'split_by_pitch'.")
    track: TrackRef = Field(description="The track to split: a name or a 0-based index.")
    split_pitch: int = Field(
        ge=1, le=127, description="Notes at or above this MIDI pitch go to the high part."
    )


class SetProgramOp(StrictModel):
    """Change a track's General MIDI program."""

    op: Literal["set_program"] = Field(description="Operation name: 'set_program'.")
    track: TrackRef = Field(description="The track to change: a name or a 0-based index.")
    program: int = Field(
        ge=0,
        le=127,
        description="General MIDI program 0-127 (0 = acoustic piano; see music_catalog).",
    )


class TransformOp(StrictModel):
    """Melodic inversion and/or retrograde."""

    op: Literal["transform"] = Field(description="Operation name: 'transform'.")
    kind: Literal["invert", "retrograde", "retrograde_invert"] = Field(
        description="'invert' mirrors pitches around the pivot, 'retrograde' reverses time, "
        "'retrograde_invert' does both."
    )
    pivot: int | None = Field(
        default=None,
        ge=0,
        le=127,
        description="MIDI pitch to mirror around (default: the track's first note).",
    )
    tracks: list[TrackRef] | None = _tracks_field()


class ArpeggiateOp(StrictModel):
    """Turn each chord into an arpeggio."""

    op: Literal["arpeggiate"] = Field(description="Operation name: 'arpeggiate'.")
    pattern: Literal["up", "down", "updown"] = Field(description="Order of the chord tones.")
    rate: str = Field(
        default="1/16", pattern=GRID_PATTERN, description=f"Step length, a {GRID_HELP}."
    )
    tracks: list[TrackRef] | None = _tracks_field()


class GrooveOp(StrictModel):
    """Impose the timing and velocity feel of another source (libcantus groove template)."""

    op: Literal["groove"] = Field(description="Operation name: 'groove'.")
    from_: SourceArg = Field(
        alias="from",
        description="Where the feel comes from: " + SOURCE_HELP + " Its time signature must "
        "match the edited score's.",
    )
    subdivision: str = Field(
        default="1/16",
        pattern=GROOVE_PATTERN,
        description="Grid the feel is read on: '1/4', '1/8', '1/16', '1/32', '1/64' or a triplet "
        "'1/8t', '1/16t', '1/32t' (default '1/16').",
    )
    tracks: list[TrackRef] | None = _tracks_field()


MidiOp = Annotated[
    TransposeOp
    | QuantizeOp
    | HumanizeOp
    | RetimeOp
    | SetTempoOp
    | VelocityOp
    | FilterOp
    | FoldToRangeOp
    | MergeTracksOp
    | SplitByPitchOp
    | SetProgramOp
    | TransformOp
    | ArpeggiateOp
    | GrooveOp,
    Field(discriminator="op"),
]


class MidiEditInput(SymbolicWriteArgs):
    """Arguments of midi_edit."""

    source: SourceArg = _SOURCE_FIELD
    ops: list[MidiOp] = Field(
        description="Operations applied in order, each an object with an 'op' name plus its "
        "fields. An empty list only converts the source to the output format."
    )


@dataclass
class _State:
    """The score being edited plus what the ops report."""

    score: Score
    warnings: list[str] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)

    def tracks_of(self, tool: str, selectors: list[TrackRef] | None, op: str) -> list[int]:
        """Resolved track indices, minus drum tracks for ops that do not apply to them."""
        picked = select_tracks(tool, self.score, selectors)
        if op in ("transpose", "transform", "arpeggiate", "fold_to_range"):
            drums = [i for i in picked if self.score.tracks[i].is_drum]
            if drums:
                names = ", ".join(f"'{self.score.tracks[i].name}'" for i in drums)
                self.warnings.append(f"{op} skipped the drum track {names}")
            picked = [i for i in picked if i not in drums]
        return picked

    def replace(self, new_notes: dict[int, list[Note]]) -> None:
        self.score = self.score.model_copy(
            update={
                "tracks": [
                    t.model_copy(update={"notes": new_notes[i]}) if i in new_notes else t
                    for i, t in enumerate(self.score.tracks)
                ]
            }
        )

    def record(self, op: str, indices: list[int] | None = None, **detail: Any) -> None:
        entry: dict[str, Any] = {"op": op}
        if indices is not None:
            entry["tracks"] = [self.score.tracks[i].name for i in indices]
        self.applied.append({**entry, **detail})


def _events(notes: list[Note]) -> list[dict[str, Any]]:
    return [n.model_dump(by_alias=True) for n in notes]


def _from_events(events: list[dict[str, Any]]) -> list[Note]:
    return sorted(
        (
            Note(
                pitch=int(e["pitch"]),
                start_beat=max(0.0, round(float(e["startBeat"]), 9)),
                duration_beat=float(e["durationBeat"]),
                velocity=min(127, max(1, round(e.get("velocity") or 96))),
            )
            for e in events
        ),
        key=lambda n: (n.start_beat, n.pitch),
    )


def _meter(score: Score) -> dict[str, int]:
    first = score.time_signatures[0]
    return {"numerator": first.numerator, "denominator": first.denominator}


def _library_error(where: str, exc: Exception) -> ToolError:
    return ToolError(f"midi_edit: {where}: {exc}. Check the value against the op's description.")


def _key_root(name: str, where: str) -> tuple[int, str]:
    try:
        parsed = cantus().parse_key_name(name)
    except Exception as exc:
        if not is_library_error(exc):
            raise
        raise _library_error(where, exc) from exc
    tonic = parsed["tonic"]
    return (_LETTER_PC[tonic["letter"]] + tonic["alter"]) % 12, parsed["mode"]


def _score_key(st: _State, where: str) -> dict[str, Any]:
    """The score's key as a libcantus key object, detected from its notes when it has none."""
    lc = cantus()
    if st.score.key:
        root, mode = _key_root(st.score.key, where)
        return dict(lc.major_key(root) if mode == "major" else lc.minor_key(root))
    events = [e for t in st.score.tracks if not t.is_drum for e in _events(t.notes)]
    if not events:
        raise ToolError(f"midi_edit: {where}: the score has no pitched notes to detect a key from.")
    best = lc.detect_key_from_notes(events)[0]["key"]
    st.warnings.append(
        f"{where}: the score has no key; used the key estimated from its notes "
        f"({_PC_NAMES[best['rootPc']]} {'minor' if best['modeMask12'] == 1453 else 'major'}), "
        "which can be wrong. Set 'key' in the score to be certain."
    )
    return dict(best)


def _shift_notes(where: str, notes: list[Note], shift: Any) -> list[Note]:
    out = []
    for n in notes:
        pitch = int(shift(n.pitch))
        if not 0 <= pitch <= 127:
            raise ToolError(
                f"midi_edit: {where}: pitch {n.pitch} would become {pitch}, outside 0-127. "
                "Use a smaller shift or select fewer tracks."
            )
        out.append(n.model_copy(update={"pitch": pitch}))
    return out


def _do_transpose(op: TransposeOp, st: _State, where: str) -> None:
    lc = cantus()
    idx = st.tracks_of("midi_edit", op.tracks, "transpose")
    steps: int | None = None
    if op.to_key is not None:
        target, _ = _key_root(op.to_key, where)
        source = _score_key(st, where)["rootPc"]
        shortest = (target - source) % 12
        steps = shortest - 12 if shortest > 6 else shortest
        label = f"to {op.to_key} ({steps:+d} semitones)"
    elif op.interval is not None:
        try:
            interval = lc.parse_interval(op.interval)
        except Exception as exc:
            if not is_library_error(exc):
                raise
            raise _library_error(where, exc) from exc
        if op.diatonic:
            sign = -1 if interval["descending"] else 1
            degrees = sign * (interval["number"] - 1)
            key = _score_key(st, where)
            new = {
                i: _shift_notes(
                    where,
                    st.score.tracks[i].notes,
                    lambda p, d=degrees, k=key: lc.shift_by_scale_degrees(p, d, k),
                )
                for i in idx
            }
            st.replace(new)
            if op.tracks is None and (st.score.key or st.score.chords):
                st.warnings.append(
                    f"{where}: diatonic shifts leave the key and chord labels unchanged"
                )
            st.record("transpose", idx, detail=f"{op.interval} diatonic ({degrees:+d} degrees)")
            return
        steps = interval["semitones"]
        label = f"{op.interval} ({steps:+d} semitones)"
    else:
        steps = op.semitones
        label = f"{steps:+d} semitones"
    assert steps is not None
    st.replace({i: _shift_notes(where, st.score.tracks[i].notes, lambda p: p + steps) for i in idx})
    # Key and chord labels follow only a whole-score shift.
    if op.tracks is None and steps != 0:
        update: dict[str, Any] = {}
        if op.to_key is not None:
            update["key"] = lc.format_key_name(lc.parse_key_name(op.to_key))
        elif st.score.key:
            parsed = lc.parse_key_name(st.score.key)
            update["key"] = lc.format_key_name(
                {"tonic": lc.transpose_note(parsed["tonic"], steps), "mode": parsed["mode"]}
            )
        if st.score.chords:
            update["chords"] = [
                c.model_copy(update={"symbol": lc.transpose_chord_symbol(c.symbol, steps)})
                for c in st.score.chords
            ]
        st.score = st.score.model_copy(update=update)
    st.record("transpose", idx, detail=label)


def _do_filter(op: FilterOp, st: _State, where: str) -> None:
    keep = select_tracks("midi_edit", st.score, op.tracks)
    lo = op.pitch_min if op.pitch_min is not None else 0
    hi = op.pitch_max if op.pitch_max is not None else 127
    start, end = (
        (op.range_beats.start_beat, op.range_beats.end_beat) if op.range_beats else (0.0, math.inf)
    )
    before = sum(len(st.score.tracks[i].notes) for i in keep)
    tracks = [
        st.score.tracks[i].model_copy(
            update={
                "notes": [
                    n
                    for n in st.score.tracks[i].notes
                    if lo <= n.pitch <= hi and start <= n.start_beat < end
                ]
            }
        )
        for i in keep
    ]
    st.score = st.score.model_copy(update={"tracks": tracks})
    after = sum(len(t.notes) for t in tracks)
    st.record("filter", keep, detail=f"kept {after} of {before} notes")


def _single_track(st: _State, ref: TrackRef, where: str) -> int:
    hits = select_tracks("midi_edit", st.score, [ref])
    if len(hits) != 1:
        raise ToolError(
            f"midi_edit: {where}: the name '{ref}' matches {len(hits)} tracks. Pass the 0-based "
            "index of the one you mean."
        )
    return hits[0]


def _do_groove(op: GrooveOp, st: _State, where: str) -> None:
    lc = cantus()
    donor = load_source("midi_edit", op.from_)
    ts, donor_ts = _meter(st.score), _meter(donor)
    if ts != donor_ts:
        raise ToolError(
            f"midi_edit: {where}: the groove source is in {donor_ts['numerator']}/"
            f"{donor_ts['denominator']} but the score is in {ts['numerator']}/{ts['denominator']}. "
            "Use a groove source in the same time signature."
        )
    donor_events = [e for t in donor.tracks for e in _events(t.notes)]
    if not donor_events:
        raise ToolError(f"midi_edit: {where}: the groove source has no notes. Pass one with notes.")
    steps = round(1.0 / parse_grid("midi_edit", op.subdivision))
    template = lc.extract_groove_template(donor_events, ts, steps)
    idx = st.tracks_of("midi_edit", op.tracks, "groove")
    st.replace(
        {
            i: _from_events(
                lc.apply_groove_template(_events(st.score.tracks[i].notes), template, ts)
            )
            for i in idx
        }
    )
    st.record("groove", idx, detail=f"feel of the source on a {op.subdivision} grid")


def _apply(op: Any, st: _State, where: str) -> None:
    """Apply one op to ``st.score``."""
    lc = cantus()
    if isinstance(op, TransposeOp):
        _do_transpose(op, st, where)
    elif isinstance(op, QuantizeOp):
        grid = parse_grid("midi_edit", op.grid)
        idx = st.tracks_of("midi_edit", op.tracks, "quantize")
        st.replace(
            {i: quantize(st.score.tracks[i].notes, grid, op.strength, op.swing) for i in idx}
        )
        st.record("quantize", idx, detail=f"grid {op.grid}, strength {_fmt(op.strength)}")
    elif isinstance(op, HumanizeOp):
        ts = _meter(st.score)
        idx = st.tracks_of("midi_edit", op.tracks, "humanize")
        out: dict[int, list[Note]] = {}
        for i in idx:
            track = st.score.tracks[i]
            moved = lc.humanize(
                _events(track.notes),
                ts=ts,
                timing=op.timing,
                velocity=op.velocity,
                ctx={"seed": op.seed},
                part=f"{track.name}#{i}",
            )
            out[i] = _from_events(moved)
        st.replace(out)
        st.record("humanize", idx, detail=f"timing +-{_fmt(op.timing)} beat, seed {op.seed}")
    elif isinstance(op, RetimeOp):
        st.score = retime(st.score, op.factor)
        st.record("retime", detail=f"x{_fmt(op.factor)}")
    elif isinstance(op, SetTempoOp):
        st.score = st.score.model_copy(
            update={"tempo": [st.score.tempo[0].model_copy(update={"bpm": op.bpm})]}
        )
        st.record("set_tempo", detail=f"{_fmt(op.bpm)} BPM")
    elif isinstance(op, VelocityOp):
        mode, value = (
            ("scale", op.scale)
            if op.scale is not None
            else ("set", op.set)
            if op.set is not None
            else ("compress", op.compress)
        )
        assert value is not None
        idx = st.tracks_of("midi_edit", op.tracks, "velocity")
        st.replace({i: velocity(st.score.tracks[i].notes, mode, float(value)) for i in idx})  # type: ignore[arg-type]
        st.record("velocity", idx, detail=f"{mode} {_fmt(float(value))}")
    elif isinstance(op, FilterOp):
        _do_filter(op, st, where)
    elif isinstance(op, FoldToRangeOp):
        if op.instrument not in FOLD_INSTRUMENTS:
            raise ToolError(
                f"midi_edit: {where}: unknown instrument '{op.instrument}'; use one of "
                f"{', '.join(FOLD_INSTRUMENTS)}."
            )
        profile = instrument_profile("midi_edit", op.instrument)
        idx = st.tracks_of("midi_edit", op.tracks, "fold_to_range")
        st.replace(
            {
                i: _shift_notes(
                    where,
                    st.score.tracks[i].notes,
                    lambda p: lc.fold_into_range(p, profile),
                )
                for i in idx
            }
        )
        st.record("fold_to_range", idx, detail=f"into the {op.instrument} range")
    elif isinstance(op, MergeTracksOp):
        picked = None if op.tracks is None else select_tracks("midi_edit", st.score, op.tracks)
        st.score = merge_tracks("midi_edit", st.score, picked)
        st.record("merge_tracks", picked)
    elif isinstance(op, SplitByPitchOp):
        i = _single_track(st, op.track, where)
        st.score = split_by_pitch("midi_edit", st.score, i, op.split_pitch)
        st.record("split_by_pitch", [i], detail=f"at pitch {op.split_pitch}")
    elif isinstance(op, SetProgramOp):
        i = _single_track(st, op.track, where)
        tracks = list(st.score.tracks)
        tracks[i] = tracks[i].model_copy(update={"program": op.program})
        st.score = st.score.model_copy(update={"tracks": tracks})
        st.record(
            "set_program",
            [i],
            detail=f"{op.program} ({libsonare.Project.gm_instrument_name(op.program)})",
        )
    elif isinstance(op, TransformOp):
        idx = st.tracks_of("midi_edit", op.tracks, "transform")
        st.replace(
            {i: transform("midi_edit", st.score.tracks[i].notes, op.kind, op.pivot) for i in idx}
        )
        st.record("transform", idx, detail=op.kind)
    elif isinstance(op, ArpeggiateOp):
        rate = parse_grid("midi_edit", op.rate)
        idx = st.tracks_of("midi_edit", op.tracks, "arpeggiate")
        st.replace({i: arpeggiate(st.score.tracks[i].notes, op.pattern, rate) for i in idx})
        st.record("arpeggiate", idx, detail=f"{op.pattern} at {op.rate}")
    elif isinstance(op, GrooveOp):
        _do_groove(op, st, where)


def _apply_all(score: Score, ops: list[Any], ctx: ToolContext) -> _State:
    st = _State(score)
    report = jobs.thread_progress(ctx, 0.1, 0.8)
    for n, op in enumerate(ops):
        if ctx.cancelled():
            break
        report(n / max(len(ops), 1), op.op)
        where = f"ops[{n}] ({op.op})"
        try:
            _apply(op, st, where)
        except ToolError:
            raise
        except Exception as exc:
            if not is_library_error(exc):
                raise
            raise _library_error(where, exc) from exc
    return st


async def _edit(args: MidiEditInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(args.source)
    await ctx.progress(0.0, "loading")
    score = await jobs.run_blocking(load_source, ctx.tool, args.source, ctx=ctx)
    notes_before = sum(len(t.notes) for t in score.tracks)
    st = await jobs.run_blocking(_apply_all, score, list(args.ops), ctx, ctx=ctx)
    await ctx.progress(0.85, "writing")
    names = list(dict.fromkeys(a["op"] for a in st.applied))[:3]
    files = await jobs.run_blocking(
        write_score_outputs,
        ctx.tool,
        st.score,
        args,
        stem=ctx.stem,
        tag=output_tag(ctx.tool, *names),
        default_kind="midi" if _is_midi_path(args.source) else "score",
        ctx=ctx,
    )
    notes_after = sum(len(t.notes) for t in st.score.tracks)
    verb = "would write" if args.dry_run else "wrote"
    done = ", ".join(a["op"] for a in st.applied) or "no ops (format conversion only)"
    data: dict[str, Any] = {
        "summary": (
            f"Applied {done}; {verb} {files[0]['path']} with {_describe(st.score)} "
            f"(notes {notes_before} -> {notes_after})."
        ),
        "applied": st.applied,
        "notes_before": notes_before,
        "notes_after": notes_after,
        "tracks": _track_rows(st.score, list(range(len(st.score.tracks))), "concise"),
        "files": files,
    }
    if notes_after == 0:
        st.warnings.append("the edited score has no notes")
    if st.warnings:
        data["warnings"] = st.warnings
    return ToolResult(data)


# --- midi_render -----------------------------------------------------------------------


class MidiRenderInput(AudioWriteArgs):
    """Arguments of midi_render."""

    source: SourceArg = _SOURCE_FIELD
    instruments: dict[str, str] = Field(
        default_factory=lambda: {"*": GM},
        description="Instrument per track: a map from track name (or '*' for all other tracks) "
        "to 'gm' (the track's General MIDI program; GM drum kit on channel 10) or a synth "
        "preset name (see music_catalog kind 'synth_presets'). Default: every track 'gm'.",
    )
    soundfont: str | None = Field(
        default=None,
        description="Path of an .sf2 SoundFont played by every track instead of the built-in "
        "synth (cannot be combined with synth presets in 'instruments').",
    )
    sample_rate: int | None = Field(
        default=48000,
        ge=MIN_SAMPLE_RATE,
        le=MAX_SAMPLE_RATE,
        description="Render and output sample rate in Hz (default 48000; opus is always 48000).",
    )
    tail_seconds: float = Field(
        default=2.0,
        ge=0,
        le=MAX_TAIL_SECONDS,
        allow_inf_nan=False,
        description="Silence-padded decay time after the last note ends, in seconds (default 2).",
    )


def _resolve_instruments(score: Score, chosen: dict[str, str]) -> list[dict[str, str]]:
    return [
        {"track": t.name, "instrument": chosen.get(t.name, chosen.get("*", GM))}
        for t in score.tracks
    ]


async def _render(args: MidiRenderInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(args.source)
    rate = args.sample_rate or 48000
    score = await jobs.run_blocking(load_source, ctx.tool, args.source, ctx=ctx)
    soundfont = resolve_input(ctx.tool, args.soundfont) if args.soundfont else None
    if score.end_beat <= 0:
        raise ToolError(f"{ctx.tool}: the score has no notes to render. Pass a score with notes.")
    seconds = float(beats_to_seconds(score.tempo, score.end_beat)) + args.tail_seconds
    if seconds > max_heavy_seconds():
        raise ToolError(
            f"{ctx.tool}: the score renders to {seconds:.0f} s, over the "
            f"{max_heavy_seconds():.0f} s limit. "
            "Edit it shorter first (midi_edit filter with range_beats)."
        )
    tag = output_tag(ctx.tool)
    used = _resolve_instruments(score, args.instruments)
    warnings: list[str] = []
    if args.dry_run:
        plan = plan_audio_output(
            ctx.tool,
            args,
            sample_rate=rate,
            channels=2,
            frames=math.ceil(seconds * rate),
            source=None,
            stem=ctx.stem,
            tag=tag,
        )
        warnings.extend(plan.pop("warnings"))
        entry = plan
    else:
        await ctx.progress(0.05, "rendering")
        audio = await jobs.run_blocking(
            render_audio,
            ctx.tool,
            score,
            args.instruments,
            rate,
            args.tail_seconds,
            soundfont,
            ctx=ctx,
        )
        await ctx.progress(0.8, "encoding")
        peak = float(np.max(np.abs(audio))) if audio.size else 0.0
        if peak < 1e-4:
            warnings.append(
                "the rendered audio is silent; check that the instruments can play these notes"
            )
        elif peak > 1.0:
            warnings.append(f"the render peaks at {20 * math.log10(peak):.1f} dBFS and will clip")
        entry = await jobs.run_blocking(
            write_audio_output,
            ctx.tool,
            args,
            audio,
            rate,
            source=None,
            stem=ctx.stem,
            tag=tag,
            warnings=warnings,
            ctx=ctx,
        )
    verb = "Would render" if args.dry_run else "Rendered"
    data: dict[str, Any] = {
        "summary": (
            f"{verb} {_describe(score)} to {entry['path']} ({seconds:.2f} s at {rate} Hz, "
            f"{'SoundFont ' + Path(args.soundfont).name if args.soundfont else 'built-in synth'})."
        ),
        "duration_seconds": round(seconds, 3),
        "sample_rate": rate,
        "instruments": used,
        "files": [entry],
    }
    if warnings:
        data["warnings"] = warnings
    return ToolResult(data)


# --- registry --------------------------------------------------------------------------


def _read_probe(fx: Fixtures) -> dict[str, Any]:
    return {"source": _probe_notes(1500), "detail": "full", "limit": MAX_LIMIT}


def _write_probe(fx: Fixtures) -> dict[str, Any]:
    score = {"tracks": [{"name": "lead", "program": 80, "notes": _probe_notes(64)}]}
    return {"score": score, "dry_run": True}


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "source": str(fx.smf_two_tracks),
        "ops": [
            {"op": "transpose", "semitones": 2},
            {"op": "quantize", "grid": "1/8"},
            {"op": "humanize", "seed": 1},
            {"op": "velocity", "scale": 0.9},
        ],
        "dry_run": True,
    }


def _render_probe(fx: Fixtures) -> dict[str, Any]:
    return {"source": str(fx.smf_two_tracks), "dry_run": True}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="midi_read",
            title="Read a MIDI file or score",
            description=(
                "Lists what is inside a Standard MIDI File or score JSON: tracks with channel, "
                "General MIDI instrument, note count and pitch range, the tempo (BPM) map, time "
                "signatures, key, length in beats and seconds, and a paged piano-roll note table. "
                "Use it to inspect a .mid file before editing, transposing or rendering it, or to "
                "check what another tool wrote. Not for audio files (use audio_analyze or "
                "audio_transcribe) and not for changing the music (use midi_edit). Example: "
                '{"source": "song.mid", "detail": "full", "range_beats": {"start_beat": 0, '
                '"end_beat": 16}}.'
            ),
            input_model=MidiReadInput,
            handler=_read,
            read_only=True,
            truncatable=("notes", "chords"),
            budget_probe=_read_probe,
        ),
        ToolDef(
            name="midi_write",
            title="Write a score to MIDI or JSON",
            description=(
                "Writes a score JSON (inline or from a .json file) as a Standard MIDI File or as a "
                "normalized score JSON, chosen by the output extension (.mid or .json). Use it to "
                "turn notes you composed or received as JSON into a playable .mid file. Not for "
                "changing the music (use midi_edit) and not for generating music (use "
                "midi_compose); to convert an existing .mid to JSON call midi_edit with ops []. "
                'Example: {"score": {"tracks": [{"name": "lead", "program": 80, "notes": '
                '[{"pitch": 60, "startBeat": 0, "durationBeat": 1}]}]}, "output": "lead.mid"}.'
            ),
            input_model=MidiWriteInput,
            handler=_write,
            read_only=False,
            truncatable=("tracks",),
            budget_probe=_write_probe,
        ),
        ToolDef(
            name="midi_edit",
            title="Edit MIDI notes and tempo",
            description=(
                "Transforms a MIDI file or score with an ordered list of operations: transpose "
                "(semitones, interval, or to a key), quantize with swing, humanize, retime, set "
                "tempo (BPM), change velocity, filter notes, fold into an instrument range, merge "
                "or split tracks, set the GM program, invert or reverse, arpeggiate, and apply the "
                "groove of another file. Use it for any change to existing notes; operations "
                "without a 'tracks' selector apply to every track and drums are skipped by "
                "transpose, transform and arpeggiate. Not for reading (use midi_read) or for "
                "making audio (use midi_render). Example: "
                '{"source": "song.mid", "ops": [{"op": "transpose", "semitones": -2}, '
                '{"op": "quantize", "grid": "1/16", "strength": 0.8}]}.'
            ),
            input_model=MidiEditInput,
            handler=_edit,
            read_only=False,
            truncatable=("tracks",),
            budget_probe=_edit_probe,
        ),
        ToolDef(
            name="midi_render",
            title="Render MIDI to audio",
            description=(
                "Renders a MIDI file or score to an audio file with the built-in General MIDI "
                "synth, a synth preset per track, or an .sf2 SoundFont, including a decay tail "
                "after the last note. Use it to hear a MIDI arrangement as wav, flac or mp3, or to "
                "get audio that audio_analyze, audio_master or audio_mix can process. Not for "
                "reading the notes (use midi_read) and not for editing them (use midi_edit); "
                "audio_play plays an existing file. Example: "
                '{"source": "song.mid", "instruments": {"*": "gm", "lead": "warm-pad"}, '
                '"format": "wav"}.'
            ),
            input_model=MidiRenderInput,
            handler=_render,
            read_only=False,
            truncatable=("instruments",),
            budget_probe=_render_probe,
        ),
    ]
