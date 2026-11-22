"""MIDI tools: midi_read, midi_write and midi_edit.

Notes are read from, and written back to, a libsonare Project: a .mid file is imported into a
scratch Project, a project file is loaded as it is, and inline tracks are plain data. Reading
the notes of a file needs ``Project.midi_events``; where this libsonare lacks it the call is
refused naming the entry. Positions are quarter notes (PPQ); ``*_sec`` twins appear when this
libsonare converts PPQ to seconds. A note is ``{pitch, start_ppq, length_ppq, velocity,
channel}`` and the edit ops are pure transforms over those rows (libcantus for humanize,
groove, key-aware shifts and range folding). Editing a project rewrites one MIDI clip per
track in place (or into ``output``); editing a .mid or inline tracks writes a new .mid. Ops
that change tracks, programs or the tempo map rebuild a .mid from its notes and are refused on
a project, whose tracks belong to project_edit.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import libcantus
import libsonare
from pydantic import Field, model_validator

from ..core import jobs, paths
from ..core.catalog import PLAYABILITY_PROFILES, cantus, instrument_profile
from ..core.errors import ToolError, unknown_name_message
from ..core.project import (
    PROJECT_SUFFIX,
    LoadedProject,
    MidiPart,
    core_tempo,
    inline_parts,
    load,
    notes,
    read_tempo,
    read_time_signatures,
    reference_kind,
    replace_notes,
    save,
    summary,
)
from ..core.project import smf_bytes as core_smf_bytes
from ..core.schema import (
    DEFAULT_VELOCITY,
    DRUM_CHANNEL,
    DetailArgs,
    Fixtures,
    InlineSource,
    InlineTrack,
    PpqRange,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

READ = "midi_read"
WRITE = "midi_write"
EDIT = "midi_edit"

MAX_OFFSET = 2**31 - 1
MAX_LIMIT = 1000
MAX_SEED = 0xFFFFFFFF
MAX_OPS = 64
DEFAULT_LIMIT = 200
DEFAULT_TEMPO_BPM = 120.0
GRID_PATTERN = r"^1/(1|2|4|8|16|32|64)[t.]?$"
GROOVE_PATTERN = r"^1/(4|8|16|32|64)$|^1/(8|16|32)t$"
INTERVAL_PATTERN = r"^-?(?:P|M|m|AA|A|dd|d)[1-9][0-9]*$"
FOLD_INSTRUMENTS = tuple(n for n in PLAYABILITY_PROFILES if n != "drums")
_PC_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_LETTER_PC = (0, 2, 4, 5, 7, 9, 11)
_GRID = re.compile(r"^1/(1|2|4|8|16|32|64)([t.]?)$")
_PITCHED_OPS = ("transpose", "transform", "arpeggiate", "foldToRange", "splitByPitch", "setProgram")
# Ops that change tracks or maps: a .mid is rebuilt from its notes, a project is refused.
_STRUCTURE_OPS = ("mergeTracks", "splitByPitch", "retime", "setTempo", "setProgram")
MINOR_MASK = 1453

NAMING_ALLOW: dict[str, str] = {
    "pitch_min": "lowest MIDI note number to keep",
    "pitch_max": "highest MIDI note number to keep",
    "pivot": "MIDI note number the inversion mirrors around",
    "bar": "1-based bar number, a position index",
    "beat": "1-based beat number inside the bar, a position index",
    "pitch_low": "lowest MIDI note number of a track",
    "pitch_high": "highest MIDI note number of a track",
    "velocity_min": "lowest MIDI velocity of a track",
    "velocity_max": "highest MIDI velocity of a track",
    "velocity_mean": "mean MIDI velocity of a track",
}

SOURCE_HELP = (
    "A .mid/.midi file path, a project file path (.sonare.json) or inline tracks "
    "[{name?, program?, channel?, is_drum?, notes: [{pitch, start_ppq, length_ppq, "
    "velocity}]}]. Track ids of a file are the core's (1, 2, ...); inline tracks count from 1."
)
TRACK_HELP = "Track to use: its id (integer from 1) or its unique name. Omit for every track."


# --- inline tracks ----------------------------------------------------------------------


Source = InlineSource
TrackRef = int | str


class TempoSegment(StrictModel):
    """One tempo segment."""

    start_ppq: float = Field(ge=0, description="Start in quarter notes; the first must be 0.")
    tempo_bpm: float = Field(gt=0, le=1000, description="Quarter notes per minute.")
    end_tempo_bpm: float | None = Field(
        default=None, gt=0, le=1000, description="Tempo at the segment end for a ramp."
    )


class MeterSegment(StrictModel):
    """One time-signature segment."""

    start_ppq: float = Field(ge=0, description="Start in quarter notes; the first must be 0.")
    numerator: int = Field(ge=1, le=32, description="Beats per bar (1-32).")
    denominator: int = Field(description="Beat unit: 1, 2, 4, 8, 16 or 32.")

    @model_validator(mode="after")
    def _unit(self) -> MeterSegment:
        if self.denominator not in (1, 2, 4, 8, 16, 32):
            raise ValueError(f"denominator {self.denominator} must be 1, 2, 4, 8, 16 or 32")
        return self


# --- the in-memory piece ----------------------------------------------------------------


@dataclass
class Part:
    """One track's notes; ``id`` is the core track id (inline tracks count from 1)."""

    id: int
    name: str
    program: int | None
    notes: list[dict[str, Any]]

    @property
    def channel(self) -> int:
        return int(self.notes[0]["channel"]) if self.notes else 0

    @property
    def is_drum(self) -> bool:
        return bool(self.notes) and all(n["channel"] == DRUM_CHANNEL for n in self.notes)


@dataclass
class Piece:
    """A source's tracks, maps and (for files) the Project holding them."""

    kind: Literal["inline", "midi", "project"]
    stem: str
    parts: list[Part]
    tempo: list[dict[str, float]]
    meter: list[dict[str, float | int]]
    project: libsonare.Project | None = None
    loaded: LoadedProject | None = None
    warnings: list[str] = field(default_factory=list)

    def pick(self, tool: str, ref: TrackRef | None) -> list[Part]:
        """The parts ``ref`` names (all parts for ``None``)."""
        if ref is None:
            return list(self.parts)
        if isinstance(ref, int):
            hits = [p for p in self.parts if p.id == ref]
            if not hits:
                ids = ", ".join(str(p.id) for p in self.parts)
                raise ToolError(
                    f"{tool}: there is no track with id {ref}. Pass one of the ids {ids}, or a "
                    "track name."
                )
            return hits
        hits = [p for p in self.parts if p.name == ref]
        if not hits:
            raise ToolError(
                f"{tool}: "
                + unknown_name_message("track", ref, [p.name for p in self.parts])
                + ". Pass a name from the file or a track id."
            )
        if len(hits) > 1:
            ids = ", ".join(str(p.id) for p in hits)
            raise ToolError(
                f"{tool}: the name '{ref}' matches several tracks (ids {ids}). Pass the id."
            )
        return hits


def _inline_parts(tool: str, tracks: Sequence[InlineTrack]) -> list[Part]:
    return [
        Part(index, p.name, p.program, p.notes)
        for index, p in enumerate(inline_parts(tool, tracks), start=1)
    ]


def _project_parts(tool: str, project: libsonare.Project) -> list[Part]:
    midi_clips = {c.track_id for c in project.clips() if c.source_kind == "midi"}
    wanted = [t for t in project.tracks() if t.kind == "midi" or t.id in midi_clips]
    programs: dict[int, int | None] = {}
    if wanted:
        rows = summary(project)["tracks"]
        programs = {r["id"]: r.get("instrument", {}).get("program") for r in rows}
    return [
        Part(
            t.id,
            t.name or f"track {t.id}",
            programs.get(t.id),
            [dict(n) for n in notes(tool, project, t.id)],
        )
        for t in wanted
    ]


def load_piece(tool: str, source: Source) -> Piece:
    """Read ``source`` (file path or inline tracks) into a :class:`Piece`."""
    if not isinstance(source, str):
        parts = _inline_parts(tool, source)
        tempo = [{"start_ppq": 0.0, "tempo_bpm": DEFAULT_TEMPO_BPM}]
        meter: list[dict[str, float | int]] = [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}]
        return Piece("inline", "inline", parts, tempo, meter)
    kind, path = reference_kind(tool, source)
    if kind == "audio":
        raise ToolError(
            f"{tool}: {path.name} is an audio file. Pass a .mid file, a project file or inline "
            "tracks; audio_transcribe turns audio into a .mid."
        )
    loaded: LoadedProject | None = None
    if kind == "midi":
        project = libsonare.Project()
        project.import_smf(path.read_bytes())
        stem, warnings = path.stem, []
    else:
        loaded = load(tool, path)
        project, warnings = loaded.project, list(loaded.warnings)
        stem = path.name.removesuffix(PROJECT_SUFFIX)
    parts = _project_parts(tool, project)
    tempo, meter = read_tempo(project), read_time_signatures(project)
    if not tempo:
        tempo = [{"start_ppq": 0.0, "tempo_bpm": DEFAULT_TEMPO_BPM}]
    if not meter:
        meter = [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}]
    return Piece(kind, stem, parts, tempo, meter, project, loaded, warnings)


def smf_bytes(
    parts: Sequence[Part],
    tempo: Sequence[dict[str, float]],
    meter: Sequence[dict[str, float | int]],
) -> bytes:
    """A Standard MIDI File with one MIDI clip per part."""
    return core_smf_bytes(
        [MidiPart(p.name, p.channel, p.program, p.notes) for p in parts], tempo, meter
    )


# --- shared summaries -------------------------------------------------------------------


def _pitch_name(pitch: int) -> str:
    return f"{_PC_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _seconds_fn(tempo: Sequence[dict[str, float]]) -> Callable[[float], float] | None:
    """PPQ to seconds through the tempo map, or ``None`` where this libsonare cannot."""
    scratch = libsonare.Project()
    convert = getattr(scratch, "ppq_to_seconds", None)
    if convert is None:
        return None
    scratch.set_tempo_segments(core_tempo(tempo))
    return convert


def _bar_beat(meter: Sequence[dict[str, float | int]], ppq: float) -> tuple[int, float]:
    """1-based bar and 1-based beat in the meter's own unit (the 3 of 6/8 is an eighth)."""
    bars_before = 0.0
    for k, sig in enumerate(meter):
        bar = float(sig["numerator"]) * 4.0 / float(sig["denominator"])
        nxt = float(meter[k + 1]["start_ppq"]) if k + 1 < len(meter) else math.inf
        if ppq < nxt - 1e-9:
            into = (ppq - float(sig["start_ppq"])) / bar
            whole = math.floor(into + 1e-9)
            rest = (into - whole) * bar
            return int(bars_before + whole) + 1, round(
                1.0 + rest * float(sig["denominator"]) / 4.0, 4
            )
        bars_before += (nxt - float(sig["start_ppq"])) / bar
    return 1, 1.0


def _gm_name(part: Part) -> str | None:
    if part.is_drum:
        return "GM drum kit"
    if part.program is None:
        return None
    return libsonare.Project.gm_instrument_name(part.program) or f"program {part.program}"


def _track_rows(parts: Sequence[Part], full: bool) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for p in parts:
        row: dict[str, Any] = {
            "id": p.id,
            "name": p.name,
            "channel": p.channel,
            "program": p.program,
            "program_name": _gm_name(p),
            "is_drum": p.is_drum,
            "n_notes": len(p.notes),
        }
        if p.notes:
            pitches = [n["pitch"] for n in p.notes]
            row["pitch_low"], row["pitch_high"] = min(pitches), max(pitches)
            row["start_ppq"] = min(n["start_ppq"] for n in p.notes)
            row["end_ppq"] = max(n["start_ppq"] + n["length_ppq"] for n in p.notes)
            if full:
                vel = [n["velocity"] for n in p.notes]
                row["velocity_min"], row["velocity_max"] = min(vel), max(vel)
                row["velocity_mean"] = round(sum(vel) / len(vel), 1)
        rows.append(row)
    return rows


def _end_ppq(parts: Sequence[Part]) -> float:
    return max((n["start_ppq"] + n["length_ppq"] for p in parts for n in p.notes), default=0.0)


def _describe(parts: Sequence[Part]) -> str:
    n = sum(len(p.notes) for p in parts)
    return f"{len(parts)} tracks, {n} notes, {_fmt(_end_ppq(parts))} quarter notes"


def _page(
    items: list[Any], offset: int, limit: int, field_name: str, truncated: list[dict[str, Any]]
) -> list[Any]:
    """The ``offset``/``limit`` slice, recording a cursor or the total when it is partial."""
    page = items[offset : offset + limit]
    record: dict[str, Any] = {"field": field_name, "returned": len(page), "total": len(items)}
    if offset + len(page) < len(items):
        truncated.append({**record, "next_offset": offset + len(page)})
    elif offset > 0 and not page:
        truncated.append(record)
    return page


def _summary_first(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    out = {"summary": data.pop("summary"), **data}
    if warnings:
        out["warnings"] = warnings
    return out


# --- midi_read --------------------------------------------------------------------------


class MidiReadInput(DetailArgs):
    """Arguments of midi_read."""

    source: Source = Field(description=SOURCE_HELP)
    track: TrackRef | None = Field(default=None, description=TRACK_HELP)
    range: PpqRange | None = Field(
        default=None,
        description="Only list notes starting inside this window (quarter notes). Omit for all.",
    )
    offset: int = Field(
        default=0, ge=0, le=MAX_OFFSET, description="Index of the first note row to return."
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum number of note rows to return (1-1000, default 200).",
    )


async def _read(args: MidiReadInput, ctx: ToolContext) -> ToolResult:
    piece = await jobs.run_blocking(load_piece, ctx.tool, args.source, ctx=ctx)
    if isinstance(args.source, str):
        ctx.stem = piece.stem
    picked = piece.pick(ctx.tool, args.track)
    full = args.detail == "full"
    low, high = (args.range.start_ppq, args.range.end_ppq) if args.range else (0.0, math.inf)
    rows = sorted(
        ({"track": p.id, **n} for p in picked for n in p.notes if low <= n["start_ppq"] < high),
        key=lambda r: (r["start_ppq"], r["track"], r["pitch"]),
    )
    warnings = list(piece.warnings)
    truncated: list[dict[str, Any]] = []
    page = _page(rows, args.offset, args.limit, "notes", truncated)
    to_sec = _seconds_fn(piece.tempo)
    if to_sec is None:
        warnings.append(
            "*_sec positions omitted: needs libsonare Project.ppq_to_seconds, which this "
            "libsonare does not provide"
        )
    drums = {p.id for p in picked if p.is_drum}
    for row in page:
        if full:
            bar, beat = _bar_beat(piece.meter, row["start_ppq"])
            row["name"] = (
                libsonare.Project.gm_drum_name(row["pitch"]) if row["track"] in drums else None
            ) or _pitch_name(row["pitch"])
            row["bar"], row["beat"] = bar, beat
        if to_sec is not None and full:
            row["start_sec"] = round(float(to_sec(row["start_ppq"])), 4)
    end = _end_ppq(picked)
    tempo = [dict(t) for t in piece.tempo]
    meter = [dict(m) for m in piece.meter]
    if to_sec is not None:
        for row in [*tempo, *meter]:
            row["start_sec"] = round(float(to_sec(row["start_ppq"])), 4)
    bpms = sorted({t["tempo_bpm"] for t in piece.tempo})
    text = (
        f"{piece.kind.capitalize()} with {_describe(picked)}, tempo "
        + (_fmt(bpms[0]) if len(bpms) == 1 else f"{_fmt(bpms[0])}-{_fmt(bpms[-1])}")
        + " BPM, meter "
        + ", ".join(f"{m['numerator']}/{m['denominator']}" for m in piece.meter)
        + "."
    )
    if args.range or args.offset or truncated:
        text += f" Listing {len(page)} of {len(rows)} matching notes from row {args.offset}."
    data: dict[str, Any] = {
        "summary": text,
        "source_kind": piece.kind,
        "length_ppq": end,
        "tracks": _track_rows(picked, full),
        "tempo": tempo,
        "time_signatures": meter,
        "n_notes_total": len(rows),
        "notes": page,
    }
    if to_sec is not None:
        data["length_sec"] = round(float(to_sec(end)), 4)
    if truncated:
        data["truncated"] = truncated
    return ToolResult(_summary_first(data, warnings))


def _probe_notes(count: int) -> list[dict[str, Any]]:
    return [
        {
            "pitch": 36 + (i * 7) % 48,
            "start_ppq": i * 0.25,
            "length_ppq": 0.25,
            "velocity": 60 + i % 60,
        }
        for i in range(count)
    ]


def _read_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [{"name": "lead", "program": 80, "notes": _probe_notes(1500)}]
    return {"source": tracks, "detail": "full", "limit": MAX_LIMIT}


# --- midi_write -------------------------------------------------------------------------


class _OutputArgs(DetailArgs):
    """Output arguments shared by the tools that write a .mid file."""

    output: str | None = Field(
        default=None,
        description="Output .mid path. Omit to auto-name a file in the output directory.",
    )
    overwrite: bool = Field(
        default=False, description="Replace an existing file at 'output' (default false)."
    )
    dry_run: bool = Field(
        default=False, description="Report what would be written, with the planned path, only."
    )


def _check_mid_name(output: str | None) -> None:
    if output is not None and Path(output).suffix.lower() not in (".mid", ".midi"):
        raise ValueError(f"output '{output}' must end in .mid; change the extension")


class MidiWriteInput(_OutputArgs):
    """Arguments of midi_write."""

    source: Source = Field(
        description="What to write: inline tracks, or a project file (its tracks and tempo map "
        "are exported). " + SOURCE_HELP
    )
    tempo_segments: list[TempoSegment] | None = Field(
        default=None,
        min_length=1,
        description="Tempo map for inline tracks (default: constant 120 BPM). Not for a project "
        "source, which carries its own.",
    )
    time_signatures: list[MeterSegment] | None = Field(
        default=None,
        min_length=1,
        description="Time signatures for inline tracks (default: 4/4). Not for a project source.",
    )

    @model_validator(mode="after")
    def _maps(self) -> MidiWriteInput:
        _check_mid_name(self.output)
        for name in ("tempo_segments", "time_signatures"):
            rows = getattr(self, name)
            if rows is not None and rows[0].start_ppq != 0:
                raise ValueError(f"the first of {name} must start at start_ppq 0")
        return self


def _write_target(tool: str, args: _OutputArgs, stem: str, tag: str) -> paths.OutputPath:
    return paths.resolve_output(
        tool,
        args.output,
        stem=stem,
        tag=tag,
        ext="mid",
        overwrite=args.overwrite,
        reserve=not args.dry_run,
    )


def _write_bytes(tool: str, target: paths.OutputPath, data: bytes) -> None:
    def write(tmp: Path) -> None:
        tmp.write_bytes(data)

    paths.atomic_write(tool, target, write)


def _validate_maps(args: MidiWriteInput) -> None:
    if not isinstance(args.source, list):
        if args.tempo_segments is not None or args.time_signatures is not None:
            raise ToolError(
                f"{WRITE}: tempo_segments and time_signatures apply to inline tracks only; a "
                "project source carries its own maps. Drop them, or change the tempo with "
                "project_edit first."
            )
        if reference_kind(WRITE, args.source)[0] != "project":
            raise ToolError(
                f"{WRITE}: a path source must be a project file (.sonare.json). To change a "
                ".mid file use midi_edit; to write notes pass them inline."
            )


def _write_blocking(args: MidiWriteInput) -> tuple[bytes, str, list[dict[str, Any]]]:
    """The file bytes, a description of what they hold, and its track rows."""
    if isinstance(args.source, list):
        parts = _inline_parts(WRITE, args.source)
        tempo = (
            [t.model_dump(exclude_none=True) for t in args.tempo_segments]
            if args.tempo_segments
            else [{"start_ppq": 0.0, "tempo_bpm": DEFAULT_TEMPO_BPM}]
        )
        meter: list[dict[str, float | int]] = (
            [m.model_dump() for m in args.time_signatures]
            if args.time_signatures
            else [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}]
        )
        return smf_bytes(parts, tempo, meter), _describe(parts), _track_rows(parts, False)
    project = load(WRITE, args.source).project
    rows = [
        {"id": t.id, "name": t.name or f"track {t.id}", "kind": t.kind} for t in project.tracks()
    ]
    return project.export_smf(), f"{len(rows)} tracks and the tempo map", rows


async def _write(args: MidiWriteInput, ctx: ToolContext) -> ToolResult:
    _validate_maps(args)
    data, described, rows = await jobs.run_blocking(_write_blocking, args, ctx=ctx)
    stem = "inline" if isinstance(args.source, list) else Path(args.source).name.split(".")[0]
    ctx.stem = stem
    target = _write_target(ctx.tool, args, stem, "write")
    if not args.dry_run:
        _write_bytes(ctx.tool, target, data)
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {target.path}: {described}.",
            "files": [{"path": str(target.path), "kind": "midi", "format": "mid"}],
            "tracks": rows,
        }
    )


def _write_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [{"name": "lead", "program": 80, "notes": _probe_notes(64)}]
    return {"source": tracks, "dry_run": True}


# --- midi_edit --------------------------------------------------------------------------


class TransposeOp(StrictModel):
    """Shift pitches by semitones, a named interval, or to a target key."""

    op: Literal["transpose"] = Field(description="Operation name: 'transpose'.")
    shift_semitones: int | None = Field(
        default=None, ge=-96, le=96, description="Shift by this many semitones (negative = down)."
    )
    interval: str | None = Field(
        default=None,
        pattern=INTERVAL_PATTERN,
        description="Shift by a named interval such as 'M3', 'P5' or '-m6' (leading '-' = down).",
    )
    to_key: str | None = Field(
        default=None,
        description="Move the key to this key name (e.g. 'D major', 'F# minor') by the shortest "
        "distance, at most a tritone. The source key is detected from the notes.",
    )
    diatonic: bool = Field(
        default=False,
        description="With 'interval': move by scale degrees inside the detected key (a 'M3' "
        "becomes two degrees up) instead of by fixed semitones.",
    )

    @model_validator(mode="after")
    def _one_amount(self) -> TransposeOp:
        given = [
            k for k in ("shift_semitones", "interval", "to_key") if getattr(self, k) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of shift_semitones, interval, to_key (received "
                f"{', '.join(given) if given else 'none'})"
            )
        if self.diatonic and self.interval is None:
            raise ValueError(
                "diatonic needs 'interval' (e.g. 'M3'); shift_semitones and to_key are fixed"
            )
        return self


class QuantizeOp(StrictModel):
    """Pull note starts and ends toward a grid."""

    op: Literal["quantize"] = Field(description="Operation name: 'quantize'.")
    grid: str = Field(
        default="1/16",
        pattern=GRID_PATTERN,
        description="Note grid '1/N' (N = 1, 2, 4, 8, 16, 32 or 64) with an optional 't' "
        "(triplet) or '.' (dotted); '1/4' is one quarter note (default '1/16').",
    )
    strength_ratio: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="How far notes move to the grid, 0 (not at all) to 1 (exactly; default).",
    )
    swing_ratio: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Delay of odd grid lines as a fraction of half a grid step, 0-1 (default 0).",
    )


class HumanizeOp(StrictModel):
    """Add small random timing and velocity deviations (libcantus humanize)."""

    op: Literal["humanize"] = Field(description="Operation name: 'humanize'.")
    timing_ppq: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="Maximum onset jitter in quarter notes, plus or minus (default 0.02).",
    )
    velocity: int = Field(
        default=8, ge=0, le=127, description="Maximum velocity jitter, plus or minus (default 8)."
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Random seed; the same seed gives the same result (default 0).",
    )


class VelocityOp(StrictModel):
    """Scale, set or compress note velocities."""

    op: Literal["velocity"] = Field(description="Operation name: 'velocity'.")
    scale_ratio: float | None = Field(
        default=None, gt=0, le=4, description="Multiply every velocity by this."
    )
    velocity: int | None = Field(
        default=None, ge=1, le=127, description="Give every note this velocity (1-127)."
    )
    compress_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Pull velocities toward their mean: 0 = unchanged, 1 = all equal.",
    )

    @model_validator(mode="after")
    def _one_mode(self) -> VelocityOp:
        given = [
            k for k in ("scale_ratio", "velocity", "compress_ratio") if getattr(self, k) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of scale_ratio, velocity, compress_ratio (received "
                f"{', '.join(given) if given else 'none'})"
            )
        return self


class FilterOp(StrictModel):
    """Keep only notes inside a pitch and/or position window."""

    op: Literal["filter"] = Field(description="Operation name: 'filter'.")
    pitch_min: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes below this MIDI pitch."
    )
    pitch_max: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes above this MIDI pitch."
    )
    range: PpqRange | None = Field(
        default=None, description="Keep only notes starting inside this window (quarter notes)."
    )

    @model_validator(mode="after")
    def _something(self) -> FilterOp:
        if (
            self.pitch_min is not None
            and self.pitch_max is not None
            and self.pitch_min > self.pitch_max
        ):
            raise ValueError(f"pitch_min ({self.pitch_min}) is above pitch_max ({self.pitch_max})")
        if self.pitch_min is None and self.pitch_max is None and self.range is None:
            raise ValueError("pass at least one of pitch_min, pitch_max, range")
        return self


class FoldToRangeOp(StrictModel):
    """Move notes by octaves into an instrument's playable range (libcantus fold_into_range)."""

    op: Literal["foldToRange"] = Field(description="Operation name: 'foldToRange'.")
    instrument: str = Field(
        description="Instrument whose range to fold into: " + ", ".join(FOLD_INSTRUMENTS) + "."
    )


class TransformOp(StrictModel):
    """Melodic inversion and/or retrograde."""

    op: Literal["transform"] = Field(description="Operation name: 'transform'.")
    kind: Literal["invert", "retrograde", "retrogradeInvert"] = Field(
        description="'invert' mirrors pitches around the pivot, 'retrograde' reverses time, "
        "'retrogradeInvert' does both."
    )
    pivot: int | None = Field(
        default=None,
        ge=0,
        le=127,
        description="MIDI pitch to mirror around (default: the track's first note).",
    )


class ArpeggiateOp(StrictModel):
    """Turn each chord into an arpeggio."""

    op: Literal["arpeggiate"] = Field(description="Operation name: 'arpeggiate'.")
    pattern: Literal["up", "down", "upDown"] = Field(description="Order of the chord tones.")
    rate: str = Field(
        default="1/16",
        pattern=GRID_PATTERN,
        description="Step length as a note grid such as '1/16' or '1/8t' (default '1/16').",
    )


class GrooveOp(StrictModel):
    """Impose the timing and velocity feel of another source (libcantus groove template)."""

    op: Literal["groove"] = Field(description="Operation name: 'groove'.")
    reference: Source = Field(
        description="Where the feel comes from: " + SOURCE_HELP + " Its first time signature "
        "must match the edited one."
    )
    subdivision: str = Field(
        default="1/16",
        pattern=GROOVE_PATTERN,
        description="Grid the feel is read on: '1/4', '1/8', '1/16', '1/32', '1/64' or a "
        "triplet '1/8t', '1/16t', '1/32t' (default '1/16').",
    )


class MergeTracksOp(StrictModel):
    """Merge tracks into the first one named."""

    op: Literal["mergeTracks"] = Field(description="Operation name: 'mergeTracks'.")
    tracks: list[TrackRef] | None = Field(
        default=None,
        min_length=2,
        description="Tracks to merge (ids or unique names), at least two, all drum or all "
        "pitched; the result keeps the first one's id, name, channel and program (default: "
        "every selected pitched track).",
    )


class SplitByPitchOp(StrictModel):
    """Split each selected track into '<name> low' and '<name> high' at a pitch."""

    op: Literal["splitByPitch"] = Field(description="Operation name: 'splitByPitch'.")
    pitch: int = Field(
        ge=1,
        le=127,
        description="MIDI pitch 1-127 to split at: notes at or above it go to a new '<name> "
        "high' track, the rest stay on the track, renamed '<name> low'.",
    )


class RetimeOp(StrictModel):
    """Stretch note positions and lengths by a factor."""

    op: Literal["retime"] = Field(description="Operation name: 'retime'.")
    factor_ratio: float = Field(
        ge=0.0625,
        le=16,
        allow_inf_nan=False,
        description="Multiplier for every position and length in quarter notes: 2 doubles "
        "them, 0.5 halves them. With every track selected the tempo map and time signatures "
        "move with the notes.",
    )


class SetTempoOp(StrictModel):
    """Replace the tempo map with one constant tempo."""

    op: Literal["setTempo"] = Field(description="Operation name: 'setTempo'.")
    tempo_bpm: float = Field(
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Quarter notes per minute for the whole piece, whatever 'track' selects.",
    )


class SetProgramOp(StrictModel):
    """Change the General MIDI program of the selected tracks."""

    op: Literal["setProgram"] = Field(description="Operation name: 'setProgram'.")
    program: int = Field(
        ge=0, le=127, description="General MIDI program 0-127 (0 = acoustic piano)."
    )


MidiOp = Annotated[
    TransposeOp
    | QuantizeOp
    | HumanizeOp
    | VelocityOp
    | FilterOp
    | FoldToRangeOp
    | TransformOp
    | ArpeggiateOp
    | GrooveOp
    | MergeTracksOp
    | SplitByPitchOp
    | RetimeOp
    | SetTempoOp
    | SetProgramOp,
    Field(discriminator="op"),
]


class MidiEditInput(_OutputArgs):
    """Arguments of midi_edit."""

    source: Source = Field(
        description="What to edit. A .mid file or inline tracks give a new .mid; a project file "
        "is rewritten in place (or into 'output', a .sonare.json) and each edited track must "
        "have one MIDI clip. " + SOURCE_HELP
    )
    track: TrackRef | None = Field(
        default=None,
        description="Edit only this track: its id (integer from 1) or its unique name. Omit to "
        "edit every track.",
    )
    ops: list[MidiOp] = Field(
        min_length=1,
        max_length=MAX_OPS,
        description="Operations applied in order, each an object with an 'op' name plus its "
        "fields (1-64). Drum tracks are skipped by transpose, transform, arpeggiate, "
        "foldToRange, splitByPitch and setProgram. mergeTracks, splitByPitch, retime, setTempo "
        "and setProgram need a .mid file or inline tracks.",
    )

    @model_validator(mode="after")
    def _output_kind(self) -> MidiEditInput:
        is_project = isinstance(self.source, str) and self.source.endswith(PROJECT_SUFFIX)
        if is_project:
            if self.output is not None and not self.output.endswith(PROJECT_SUFFIX):
                raise ValueError(
                    f"output '{self.output}' must end in {PROJECT_SUFFIX} for a project source"
                )
        else:
            _check_mid_name(self.output)
        return self


# --- edit engine ------------------------------------------------------------------------

Note = dict[str, Any]


def _clean(value: float) -> float:
    return max(0.0, round(value, 9))


def _sorted(rows: list[Note]) -> list[Note]:
    return sorted(rows, key=lambda n: (n["start_ppq"], n["pitch"]))


def _grid_ppq(text: str) -> float:
    """Length in quarter notes of a grid such as ``1/16``, ``1/8t`` or ``1/4.``."""
    match = _GRID.match(text)
    assert match is not None  # the schema pattern guarantees it
    return 4.0 / int(match.group(1)) * {"": 1.0, "t": 2.0 / 3.0, ".": 1.5}[match.group(2)]


def _events(rows: list[Note]) -> list[dict[str, Any]]:
    return [
        {
            "pitch": n["pitch"],
            "startBeat": n["start_ppq"],
            "durationBeat": n["length_ppq"],
            "velocity": n["velocity"],
        }
        for n in rows
    ]


def _from_events(events: list[dict[str, Any]], channel: int) -> list[Note]:
    return _sorted(
        [
            {
                "pitch": int(e["pitch"]),
                "start_ppq": _clean(float(e["startBeat"])),
                "length_ppq": float(e["durationBeat"]),
                "velocity": min(127, max(1, round(e.get("velocity") or DEFAULT_VELOCITY))),
                "channel": channel,
            }
            for e in events
        ]
    )


def _per_channel(rows: list[Note], fn: Callable[[list[Note], int], list[Note]]) -> list[Note]:
    """Apply ``fn(notes, channel)`` to each channel's notes so every note keeps its channel."""
    groups: dict[int, list[Note]] = defaultdict(list)
    for n in rows:
        groups[n["channel"]].append(n)
    return _sorted([n for channel, group in sorted(groups.items()) for n in fn(group, channel)])


def _shift(where: str, rows: list[Note], fn: Callable[[int], int]) -> list[Note]:
    out: list[Note] = []
    for n in rows:
        pitch = int(fn(n["pitch"]))
        if not 0 <= pitch <= 127:
            raise ToolError(
                f"{EDIT}: {where}: pitch {n['pitch']} would become {pitch}, outside 0-127. Use a "
                "smaller shift or select fewer tracks."
            )
        out.append({**n, "pitch": pitch})
    return out


def _quantize(rows: list[Note], grid: float, strength: float, swing: float) -> list[Note]:
    def snap(x: float) -> float:
        index = math.floor(x / grid + 0.5)
        target = index * grid + (swing * grid / 2.0 if index % 2 == 1 else 0.0)
        return x + strength * (target - x)

    out: list[Note] = []
    for n in rows:
        start = snap(n["start_ppq"])
        length = snap(n["start_ppq"] + n["length_ppq"]) - start
        out.append(
            {
                **n,
                "start_ppq": _clean(start),
                "length_ppq": _clean(length) if length > 1e-9 else grid,
            }
        )
    return _sorted(out)


def _velocity(rows: list[Note], op: VelocityOp) -> list[Note]:
    if not rows:
        return []
    values = [float(n["velocity"]) for n in rows]
    mean = sum(values) / len(values)
    if op.scale_ratio is not None:
        new = [v * op.scale_ratio for v in values]
    elif op.velocity is not None:
        new = [float(op.velocity)] * len(values)
    else:
        assert op.compress_ratio is not None
        new = [mean + (v - mean) * (1.0 - op.compress_ratio) for v in values]
    return [{**n, "velocity": min(127, max(1, round(v)))} for n, v in zip(rows, new, strict=True)]


def _transform(where: str, rows: list[Note], op: TransformOp) -> list[Note]:
    if not rows:
        return []
    out = [dict(n) for n in rows]
    if op.kind in ("invert", "retrogradeInvert"):
        first = min(rows, key=lambda n: (n["start_ppq"], n["pitch"]))
        axis = op.pivot if op.pivot is not None else first["pitch"]
        low, high = (
            2 * axis - max(n["pitch"] for n in rows),
            2 * axis - min(n["pitch"] for n in rows),
        )
        if low < 0 or high > 127:
            raise ToolError(
                f"{EDIT}: {where}: inverting around pitch {axis} gives pitches {low}..{high}, "
                "outside 0-127. Pass a 'pivot' nearer the middle of the notes' range."
            )
        for n in out:
            n["pitch"] = 2 * axis - n["pitch"]
    if op.kind in ("retrograde", "retrogradeInvert"):
        low = min(n["start_ppq"] for n in rows)
        high = max(n["start_ppq"] + n["length_ppq"] for n in rows)
        for n in out:
            n["start_ppq"] = _clean(low + high - (n["start_ppq"] + n["length_ppq"]))
    return _sorted(out)


def _arpeggiate(rows: list[Note], pattern: str, rate: float) -> list[Note]:
    groups: dict[float, list[Note]] = defaultdict(list)
    for n in rows:
        groups[_clean(n["start_ppq"])].append(n)
    out: list[Note] = []
    for start, group in groups.items():
        if len(group) < 2:
            out.extend(group)
            continue
        velocity = {n["pitch"]: n["velocity"] for n in group}
        up = sorted(velocity)
        sequence = {"up": up, "down": up[::-1], "upDown": up + up[-2:0:-1]}[pattern]
        end = start + max(n["length_ppq"] for n in group)
        steps = max(1, math.ceil((end - start) / rate - 1e-9))
        for k in range(steps):
            at = start + k * rate
            pitch = sequence[k % len(sequence)]
            out.append(
                {
                    "pitch": pitch,
                    "start_ppq": _clean(at),
                    "length_ppq": _clean(min(rate, end - at)),
                    "velocity": velocity[pitch],
                    "channel": group[0]["channel"],
                }
            )
    return _sorted(out)


def _key_pc(name: str, where: str) -> tuple[int, str]:
    try:
        parsed = cantus().parse_key_name(name)
    except libcantus.CantusError as exc:
        raise _lib_error(where, exc) from exc
    tonic = parsed["tonic"]
    return (_LETTER_PC[tonic["letter"]] + tonic["alter"]) % 12, parsed["mode"]


def _lib_error(where: str, exc: libcantus.CantusError) -> ToolError:
    return ToolError(
        f"{EDIT}: {where}: libcantus rejected the request ({exc}). Check the value against the "
        "op's description."
    )


@dataclass
class _State:
    """The parts being edited plus what the ops report."""

    piece: Piece
    selected: list[Part]
    warnings: list[str] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)
    restructured: bool = False

    def parts_for(self, op: str) -> list[Part]:
        """The selected parts, minus drum tracks for ops that make no sense on them."""
        if op not in _PITCHED_OPS:
            return list(self.selected)
        drums = [p for p in self.selected if p.is_drum]
        if drums:
            names = ", ".join(f"'{p.name}'" for p in drums)
            self.warnings.append(f"{op} skipped the drum track {names}")
        return [p for p in self.selected if not p.is_drum]

    def meter(self) -> dict[str, int]:
        first = self.piece.meter[0]
        return {"numerator": int(first["numerator"]), "denominator": int(first["denominator"])}

    def detected_key(self, where: str) -> dict[str, Any]:
        """The key of the selected pitched notes, estimated by libcantus."""
        rows = [n for p in self.selected if not p.is_drum for n in p.notes]
        if not rows:
            raise ToolError(f"{EDIT}: {where}: there are no pitched notes to detect a key from.")
        best = cantus().detect_key_from_notes(_events(_sorted(rows)))[0]["key"]
        minor = best["modeMask12"] == MINOR_MASK
        self.warnings.append(
            f"{where}: no key is stored with the notes; used the key estimated from them "
            f"({_PC_NAMES[best['rootPc']]} {'minor' if minor else 'major'}), which can be wrong."
        )
        return dict(best)

    def record(self, n: int, op: str, parts: list[Part] | None = None, detail: str = "") -> None:
        row: dict[str, Any] = {"op_index": n, "op": op}
        if parts is not None:
            row["tracks"] = [p.name for p in parts]
        if detail:
            row["detail"] = detail
        self.applied.append(row)


def _transpose(op: TransposeOp, st: _State, parts: list[Part], where: str) -> str:
    lc = cantus()
    if op.to_key is not None:
        target, _ = _key_pc(op.to_key, where)
        shortest = (target - int(st.detected_key(where)["rootPc"])) % 12
        steps = shortest - 12 if shortest > 6 else shortest
        label = f"to {op.to_key} ({steps:+d} semitones)"
    elif op.interval is not None:
        try:
            interval = lc.parse_interval(op.interval)
        except libcantus.CantusError as exc:
            raise _lib_error(where, exc) from exc
        if op.diatonic:
            degrees = (-1 if interval["descending"] else 1) * (interval["number"] - 1)
            key = st.detected_key(where)
            for p in parts:
                p.notes = _shift(
                    where,
                    p.notes,
                    lambda pitch, d=degrees: lc.shift_by_scale_degrees(pitch, d, key),
                )
            return f"{op.interval} diatonic ({degrees:+d} degrees)"
        steps = interval["semitones"]
        label = f"{op.interval} ({steps:+d} semitones)"
    else:
        assert op.shift_semitones is not None
        steps = op.shift_semitones
        label = f"{steps:+d} semitones"
    for p in parts:
        p.notes = _shift(where, p.notes, lambda pitch, s=steps: pitch + s)
    return label


def _humanize(op: HumanizeOp, st: _State, parts: list[Part]) -> str:
    lc = cantus()
    meter = st.meter()
    for p in parts:

        def run(group: list[Note], channel: int, part: Part = p) -> list[Note]:
            moved = lc.humanize(
                _events(group),
                ts=meter,
                timing=op.timing_ppq,
                velocity=op.velocity,
                ctx={"seed": op.seed},
                part=f"{part.name}#{part.id}",
            )
            return _from_events(moved, channel)

        p.notes = _per_channel(p.notes, run)
    return f"timing +-{_fmt(op.timing_ppq)} quarter notes, seed {op.seed}"


def _groove(op: GrooveOp, st: _State, parts: list[Part], where: str) -> str:
    lc = cantus()
    donor = load_piece(EDIT, op.reference)
    own, theirs = st.meter(), donor.meter[0]
    if (theirs["numerator"], theirs["denominator"]) != (own["numerator"], own["denominator"]):
        raise ToolError(
            f"{EDIT}: {where}: the groove source is in {theirs['numerator']}/"
            f"{theirs['denominator']} but the notes are in {own['numerator']}/"
            f"{own['denominator']}. Use a groove source in the same time signature."
        )
    donor_events = _events(_sorted([n for p in donor.parts for n in p.notes]))
    if not donor_events:
        raise ToolError(f"{EDIT}: {where}: the groove source has no notes. Pass one with notes.")
    steps = round(1.0 / _grid_ppq(op.subdivision))
    template = lc.extract_groove_template(donor_events, own, steps)
    for p in parts:
        p.notes = _per_channel(
            p.notes,
            lambda group, channel: _from_events(
                lc.apply_groove_template(_events(group), template, own), channel
            ),
        )
    return f"feel of the source on a {op.subdivision} grid"


def _merge(op: MergeTracksOp, st: _State, where: str) -> tuple[list[Part], str]:
    if op.tracks is not None:
        picked = [p for ref in op.tracks for p in st.piece.pick(EDIT, ref)]
    else:
        picked = [p for p in st.selected if not p.is_drum]
    pool = list({p.id: p for p in picked}.values())
    if len(pool) < 2:
        raise ToolError(
            f"{EDIT}: {where}: merging needs two or more tracks but got {len(pool)}. Pass "
            "'tracks' with at least two different ids or names."
        )
    if len({p.is_drum for p in pool if p.notes}) > 1:
        raise ToolError(
            f"{EDIT}: {where}: the tracks mix drum and pitched parts. Merge drum tracks and "
            "pitched tracks in separate ops."
        )
    keep, channel = pool[0], pool[0].channel
    keep.notes = _sorted([{**x, "channel": channel} for p in pool for x in p.notes])
    gone = {p.id for p in pool[1:]}
    st.piece.parts = [p for p in st.piece.parts if p.id not in gone]
    st.selected = [p for p in st.selected if p.id not in gone]
    return [keep], f"{len(pool)} tracks into '{keep.name}'"


def _split(op: SplitByPitchOp, st: _State, parts: list[Part]) -> str:
    next_id = max(p.id for p in st.piece.parts) + 1
    for p in parts:
        high = Part(
            next_id,
            f"{p.name} high",
            p.program,
            [x for x in p.notes if x["pitch"] >= op.pitch],
        )
        next_id += 1
        p.name, p.notes = f"{p.name} low", [x for x in p.notes if x["pitch"] < op.pitch]
        for rows in (st.piece.parts, st.selected):
            rows.insert(rows.index(p) + 1, high)
    return f"at {_pitch_name(op.pitch)}"


def _retime(op: RetimeOp, st: _State, parts: list[Part]) -> str:
    f = op.factor_ratio
    for p in parts:
        p.notes = _sorted(
            [
                {**x, "start_ppq": _clean(x["start_ppq"] * f), "length_ppq": x["length_ppq"] * f}
                for x in p.notes
            ]
        )
    if len(parts) == len(st.piece.parts):
        st.piece.tempo = [{**t, "start_ppq": t["start_ppq"] * f} for t in st.piece.tempo]
        st.piece.meter = [{**m, "start_ppq": m["start_ppq"] * f} for m in st.piece.meter]
    else:
        st.warnings.append(
            "retime stretched only the selected tracks; the tempo map and time signatures "
            "are unchanged"
        )
    return f"x{_fmt(f)}"


def _project_refusal(where: str, op: str) -> ToolError:
    return ToolError(
        f"{EDIT}: {where}: '{op}' changes tracks, programs or the tempo map, which midi_edit "
        "does not do to a project file. Use project_edit (addTrack, addMidiClip, setProgram, "
        "setTempoSegments) on the project, or edit a .mid file or inline tracks."
    )


def _apply(n: int, op: Any, st: _State) -> None:
    """Apply op number ``n`` to the selected parts of ``st``."""
    where = f"ops[{n}] ({op.op})"
    if op.op in _STRUCTURE_OPS:
        if st.piece.kind == "project":
            raise _project_refusal(where, op.op)
        st.restructured = True
    parts = st.parts_for(op.op)
    if isinstance(op, MergeTracksOp):
        parts, detail = _merge(op, st, where)
    elif isinstance(op, SplitByPitchOp):
        detail = _split(op, st, parts)
    elif isinstance(op, RetimeOp):
        detail = _retime(op, st, parts)
    elif isinstance(op, SetTempoOp):
        st.piece.tempo = [{"start_ppq": 0.0, "tempo_bpm": op.tempo_bpm}]
        parts, detail = [], f"{_fmt(op.tempo_bpm)} BPM"
    elif isinstance(op, SetProgramOp):
        for p in parts:
            p.program = op.program
        detail = f"program {op.program}"
    elif isinstance(op, TransposeOp):
        detail = _transpose(op, st, parts, where)
    elif isinstance(op, QuantizeOp):
        for p in parts:
            p.notes = _quantize(p.notes, _grid_ppq(op.grid), op.strength_ratio, op.swing_ratio)
        detail = f"grid {op.grid}, strength {_fmt(op.strength_ratio)}"
    elif isinstance(op, HumanizeOp):
        detail = _humanize(op, st, parts)
    elif isinstance(op, VelocityOp):
        for p in parts:
            p.notes = _velocity(p.notes, op)
        detail = "scale" if op.scale_ratio is not None else "set" if op.velocity else "compress"
    elif isinstance(op, FilterOp):
        low = op.pitch_min if op.pitch_min is not None else 0
        high = op.pitch_max if op.pitch_max is not None else 127
        start, end = (op.range.start_ppq, op.range.end_ppq) if op.range else (0.0, math.inf)
        before = sum(len(p.notes) for p in parts)
        for p in parts:
            p.notes = [
                x for x in p.notes if low <= x["pitch"] <= high and start <= x["start_ppq"] < end
            ]
        detail = f"kept {sum(len(p.notes) for p in parts)} of {before} notes"
    elif isinstance(op, FoldToRangeOp):
        if op.instrument not in FOLD_INSTRUMENTS:
            raise ToolError(
                f"{EDIT}: {where}: unknown instrument '{op.instrument}'; use one of "
                f"{', '.join(FOLD_INSTRUMENTS)}."
            )
        profile = instrument_profile(EDIT, op.instrument)
        lc = cantus()
        for p in parts:
            p.notes = _shift(where, p.notes, lambda pitch: lc.fold_into_range(pitch, profile))
        detail = f"into the {op.instrument} range"
    elif isinstance(op, TransformOp):
        for p in parts:
            p.notes = _transform(where, p.notes, op)
        detail = op.kind
    elif isinstance(op, ArpeggiateOp):
        for p in parts:
            p.notes = _arpeggiate(p.notes, op.pattern, _grid_ppq(op.rate))
        detail = f"{op.pattern} at {op.rate}"
    else:
        assert isinstance(op, GrooveOp)
        detail = _groove(op, st, parts, where)
    st.record(n, op.op, parts, detail)


def _apply_all(piece: Piece, selected: list[Part], ops: list[Any], ctx: ToolContext) -> _State:
    st = _State(piece, selected)
    report = jobs.thread_progress(ctx, 0.1, 0.8)
    for n, op in enumerate(ops):
        if ctx.cancelled():
            break
        report(n / max(len(ops), 1), op.op)
        try:
            _apply(n, op, st)
        except libcantus.CantusError as exc:
            raise _lib_error(f"ops[{n}] ({op.op})", exc) from exc
    return st


def _edit_blocking(
    args: MidiEditInput, ctx: ToolContext
) -> tuple[Piece, _State, list[Part], dict[int, list[Note]]]:
    piece = load_piece(ctx.tool, args.source)
    selected = piece.pick(ctx.tool, args.track)
    before = {p.id: [dict(n) for n in p.notes] for p in piece.parts}
    state = _apply_all(piece, selected, list(args.ops), ctx)
    return piece, state, selected, before


async def _edit(args: MidiEditInput, ctx: ToolContext) -> ToolResult:
    await ctx.progress(0.0, "loading")
    piece, st, _, before = await jobs.run_blocking(_edit_blocking, args, ctx, ctx=ctx)
    if isinstance(args.source, str):
        ctx.stem = piece.stem
    changed = [p for p in piece.parts if p.notes != before.get(p.id)]
    n_before = sum(len(v) for v in before.values())
    n_after = sum(len(p.notes) for p in piece.parts)
    await ctx.progress(0.85, "writing")
    if piece.kind == "project":
        assert piece.loaded is not None
        project = piece.loaded.project
        for p in changed:
            replace_notes(ctx.tool, project, p.id, p.notes)
        if args.dry_run:
            target = args.output or str(piece.loaded.path)
        else:
            target = str(save(ctx.tool, piece.loaded, output=args.output, overwrite=args.overwrite))
        files = [{"path": target, "kind": "project", "format": "sonare.json"}]
    else:
        if piece.kind == "midi" and not st.restructured:
            assert piece.project is not None
            for p in changed:
                replace_notes(ctx.tool, piece.project, p.id, p.notes)
            data = piece.project.export_smf()
        else:
            data = smf_bytes(piece.parts, piece.tempo, piece.meter)
        out = _write_target(ctx.tool, args, piece.stem, "edit")
        if not args.dry_run:
            _write_bytes(ctx.tool, out, data)
        files = [{"path": str(out.path), "kind": "midi", "format": "mid"}]
    warnings = [*piece.warnings, *st.warnings]
    if piece.kind == "midi" and st.restructured:
        warnings.append(
            "rebuilt the .mid from its notes, programs, tempo map and time signatures; its "
            "other events (controllers, pitch bends, lyrics) were dropped"
        )
    if not changed and not st.restructured:
        warnings.append("the ops changed no notes")
    if n_after == 0:
        warnings.append("the edited notes are empty")
    verb = "would write" if args.dry_run else "wrote"
    done = ", ".join(dict.fromkeys(a["op"] for a in st.applied))
    data_out: dict[str, Any] = {
        "summary": (
            f"Applied {done}; {verb} {files[0]['path']} with {_describe(piece.parts)} "
            f"(notes {n_before} -> {n_after})."
        ),
        "applied": st.applied,
        "n_notes_before": n_before,
        "n_notes_after": n_after,
        "tracks": _track_rows(piece.parts, args.detail == "full"),
        "files": files,
    }
    return ToolResult(_summary_first(data_out, warnings))


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [
        {"name": "lead", "program": 80, "notes": _probe_notes(64)},
        {"name": "kick", "is_drum": True, "notes": _probe_notes(8)},
    ]
    return {
        "source": tracks,
        "ops": [
            {"op": "transpose", "shift_semitones": 2},
            {"op": "quantize", "grid": "1/8"},
            {"op": "humanize", "seed": 1},
            {"op": "velocity", "scale_ratio": 0.9},
        ],
        "dry_run": True,
    }


# --- tool table -------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=READ,
            title="Read a MIDI file or project",
            description=(
                "Lists what is inside a Standard MIDI File, a project file's MIDI tracks or "
                "inline tracks: tracks with channel, General MIDI instrument, note count and "
                "pitch range, the tempo (BPM) map, time signatures, length in quarter notes "
                "(PPQ), and a paged piano-roll note table. Use it to inspect a .mid file before "
                "editing or placing it on a project track, or to check what another tool "
                "wrote. Not for audio files (use audio_analyze or audio_transcribe) and not for "
                "changing the music (use midi_edit). Example: "
                '{"source": "song.mid", "detail": "full", "range": {"start_ppq": 0, '
                '"end_ppq": 16}}.'
            ),
            input_model=MidiReadInput,
            handler=_read,
            read_only=True,
            truncatable=("notes", "tracks"),
            budget_probe=_read_probe,
        ),
        ToolDef(
            name=WRITE,
            title="Write notes to a MIDI file",
            description=(
                "Writes inline tracks (with an optional tempo map and time signatures), or a "
                "project file's tracks and tempo map, as a Standard MIDI File. Use it to turn "
                "notes you composed as JSON into a playable .mid file, or to export a project "
                "for another program. Not for changing the music (use midi_edit) and not for "
                "generating music (use midi_compose); to hear it, put the .mid on a project "
                "track with project_edit addMidiClip and call project_render. Example: "
                '{"source": [{"name": "lead", "program": 80, "notes": [{"pitch": 60, '
                '"start_ppq": 0, "length_ppq": 1}]}], "output": "lead.mid"}.'
            ),
            input_model=MidiWriteInput,
            handler=_write,
            read_only=False,
            truncatable=("tracks",),
            budget_probe=_write_probe,
        ),
        ToolDef(
            name=EDIT,
            title="Edit MIDI notes",
            description=(
                "Transforms notes with an ordered list of operations: transpose (semitones, "
                "interval, or to a key), quantize with swing, humanize, change velocity, filter "
                "notes, fold into an instrument range, invert or reverse, arpeggiate, and apply "
                "the groove of another file; on a .mid file or inline tracks also merge "
                "tracks, split a track by pitch, retime, set one tempo and set the program. A "
                "project file is rewritten in place (or into 'output'); a .mid file or inline "
                "tracks give a new .mid. Use it for any change to existing notes; pass 'track' "
                "to touch one track, and drums are skipped by transpose, transform, arpeggiate, "
                "foldToRange, splitByPitch and setProgram. Track, tempo and program changes on a "
                "project belong to project_edit (addTrack, setTempoSegments, setProgram). Not "
                "for reading (use midi_read). Example: "
                '{"source": "song.mid", "ops": [{"op": "transpose", "shift_semitones": -2}, '
                '{"op": "quantize", "grid": "1/16", "strength_ratio": 0.8}]}.'
            ),
            input_model=MidiEditInput,
            handler=_edit,
            read_only=False,
            truncatable=("tracks", "applied"),
            budget_probe=_edit_probe,
        ),
    ]
