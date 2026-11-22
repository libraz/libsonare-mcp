"""MIDI tools: midi_read and midi_write.

Notes are read from, and written back to, a libsonare Project: a .mid file is imported into a
scratch Project, a project file is loaded as it is, and inline tracks are plain data. Reading
the notes of a file needs ``Project.midi_events``; where this libsonare lacks it the call is
refused naming the entry. Positions are quarter notes (PPQ); ``*_sec`` twins come from the
tempo map. A note is ``{pitch, start_ppq, length_ppq, velocity, channel}``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import libsonare
from pydantic import Field, model_validator

from ..core import jobs
from ..core.errors import ToolError
from ..core.piece import (
    SOURCE_HELP,
    OutputArgs,
    Source,
    TrackRef,
    check_mid_name,
    describe,
    end_ppq,
    fmt,
    inline_parts,
    load_piece,
    probe_notes,
    smf_bytes,
    summary_first,
    track_rows,
    write_bytes,
    write_target,
)
from ..core.pitch import note_name
from ..core.project import (
    default_meter,
    default_tempo,
    load,
    ppq_to_seconds_fn,
    reference_kind,
)
from ..core.response import page
from ..core.schema import (
    MAX_LIMIT,
    MAX_OFFSET,
    DetailArgs,
    Fixtures,
    PpqRange,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

READ = "midi_read"
WRITE = "midi_write"

DEFAULT_LIMIT = 200

NAMING_ALLOW: dict[str, str] = {
    "bar": "1-based bar number, a position index",
    "beat": "1-based beat number inside the bar, a position index",
    "pitch_low": "lowest MIDI note number of a track",
    "pitch_high": "highest MIDI note number of a track",
    "velocity_min": "lowest MIDI velocity of a track",
    "velocity_max": "highest MIDI velocity of a track",
    "velocity_mean": "mean MIDI velocity of a track",
}

TRACK_HELP = "Track to use: its id (integer from 1) or its unique name. Omit for every track."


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
    listed = page(rows, args.offset, args.limit, "notes", truncated)
    to_sec = ppq_to_seconds_fn(piece.tempo)
    drums = {p.id for p in picked if p.is_drum}
    for row in listed:
        if full:
            bar, beat = _bar_beat(piece.meter, row["start_ppq"])
            row["name"] = (
                libsonare.Project.gm_drum_name(row["pitch"]) if row["track"] in drums else None
            ) or note_name(row["pitch"])
            row["bar"], row["beat"] = bar, beat
            row["start_sec"] = round(float(to_sec(row["start_ppq"])), 4)
    end = end_ppq(picked)
    tempo = [dict(t) for t in piece.tempo]
    meter = [dict(m) for m in piece.meter]
    for row in [*tempo, *meter]:
        row["start_sec"] = round(float(to_sec(row["start_ppq"])), 4)
    bpms = sorted({t["tempo_bpm"] for t in piece.tempo})
    text = (
        f"{piece.kind.capitalize()} with {describe(picked)}, tempo "
        + (fmt(bpms[0]) if len(bpms) == 1 else f"{fmt(bpms[0])}-{fmt(bpms[-1])}")
        + " BPM, meter "
        + ", ".join(f"{m['numerator']}/{m['denominator']}" for m in piece.meter)
        + "."
    )
    if args.range or args.offset or truncated:
        text += f" Listing {len(listed)} of {len(rows)} matching notes from row {args.offset}."
    data: dict[str, Any] = {
        "summary": text,
        "source_kind": piece.kind,
        "length_ppq": end,
        "tracks": track_rows(picked, full),
        "tempo": tempo,
        "time_signatures": meter,
        "n_notes_total": len(rows),
        "notes": listed,
    }
    data["length_sec"] = round(float(to_sec(end)), 4)
    if truncated:
        data["truncated"] = truncated
    return ToolResult(summary_first(data, warnings))


def _read_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [{"name": "lead", "program": 80, "notes": probe_notes(1500)}]
    return {"source": tracks, "detail": "full", "limit": MAX_LIMIT}


# --- midi_write -------------------------------------------------------------------------


class MidiWriteInput(OutputArgs):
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
        check_mid_name(self.output)
        for name in ("tempo_segments", "time_signatures"):
            rows = getattr(self, name)
            if rows is not None and rows[0].start_ppq != 0:
                raise ValueError(f"the first of {name} must start at start_ppq 0")
        return self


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
        parts = inline_parts(WRITE, args.source)
        tempo = (
            [t.model_dump(exclude_none=True) for t in args.tempo_segments]
            if args.tempo_segments
            else default_tempo()
        )
        meter: list[dict[str, float | int]] = (
            [m.model_dump() for m in args.time_signatures]
            if args.time_signatures
            else default_meter()
        )
        return smf_bytes(parts, tempo, meter), describe(parts), track_rows(parts, False)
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
    target = write_target(ctx.tool, args, stem, "write")
    if not args.dry_run:
        write_bytes(ctx.tool, target, data)
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {target.path}: {described}.",
            "files": [{"path": str(target.path), "kind": "midi", "format": "mid"}],
            "tracks": rows,
        }
    )


def _write_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [{"name": "lead", "program": 80, "notes": probe_notes(64)}]
    return {"source": tracks, "dry_run": True}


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
    ]
