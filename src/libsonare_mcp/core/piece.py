"""The in-memory view of a MIDI source shared by the midi tools.

A :class:`Piece` holds the tracks (:class:`Part`), tempo map and time signatures read from a
.mid file, a project file or inline tracks, and ``smf_bytes`` writes parts back as a Standard
MIDI File. The track rows, summaries, output arguments and file-writing helpers are the pieces
midi_read, midi_write and midi_edit have in common. Positions are quarter notes (PPQ).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import libsonare
from pydantic import Field

from . import paths
from .errors import ToolError, unknown_name_message
from .project import (
    LoadedProject,
    default_meter,
    default_tempo,
    load,
    project_stem,
    read_tempo,
    read_time_signatures,
    reference_kind,
    summary,
)
from .project_midi import MidiPart, notes
from .project_midi import inline_parts as core_inline_parts
from .project_midi import smf_bytes as core_smf_bytes
from .response import num
from .schema import DRUM_CHANNEL, DetailArgs, InlineSource, InlineTrack

SOURCE_HELP = (
    "A .mid/.midi file path, a project file path (.sonare.json) or inline tracks "
    "[{name?, program?, channel?, is_drum?, notes: [{pitch, start_ppq, length_ppq, "
    "velocity}]}]. Track ids of a file are the core's (1, 2, ...); inline tracks count from 1."
)

Source = InlineSource
TrackRef = int | str


# --- the in-memory piece ----------------------------------------------------------------


@dataclass
class Part:
    """One track's notes; ``id`` is the core track id (inline tracks count from 1)."""

    id: int
    name: str
    program: int | None
    notes: list[dict[str, Any]]
    default_channel: int = 0

    @property
    def channel(self) -> int:
        """The channel of the notes; an empty part keeps the channel it was declared with."""
        return int(self.notes[0]["channel"]) if self.notes else self.default_channel

    @property
    def is_drum(self) -> bool:
        if not self.notes:
            return self.default_channel == DRUM_CHANNEL
        return all(n["channel"] == DRUM_CHANNEL for n in self.notes)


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
        return [pick_part(tool, self.parts, ref)]


def pick_part(tool: str, parts: Sequence[Part], ref: TrackRef) -> Part:
    """The one part ``ref`` names: a track id (from 1) or a unique track name."""
    if isinstance(ref, int):
        hits = [p for p in parts if p.id == ref]
        if not hits:
            ids = ", ".join(str(p.id) for p in parts)
            raise ToolError(
                f"{tool}: there is no track with id {ref}. Pass one of the ids {ids}, or a "
                "track name."
            )
        return hits[0]
    hits = [p for p in parts if p.name == ref]
    if not hits:
        raise ToolError(
            f"{tool}: "
            + unknown_name_message("track", ref, [p.name for p in parts])
            + ". Pass a name from the file or a track id."
        )
    if len(hits) > 1:
        ids = ", ".join(str(p.id) for p in hits)
        raise ToolError(
            f"{tool}: the name '{ref}' matches several tracks (ids {ids}). Pass the id."
        )
    return hits[0]


def smf_track_index(tool: str, smf: bytes, ref: TrackRef) -> int:
    """The 0-based index among a .mid file's MIDI-bearing tracks of the track ``ref`` names.

    The index is what libsonare's SMF readers take; ``ref`` is the id or name midi_read lists.
    """
    project = libsonare.Project()
    project.import_smf(smf)
    tracks = project.tracks()
    parts = [Part(t.id, t.name or f"track {t.id}", None, []) for t in tracks]
    return [t.id for t in tracks].index(pick_part(tool, parts, ref).id)


def inline_parts(tool: str, tracks: Sequence[InlineTrack]) -> list[Part]:
    return [
        Part(index, p.name, p.program, p.notes, p.channel)
        for index, p in enumerate(core_inline_parts(tool, tracks), start=1)
    ]


def midi_tracks(project: libsonare.Project) -> list[libsonare.ProjectTrack]:
    """The tracks that carry notes: MIDI-kind tracks and any track holding a MIDI clip."""
    midi_clips = {c.track_id for c in project.clips() if c.source_kind == "midi"}
    return [t for t in project.tracks() if t.kind == "midi" or t.id in midi_clips]


def _project_parts(tool: str, project: libsonare.Project) -> list[Part]:
    wanted = midi_tracks(project)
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
        parts = inline_parts(tool, source)
        tempo = default_tempo()
        meter = default_meter()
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
        stem = project_stem(path)
    parts = _project_parts(tool, project)
    tempo, meter = read_tempo(project), read_time_signatures(project)
    if not tempo:
        tempo = default_tempo()
    if not meter:
        meter = default_meter()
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


def fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _gm_name(part: Part) -> str | None:
    if part.is_drum:
        return "GM drum kit"
    if part.program is None:
        return None
    return libsonare.Project.gm_instrument_name(part.program) or f"program {part.program}"


def track_rows(parts: Sequence[Part], full: bool) -> list[dict[str, Any]]:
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
                row["velocity_mean"] = num(sum(vel) / len(vel), 1)
        rows.append(row)
    return rows


def end_ppq(parts: Sequence[Part]) -> float:
    return max((n["start_ppq"] + n["length_ppq"] for p in parts for n in p.notes), default=0.0)


def describe(parts: Sequence[Part]) -> str:
    n = sum(len(p.notes) for p in parts)
    return f"{len(parts)} tracks, {n} notes, {fmt(end_ppq(parts))} quarter notes"


def summary_first(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    out = {"summary": data.pop("summary"), **data}
    if warnings:
        out["warnings"] = warnings
    return out


def probe_notes(count: int) -> list[dict[str, Any]]:
    return [
        {
            "pitch": 36 + (i * 7) % 48,
            "start_ppq": i * 0.25,
            "length_ppq": 0.25,
            "velocity": 60 + i % 60,
        }
        for i in range(count)
    ]


class OutputArgs(DetailArgs):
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


def check_mid_name(output: str | None) -> None:
    if output is not None and Path(output).suffix.lower() not in (".mid", ".midi"):
        raise ValueError(f"output '{output}' must end in .mid; change the extension")


def write_target(tool: str, args: OutputArgs, stem: str, tag: str) -> paths.OutputPath:
    return paths.resolve_output(
        tool,
        args.output,
        stem=stem,
        tag=tag,
        ext="mid",
        overwrite=args.overwrite,
        reserve=not args.dry_run,
    )


def write_bytes(tool: str, target: paths.OutputPath, data: bytes) -> None:
    def write(tmp: Path) -> None:
        tmp.write_bytes(data)

    paths.atomic_write(tool, target, write)


def midi_file(path: Path | str) -> dict[str, str]:
    """The ``files`` entry of a written .mid."""
    return {"path": str(path), "kind": "midi", "format": "mid"}


def derived_record(
    argument: str,
    kind: str,
    path: Path | str,
    confidence: Mapping[str, float],
    overridden: Sequence[str],
) -> dict[str, Any]:
    """A ``derived_from`` entry: the reference ``argument`` read and the values it did not set."""
    return {
        "argument": argument,
        "kind": kind,
        "path": str(path),
        "confidence": dict(confidence),
        "overridden": list(overridden),
    }
