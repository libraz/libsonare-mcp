"""Note material for the theory tools: note references, inline notes and file notes."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Annotated, Any

import libcantus
import libsonare
from pydantic import Field

from . import cantus_ops, project, project_midi
from .errors import ToolError
from .schema import (
    DRUM_CHANNEL,
    MAX_NOTES,
    InlineSource,
    InlineTrack,
)

NoteRef = str | Annotated[int, Field(ge=0, le=127)]


def _stem(source: Any) -> str:
    """The output-name stem of a file source; inline sources and no source are 'theory'."""
    return project.project_stem(Path(source)) if isinstance(source, str) else "theory"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


SourceArg = InlineSource


def _check_note_total(source: SourceArg | None) -> None:
    if isinstance(source, list):
        total = sum(len(t.notes) for t in source)
        if total > MAX_NOTES:
            raise ValueError(f"at most {MAX_NOTES} inline notes per call (received {total})")


# --- notes from references --------------------------------------------------------------


def _inline_notes(tracks: Sequence[InlineTrack], drums: bool) -> list[dict[str, Any]]:
    return cantus_ops.sorted_events(
        [
            cantus_ops.note_event(n.model_dump())
            for t in tracks
            if t.is_drum == drums
            for n in t.notes
        ]
    )


def _project_notes(
    tool: str, source: libsonare.Project, track_ids: Sequence[int], drums: bool
) -> list[dict[str, Any]]:
    """Notes of the listed tracks; drum notes are those on the GM drum channel."""
    return cantus_ops.sorted_events(
        [
            cantus_ops.note_event(n)
            for track_id in track_ids
            for n in project_midi.notes(tool, source, track_id)
            if (n["channel"] == DRUM_CHANNEL) == drums
        ]
    )


def _reference_notes(tool: str, kind: project.RefKind, path: Path, drums: bool) -> list[Any]:
    """The notes of a .mid or project file (audio has none to read)."""
    if kind == "midi":
        scratch = libsonare.Project()
        ids = project.import_smf_tracks(tool, scratch, str(path))
        return _project_notes(tool, scratch, ids, drums)
    loaded = project.load(tool, path)
    ids = [t.id for t in loaded.project.tracks() if t.kind == "midi"]
    return _project_notes(tool, loaded.project, ids, drums)


def _audio_has_no_notes(tool: str, what: str) -> ToolError:
    return ToolError(
        f"{tool}: {what} needs notes, and an audio file has none to read. Transcribe it with "
        "audio_transcribe and pass the .mid file, or pass a .mid, a project or inline notes."
    )


def _note(tool: str, ref: str | int, what: str) -> dict[str, Any]:
    """A libcantus note with octave from a note name or a MIDI number."""
    if isinstance(ref, int):
        return libcantus.midi_to_note(ref)
    note = libcantus.parse_note(ref)
    if "octave" not in note:
        raise ToolError(
            f"{tool}: {what} '{ref}' has no octave. Write it like '{ref}4' or give a MIDI number."
        )
    return note


def _midi(tool: str, ref: str | int, what: str) -> int:
    return ref if isinstance(ref, int) else int(libcantus.note_to_midi(_note(tool, ref, what)))
