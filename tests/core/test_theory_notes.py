"""The theory tools and the midi tools pick the same tracks of a project as MIDI tracks."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import cast

import libsonare
import pytest

from libsonare_mcp.core import piece, project_midi, theory_notes
from libsonare_mcp.core import project as core_project
from libsonare_mcp.core.errors import ToolError


class _FakeProject:
    """Track 1 is an audio-kind track that holds a MIDI clip; track 2 is a MIDI track."""

    def tracks(self):
        return [SimpleNamespace(id=1, kind="audio"), SimpleNamespace(id=2, kind="midi")]

    def clips(self):
        return [SimpleNamespace(track_id=1, source_kind="midi")]


def _row(pitch: int) -> dict:
    return {"channel": 0, "pitch": pitch, "start_ppq": 0.0, "length_ppq": 1.0, "velocity": 90}


def test_reference_notes_read_every_track_the_midi_tools_read(monkeypatch: pytest.MonkeyPatch):
    fake = _FakeProject()
    monkeypatch.setattr(
        core_project, "load", lambda tool, path: SimpleNamespace(project=fake, warnings=[])
    )
    monkeypatch.setattr(
        project_midi, "notes", lambda tool, proj, track_id: [_row(60 if track_id == 1 else 64)]
    )
    events = theory_notes.reference_notes("theory_analyze", "project", Path("x.sonare.json"), False)
    assert sorted(e["pitch"] for e in events) == [60, 64]
    assert [t.id for t in piece.midi_tracks(cast(libsonare.Project, fake))] == [1, 2]


@pytest.mark.parametrize("name", ["A9", "G#9", "Cb-1", "C-2"])
def test_note_names_outside_the_midi_range_are_refused(name: str) -> None:
    with pytest.raises(ToolError, match=rf"theory_check: cantus firmus note '{name}'.*0\.\.127"):
        theory_notes.note("theory_check", name, "cantus firmus note")


@pytest.mark.parametrize(("name", "midi"), [("C-1", 0), ("G9", 127), ("C4", 60)])
def test_note_names_inside_the_midi_range_are_read(name: str, midi: int) -> None:
    assert theory_notes.midi("theory_check", name, "cantus firmus note") == midi
