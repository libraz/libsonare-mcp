"""A .mid track is addressed the same way everywhere: its id from 1 or its unique name."""

from __future__ import annotations

import libsonare
import pytest

from libsonare_mcp.core import piece
from libsonare_mcp.core.errors import ToolError

TOOL = "test"


@pytest.mark.parametrize(("ref", "index"), [(1, 0), (2, 1), ("bass", 0), ("drums", 1)])
def test_smf_track_index_takes_the_ids_and_names_midi_read_lists(fx, ref, index) -> None:
    smf = fx.smf_two_tracks.read_bytes()
    project = libsonare.Project()
    project.import_smf(smf)
    assert [(t.id, t.name) for t in project.tracks()] == [(1, "bass"), (2, "drums")]
    assert piece.smf_track_index(TOOL, smf, ref) == index


@pytest.mark.parametrize(
    ("ref", "expected"),
    [(0, "no track with id 0. Pass one of the ids 1, 2"), ("lead", "unknown track 'lead'")],
)
def test_smf_track_index_refuses_what_the_file_lacks(fx, ref, expected) -> None:
    with pytest.raises(ToolError, match=expected):
        piece.smf_track_index(TOOL, fx.smf_two_tracks.read_bytes(), ref)


def test_a_bare_project_file_name_takes_the_project_stem(fx, tmp_path, monkeypatch) -> None:
    target = tmp_path / ".sonare.json"
    target.write_bytes(fx.project_song.read_bytes())
    monkeypatch.setattr(piece, "_project_parts", lambda tool, project: [])
    assert piece.load_piece("midi_edit", str(target)).stem == "project"


def test_an_empty_inline_track_keeps_its_channel_and_drum_flag() -> None:
    from libsonare_mcp.core.schema import InlineTrack

    parts = piece.inline_parts(
        TOOL,
        [
            InlineTrack(name="kit", is_drum=True, notes=[]),
            InlineTrack(name="pad", program=5, channel=3, notes=[]),
        ],
    )
    assert [(p.channel, p.is_drum) for p in parts] == [(9, True), (3, False)]
    rows = piece.track_rows(parts, full=False)
    assert [(r["channel"], r["is_drum"]) for r in rows] == [(9, True), (3, False)]
