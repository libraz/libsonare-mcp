"""midi_read, midi_write and midi_edit."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import pytest

from libsonare_mcp.core import piece as core_piece
from libsonare_mcp.core.project import project_file
from libsonare_mcp.core.schema import ToolContext, ToolDef
from libsonare_mcp.tools import midi, midi_edit

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.midi", "libsonare_mcp.tools.midi_edit")
SEC_PER_PPQ = 0.5


def _tools() -> list[ToolDef]:
    return [*midi.tools(), *midi_edit.tools()]


def _lacks(entry: str) -> bool:
    return not hasattr(libsonare.Project, entry)


needs_midi_events = pytest.mark.needs_core
refusal_only = pytest.mark.skipif(
    not _lacks("midi_events"), reason="libsonare provides Project.midi_events"
)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the midi tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _notes(*pitches: int, step: float = 1.0, length: float = 1.0) -> list[dict[str, Any]]:
    return [
        {"pitch": p, "start_ppq": i * step, "length_ppq": length, "velocity": 90}
        for i, p in enumerate(pitches)
    ]


def _lead(*pitches: int, **extra: Any) -> dict[str, Any]:
    return {"name": "lead", "program": 80, "notes": _notes(*pitches), **extra}


def _read_back(path: str | Path, track_index: int = 0) -> list[tuple[int, float, float]]:
    """``(pitch, start_sec, end_sec)`` of one file track, read without Project.midi_events."""
    data = Path(path).read_bytes()
    return [
        (int(t.target_midi), t.start_sec, t.end_sec)
        for t in libsonare.note_targets_from_smf(data, track_index=track_index)
    ]


def _edit_parts(
    tracks: list[dict[str, Any]], ops: list[dict[str, Any]], track: int | str | None = None
) -> tuple[core_piece.Piece, midi_edit._State]:
    """Apply ``ops`` to inline ``tracks`` in memory and return the piece and the state."""
    model = midi_edit.MidiEditInput.model_validate({"source": tracks, "ops": ops, "track": track})
    ctx = ToolContext("midi_edit")
    piece = core_piece.load_piece("midi_edit", model.source)
    state = midi_edit._apply_all(piece, piece.pick("midi_edit", model.track), list(model.ops), ctx)
    return piece, state


def _pitches(piece: core_piece.Piece, index: int = 0) -> list[int]:
    return [n["pitch"] for n in piece.parts[index].notes]


# --- tool table -------------------------------------------------------------------------


def test_tools_listed() -> None:
    defs = {t.name: t for t in _tools()}
    assert list(defs) == ["midi_read", "midi_write", "midi_edit"]
    assert defs["midi_read"].read_only is True
    assert all(not defs[n].read_only for n in ("midi_write", "midi_edit"))


def test_every_field_is_described() -> None:
    for tool in _tools():
        schema = tool.input_model.model_json_schema()
        defs = schema.get("$defs", {})
        for name, prop in schema["properties"].items():
            assert prop.get("description") or "$ref" in prop or "anyOf" in prop, name
        for def_name, node in defs.items():
            for name, prop in node.get("properties", {}).items():
                assert prop.get("description"), f"{tool.name}.{def_name}.{name}"


# --- midi_read --------------------------------------------------------------------------


async def test_read_inline_tracks_tempo_and_meter(call_tool) -> None:
    drums = {
        "name": "kit",
        "is_drum": True,
        "notes": [{"pitch": 36, "start_ppq": 0, "length_ppq": 0.25}],
    }
    data, result = await call_tool("midi_read", {"source": [_lead(60, 62, 64), drums]})
    assert result.is_error is False, data
    lead, kit = data["tracks"]
    assert (lead["id"], lead["name"], lead["channel"], lead["program"]) == (1, "lead", 0, 80)
    assert lead["program_name"] == "Lead 1 (square)"
    assert lead["n_notes"] == 3 and lead["pitch_low"] == 60 and lead["pitch_high"] == 64
    assert (kit["channel"], kit["is_drum"], kit["program_name"]) == (9, True, "GM drum kit")
    assert data["tempo"][0]["tempo_bpm"] == 120.0
    assert data["time_signatures"][0]["numerator"] == 4
    assert data["length_ppq"] == 3.0
    assert data["n_notes_total"] == 4 and len(data["notes"]) == 4
    assert data["source_kind"] == "inline"
    assert "truncated" not in data


async def test_read_pages_the_note_table(call_tool) -> None:
    source = [_lead(*range(40, 60))]
    first, _ = await call_tool("midi_read", {"source": source, "limit": 5})
    assert len(first["notes"]) == 5
    assert first["truncated"] == [{"field": "notes", "returned": 5, "total": 20, "next_offset": 5}]
    rest, _ = await call_tool("midi_read", {"source": source, "offset": 5, "limit": 100})
    assert len(rest["notes"]) == 15 and "truncated" not in rest
    starts = [n["start_ppq"] for n in first["notes"] + rest["notes"]]
    assert starts == sorted(starts)
    past, _ = await call_tool("midi_read", {"source": source, "offset": 99})
    assert past["notes"] == [] and past["truncated"][0]["total"] == 20


async def test_read_track_selection_and_range(call_tool) -> None:
    source = [_lead(60, 62, 64, 65), {"name": "bass", "notes": _notes(36, 38, 40)}]
    data, _ = await call_tool(
        "midi_read",
        {"source": source, "track": "bass", "range": {"start_ppq": 1, "end_ppq": 3}},
    )
    assert [t["name"] for t in data["tracks"]] == ["bass"]
    assert [n["start_ppq"] for n in data["notes"]] == [1.0, 2.0]
    assert {n["track"] for n in data["notes"]} == {2}
    by_id, _ = await call_tool("midi_read", {"source": source, "track": 1})
    assert [t["name"] for t in by_id["tracks"]] == ["lead"]


async def test_read_unknown_track_suggests_names(call_tool) -> None:
    data, result = await call_tool("midi_read", {"source": [_lead(60)], "track": "leed"})
    assert result.is_error is True
    assert "did you mean 'lead'" in data
    data, result = await call_tool("midi_read", {"source": [_lead(60)], "track": 7})
    assert result.is_error is True and "no track with id 7" in data


async def test_read_full_detail_has_bar_beat_and_names(call_tool) -> None:
    source = [
        {
            "name": "kit",
            "is_drum": True,
            "notes": [{"pitch": 36, "start_ppq": 5.5, "length_ppq": 0.25}],
        }
    ]
    data, _ = await call_tool("midi_read", {"source": source, "detail": "full"})
    note = data["notes"][0]
    assert (note["bar"], note["beat"]) == (2, 2.5)
    assert note["name"] == libsonare.Project.gm_drum_name(36)
    concise, _ = await call_tool("midi_read", {"source": source})
    assert "bar" not in concise["notes"][0]


async def test_read_seconds_follow_the_tempo_map(call_tool) -> None:
    data, _ = await call_tool("midi_read", {"source": [_lead(60)], "detail": "full"})
    assert data["length_sec"] == pytest.approx(SEC_PER_PPQ)
    assert not any("ppq_to_seconds" in w for w in data.get("warnings", []))


@refusal_only
async def test_read_of_a_file_names_the_missing_entry(call_tool, fx) -> None:
    for source in (fx.smf_two_tracks, fx.project_song):
        data, result = await call_tool("midi_read", {"source": str(source)})
        assert result.is_error is True
        assert "needs libsonare Project.midi_events" in data


async def test_read_rejects_audio_and_unknown_json(call_tool, fx, tmp_path) -> None:
    data, result = await call_tool("midi_read", {"source": str(fx.sine_440)})
    assert result.is_error is True and "audio file" in data
    other = tmp_path / "notes.json"
    other.write_text("{}")
    data, result = await call_tool("midi_read", {"source": str(other)})
    assert result.is_error is True and "not a music reference" in data


@needs_midi_events
async def test_read_smf_tracks_tempo_and_meter(call_tool, fx) -> None:
    data, result = await call_tool("midi_read", {"source": str(fx.smf_two_tracks)})
    assert result.is_error is False, data
    bass, drums = data["tracks"]
    assert (bass["name"], bass["channel"], bass["program"]) == ("bass", 1, 33)
    assert bass["n_notes"] == 7 and drums["is_drum"] is True and drums["n_notes"] == 10
    assert [(t["start_ppq"], t["tempo_bpm"]) for t in data["tempo"]] == [(0, 120), (6, 90)]
    assert [(m["numerator"], m["denominator"]) for m in data["time_signatures"]] == [
        (3, 4),
        (4, 4),
    ]


@needs_midi_events
async def test_read_project_selects_a_track(call_tool, fx) -> None:
    data, result = await call_tool("midi_read", {"source": str(fx.project_song), "track": "bass"})
    assert result.is_error is False, data
    assert data["source_kind"] == "project"
    assert [t["name"] for t in data["tracks"]] == ["bass"]
    assert data["tracks"][0]["program"] == 33 and data["n_notes_total"] == 64


# --- midi_write -------------------------------------------------------------------------


async def test_write_inline_notes_round_trip(call_tool, tmp_path) -> None:
    out = tmp_path / "lead.mid"
    data, result = await call_tool(
        "midi_write", {"source": [_lead(60, 62, 64)], "output": str(out)}
    )
    assert result.is_error is False, data
    assert data["files"] == [{"path": str(out), "kind": "midi", "format": "mid"}]
    assert _read_back(out) == [
        (60, pytest.approx(0.0), pytest.approx(0.5)),
        (62, pytest.approx(0.5), pytest.approx(1.0)),
        (64, pytest.approx(1.0), pytest.approx(1.5)),
    ]
    project = libsonare.Project()
    project.import_smf(out.read_bytes())
    assert [t.name for t in project.tracks()] == ["lead"]
    assert project.tempo_segments()[0]["bpm"] == pytest.approx(120.0)


async def test_write_tempo_map_and_meter(call_tool, tmp_path) -> None:
    out = tmp_path / "maps.mid"
    _, result = await call_tool(
        "midi_write",
        {
            "source": [_lead(60, 62)],
            "tempo_segments": [
                {"start_ppq": 0, "tempo_bpm": 100},
                {"start_ppq": 4, "tempo_bpm": 90},
            ],
            "time_signatures": [{"start_ppq": 0, "numerator": 3, "denominator": 4}],
            "output": str(out),
        },
    )
    assert result.is_error is False
    project = libsonare.Project()
    project.import_smf(out.read_bytes())
    assert [(s["start_ppq"], round(s["bpm"], 3)) for s in project.tempo_segments()] == [
        (0.0, 100.0),
        (4.0, 90.0),
    ]
    assert [(s["numerator"], s["denominator"]) for s in project.time_signatures()] == [(3, 4)]


async def test_write_two_tracks_keep_programs_and_channels(call_tool, tmp_path) -> None:
    drums = {"name": "kit", "is_drum": True, "notes": _notes(36, 38, step=0.5, length=0.25)}
    out = tmp_path / "two.mid"
    _, result = await call_tool(
        "midi_write", {"source": [_lead(60, 62), drums], "output": str(out)}
    )
    assert result.is_error is False
    assert [p for p, *_ in _read_back(out, 0)] == [60, 62]
    assert [p for p, *_ in _read_back(out, 1)] == [36, 38]


async def test_write_auto_name_dry_run_and_overwrite(call_tool, tmp_path, output_dir) -> None:
    data, result = await call_tool("midi_write", {"source": [_lead(60)], "dry_run": True})
    assert result.is_error is False
    assert data["files"][0]["path"].endswith("inline.write.mid")
    assert not output_dir.exists() or not list(output_dir.iterdir())
    out = tmp_path / "x.mid"
    out.write_bytes(b"keep")
    data, result = await call_tool("midi_write", {"source": [_lead(60)], "output": str(out)})
    assert result.is_error is True and "overwrite" in data
    assert out.read_bytes() == b"keep"
    _, result = await call_tool(
        "midi_write", {"source": [_lead(60)], "output": str(out), "overwrite": True}
    )
    assert result.is_error is False and out.read_bytes() != b"keep"


async def test_write_project_exports_its_tempo(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "song.mid"
    data, result = await call_tool(
        "midi_write", {"source": str(fx.project_song), "output": str(out)}
    )
    assert result.is_error is False, data
    project = libsonare.Project()
    project.import_smf(out.read_bytes())
    assert project.tempo_segments()[0]["bpm"] == pytest.approx(120.0)
    assert [t.name for t in project.tracks()] == ["bass"]


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        ({"output": "x.wav"}, "must end in .mid"),
        ({"tempo_segments": [{"start_ppq": 1, "tempo_bpm": 100}]}, "start at start_ppq 0"),
        ({"time_signatures": [{"start_ppq": 0, "numerator": 4, "denominator": 3}]}, "denominator"),
        ({"source": []}, "at least 1"),
        (
            {
                "source": [
                    {"notes": [{"pitch": 60, "start_ppq": 0, "length_ppq": 1, "velocity": 0}]}
                ]
            },
            "velocity",
        ),
        ({"source": [{"notes": [{"pitch": 128, "start_ppq": 0, "length_ppq": 1}]}]}, "pitch"),
        ({"source": [{"notes": [{"pitch": 60, "start_ppq": 0, "length_ppq": 0}]}]}, "length_ppq"),
        ({"source": [{"channel": 9, "notes": []}]}, "drum channel"),
        ({"source": [{"is_drum": True, "channel": 3, "notes": []}]}, "channel 9"),
    ],
)
async def test_write_rejects_bad_arguments(call_tool, arguments: dict, message: str) -> None:
    data, result = await call_tool("midi_write", {"source": [_lead(60)], **arguments})
    assert result.is_error is True
    assert message in data


async def test_write_project_refuses_inline_maps_and_other_paths(call_tool, fx) -> None:
    data, result = await call_tool(
        "midi_write",
        {"source": str(fx.project_song), "tempo_segments": [{"start_ppq": 0, "tempo_bpm": 90}]},
    )
    assert result.is_error is True and "inline tracks only" in data
    data, result = await call_tool("midi_write", {"source": str(fx.smf_two_tracks)})
    assert result.is_error is True and "must be a project file" in data


# --- midi_edit: ops (in memory) ---------------------------------------------------------


def test_transpose_semitones_interval_and_key() -> None:
    piece, _ = _edit_parts([_lead(60, 64, 67)], [{"op": "transpose", "shift_semitones": -2}])
    assert _pitches(piece) == [58, 62, 65]
    piece, _ = _edit_parts([_lead(60, 64, 67)], [{"op": "transpose", "interval": "M3"}])
    assert _pitches(piece) == [64, 68, 71]
    piece, _ = _edit_parts([_lead(60, 64, 67)], [{"op": "transpose", "interval": "-P5"}])
    assert _pitches(piece) == [53, 57, 60]
    # C E G detected as C major; D major is two semitones up.
    piece, state = _edit_parts(
        [_lead(60, 64, 67, 60, 64, 67)], [{"op": "transpose", "to_key": "D major"}]
    )
    assert _pitches(piece)[:3] == [62, 66, 69]
    assert any("estimated" in w for w in state.warnings)


def test_transpose_diatonic_stays_in_key() -> None:
    piece, _ = _edit_parts(
        [_lead(60, 62, 64, 65, 67, 69, 71, 72)],
        [{"op": "transpose", "interval": "M3", "diatonic": True}],
    )
    assert _pitches(piece) == [64, 65, 67, 69, 71, 72, 74, 76]


def test_transpose_out_of_range_names_the_op() -> None:
    with pytest.raises(
        midi_edit.ToolError, match=r"ops\[0\] \(transpose\): pitch 120 would become 130"
    ):
        _edit_parts([_lead(120)], [{"op": "transpose", "shift_semitones": 10}])


def test_pitched_ops_skip_drums_with_a_warning() -> None:
    kit = {"name": "kit", "is_drum": True, "notes": _notes(36, 38)}
    piece, state = _edit_parts(
        [_lead(60), kit],
        [{"op": "transpose", "shift_semitones": 5}, {"op": "velocity", "velocity": 50}],
    )
    assert _pitches(piece, 0) == [65] and _pitches(piece, 1) == [36, 38]
    assert any("skipped the drum track 'kit'" in w for w in state.warnings)
    assert {n["velocity"] for n in piece.parts[1].notes} == {50}


def test_key_ops_on_drums_alone_say_what_to_do() -> None:
    kit = {"name": "kit", "is_drum": True, "notes": _notes(36, 38)}
    with pytest.raises(
        midi_edit.ToolError, match=r"no pitched notes to detect a key from\. Select"
    ):
        _edit_parts([kit], [{"op": "transpose", "to_key": "D major"}])


def test_quantize_moves_notes_to_the_grid() -> None:
    notes = [
        {"pitch": 60, "start_ppq": 0.07, "length_ppq": 0.9, "velocity": 90},
        {"pitch": 62, "start_ppq": 1.2, "length_ppq": 0.9, "velocity": 90},
    ]
    piece, _ = _edit_parts(
        [{"notes": notes}], [{"op": "quantize", "grid": "1/4", "strength_ratio": 1}]
    )
    assert [(n["start_ppq"], n["length_ppq"]) for n in piece.parts[0].notes] == [
        (0.0, 1.0),
        (1.0, 1.0),
    ]
    half, _ = _edit_parts(
        [{"notes": notes[:1]}], [{"op": "quantize", "grid": "1/4", "strength_ratio": 0.5}]
    )
    assert half.parts[0].notes[0]["start_ppq"] == pytest.approx(0.035)
    swung, _ = _edit_parts(
        [{"notes": [{"pitch": 60, "start_ppq": 0.5, "length_ppq": 0.25}]}],
        [{"op": "quantize", "grid": "1/8", "swing_ratio": 1}],
    )
    assert swung.parts[0].notes[0]["start_ppq"] == pytest.approx(0.5 + 0.5 / 2)


def test_velocity_modes() -> None:
    notes = [
        {"pitch": 60 + i, "start_ppq": i, "length_ppq": 1, "velocity": v}
        for i, v in enumerate((40, 80, 120))
    ]
    source = [{"notes": notes}]
    piece, _ = _edit_parts(source, [{"op": "velocity", "scale_ratio": 2}])
    assert [n["velocity"] for n in piece.parts[0].notes] == [80, 127, 127]
    piece, _ = _edit_parts(source, [{"op": "velocity", "compress_ratio": 1}])
    assert {n["velocity"] for n in piece.parts[0].notes} == {80}
    piece, _ = _edit_parts(source, [{"op": "velocity", "velocity": 64}])
    assert {n["velocity"] for n in piece.parts[0].notes} == {64}


def test_filter_pitch_and_range() -> None:
    piece, state = _edit_parts(
        [_lead(50, 60, 70, 80)],
        [
            {"op": "filter", "pitch_min": 55, "pitch_max": 75},
            {"op": "filter", "range": {"start_ppq": 2, "end_ppq": 4}},
        ],
    )
    assert _pitches(piece) == [70]
    assert state.applied[0]["detail"] == "kept 2 of 4 notes"


def test_transform_invert_and_retrograde() -> None:
    piece, _ = _edit_parts([_lead(60, 62, 64)], [{"op": "transform", "kind": "invert"}])
    assert _pitches(piece) == [60, 58, 56]
    piece, _ = _edit_parts([_lead(60, 62, 64)], [{"op": "transform", "kind": "retrograde"}])
    assert _pitches(piece) == [64, 62, 60]
    with pytest.raises(midi_edit.ToolError, match="outside 0-127"):
        _edit_parts([_lead(10, 120)], [{"op": "transform", "kind": "invert", "pivot": 0}])


def test_arpeggiate_spreads_a_chord_over_its_length() -> None:
    chord = [
        {"pitch": p, "start_ppq": 0, "length_ppq": 1, "velocity": 70 + p % 7} for p in (60, 64, 67)
    ]
    piece, _ = _edit_parts(
        [{"notes": chord}], [{"op": "arpeggiate", "pattern": "up", "rate": "1/8"}]
    )
    assert [(n["pitch"], n["start_ppq"], n["length_ppq"]) for n in piece.parts[0].notes] == [
        (60, 0.0, 0.5),
        (64, 0.5, 0.5),
    ]
    piece, _ = _edit_parts(
        [{"notes": chord}], [{"op": "arpeggiate", "pattern": "upDown", "rate": "1/16"}]
    )
    assert _pitches(piece) == [60, 64, 67, 64]


def test_humanize_is_seeded_and_keeps_notes() -> None:
    source = [_lead(60, 62, 64, 65)]
    a, _ = _edit_parts(source, [{"op": "humanize", "seed": 3}])
    b, _ = _edit_parts(source, [{"op": "humanize", "seed": 3}])
    c, _ = _edit_parts(source, [{"op": "humanize", "seed": 4}])
    starts = lambda piece: [n["start_ppq"] for n in piece.parts[0].notes]  # noqa: E731
    assert starts(a) == starts(b) != starts(c)
    assert sorted(_pitches(a)) == [60, 62, 64, 65]
    assert all(abs(s - i) <= 0.02 + 1e-9 for i, s in enumerate(starts(a)) if s)


def test_fold_to_range_moves_notes_by_octaves() -> None:
    piece, _ = _edit_parts([_lead(20, 100)], [{"op": "foldToRange", "instrument": "bass4"}])
    low, high = _pitches(piece)
    assert 28 <= low <= 67 and 28 <= high <= 67 and low % 12 == 20 % 12 and high % 12 == 100 % 12
    with pytest.raises(
        midi_edit.ToolError, match=r"midi_edit: ops\[0\] \(foldToRange\): unknown instrument 'tuba'"
    ):
        _edit_parts([_lead(60)], [{"op": "foldToRange", "instrument": "tuba"}])


def test_groove_takes_the_feel_of_another_source() -> None:
    donor = [
        {
            "notes": [
                {"pitch": 36, "start_ppq": i + (0.15 if i % 2 else 0), "length_ppq": 0.25}
                for i in range(8)
            ]
        }
    ]
    ops = [{"op": "groove", "reference": donor, "subdivision": "1/16"}]
    straight = [
        {"notes": [{"pitch": 42, "start_ppq": i * 0.5, "length_ppq": 0.25} for i in range(8)]}
    ]
    piece, state = _edit_parts(straight, ops)
    assert len(piece.parts[0].notes) == 8
    assert state.applied[0]["op"] == "groove"
    mismatch = [{"notes": donor[0]["notes"]}]
    bad_meter = midi_edit.MidiEditInput.model_validate({"source": mismatch, "ops": ops})
    piece = core_piece.load_piece("midi_edit", bad_meter.source)
    piece.meter[0]["numerator"] = 3
    with pytest.raises(midi_edit.ToolError, match="same time signature"):
        midi_edit._apply_all(piece, piece.parts, list(bad_meter.ops), ToolContext("midi_edit"))


def test_track_selection_limits_the_ops() -> None:
    source = [_lead(60), {"name": "bass", "notes": _notes(36)}]
    piece, state = _edit_parts(source, [{"op": "transpose", "shift_semitones": 12}], track="bass")
    assert _pitches(piece, 0) == [60] and _pitches(piece, 1) == [48]
    assert state.applied[0]["tracks"] == ["bass"]


def test_channels_survive_a_libcantus_round_trip() -> None:
    source = [
        {
            "name": "two channels",
            "notes": _notes(60, 62, 64),
        }
    ]
    piece = core_piece.load_piece(
        "midi_edit",
        midi_edit.MidiEditInput.model_validate(
            {"source": source, "ops": [{"op": "humanize"}]}
        ).source,
    )
    piece.parts[0].notes[1]["channel"] = 3
    model = midi_edit.MidiEditInput.model_validate(
        {"source": source, "ops": [{"op": "humanize", "seed": 1}]}
    )
    midi_edit._apply_all(piece, piece.parts, list(model.ops), ToolContext("midi_edit"))
    assert sorted((n["pitch"], n["channel"]) for n in piece.parts[0].notes) == [
        (60, 0),
        (62, 3),
        (64, 0),
    ]


def test_merge_tracks_keeps_the_first_name_channel_and_program() -> None:
    source = [
        _lead(72, 74),
        {"name": "pad", "program": 88, "channel": 2, "notes": _notes(60)},
        {"name": "kick", "is_drum": True, "notes": _notes(36)},
    ]
    piece, state = _edit_parts(source, [{"op": "mergeTracks"}])
    assert [p.name for p in piece.parts] == ["lead", "kick"]
    lead = piece.parts[0]
    assert lead.program == 80 and {n["channel"] for n in lead.notes} == {0}
    assert sorted(n["pitch"] for n in lead.notes) == [60, 72, 74]
    assert state.restructured and state.applied[0]["tracks"] == ["lead"]
    with pytest.raises(midi_edit.ToolError, match="mix drum and pitched"):
        _edit_parts(source, [{"op": "mergeTracks", "tracks": ["lead", "kick"]}])
    with pytest.raises(midi_edit.ToolError, match="two or more tracks but got 1"):
        _edit_parts(source, [{"op": "mergeTracks", "tracks": [1, "lead"]}])


def test_split_by_pitch_adds_a_high_track() -> None:
    piece, _ = _edit_parts([_lead(48, 60, 72)], [{"op": "splitByPitch", "pitch": 60}])
    assert [(p.id, p.name) for p in piece.parts] == [(1, "lead low"), (2, "lead high")]
    assert _pitches(piece, 0) == [48] and _pitches(piece, 1) == [60, 72]
    assert piece.parts[1].program == 80


def test_retime_scales_notes_and_maps_only_for_every_track() -> None:
    source = [_lead(60, 62), {"name": "bass", "notes": _notes(36)}]
    piece, state = _edit_parts(source, [{"op": "retime", "factor_ratio": 2}])
    assert [(n["start_ppq"], n["length_ppq"]) for n in piece.parts[0].notes] == [
        (0.0, 2.0),
        (2.0, 2.0),
    ]
    assert not state.warnings
    piece, state = _edit_parts(source, [{"op": "retime", "factor_ratio": 0.5}], track="bass")
    assert (
        piece.parts[1].notes[0]["length_ppq"] == 0.5 and piece.parts[0].notes[1]["start_ppq"] == 1
    )
    assert "only the selected tracks" in state.warnings[0]


def test_set_tempo_and_program_change_the_piece() -> None:
    source = [_lead(60), {"name": "kick", "is_drum": True, "notes": _notes(36)}]
    piece, state = _edit_parts(
        source, [{"op": "setTempo", "tempo_bpm": 90}, {"op": "setProgram", "program": 33}]
    )
    assert piece.tempo == [{"start_ppq": 0.0, "tempo_bpm": 90.0}]
    assert piece.parts[0].program == 33 and piece.parts[1].program == 0
    assert "setProgram skipped the drum track 'kick'" in state.warnings


def test_structure_ops_refuse_a_project() -> None:
    tracks = [core_piece.Part(1, "lead", 80, _notes(60))]
    tempo = [{"start_ppq": 0.0, "tempo_bpm": 120.0}]
    meter = [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}]
    model = midi_edit.MidiEditInput.model_validate(
        {"source": [_lead(60)], "ops": [{"op": "setTempo", "tempo_bpm": 90}]}
    )
    piece = core_piece.Piece("project", "song", tracks, tempo, meter)
    with pytest.raises(midi_edit.ToolError, match="Use project_edit"):
        midi_edit._apply_all(piece, piece.parts, list(model.ops), ToolContext("midi_edit"))


async def test_edit_structure_ops_write_the_new_tracks(call_tool, tmp_path) -> None:
    out = tmp_path / "split.mid"
    data, result = await call_tool(
        "midi_edit",
        {
            "source": [_lead(48, 72)],
            "ops": [
                {"op": "splitByPitch", "pitch": 60},
                {"op": "setTempo", "tempo_bpm": 60},
            ],
            "output": str(out),
        },
    )
    assert result.is_error is False, data
    assert [t["name"] for t in data["tracks"]] == ["lead low", "lead high"]
    assert [p for p, *_ in _read_back(out, 0)] == [48]
    assert [(p, s) for p, s, _ in _read_back(out, 1)] == [(72, 1.0)]


# --- midi_edit: tool --------------------------------------------------------------------


async def test_edit_inline_writes_a_new_mid(call_tool, tmp_path) -> None:
    out = tmp_path / "edited.mid"
    data, result = await call_tool(
        "midi_edit",
        {
            "source": [_lead(60, 62, 64)],
            "ops": [{"op": "transpose", "shift_semitones": 2}, {"op": "filter", "pitch_min": 63}],
            "output": str(out),
        },
    )
    assert result.is_error is False, data
    assert [p for p, *_ in _read_back(out)] == [64, 66]
    assert data["n_notes_before"] == 3 and data["n_notes_after"] == 2
    assert [a["op"] for a in data["applied"]] == ["transpose", "filter"]
    assert data["files"][0] == {"path": str(out), "kind": "midi", "format": "mid"}
    assert data["tracks"][0]["pitch_low"] == 64


async def test_edit_dry_run_and_auto_name(call_tool, output_dir) -> None:
    data, result = await call_tool(
        "midi_edit",
        {"source": [_lead(60)], "ops": [{"op": "velocity", "velocity": 40}], "dry_run": True},
    )
    assert result.is_error is False
    assert data["files"][0]["path"].endswith("inline.edit.mid")
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_edit_warns_when_nothing_changes(call_tool) -> None:
    data, _ = await call_tool(
        "midi_edit",
        {
            "source": [_lead(60)],
            "ops": [{"op": "transpose", "shift_semitones": 0}],
            "dry_run": True,
        },
    )
    assert "the ops changed no notes" in data["warnings"]


@pytest.mark.parametrize(
    ("ops", "message"),
    [
        ([], "at least 1"),
        ([{"op": "transpose"}], "exactly one of shift_semitones, interval, to_key"),
        ([{"op": "transpose", "shift_semitones": 1, "diatonic": True}], "diatonic needs"),
        ([{"op": "velocity", "scale_ratio": 1, "velocity": 3}], "exactly one of scale_ratio"),
        ([{"op": "filter"}], "at least one of"),
        ([{"op": "filter", "pitch_min": 70, "pitch_max": 60}], "above pitch_max"),
        ([{"op": "quantize", "grid": "1/3"}], "grid"),
        ([{"op": "arpeggiate", "pattern": "sideways"}], "pattern"),
        ([{"op": "tempo"}], "op"),
        ([{"op": "transpose", "shift_semitones": 1.5}], "integer"),
        ([{"op": "transpose", "shift_semitones": 97}], "less than or equal to 96"),
        ([{"op": "quantize", "strength_ratio": float("nan")}], "valid number"),
    ],
)
async def test_edit_rejects_bad_ops(call_tool, ops: list, message: str) -> None:
    data, result = await call_tool("midi_edit", {"source": [_lead(60)], "ops": ops})
    assert result.is_error is True
    assert message in data


async def test_edit_op_limit(call_tool) -> None:
    op = {"op": "transpose", "shift_semitones": 0}
    _, result = await call_tool(
        "midi_edit", {"source": [_lead(60)], "ops": [op] * 64, "dry_run": True}
    )
    assert result.is_error is False
    data, result = await call_tool("midi_edit", {"source": [_lead(60)], "ops": [op] * 65})
    assert result.is_error is True and "at most 64" in data


async def test_edit_output_extension_follows_the_source(call_tool, fx) -> None:
    ops = [{"op": "transpose", "shift_semitones": 1}]
    data, result = await call_tool(
        "midi_edit", {"source": [_lead(60)], "ops": ops, "output": "x.sonare.json"}
    )
    assert result.is_error is True and "must end in .mid" in data
    data, result = await call_tool(
        "midi_edit", {"source": str(fx.project_song), "ops": ops, "output": "x.mid"}
    )
    assert result.is_error is True and ".sonare.json" in data


@refusal_only
async def test_edit_of_a_file_names_the_missing_entry(call_tool, fx) -> None:
    ops = [{"op": "transpose", "shift_semitones": 1}]
    for source in (fx.smf_two_tracks, fx.project_song):
        data, result = await call_tool("midi_edit", {"source": str(source), "ops": ops})
        assert result.is_error is True
        assert "needs libsonare Project.midi_events" in data


@needs_midi_events
async def test_edit_project_rewrites_one_track_in_place(call_tool, fx, tmp_path) -> None:
    target = tmp_path / "song.sonare.json"
    target.write_bytes(Path(fx.project_song).read_bytes())
    data, result = await call_tool(
        "midi_edit",
        {
            "source": str(target),
            "track": "bass",
            "ops": [{"op": "transpose", "shift_semitones": 12}],
        },
    )
    assert result.is_error is False, data
    assert data["files"] == [project_file(target)]
    after, _ = await call_tool("midi_read", {"source": str(target), "track": "bass"})
    assert after["tracks"][0]["pitch_low"] == 41 + 12


@needs_midi_events
async def test_edit_smf_keeps_tempo_and_meter(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "edited.mid"
    _, result = await call_tool(
        "midi_edit",
        {
            "source": str(fx.smf_two_tracks),
            "ops": [{"op": "transpose", "shift_semitones": 2}],
            "output": str(out),
        },
    )
    assert result.is_error is False
    project = libsonare.Project()
    project.import_smf(out.read_bytes())
    assert [round(s["bpm"], 3) for s in project.tempo_segments()] == [120.0, 90.0]


async def test_write_names_the_output_after_the_whole_project_stem(fx, tmp_path, call_tool) -> None:
    source = tmp_path / "my.song.sonare.json"
    source.write_bytes(fx.project_song.read_bytes())
    data, result = await call_tool("midi_write", {"source": str(source), "dry_run": True})
    assert result.is_error is False, data
    name = Path(data["files"][0]["path"]).name
    assert name.startswith("my.song") and ".sonare" not in name, name
