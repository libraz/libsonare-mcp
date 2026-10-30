"""midi_read, midi_write, midi_edit and midi_render."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import soundfile as sf

from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.core.score import Score, load_source
from libsonare_mcp.tools import midi

pytestmark = pytest.mark.anyio


def _notes(*pitches: int, step: float = 1.0, dur: float = 1.0) -> list[dict[str, Any]]:
    return [
        {"pitch": p, "startBeat": i * step, "durationBeat": dur, "velocity": 90}
        for i, p in enumerate(pitches)
    ]


def _score(**extra: Any) -> dict[str, Any]:
    return {
        "tracks": [{"name": "lead", "channel": 1, "program": 0, "notes": _notes(60, 62, 64)}]
    } | extra


def _pitches(score: Score, track: int = 0) -> list[int]:
    return [n.pitch for n in score.tracks[track].notes]


async def _edit(call_tool, tmp_path: Path, source: Any, ops: list[dict[str, Any]], **extra: Any):
    out = tmp_path / "edited.json"
    data, result = await call_tool(
        "midi_edit",
        {"source": source, "ops": ops, "output": str(out), "overwrite": True, **extra},
    )
    assert result.is_error is False, data
    return data, load_source("test", str(out))


# --- registry ---------------------------------------------------------------------------


def test_tools_listed() -> None:
    defs = {t.name: t for t in midi.tools()}
    assert list(defs) == ["midi_read", "midi_write", "midi_edit", "midi_render"]
    assert defs["midi_read"].read_only is True
    assert all(not defs[n].read_only for n in ("midi_write", "midi_edit", "midi_render"))


def test_every_field_is_described() -> None:
    for tool in midi.tools():
        schema = tool.input_model.model_json_schema()
        defs = schema.get("$defs", {})
        for name, prop in schema["properties"].items():
            assert prop.get("description") or "$ref" in prop or "anyOf" in prop, name
        for def_name, node in defs.items():
            for name, prop in node.get("properties", {}).items():
                assert prop.get("description"), f"{tool.name}.{def_name}.{name}"


# --- midi_read --------------------------------------------------------------------------


async def test_read_smf_tracks_tempo_and_meter(call_tool, fx) -> None:
    data, result = await call_tool("midi_read", {"source": str(fx.smf_two_tracks)})
    assert result.is_error is False
    bass, drums = data["tracks"]
    assert (bass["name"], bass["channel"], bass["program"]) == ("bass", 1, 33)
    assert bass["program_name"] == "Electric Bass (finger)"
    assert bass["note_count"] == 7
    assert bass["pitch_range"]["low"] == 36 and bass["pitch_range"]["high"] == 43
    assert drums["is_drum"] is True and drums["channel"] == 10 and drums["note_count"] == 10
    assert [(p["start_beat"], p["bpm"]) for p in data["tempo"]] == [(0, 120), (6, 90)]
    assert [(m["numerator"], m["denominator"]) for m in data["time_signatures"]] == [
        (3, 4),
        (4, 4),
    ]
    assert data["length_beats"] == pytest.approx(9.25)
    # 6 beats at 120 BPM, then 3.25 beats at 90 BPM
    assert data["length_seconds"] == pytest.approx(3.0 + 3.25 * 60 / 90, abs=1e-3)
    assert data["notes_total"] == 17 and len(data["notes"]) == 17
    assert "next_offset" not in data


async def test_read_pages_the_note_table(call_tool, fx) -> None:
    first, _ = await call_tool("midi_read", {"source": str(fx.smf_two_tracks), "limit": 5})
    assert len(first["notes"]) == 5 and first["next_offset"] == 5
    rest, _ = await call_tool(
        "midi_read", {"source": str(fx.smf_two_tracks), "offset": 5, "limit": 100}
    )
    assert len(rest["notes"]) == 12 and "next_offset" not in rest
    starts = [n["start_beat"] for n in first["notes"] + rest["notes"]]
    assert starts == sorted(starts)


async def test_read_track_filter_and_range(call_tool, fx) -> None:
    data, _ = await call_tool(
        "midi_read",
        {
            "source": str(fx.smf_two_tracks),
            "tracks": ["bass"],
            "range_beats": {"start_beat": 2, "end_beat": 5},
        },
    )
    assert [t["name"] for t in data["tracks"]] == ["bass"]
    assert [n["start_beat"] for n in data["notes"]] == [2, 3, 4.5]
    assert {n["track"] for n in data["notes"]} == {0}


async def test_read_full_detail_has_bar_beat_seconds_and_names(call_tool, fx) -> None:
    data, _ = await call_tool(
        "midi_read", {"source": str(fx.smf_two_tracks), "detail": "full", "tracks": ["bass"]}
    )
    by_start = {n["start_beat"]: n for n in data["notes"]}
    assert (by_start[4.5]["bar"], by_start[4.5]["beat"]) == (2, 2.5)
    assert (by_start[6]["bar"], by_start[6]["beat"]) == (3, 1.0)
    assert by_start[6]["start_seconds"] == pytest.approx(3.0, abs=1e-3)
    assert by_start[0]["name"] == "C2"
    assert data["tracks"][0]["velocity"] == {"min": 100, "max": 100, "mean": 100.0}
    drums, _ = await call_tool(
        "midi_read", {"source": str(fx.smf_two_tracks), "detail": "full", "tracks": [1]}
    )
    assert drums["notes"][0]["name"] == "Bass Drum 1"


async def test_read_inline_sources(call_tool) -> None:
    data, _ = await call_tool("midi_read", {"source": _notes(60, 64, 67)})
    assert data["tracks"][0]["note_count"] == 3
    data, _ = await call_tool("midi_read", {"source": _score(key="C major")})
    assert data["key"] == "C major" and "key C major" in data["summary"]


async def test_read_score_json_file(call_tool, tmp_path) -> None:
    path = tmp_path / "piece.json"
    path.write_text(json.dumps(_score()))
    data, result = await call_tool("midi_read", {"source": str(path)})
    assert result.is_error is False and data["notes_total"] == 3


async def test_read_rejections(call_tool, fx, tmp_path) -> None:
    src = str(fx.smf_two_tracks)
    data, result = await call_tool("midi_read", {"source": src, "tracks": ["bas"]})
    assert result.is_error and "bass" in data
    for bad in (
        {"source": src, "limit": 1001},
        {"source": src, "limit": 0},
        {"source": src, "offset": 2**31},
        {"source": src, "offset": -1},
        {"source": src, "range_beats": {"start_beat": 4, "end_beat": 4}},
        {"source": src, "tracks": []},
        {"source": src, "limt": 5},
    ):
        data, result = await call_tool("midi_read", bad)
        assert result.is_error, bad
    data, result = await call_tool("midi_read", {"source": str(tmp_path / "missing.mid")})
    assert result.is_error and "no such file" in data
    empty = tmp_path / "empty.mid"
    empty.write_bytes(b"")
    data, result = await call_tool("midi_read", {"source": str(empty)})
    assert result.is_error and "midi_read" in data
    data, result = await call_tool("midi_read", {"source": []})
    assert result.is_error and "empty" in data
    data, result = await call_tool("midi_read", {"source": [{"pitch": 200}]})
    assert result.is_error and "not a valid score" in data


# --- midi_write -------------------------------------------------------------------------


async def test_write_mid_round_trips(call_tool, tmp_path) -> None:
    out = tmp_path / "lead.mid"
    data, result = await call_tool(
        "midi_write", {"score": _score(key="C major"), "output": str(out)}
    )
    assert result.is_error is False and out.is_file()
    assert data["files"][0] == {"path": str(out), "kind": "midi", "format": "mid"}
    back = load_source("test", str(out))
    assert _pitches(back) == [60, 62, 64]
    assert back.tracks[0].name == "lead"


async def test_write_json_and_default_name(call_tool, tmp_path) -> None:
    out = tmp_path / "piece.json"
    _, result = await call_tool("midi_write", {"score": _score(), "output": str(out)})
    assert result.is_error is False
    assert json.loads(out.read_text())["format"] == "libsonare-mcp/score@1"
    data, result = await call_tool("midi_write", {"score": str(out)})
    assert result.is_error is False
    path = Path(data["files"][0]["path"])
    assert path.name == "piece.write.mid" and path.is_file()


async def test_write_dry_run_and_overwrite(call_tool, tmp_path) -> None:
    out = tmp_path / "x.mid"
    data, result = await call_tool(
        "midi_write", {"score": _score(), "output": str(out), "dry_run": True}
    )
    assert result.is_error is False and not out.exists()
    assert data["files"][0]["path"] == str(out)
    await call_tool("midi_write", {"score": _score(), "output": str(out)})
    data, result = await call_tool("midi_write", {"score": _score(), "output": str(out)})
    assert result.is_error and "overwrite" in data
    _, result = await call_tool(
        "midi_write", {"score": _score(), "output": str(out), "overwrite": True}
    )
    assert result.is_error is False


async def test_write_rejections(call_tool, fx, tmp_path) -> None:
    data, result = await call_tool("midi_write", {"score": str(fx.smf_two_tracks)})
    assert result.is_error and "midi_edit" in data
    data, result = await call_tool("midi_write", {"score": _score(), "output": "x.wav"})
    assert result.is_error and ".mid" in data
    data, result = await call_tool("midi_write", {"score": {"tracks": "nope"}})
    assert result.is_error and "not a valid score" in data
    _, result = await call_tool("midi_write", {"score": _score(), "extra": 1})
    assert result.is_error


# --- midi_edit: transpose ---------------------------------------------------------------


async def test_transpose_semitones_updates_key_and_chords(call_tool, tmp_path) -> None:
    src = _score(key="C major", chords=[{"symbol": "Am7", "startBeat": 0, "endBeat": 3}])
    data, out = await _edit(call_tool, tmp_path, src, [{"op": "transpose", "semitones": 2}])
    assert _pitches(out) == [62, 64, 66]
    assert out.key == "D major"
    assert out.chords is not None and out.chords[0].symbol == "Bm7"
    assert data["applied"][0]["op"] == "transpose"


async def test_transpose_to_key_takes_the_shortest_way(call_tool, tmp_path) -> None:
    _, up = await _edit(
        call_tool, tmp_path, _score(key="C major"), [{"op": "transpose", "to_key": "D major"}]
    )
    assert _pitches(up) == [62, 64, 66] and up.key == "D major"
    _, down = await _edit(
        call_tool, tmp_path, _score(key="C major"), [{"op": "transpose", "to_key": "A major"}]
    )
    assert _pitches(down) == [57, 59, 61]


async def test_transpose_to_key_detects_a_missing_key(call_tool, tmp_path) -> None:
    src = {"tracks": [{"name": "t", "notes": _notes(60, 64, 67, 64, 60, 67)}]}
    data, out = await _edit(call_tool, tmp_path, src, [{"op": "transpose", "to_key": "D major"}])
    assert _pitches(out) == [62, 66, 69, 66, 62, 69]
    assert any("estimated" in w for w in data["warnings"])


async def test_transpose_interval_and_diatonic(call_tool, tmp_path) -> None:
    _, out = await _edit(
        call_tool, tmp_path, _score(key="C major"), [{"op": "transpose", "interval": "-P5"}]
    )
    assert _pitches(out) == [53, 55, 57]
    _, out = await _edit(
        call_tool,
        tmp_path,
        _score(key="C major"),
        [{"op": "transpose", "interval": "M3", "diatonic": True}],
    )
    assert _pitches(out) == [64, 65, 67]  # two scale degrees up in C major
    assert out.key == "C major"


async def test_transpose_skips_drums_and_honours_tracks(call_tool, fx, tmp_path) -> None:
    data, out = await _edit(
        call_tool, tmp_path, str(fx.smf_two_tracks), [{"op": "transpose", "semitones": 12}]
    )
    assert _pitches(out, 0)[:2] == [48, 55]
    assert _pitches(out, 1)[:2] == [36, 38]
    assert any("drum" in w for w in data["warnings"])
    _, out = await _edit(
        call_tool,
        tmp_path,
        {"tracks": [{"name": "a", "notes": _notes(60)}, {"name": "b", "notes": _notes(60)}]},
        [{"op": "transpose", "semitones": 1, "tracks": ["b"]}],
    )
    assert (_pitches(out, 0), _pitches(out, 1)) == ([60], [61])


async def test_transpose_out_of_range_is_an_error(call_tool, tmp_path) -> None:
    data, result = await call_tool(
        "midi_edit",
        {"source": _notes(120), "ops": [{"op": "transpose", "semitones": 12}], "dry_run": True},
    )
    assert result.is_error and "outside 0-127" in data and "ops[0]" in data


@pytest.mark.parametrize(
    "op",
    [
        {"op": "transpose"},
        {"op": "transpose", "semitones": 1, "interval": "M3"},
        {"op": "transpose", "semitones": 1, "diatonic": True},
        {"op": "transpose", "semitones": 1.5},
        {"op": "transpose", "semitones": 97},
        {"op": "transpose", "interval": "banana"},
        {"op": "transpose", "semitone": 1},
        {"op": "shuffle"},
        {"op": "quantize", "grid": "1/7"},
        {"op": "quantize", "strength": 1.5},
        {"op": "humanize", "seed": 2**32},
        {"op": "humanize", "seed": 1.0},
        {"op": "velocity"},
        {"op": "velocity", "scale": 1.2, "set": 100},
        {"op": "velocity", "set": 0},
        {"op": "filter"},
        {"op": "filter", "pitch_min": 70, "pitch_max": 60},
        {"op": "set_program", "track": 0, "program": 33.0},
        {"op": "set_program", "track": 0, "program": 128},
        {"op": "retime", "factor": 0},
        {"op": "set_tempo", "bpm": 0},
        {"op": "merge_tracks", "tracks": ["only one"]},
        {"op": "groove", "subdivision": "1/16"},
        {"op": "groove", "from": [], "subdivision": "1/3"},
        {"op": "fold_to_range", "instrument": "kazoo"},
    ],
)
async def test_edit_op_validation(call_tool, op) -> None:
    _, result = await call_tool("midi_edit", {"source": _notes(60), "ops": [op], "dry_run": True})
    assert result.is_error, op


async def test_unknown_op_field_suggests_the_name(call_tool) -> None:
    data, result = await call_tool(
        "midi_edit",
        {"source": _notes(60), "ops": [{"op": "transpose", "semitone": 1}], "dry_run": True},
    )
    assert result.is_error and "semitones" in data


# --- midi_edit: other ops ---------------------------------------------------------------


async def test_quantize_snaps_and_swings(call_tool, tmp_path) -> None:
    src = {
        "tracks": [
            {
                "name": "t",
                "notes": [
                    {"pitch": 60, "startBeat": 0.07, "durationBeat": 0.5},
                    {"pitch": 62, "startBeat": 0.52, "durationBeat": 0.5},
                ],
            }
        ]
    }
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "quantize", "grid": "1/8"}])
    assert [n.start_beat for n in out.tracks[0].notes] == [0.0, 0.5]
    _, out = await _edit(
        call_tool, tmp_path, src, [{"op": "quantize", "grid": "1/8", "swing": 0.5}]
    )
    assert out.tracks[0].notes[1].start_beat == pytest.approx(0.5 + 0.5 * 0.5 / 2)


async def test_humanize_is_seeded(call_tool, tmp_path) -> None:
    src = {"tracks": [{"name": "t", "notes": _notes(*([60] * 8))}]}
    _, a = await _edit(call_tool, tmp_path, src, [{"op": "humanize", "seed": 7}])
    _, b = await _edit(call_tool, tmp_path, src, [{"op": "humanize", "seed": 7}])
    _, c = await _edit(call_tool, tmp_path, src, [{"op": "humanize", "seed": 8}])
    starts = lambda s: [n.start_beat for n in s.tracks[0].notes]  # noqa: E731
    assert starts(a) == starts(b) != starts(c)
    assert starts(a) != [float(i) for i in range(8)]
    assert all(abs(x - i) <= 0.02 + 1e-6 for i, x in enumerate(starts(a)))
    assert all(1 <= n.velocity <= 127 for n in a.tracks[0].notes)


async def test_retime_and_set_tempo(call_tool, fx, tmp_path) -> None:
    _, out = await _edit(
        call_tool, tmp_path, str(fx.smf_two_tracks), [{"op": "retime", "factor": 2}]
    )
    assert out.end_beat == pytest.approx(18.5)
    assert [p.start_beat for p in out.tempo] == [0, 12]
    _, out = await _edit(
        call_tool,
        tmp_path,
        str(fx.smf_two_tracks),
        [{"op": "set_tempo", "bpm": 100}],
    )
    assert [(p.start_beat, p.bpm) for p in out.tempo] == [(0, 100)]
    assert len(out.time_signatures) == 2


async def test_velocity_modes(call_tool, tmp_path) -> None:
    src = {"tracks": [{"name": "t", "notes": [
        {"pitch": 60, "startBeat": 0, "durationBeat": 1, "velocity": 40},
        {"pitch": 62, "startBeat": 1, "durationBeat": 1, "velocity": 100},
    ]}]}  # fmt: skip
    vel = lambda s: [n.velocity for n in s.tracks[0].notes]  # noqa: E731
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "velocity", "scale": 2}])
    assert vel(out) == [80, 127]
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "velocity", "set": 64}])
    assert vel(out) == [64, 64]
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "velocity", "compress": 1}])
    assert vel(out) == [70, 70]


async def test_filter_by_pitch_range_and_tracks(call_tool, fx, tmp_path) -> None:
    _, out = await _edit(
        call_tool,
        tmp_path,
        str(fx.smf_two_tracks),
        [{"op": "filter", "pitch_min": 40, "tracks": ["bass"]}],
    )
    assert [t.name for t in out.tracks] == ["bass"]
    assert _pitches(out) == [43, 41, 43]
    _, out = await _edit(
        call_tool,
        tmp_path,
        str(fx.smf_two_tracks),
        [{"op": "filter", "range_beats": {"start_beat": 0, "end_beat": 2}}],
    )
    assert [len(t.notes) for t in out.tracks] == [2, 2]


async def test_fold_to_range_uses_the_instrument_range(call_tool, tmp_path) -> None:
    src = {"tracks": [{"name": "b", "notes": _notes(100, 10, 40)}]}
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "fold_to_range", "instrument": "bass4"}])
    assert _pitches(out) == [64, 34, 40]  # E1..G4 is 28..67


async def test_merge_split_and_set_program(call_tool, tmp_path) -> None:
    two = {
        "tracks": [
            {"name": "a", "program": 5, "notes": _notes(60, 64)},
            {"name": "b", "notes": _notes(48, 52, step=0.5)},
        ]
    }
    _, out = await _edit(call_tool, tmp_path, two, [{"op": "merge_tracks"}])
    assert [t.name for t in out.tracks] == ["a"]
    assert len(out.tracks[0].notes) == 4 and out.tracks[0].program == 5
    _, out = await _edit(
        call_tool,
        tmp_path,
        two,
        [{"op": "split_by_pitch", "track": "a", "split_pitch": 62}],
    )
    assert [t.name for t in out.tracks] == ["a high", "a low", "b"]
    assert (_pitches(out, 0), _pitches(out, 1)) == ([64], [60])
    _, out = await _edit(
        call_tool,
        tmp_path,
        two,
        [{"op": "set_program", "track": "b", "program": 33}],
    )
    assert [t.program for t in out.tracks] == [5, 33]
    data, result = await call_tool(
        "midi_edit",
        {
            "source": two,
            "ops": [{"op": "set_program", "track": "c", "program": 1}],
            "dry_run": True,
        },
    )
    assert result.is_error and "unknown track" in data


async def test_transform_and_arpeggiate(call_tool, tmp_path) -> None:
    src = {"tracks": [{"name": "t", "notes": _notes(60, 64, 67)}]}
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "transform", "kind": "invert"}])
    assert _pitches(out) == [60, 56, 53]
    _, out = await _edit(call_tool, tmp_path, src, [{"op": "transform", "kind": "retrograde"}])
    assert _pitches(out) == [67, 64, 60]
    chord = {
        "tracks": [
            {
                "name": "c",
                "notes": [
                    {"pitch": p, "startBeat": 0, "durationBeat": 1, "velocity": 90}
                    for p in (60, 64, 67)
                ],
            }
        ]
    }
    _, out = await _edit(
        call_tool, tmp_path, chord, [{"op": "arpeggiate", "pattern": "down", "rate": "1/8"}],
    )  # fmt: skip
    assert _pitches(out) == [67, 64]
    assert [n.start_beat for n in out.tracks[0].notes] == [0.0, 0.5]


async def test_groove_from_another_source(call_tool, tmp_path) -> None:
    stiff = {"tracks": [{"name": "t", "notes": _notes(60, 60, 60, 60, step=0.5, dur=0.5)}]}
    feel = {
        "tracks": [
            {
                "name": "f",
                "notes": [
                    {"pitch": 60, "startBeat": b, "durationBeat": 0.25, "velocity": v}
                    for b, v in [(0.0, 120), (0.5, 50), (1.0, 120), (1.5, 50)]
                ],
            }
        ]
    }
    _, out = await _edit(call_tool, tmp_path, stiff, [{"op": "groove", "from": feel}])
    assert [n.velocity for n in out.tracks[0].notes] != [90, 90, 90, 90]
    waltz = {"timeSignatures": [{"startBeat": 0, "numerator": 3, "denominator": 4}], **feel}
    data, result = await call_tool(
        "midi_edit",
        {"source": stiff, "ops": [{"op": "groove", "from": waltz}], "dry_run": True},
    )
    assert result.is_error and "time signature" in data


async def test_ops_apply_in_order_and_report(call_tool, fx, tmp_path) -> None:
    data, out = await _edit(
        call_tool,
        tmp_path,
        str(fx.smf_two_tracks),
        [{"op": "split_by_pitch", "track": "bass", "split_pitch": 40}, {"op": "merge_tracks"}],
    )
    assert [a["op"] for a in data["applied"]] == ["split_by_pitch", "merge_tracks"]
    assert data["notes_before"] == data["notes_after"] == 17
    assert [t.name for t in out.tracks] == ["bass high", "drums"]


# --- midi_edit: outputs -----------------------------------------------------------------


async def test_output_kind_follows_the_input(call_tool, fx) -> None:
    data, _ = await call_tool(
        "midi_edit", {"source": str(fx.smf_two_tracks), "ops": [{"op": "retime", "factor": 1}]}
    )
    path = Path(data["files"][0]["path"])
    assert path.suffix == ".mid" and path.name.startswith("smf_two_tracks.edit.retime")
    data, _ = await call_tool("midi_edit", {"source": _score(), "ops": []})
    assert data["files"][0]["kind"] == "score" and data["files"][0]["path"].endswith(".json")
    assert "format conversion" in data["summary"]


async def test_empty_ops_converts_and_dry_run_writes_nothing(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "converted.json"
    _, result = await call_tool(
        "midi_edit", {"source": str(fx.smf_two_tracks), "ops": [], "output": str(out)}
    )
    assert result.is_error is False
    converted = load_source("test", str(out))
    assert [t.name for t in converted.tracks] == ["bass", "drums"]
    target = tmp_path / "never.mid"
    data, result = await call_tool(
        "midi_edit",
        {
            "source": str(fx.smf_two_tracks),
            "ops": [{"op": "transpose", "semitones": 1}],
            "output": str(target),
            "dry_run": True,
        },
    )
    assert result.is_error is False and not target.exists()
    assert data["files"][0]["path"] == str(target)


# --- midi_render ------------------------------------------------------------------------


async def test_render_writes_audio_of_the_right_length(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "song.wav"
    data, result = await call_tool(
        "midi_render", {"source": str(fx.smf_two_tracks), "output": str(out)}
    )
    assert result.is_error is False, data
    info = sf.info(out)
    expected = 3.0 + 3.25 * 60 / 90 + 2.0
    assert info.samplerate == 48000 and info.channels == 2
    assert info.duration == pytest.approx(expected, abs=0.05)
    peak = float(abs(sf.read(out)[0]).max())
    assert peak > 0.01
    assert data["instruments"] == [
        {"track": "bass", "instrument": "gm"},
        {"track": "drums", "instrument": "gm"},
    ]
    assert data["files"][0]["path"] == str(out)


async def test_render_options(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "lead.flac"
    data, result = await call_tool(
        "midi_render",
        {
            "source": str(fx.smf_two_tracks),
            "instruments": {"bass": "warm-pad", "*": "gm"},
            "sample_rate": 22050,
            "tail_seconds": 0,
            "output": str(out),
        },
    )
    assert result.is_error is False, data
    info = sf.info(out)
    assert info.samplerate == 22050 and info.format == "FLAC"
    assert info.duration == pytest.approx(3.0 + 3.25 * 60 / 90, abs=0.05)
    assert {"track": "bass", "instrument": "warm-pad"} in data["instruments"]


async def test_render_dry_run(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "plan.wav"
    data, result = await call_tool(
        "midi_render", {"source": str(fx.smf_two_tracks), "output": str(out), "dry_run": True}
    )
    assert result.is_error is False and not out.exists()
    assert data["files"][0]["path"] == str(out) and data["sample_rate"] == 48000


async def test_render_rejections(call_tool, fx, tmp_path) -> None:
    src = str(fx.smf_two_tracks)
    data, result = await call_tool(
        "midi_render", {"source": src, "instruments": {"bas": "gm"}, "dry_run": False}
    )
    assert result.is_error and "bass" in data
    data, result = await call_tool(
        "midi_render", {"source": src, "instruments": {"*": "warm-padd"}}
    )
    assert result.is_error and "warm-pad" in data
    data, result = await call_tool(
        "midi_render", {"source": src, "soundfont": str(tmp_path / "none.sf2")}
    )
    assert result.is_error and "no such file" in data
    data, result = await call_tool("midi_render", {"source": {"tracks": []}})
    assert result.is_error and "no notes" in data
    for bad in (
        {"source": src, "tail_seconds": -1},
        {"source": src, "tail_seconds": 61},
        {"source": src, "sample_rate": 100},
        {"source": src, "sample_rate": 44100.5},
        {"source": src, "format": "opus", "sample_rate": 44100},
    ):
        _, result = await call_tool("midi_render", bad)
        assert result.is_error, bad


# --- budget ------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", midi.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if b.type == "text")
    assert len(text) <= 20000


async def test_read_probe_truncates_with_a_cursor(call_tool, fx) -> None:
    tool = next(t for t in midi.tools() if t.name == "midi_read")
    data, _ = await call_tool("midi_read", tool.budget_probe(fx))
    cut = next(t for t in data["truncated"] if t["field"] == "notes")
    assert cut["returned"] == len(data["notes"]) < cut["total"]
    assert cut["next_offset"] == len(data["notes"])
