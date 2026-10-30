"""Score JSON model, SMF round trip, loading, note transforms, libcantus glue, rendering, writes."""

from __future__ import annotations

import itertools
import json
import math
from pathlib import Path
from typing import Any

import libcantus
import libsonare
import numpy as np
import pytest
import soundfile as sf
from pydantic import ValidationError

import fixtures_score
from conftest import FixtureSet
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.score import (
    ChordLabel,
    Note,
    Score,
    SymbolicWriteArgs,
    Track,
    arpeggiate,
    beats_to_seconds,
    chords_to_segments,
    load_source,
    merge_tracks,
    parse_grid,
    quantize,
    read_smf,
    render_audio,
    retime,
    seconds_to_beats,
    select_tracks,
    spans_to_segments,
    split_by_pitch,
    timeline_to_json,
    transform,
    velocity,
    write_score_outputs,
    write_smf,
)

SF2 = (
    Path(__file__).resolve().parents[3]
    / "libsonare"
    / "tests"
    / "fixtures"
    / "sf2"
    / "minimal_gs.sf2"
)


def _n(pitch: int, start: float, dur: float, vel: int = 96) -> Note:
    return Note(pitch=pitch, start_beat=start, duration_beat=dur, velocity=vel)


def two_track_score() -> Score:
    """Two named tracks (bass ch 2 program 33, drums ch 10), tempo 120->90, meter 3/4->4/4."""
    return Score.model_validate(
        {
            "tempo": [{"startBeat": 0, "bpm": 120}, {"startBeat": 6, "bpm": 90}],
            "timeSignatures": [
                {"startBeat": 0, "numerator": 3, "denominator": 4},
                {"startBeat": 6, "numerator": 4, "denominator": 4},
            ],
            "tracks": [
                {
                    "name": "bass line",
                    "channel": 2,
                    "program": 33,
                    "notes": [
                        {"pitch": 36, "startBeat": 0, "durationBeat": 1, "velocity": 100},
                        {"pitch": 36, "startBeat": 1, "durationBeat": 0.5, "velocity": 64},
                        {"pitch": 43, "startBeat": 1 / 3, "durationBeat": 2 / 3, "velocity": 1},
                        {"pitch": 40, "startBeat": 7.25, "durationBeat": 3.125, "velocity": 127},
                    ],
                },
                {
                    "name": "drums",
                    "isDrum": True,
                    "program": 25,
                    "notes": [
                        {"pitch": 36, "startBeat": 0, "durationBeat": 0.25, "velocity": 110},
                        {"pitch": 42, "startBeat": 0, "durationBeat": 0.125, "velocity": 80},
                        {"pitch": 38, "startBeat": 9.5, "durationBeat": 0.25, "velocity": 100},
                    ],
                },
            ],
        }
    )


def assert_round_trip(original: Score, back: Score) -> None:
    assert [t.name for t in back.tracks] == [t.name for t in original.tracks]
    for a, b in zip(original.tracks, back.tracks, strict=True):
        assert (b.channel, b.program, b.is_drum) == (a.channel, a.program, a.is_drum)
        key = lambda n: (n.start_beat, n.pitch)  # noqa: E731
        notes_a, notes_b = sorted(a.notes, key=key), sorted(b.notes, key=key)
        assert len(notes_a) == len(notes_b)
        for x, y in zip(notes_a, notes_b, strict=True):
            assert (y.pitch, y.velocity) == (x.pitch, x.velocity)
            assert abs(y.start_beat - x.start_beat) <= 1e-6
            assert abs(y.duration_beat - x.duration_beat) <= 1e-6
    assert len(back.tempo) == len(original.tempo)
    for x, y in zip(original.tempo, back.tempo, strict=True):
        assert y.start_beat == pytest.approx(x.start_beat, abs=1e-6)
        assert abs(y.bpm - x.bpm) <= 0.01
    assert [(m.start_beat, m.numerator, m.denominator) for m in back.time_signatures] == [
        (m.start_beat, m.numerator, m.denominator) for m in original.time_signatures
    ]


# --- model ---------------------------------------------------------------------------


def test_drum_flag_and_channel_10_derive_each_other() -> None:
    by_flag = Track.model_validate({"name": "d", "isDrum": True})
    by_channel = Track.model_validate({"name": "d", "channel": 10})
    assert (by_flag.channel, by_flag.is_drum) == (10, True)
    assert (by_channel.channel, by_channel.is_drum) == (10, True)
    assert Track.model_validate({"name": "p", "channel": 3}).is_drum is False
    with pytest.raises(ValidationError, match="channel 10"):
        Track.model_validate({"name": "d", "isDrum": True, "channel": 3})
    with pytest.raises(ValidationError, match="channel 10"):
        Track.model_validate({"name": "d", "isDrum": False, "channel": 10})


def test_missing_channels_take_the_lowest_free_non_drum_channel() -> None:
    score = Score.model_validate(
        {
            "tracks": [
                {"name": "a"},
                {"name": "b", "channel": 2},
                {"name": "c"},
                {"name": "d", "isDrum": True},
            ]
        }
    )
    assert [t.channel for t in score.tracks] == [1, 2, 3, 10]


def test_defaults_and_wire_keys() -> None:
    score = Score.model_validate(
        {"tracks": [{"name": "x", "notes": [{"pitch": 60, "startBeat": 0, "durationBeat": 1}]}]}
    )
    data = score.to_json()
    assert data["format"] == "libsonare-mcp/score@1"
    assert data["tempo"] == [{"startBeat": 0.0, "bpm": 120.0}]
    assert data["timeSignatures"] == [{"startBeat": 0.0, "numerator": 4, "denominator": 4}]
    assert data["tracks"][0]["notes"][0] == {
        "pitch": 60,
        "startBeat": 0.0,
        "durationBeat": 1.0,
        "velocity": 96,
    }
    assert "key" not in data and "chords" not in data
    assert Score.model_validate(json.loads(json.dumps(data))) == score


@pytest.mark.parametrize(
    "patch",
    [
        {"tempo": [{"startBeat": 1, "bpm": 120}]},
        {"tempo": [{"startBeat": 0, "bpm": 120}, {"startBeat": 0, "bpm": 90}]},
        {"timeSignatures": [{"startBeat": 0, "numerator": 4, "denominator": 3}]},
        {"tracks": [{"name": "x", "notes": [{"pitch": 60.5, "startBeat": 0, "durationBeat": 1}]}]},
        {"tracks": [{"name": "x", "notes": [{"pitch": 60, "startBeat": 0, "durationBeat": 0}]}]},
        {"tracks": [{"name": "x", "notes": [{"pitch": 60, "startBeat": -1, "durationBeat": 1}]}]},
        {"tracks": [{"name": "x", "channel": 1.0}]},
        {"tracks": [{"name": "x", "program": 128}]},
        {"tracks": [{"name": "x", "velocity": True}]},
        {"chords": [{"symbol": "C", "startBeat": 4, "endBeat": 4}]},
        {"format": "score@2"},
        {"bpm": 120},
    ],
)
def test_invalid_scores_are_rejected(patch: dict[str, Any]) -> None:
    with pytest.raises(ValidationError):
        Score.model_validate({"tracks": [], **patch})


def test_schema_documents_every_property() -> None:
    for model in (Score, SymbolicWriteArgs):
        schema = model.model_json_schema()
        nodes = [schema, *schema.get("$defs", {}).values()]
        for node in nodes:
            for name, prop in node.get("properties", {}).items():
                assert prop.get("description"), f"{model.__name__}: {name} has no description"
    props = Score.model_json_schema()["$defs"]["Note"]["properties"]
    assert set(props) == {"pitch", "startBeat", "durationBeat", "velocity"}


# --- SMF -----------------------------------------------------------------------------


def test_smf_round_trip_keeps_notes_names_channels_programs_tempo_and_meter() -> None:
    original = two_track_score()
    back = read_smf(write_smf(original))
    assert_round_trip(original, back)
    assert back.tempo[1].bpm == 90.0  # 89.99995 from SMF's integer microseconds, rounded


def test_midi_write_then_midi_read_through_the_file_layer(tmp_path: Path) -> None:
    original = two_track_score()
    files = write_score_outputs(
        "midi_write", original, SymbolicWriteArgs(output=str(tmp_path / "x.mid")), stem="x", tag="w"
    )
    assert files == [{"path": str(tmp_path / "x.mid"), "kind": "midi", "format": "mid"}]
    assert_round_trip(original, load_source("midi_read", files[0]["path"]))


def test_off_grid_times_move_by_less_than_one_tick() -> None:
    score = Score(tracks=[Track(name="t", notes=[_n(60, 0.1234567, 0.3333)])])
    note = read_smf(write_smf(score)).tracks[0].notes[0]
    assert abs(note.start_beat - 0.1234567) <= 0.5 / 480
    assert abs(note.end_beat - (0.1234567 + 0.3333)) <= 0.5 / 480


def _project_smf(events: list[tuple[float, int, int]], name: str | None = "src") -> bytes:
    project = libsonare.Project()
    track_id, clip_id = project.add_midi_clip(0.0, 8.0)
    if name is not None:
        project.rename_track(track_id, name)
    project.set_midi_events(clip_id, events)
    return project.export_smf()


def test_ump_decoding_velocity_zero_note_on_and_channel_split() -> None:
    p = libsonare.Project
    note_on_vel0 = (1.0, 0x20900000 | (0 << 16) | (60 << 8) | 0, 0)
    data = _project_smf(
        [
            p.midi_program(0.0, 0, 0, 5),
            p.midi_program(0.0, 0, 2, 40),
            p.midi_note_on(0.0, 0, 0, 60, 90),
            p.midi_note_on(0.5, 0, 2, 72, 70),
            note_on_vel0,
            p.midi_cc(1.0, 0, 0, 7, 100),
            p.midi_note_off(2.0, 0, 2, 72),
        ]
    )
    score = read_smf(data)
    assert [(t.name, t.channel, t.program) for t in score.tracks] == [
        ("src ch1", 1, 5),
        ("src ch3", 3, 40),
    ]
    assert score.tracks[0].notes == [_n(60, 0.0, 1.0, 90)]
    assert score.tracks[1].notes == [_n(72, 0.5, 1.5, 70)]


def test_overlapping_same_pitch_notes_pair_first_in_first_out() -> None:
    score = Score(tracks=[Track(name="t", notes=[_n(60, 0, 2), _n(60, 1, 2), _n(60, 3, 1)])])
    back = read_smf(write_smf(score))
    assert back.tracks[0].notes == score.tracks[0].notes


def test_file_without_tempo_or_meter_gets_defaults() -> None:
    score = read_smf(_project_smf([libsonare.Project.midi_note_on(0.0, 0, 0, 60, 90)], None))
    assert score.tempo[0].bpm == 120.0
    assert (score.time_signatures[0].numerator, score.time_signatures[0].denominator) == (4, 4)
    # An unterminated note ends at its clip's end.
    assert score.tracks[0].notes[0].duration_beat > 0


# --- loading -------------------------------------------------------------------------


def test_load_source_accepts_every_form(tmp_path: Path) -> None:
    score = two_track_score()
    mid = tmp_path / "s.MIDI"
    mid.write_bytes(write_smf(score))
    js = tmp_path / "s.json"
    js.write_text(json.dumps(score.to_json()))
    assert_round_trip(score, load_source("t", str(mid)))
    assert load_source("t", str(js)) == score
    assert load_source("t", score.to_json()) == score
    assert load_source("t", score) is score
    inline = load_source("t", [{"pitch": 60, "startBeat": 0, "durationBeat": 1}])
    assert [(t.name, t.channel, len(t.notes)) for t in inline.tracks] == [("notes", 1, 1)]


def test_load_source_errors_say_what_to_do(tmp_path: Path) -> None:
    bad_mid = tmp_path / "bad.mid"
    bad_mid.write_bytes(b"not midi")
    bad_json = tmp_path / "bad.json"
    bad_json.write_text("{")
    wrong = tmp_path / "wrong.json"
    wrong.write_text(json.dumps({"tracks": [{"name": "x", "channel": 99}]}))
    other = tmp_path / "a.wav"
    other.write_bytes(b"RIFF")
    cases = [
        (str(tmp_path / "missing.mid"), "no such file"),
        (str(bad_mid), "not a readable Standard MIDI File"),
        (str(bad_json), "not valid JSON"),
        (str(wrong), "tracks.0.channel"),
        (str(other), "unsupported source file type '.wav'"),
        ([], "empty"),
        ([{"pitch": 200, "startBeat": 0, "durationBeat": 1}], "inline note array"),
        ({"tracks": "x"}, "inline score"),
    ]
    for source, expected in cases:
        with pytest.raises(ToolError, match=expected) as info:
            load_source("midi_read", source)
        assert str(info.value).startswith("midi_read: ")


def test_select_tracks() -> None:
    score = two_track_score()
    assert select_tracks("t", score, None) == [0, 1]
    assert select_tracks("t", score, ["drums", 0, 1]) == [1, 0]
    with pytest.raises(ToolError, match="did you mean 'drums'"):
        select_tracks("t", score, ["drum"])
    with pytest.raises(ToolError, match="out of range"):
        select_tracks("t", score, [2])


# --- tempo map -----------------------------------------------------------------------


def test_beats_and_seconds_follow_the_tempo_map() -> None:
    tempo = two_track_score().tempo
    assert beats_to_seconds(tempo, 6.0) == pytest.approx(3.0)
    assert beats_to_seconds(tempo, 9.0) == pytest.approx(5.0)
    beats = np.array([0.0, 3.0, 6.0, 7.5])
    assert np.allclose(beats_to_seconds(tempo, beats), [0.0, 1.5, 3.0, 4.0])
    assert seconds_to_beats(tempo, 5.0) == pytest.approx(9.0)
    assert np.allclose(seconds_to_beats(tempo, beats_to_seconds(tempo, beats)), beats)


# --- note transforms -----------------------------------------------------------------


@pytest.mark.parametrize(
    ("text", "beats"),
    [("1/4", 1.0), ("1/16", 0.25), ("1/8t", 1 / 3), ("1/4.", 1.5), ("1/1", 4.0), ("1/64", 1 / 16)],
)
def test_parse_grid(text: str, beats: float) -> None:
    assert parse_grid("t", text) == pytest.approx(beats)


@pytest.mark.parametrize("text", ["1/3", "16", "1/16x", "", "1/128"])
def test_parse_grid_rejects(text: str) -> None:
    with pytest.raises(ToolError, match="is not a grid"):
        parse_grid("midi_edit", text)


def test_quantize_strength_swing_and_minimum_length() -> None:
    notes = [_n(60, 0.1, 0.4), _n(62, 0.6, 0.3), _n(64, 1.05, 0.05)]
    full = quantize(notes, 0.5)
    assert [(n.start_beat, n.duration_beat) for n in full] == [(0.0, 0.5), (0.5, 0.5), (1.0, 0.5)]
    half = quantize(notes, 0.5, strength=0.5)
    assert half[0].start_beat == pytest.approx(0.05)
    assert half[0].end_beat == pytest.approx(0.5)
    swung = quantize(notes, 0.5, swing=0.5)
    assert swung[1].start_beat == pytest.approx(0.5 + 0.125)  # odd grid line delayed
    assert swung[2].start_beat == pytest.approx(1.0)
    assert notes[0].start_beat == 0.1  # inputs untouched


def test_transform_kinds() -> None:
    notes = [_n(60, 0, 1), _n(64, 1, 1), _n(67, 2, 2)]
    inv = transform("t", notes, "invert")
    assert [n.pitch for n in inv] == [60, 56, 53]
    assert [n.pitch for n in transform("t", notes, "invert", pivot=62)] == [64, 60, 57]
    retro = transform("t", notes, "retrograde")
    assert [(n.pitch, n.start_beat, n.duration_beat) for n in retro] == [
        (67, 0.0, 2.0),
        (64, 2.0, 1.0),
        (60, 3.0, 1.0),
    ]
    ri = transform("t", notes, "retrograde_invert")
    assert [n.pitch for n in ri] == [53, 56, 60]
    with pytest.raises(ToolError, match="outside 0-127"):
        transform("midi_edit", notes, "invert", pivot=120)


def test_arpeggiate_patterns() -> None:
    chord = [_n(60, 0, 2, 90), _n(64, 0, 2, 80), _n(67, 0, 2, 70)]
    solo = _n(72, 4, 1)
    up = arpeggiate([*chord, solo], "up", 0.5)
    assert [(n.pitch, n.start_beat) for n in up] == [
        (60, 0.0),
        (64, 0.5),
        (67, 1.0),
        (60, 1.5),
        (72, 4.0),
    ]
    assert up[1].velocity == 80 and up[0].duration_beat == 0.5
    assert [n.pitch for n in arpeggiate(chord, "down", 0.5)] == [67, 64, 60, 67]
    assert [n.pitch for n in arpeggiate(chord, "updown", 0.25)] == [60, 64, 67, 64, 60, 64, 67, 64]
    last = arpeggiate(chord, "up", 0.75)[-1]
    assert last.end_beat == pytest.approx(2.0)


def test_velocity_ops() -> None:
    notes = [_n(60, 0, 1, 40), _n(62, 1, 1, 120)]
    assert [n.velocity for n in velocity(notes, "scale", 1.5)] == [60, 127]
    assert [n.velocity for n in velocity(notes, "set", 0)] == [1, 1]
    assert [n.velocity for n in velocity(notes, "compress", 0.5)] == [60, 100]


def test_retime_scales_every_beat_position() -> None:
    score = two_track_score().model_copy(
        update={"chords": [ChordLabel(symbol="C", start_beat=0, end_beat=6)]}
    )
    doubled = retime(score, 2.0)
    assert doubled.tracks[0].notes[3].start_beat == 14.5
    assert doubled.tracks[0].notes[3].duration_beat == 6.25
    assert doubled.tempo[1].start_beat == 12.0 and doubled.tempo[1].bpm == 90
    assert doubled.time_signatures[1].start_beat == 12.0
    assert doubled.chords is not None and doubled.chords[0].end_beat == 12.0


def test_split_and_merge_tracks() -> None:
    score = Score(
        tracks=[
            Track(name="keys", channel=1, program=4, notes=[_n(40, 0, 1), _n(72, 0, 1)]),
            Track(name="drums", is_drum=True, notes=[_n(36, 0, 1)]),
        ]
    )
    split = split_by_pitch("t", score, 0, 60)
    assert [(t.name, t.channel, t.program, [n.pitch for n in t.notes]) for t in split.tracks] == [
        ("keys high", 1, 4, [72]),
        ("keys low", 2, 4, [40]),
        ("drums", 10, 0, [36]),
    ]
    merged = merge_tracks("t", split)
    assert [(t.name, t.channel, len(t.notes)) for t in merged.tracks] == [
        ("keys high", 1, 2),
        ("drums", 10, 1),
    ]
    with pytest.raises(ToolError, match="drum and non-drum"):
        merge_tracks("t", split, [0, 2])
    with pytest.raises(ToolError, match="at least two"):
        merge_tracks("t", score)
    full = Score(tracks=[Track(name=f"t{c}", channel=c) for c in range(1, 17)])
    with pytest.raises(ToolError, match="no free MIDI channel"):
        split_by_pitch("t", full, 0, 60)


# --- libcantus glue ------------------------------------------------------------------


def test_spans_to_segments_feeds_generate_bass_line() -> None:
    spans = libcantus.generate_progression(
        {"key": "C major", "style": "minimal", "bars": 4, "ctx": 1}
    )
    segments = spans_to_segments(spans, 16)
    assert segments[0]["startBeat"] == 0 and segments[-1]["endBeat"] == 16
    assert all(a["endBeat"] == b["startBeat"] for a, b in itertools.pairwise(segments))
    assert segments[0]["chord"]["intervals"]
    bass = libcantus.generate_bass_line({"segments": segments, "key": "C major", "ctx": 1})
    assert bass
    inverted = spans_to_segments(
        [{"rootPc": 7, "quality": "dom7", "startBeat": 0, "bassPc": 11}], 4
    )
    assert inverted[0]["chord"]["bassPc"] == 11


def test_chords_to_segments() -> None:
    labels = [ChordLabel(symbol="Am7", start_beat=0, end_beat=4)]
    seg = chords_to_segments("t", labels)
    assert seg[0]["chord"]["rootPc"] == 9 and seg[0]["chord"]["quality"] == "min7"
    with pytest.raises(ToolError, match="chord symbol 'H#q'"):
        chords_to_segments("theory_analyze", [ChordLabel(symbol="H#q", start_beat=0, end_beat=4)])


def test_timeline_to_json_is_plain_json() -> None:
    notes = [
        {"pitch": p, "startBeat": s, "durationBeat": 4}
        for s, chord in ((0, (60, 64, 67)), (4, (57, 60, 64)))
        for p in chord
    ]
    result = libcantus.chord_timeline_from_notes(notes, ts="4/4")
    rows = timeline_to_json(result)
    assert [(r["symbol"], r["rootPc"], r["quality"], r["startBeat"]) for r in rows] == [
        ("C", 0, "maj", 0),
        ("Am", 9, "min", 4),
    ]
    json.dumps(rows)
    assert timeline_to_json(result["timeline"]) == rows


# --- rendering -----------------------------------------------------------------------


def test_render_gm_shape_and_length() -> None:
    score = two_track_score()
    audio = render_audio("midi_render", score, None, 24000, 0.5)
    expected = math.ceil((beats_to_seconds(score.tempo, score.end_beat) + 0.5) * 24000)
    assert audio.dtype == np.float32 and audio.shape == (2, expected)
    assert float(np.abs(audio).max()) > 0.01


def test_render_with_presets_per_track() -> None:
    score = two_track_score()
    audio = render_audio("t", score, {"bass line": "bass-fingered", "*": "gm"}, 24000, 0.1)
    assert audio.shape[0] == 2 and float(np.abs(audio).max()) > 0.01


def test_render_rejects_unknown_names() -> None:
    score = two_track_score()
    with pytest.raises(ToolError, match="did you mean 'acoustic-piano'"):
        render_audio("midi_render", score, {"*": "acoustic-pian"})
    with pytest.raises(ToolError, match="unknown track 'bass'"):
        render_audio("midi_render", score, {"bass": "gm"})
    with pytest.raises(ToolError, match="no notes"):
        render_audio("midi_render", Score(tracks=[Track(name="x")]))
    with pytest.raises(ToolError, match="soundfont"):
        render_audio("midi_render", score, {"*": "organ"}, soundfont=Path("x.sf2"))


@pytest.mark.skipif(not SF2.exists(), reason="libsonare's test SoundFont is not checked out")
def test_render_with_soundfont() -> None:
    audio = render_audio("t", two_track_score(), None, 24000, 0.1, soundfont=SF2)
    assert audio.shape[0] == 2 and np.isfinite(audio).all()


def test_render_rejects_a_broken_soundfont(tmp_path: Path) -> None:
    bad = tmp_path / "bad.sf2"
    bad.write_bytes(b"RIFF0000sfbk")
    with pytest.raises(ToolError, match="cannot load the SoundFont"):
        render_audio("midi_render", two_track_score(), None, soundfont=bad)


# --- writes --------------------------------------------------------------------------


def test_auto_named_midi_and_both(output_dir: Path) -> None:
    score = two_track_score()
    first = write_score_outputs("midi_write", score, SymbolicWriteArgs(), stem="song", tag="write")
    assert first == [{"path": str(output_dir / "song.write.mid"), "kind": "midi", "format": "mid"}]
    both = write_score_outputs(
        "audio_transcribe", score, SymbolicWriteArgs(), stem="song", tag="write", both=True
    )
    assert [Path(f["path"]).name for f in both] == ["song.write-2.mid", "song.write-2.score.json"]
    assert [f["kind"] for f in both] == ["midi", "score"]
    assert_round_trip(score, load_source("t", both[0]["path"]))
    assert load_source("t", both[1]["path"]) == score
    edited = write_score_outputs(
        "midi_edit", score, SymbolicWriteArgs(), stem="song", tag="edit", default_kind="score"
    )
    assert Path(edited[0]["path"]).name == "song.edit.score.json"
    assert sorted(p.name for p in output_dir.iterdir()) == [
        "song.edit.score.json",
        "song.write-2.mid",
        "song.write-2.score.json",
        "song.write.mid",
    ]


def test_explicit_output_extension_selects_format(tmp_path: Path) -> None:
    score = two_track_score()
    out = tmp_path / "sub" / "piece.json"
    files = write_score_outputs("t", score, SymbolicWriteArgs(output=str(out)), stem="s", tag="w")
    assert files == [{"path": str(out), "kind": "score", "format": "json"}]
    assert Score.model_validate(json.loads(out.read_text())) == score
    with pytest.raises(ToolError, match=r"must end in '\.mid' or '\.json'"):
        write_score_outputs(
            "t", score, SymbolicWriteArgs(output=str(tmp_path / "a.wav")), stem="s", tag="w"
        )
    with pytest.raises(ToolError, match=r"must end in '\.mid'"):
        write_score_outputs(
            "t", score, SymbolicWriteArgs(output=str(out)), stem="s", tag="w", both=True
        )


def test_existing_outputs_are_refused_unless_overwrite(tmp_path: Path) -> None:
    score = two_track_score()
    target = tmp_path / "a.mid"
    target.write_bytes(b"old")
    with pytest.raises(ToolError, match="already exists"):
        write_score_outputs("t", score, SymbolicWriteArgs(output=str(target)), stem="s", tag="w")
    assert target.read_bytes() == b"old"
    args = SymbolicWriteArgs(output=str(target), overwrite=True)
    write_score_outputs("t", score, args, stem="s", tag="w")
    assert target.read_bytes().startswith(b"MThd")
    sidecar = tmp_path / "b.score.json"
    sidecar.write_text("{}")
    with pytest.raises(ToolError, match=r"b\.score\.json already exists"):
        write_score_outputs(
            "t",
            score,
            SymbolicWriteArgs(output=str(tmp_path / "b.mid")),
            stem="s",
            tag="w",
            both=True,
        )
    assert not (tmp_path / "b.mid").exists()


def test_dry_run_writes_nothing(output_dir: Path) -> None:
    files = write_score_outputs(
        "t", two_track_score(), SymbolicWriteArgs(dry_run=True), stem="s", tag="w", both=True
    )
    assert [Path(f["path"]).name for f in files] == ["s.w.mid", "s.w.score.json"]
    assert not output_dir.exists() or not any(output_dir.iterdir())


# --- fixtures ------------------------------------------------------------------------


def test_every_score_fixture_generator_runs(fx: FixtureSet) -> None:
    for name in fixtures_score.GENERATORS:
        assert getattr(fx, name).stat().st_size > 0
    info = sf.info(fx.progression_c)
    assert (info.samplerate, info.channels) == (48000, 2) and info.duration >= 16.0
    info = sf.info(fx.song_3min)
    assert (info.samplerate, info.channels, info.duration) == (48000, 2, 180.0)
    smf = load_source("t", str(fx.smf_two_tracks))
    assert [(t.name, t.channel, t.program, t.is_drum) for t in smf.tracks] == [
        ("bass", 1, 33, False),
        ("drums", 10, 0, True),
    ]
    assert [p.bpm for p in smf.tempo] == [120.0, 90.0]
    assert [(m.numerator, m.denominator) for m in smf.time_signatures] == [(3, 4), (4, 4)]
