"""midi_compose."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import pytest

from libsonare_mcp.core.leadsheet import derive_leadsheet
from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.tools import compose

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.compose",)

CHORDS = [
    {"symbol": "C", "start_ppq": 0, "end_ppq": 4},
    {"symbol": "Am7", "start_ppq": 4, "end_ppq": 8},
    {"symbol": "F", "start_ppq": 8, "end_ppq": 12},
    {"symbol": "G7", "start_ppq": 12, "end_ppq": 16},
]
MELODY = [
    {
        "name": "tune",
        "notes": [
            {"pitch": p, "start_ppq": float(i), "length_ppq": 1.0, "velocity": 90}
            for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 60])
        ],
    }
]


def _lacks(entry: str) -> bool:
    return not hasattr(libsonare.Project, entry)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only midi_compose."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def _compose(call_tool, tmp_path: Path, name: str = "out", **args: Any):
    out = tmp_path / f"{name}.mid"
    data, result = await call_tool("midi_compose", {"output": str(out), "detail": "full", **args})
    assert result.is_error is False, data
    return data, out


def _smf(path: Path) -> libsonare.Project:
    project = libsonare.Project()
    project.import_smf(path.read_bytes())
    return project


def _pitches(path: Path, track_index: int = 0) -> list[int]:
    data = path.read_bytes()
    return [
        int(t.target_midi) for t in libsonare.note_targets_from_smf(data, track_index=track_index)
    ]


def _track(data: dict[str, Any], name: str) -> dict[str, Any]:
    return next(t for t in data["tracks"] if t["name"] == name)


def test_tool_listed() -> None:
    (tool,) = compose.tools()
    assert tool.name == "midi_compose"
    assert tool.read_only is False


def test_every_field_is_described() -> None:
    schema = compose.MidiComposeInput.model_json_schema()
    for name, prop in schema["properties"].items():
        assert prop.get("description"), name
    for def_name, node in schema.get("$defs", {}).items():
        for name, prop in node.get("properties", {}).items():
            assert prop.get("description"), f"{def_name}.{name}"


# --- positive cases per part -------------------------------------------------------------


async def test_backing_has_three_tracks_and_chords(call_tool, tmp_path: Path) -> None:
    data, out = await _compose(call_tool, tmp_path, part="backing", bars=4, seed=3)
    assert [t["name"] for t in data["tracks"]] == ["chords", "bass", "drums"]
    chords, bass, drums = data["tracks"]
    assert (chords["channel"], chords["program"]) == (0, 0)
    assert (bass["channel"], bass["program"]) == (1, 33)
    assert drums["channel"] == 9 and drums["is_drum"]
    assert all(t["n_notes"] > 0 for t in data["tracks"])
    assert data["key"] == "C major" and data["n_bars"] == 4
    assert len(data["chords"]) == 4
    assert data["files"] == [{"path": str(out), "kind": "midi", "format": "mid"}]
    assert data["chords"][0]["symbol"] in data["summary"]
    assert [t.name for t in _smf(out).tracks()] == ["chords", "bass", "drums"]
    assert "derived_from" not in data


@pytest.mark.parametrize("style", ["minimal", "dance", "idol", "rock"])
async def test_backing_style_defaults_exist_in_libcantus(call_tool, tmp_path, style) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="backing", style=style)
    assert len(data["tracks"]) == 3


async def test_progression_in_minor(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="progression", key="A minor", bars=8)
    assert data["key"] == "A minor"
    assert len(data["chords"]) == 8
    assert data["chords"][-1]["end_ppq"] == 32
    assert data["length_ppq"] == pytest.approx(32)


async def test_bass_follows_given_chords(call_tool, tmp_path: Path) -> None:
    data, out = await _compose(call_tool, tmp_path, part="bass", chords=CHORDS, style="walking")
    bass = _track(data, "bass")
    assert bass["program"] == 33 and bass["n_notes"] > 4
    assert _pitches(out)[0] % 12 == 0
    assert data["chords"][0]["symbol"] == "C"
    assert data["n_bars"] == 4


async def test_voicing_from_given_chords(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="voicing", chords=CHORDS, style="drop2")
    assert _track(data, "chords")["n_notes"] >= 12


@pytest.mark.parametrize("style", ["standard", "funk", "house"])
async def test_drums(call_tool, tmp_path, style) -> None:
    data, out = await _compose(call_tool, tmp_path, part="drums", style=style, bars=2)
    (drums,) = data["tracks"]
    assert drums["is_drum"] and drums["channel"] == 9
    assert data["length_ppq"] <= 8 + 1e-6
    assert len(_pitches(out)) == drums["n_notes"]


async def test_motif_and_rhythm(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, "m", part="motif", style="wave", bars=2)
    assert _track(data, "motif")["n_notes"] >= 1
    data, out = await _compose(
        call_tool,
        tmp_path,
        "r",
        part="rhythm",
        time_signature={"numerator": 3, "denominator": 4},
        bars=2,
    )
    assert data["time_signature"] == {"numerator": 3, "denominator": 4}
    assert len(set(_pitches(out))) == 1
    assert [(s["numerator"], s["denominator"]) for s in _smf(out).time_signatures()] == [(3, 4)]


async def test_melody_with_and_without_reference(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, "a", part="melody", bars=4)
    assert _track(data, "melody")["n_notes"] >= 1
    data, _ = await _compose(call_tool, tmp_path, "b", part="melody", melody=MELODY)
    assert _track(data, "melody")["n_notes"] >= 1


async def test_counter_melody_keeps_the_lead(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="counterMelody", melody=MELODY)
    assert [t["name"] for t in data["tracks"]] == ["melody", "counterMelody"]
    assert _track(data, "melody")["n_notes"] == len(MELODY[0]["notes"])
    assert _track(data, "counterMelody")["n_notes"] >= 1
    assert data["n_bars"] == 4


async def test_counter_melody_with_given_chords(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(
        call_tool, tmp_path, part="counterMelody", melody=MELODY, chords=CHORDS, style="pop"
    )
    assert data["chords"][1]["symbol"] == "Am7"


async def test_harmonize_returns_chords(call_tool, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="harmonize", melody=MELODY)
    assert data["chords"]
    assert data["key"] == "C major"
    assert [t["name"] for t in data["tracks"]] == ["melody", "chords"]
    assert data["chords"][0]["symbol"] in data["summary"]


async def test_tempo_and_meter_arguments_reach_the_file(call_tool, tmp_path: Path) -> None:
    _, out = await _compose(call_tool, tmp_path, part="drums", bars=2, tempo_bpm=97.5)
    assert [round(s["bpm"], 3) for s in _smf(out).tempo_segments()] == [97.5]


async def test_dry_run_writes_nothing(call_tool, tmp_path: Path) -> None:
    out = tmp_path / "dry.mid"
    data, result = await call_tool(
        "midi_compose", {"part": "backing", "output": str(out), "dry_run": True}
    )
    assert result.is_error is False
    assert not out.exists() and len(data["files"]) == 1


async def test_concise_leaves_out_the_tables(call_tool) -> None:
    data, _ = await call_tool("midi_compose", {"part": "progression", "dry_run": True})
    assert "chords" not in data and "tempo_segments" not in data
    assert data["summary"].count("Chords:") == 1


# --- seed reproducibility ---------------------------------------------------------------


@pytest.mark.parametrize("part", ["backing", "melody", "counterMelody", "harmonize"])
async def test_same_seed_gives_byte_identical_files(call_tool, tmp_path: Path, part) -> None:
    extra: dict[str, Any] = {"melody": MELODY} if part in ("counterMelody", "harmonize") else {}
    bars = 4 if part == "melody" else 8  # libcantus finds no 8-bar melody for a plain motif
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _, mid1 = await _compose(call_tool, first, part=part, bars=bars, seed=12345, **extra)
    _, mid2 = await _compose(call_tool, second, part=part, bars=bars, seed=12345, **extra)
    assert mid1.read_bytes() == mid2.read_bytes()


async def test_different_seeds_differ(call_tool, tmp_path: Path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _, a = await _compose(call_tool, first, part="drums", bars=4, seed=1, style="funk")
    _, b = await _compose(call_tool, second, part="drums", bars=4, seed=2, style="funk")
    assert a.read_bytes() != b.read_bytes()


# --- context ----------------------------------------------------------------------------


def _tempo_map(path: Path) -> list[tuple[float, float]]:
    return [(s["start_ppq"], s["bpm"]) for s in _smf(path).tempo_segments()]


async def test_context_project_supplies_tempo_meter_and_length(
    call_tool, fx, tmp_path: Path
) -> None:
    data, out = await _compose(call_tool, tmp_path, part="drums", context=str(fx.project_song))
    assert _tempo_map(out) == [(0.0, pytest.approx(120.0))]
    assert [(s["numerator"], s["denominator"]) for s in _smf(out).time_signatures()] == [(4, 4)]
    # 65 quarter notes of audio span 17 bars of 4/4
    assert data["n_bars"] == 17
    (derived,) = data["derived_from"]
    assert derived["argument"] == "context" and derived["kind"] == "project"
    assert derived["path"] == str(Path(fx.project_song).resolve())
    assert derived["overridden"] == []


async def test_context_project_tempo_ramp_reaches_the_file(call_tool, tmp_path: Path) -> None:
    project = libsonare.Project()
    project.set_tempo_segments(
        [
            {"start_ppq": 0.0, "bpm": 100.0},
            {"start_ppq": 8.0, "bpm": 100.0, "end_bpm": 140.0},
            {"start_ppq": 16.0, "bpm": 140.0},
        ]
    )
    project.set_time_signatures([{"start_ppq": 0.0, "numerator": 3, "denominator": 4}])
    track = project.add_track("midi", name="x")
    clip = project.add_clip(track, 0.0, 12.0, is_midi=True)
    assert clip
    path = tmp_path / "ramp.sonare.json"
    path.write_bytes(project.to_json_bytes())
    data, out = await _compose(call_tool, tmp_path, part="rhythm", context=str(path), bars=2)
    # SMF has no tempo ramps: the core writes the ramp as steps between its two tempi
    written = _smf(out).tempo_segments()
    assert (written[0]["start_ppq"], round(written[0]["bpm"], 3)) == (0.0, 100.0)
    assert len(written) > 3 and round(written[-1]["bpm"], 1) == 140.0
    bpms = [s["bpm"] for s in written]
    assert bpms == sorted(bpms)
    assert [(s["numerator"], s["denominator"]) for s in _smf(out).time_signatures()] == [(3, 4)]
    assert data["time_signature"] == {"numerator": 3, "denominator": 4}


async def test_explicit_arguments_win_and_are_listed(call_tool, fx, tmp_path: Path) -> None:
    data, out = await _compose(
        call_tool,
        tmp_path,
        part="progression",
        context=str(fx.project_song),
        tempo_bpm=90,
        bars=2,
        key="D minor",
    )
    assert _tempo_map(out) == [(0.0, pytest.approx(90.0))]
    assert data["n_bars"] == 2 and data["key"] == "D minor"
    assert data["derived_from"][0]["overridden"] == ["tempo_bpm", "key", "bars"]


async def test_context_project_with_explicit_chords(call_tool, fx, tmp_path: Path) -> None:
    data, out = await _compose(
        call_tool, tmp_path, part="bass", context=str(fx.project_song), chords=CHORDS
    )
    assert _tempo_map(out) == [(0.0, pytest.approx(120.0))]
    assert data["derived_from"][0]["overridden"] == ["chords"]
    assert data["n_bars"] == 4


async def test_context_audio_supplies_tempo_and_key(call_tool, fx, tmp_path: Path) -> None:
    data, out = await _compose(
        call_tool, tmp_path, part="progression", context=str(fx.song_am), bars=4
    )
    sheet = derive_leadsheet("test", str(fx.song_am), ["tempo", "meter", "key"])
    written = _smf(out).tempo_segments()
    # the file's first tempo applies from tick 0; the lead sheet's starts 0.02 PPQ in
    assert [s["start_ppq"] for s in written] == [
        pytest.approx(s["start_ppq"], abs=0.05) for s in sheet.tempo_segments
    ]
    assert [s["bpm"] for s in written] == [
        pytest.approx(s["tempo_bpm"], rel=1e-4) for s in sheet.tempo_segments
    ]
    first = sheet.key_segments[0]
    assert data["key"].startswith(first["tonic"])
    (derived,) = data["derived_from"]
    assert derived["kind"] == "audio"
    assert derived["confidence"]["tempo"] == pytest.approx(sheet.confidence["tempo"])
    assert derived["confidence"]["key"] == pytest.approx(sheet.confidence["key"])
    assert "chords" not in derived["confidence"]


async def test_context_smf_supplies_its_tempo_map(call_tool, fx, tmp_path: Path) -> None:
    data, out = await _compose(call_tool, tmp_path, part="rhythm", context=str(fx.smf_two_tracks))
    assert [(a, round(b, 3)) for a, b in _tempo_map(out)] == [(0.0, 120.0), (6.0, 90.0)]
    assert data["time_signature"] == {"numerator": 3, "denominator": 4}
    assert any("changes meter" in w for w in data["warnings"])
    assert data["derived_from"][0]["kind"] == "midi"


@pytest.mark.skipif(not _lacks("chord_annotations"), reason="the core reads chord annotations")
async def test_context_project_chords_need_the_annotation_reader(
    call_tool, fx, tmp_path: Path
) -> None:
    data, result = await call_tool(
        "midi_compose",
        {"part": "bass", "context": str(fx.project_song), "output": str(tmp_path / "x.mid")},
    )
    assert result.is_error is True
    assert "needs libsonare Project.chord_annotations" in data


@pytest.mark.skipif(not _lacks("seconds_to_ppq"), reason="the core converts seconds to PPQ")
async def test_context_audio_chords_need_the_seconds_converter(
    call_tool, fx, tmp_path: Path
) -> None:
    data, result = await call_tool(
        "midi_compose",
        {"part": "bass", "context": str(fx.song_am), "output": str(tmp_path / "x.mid")},
    )
    assert result.is_error is True
    assert "needs libsonare Project.seconds_to_ppq" in data
    ok, result = await call_tool(
        "midi_compose",
        {"part": "drums", "context": str(fx.song_am), "dry_run": True},
    )
    assert result.is_error is False
    assert any("length is not available" in w for w in ok["warnings"])


async def test_context_smf_has_no_chords(call_tool, fx, tmp_path: Path) -> None:
    data, result = await call_tool(
        "midi_compose",
        {"part": "bass", "context": str(fx.smf_two_tracks), "output": str(tmp_path / "x.mid")},
    )
    assert result.is_error is True and "carries no chords" in data


@pytest.mark.needs_core
async def test_context_audio_chords_follow_the_detected_progression(
    call_tool, fx, tmp_path: Path
) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="bass", context=str(fx.song_am))
    assert [c["symbol"] for c in data["chords"][:4]] == ["Am", "F", "C", "G"]
    assert data["derived_from"][0]["confidence"]["chords"] > 0.5
    assert data["n_bars"] >= 16


@pytest.mark.needs_core
async def test_context_audio_length_sets_the_bars(call_tool, fx, tmp_path: Path) -> None:
    data, _ = await _compose(call_tool, tmp_path, part="drums", context=str(fx.song_am))
    assert data["n_bars"] == 17


@pytest.mark.needs_core
async def test_context_project_chord_annotations(call_tool, tmp_path: Path) -> None:
    project = libsonare.Project()
    project.set_tempo_segments([{"start_ppq": 0.0, "bpm": 100.0}])
    project.annotate_chords(
        [
            {"start_ppq": 0.0, "end_ppq": 4.0, "root_pc": 9, "quality": "minor"},
            {"start_ppq": 4.0, "end_ppq": 8.0, "root_pc": 5, "quality": "major"},
        ]
    )
    project.annotate_keys([{"start_ppq": 0.0, "end_ppq": 8.0, "tonic_pc": 9, "mode": "minor"}])
    path = tmp_path / "annotated.sonare.json"
    path.write_bytes(project.to_json_bytes())
    data, _ = await _compose(call_tool, tmp_path, part="bass", context=str(path))
    assert [c["symbol"] for c in data["chords"]] == ["Am", "F"]
    assert data["key"] == "A minor"


async def test_context_must_be_a_music_reference(call_tool, tmp_path: Path) -> None:
    other = tmp_path / "notes.json"
    other.write_text("{}")
    data, result = await call_tool(
        "midi_compose", {"part": "drums", "context": str(other), "dry_run": True}
    )
    assert result.is_error is True and "not a music reference" in data


# --- rejections --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        {"part": "bass"},
        {"part": "voicing"},
        {"part": "counterMelody"},
        {"part": "harmonize"},
        {"part": "counter_melody", "melody": MELODY},
        {"part": "nonsense"},
        {"part": "backing", "seed": 2**32},
        {"part": "backing", "seed": -1},
        {"part": "backing", "bars": 0},
        {"part": "backing", "bars": 129},
        {"part": "backing", "tempo_bpm": 0},
        {"part": "backing", "tempo_bpm": 1001},
        {"part": "backing", "bpm": 120},
        {"part": "backing", "time_signature": {"numerator": 4, "denominator": 3}},
        {"part": "backing", "time_signature": {"numerator": 0, "denominator": 4}},
        {"part": "backing", "key": "Q major"},
        {"part": "backing", "key": ""},
        {"part": "backing", "style": "polka"},
        {"part": "drums", "style": "polka"},
        {"part": "drums", "time_signature": {"numerator": 3, "denominator": 4}},
        {"part": "backing", "chords": CHORDS},
        {"part": "bass", "chords": CHORDS, "melody": MELODY},
        {"part": "rhythm", "style": "funk"},
        {"part": "bass", "chords": [{"symbol": "Xyz", "start_ppq": 0, "end_ppq": 4}]},
        {"part": "bass", "chords": [{"symbol": "C", "start_ppq": 4, "end_ppq": 4}]},
        {"part": "bass", "chords": []},
        {"part": "bass", "chords": [{"symbol": "C", "start_ppq": 0, "end_ppq": 4}], "style": "x"},
        {"part": "backing", "output": "x.wav"},
        {"part": "backing", "unknown": 1},
        {"part": "melody", "melody": "missing.mid"},
        {"part": "harmonize", "melody": []},
    ],
    ids=lambda a: ",".join(f"{k}={v!s:.12}" for k, v in a.items()),
)
async def test_rejections(call_tool, tmp_path: Path, args: dict[str, Any]) -> None:
    arguments = {"output": str(tmp_path / "x.mid"), **args}
    if "output" in args:
        arguments["output"] = args["output"]
    data, result = await call_tool("midi_compose", arguments)
    assert result.is_error, data
    assert not (tmp_path / "x.mid").exists()


async def test_existing_output_needs_overwrite(call_tool, tmp_path: Path) -> None:
    out = tmp_path / "keep.mid"
    out.write_bytes(b"x")
    _, result = await call_tool("midi_compose", {"part": "drums", "output": str(out)})
    assert result.is_error
    assert out.read_bytes() == b"x"


async def test_melody_from_a_file_names_the_missing_entry(call_tool, fx) -> None:
    if not _lacks("midi_events"):
        pytest.skip("libsonare provides Project.midi_events")
    data, result = await call_tool(
        "midi_compose",
        {"part": "counterMelody", "melody": str(fx.smf_two_tracks), "dry_run": True},
    )
    assert result.is_error is True
    assert "needs libsonare Project.midi_events" in data


# --- budget ------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", compose.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if b.type == "text")
    assert len(text) <= 20000
