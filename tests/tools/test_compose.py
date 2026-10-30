"""midi_compose."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.core.score import Score, load_source
from libsonare_mcp.tools import compose

pytestmark = pytest.mark.anyio

CHORDS = [
    {"symbol": "C", "startBeat": 0, "endBeat": 4},
    {"symbol": "Am7", "startBeat": 4, "endBeat": 8},
    {"symbol": "F", "startBeat": 8, "endBeat": 12},
    {"symbol": "G7", "startBeat": 12, "endBeat": 16},
]
MELODY = [
    {"pitch": p, "startBeat": float(i), "durationBeat": 1.0, "velocity": 90}
    for i, p in enumerate([60, 62, 64, 65, 67, 65, 64, 62, 60, 62, 64, 65, 67, 69, 67, 60])
]


async def _compose(call_tool, tmp_path: Path, name: str = "out", **args: Any):
    out = tmp_path / f"{name}.mid"
    data, result = await call_tool("midi_compose", {"output": str(out), **args})
    assert result.is_error is False, data
    return data, load_source("test", str(out.with_name(f"{name}.score.json"))), out


def _track(score: Score, name: str):
    return next(t for t in score.tracks if t.name == name)


def test_tool_listed() -> None:
    (tool,) = compose.tools()
    assert tool.name == "midi_compose"
    assert tool.read_only is False


def test_every_field_is_described() -> None:
    schema = compose.MidiComposeInput.model_json_schema()
    for name, prop in schema["properties"].items():
        assert prop.get("description"), name


# --- positive cases per part -------------------------------------------------------------


async def test_backing_has_three_tracks_and_chords(call_tool, tmp_path: Path) -> None:
    data, score, out = await _compose(call_tool, tmp_path, part="backing", bars=4, seed=3)
    assert [t.name for t in score.tracks] == ["chords", "bass", "drums"]
    chords, bass, drums = score.tracks
    assert (chords.channel, chords.program) == (1, 0)
    assert (bass.channel, bass.program) == (2, 33)
    assert drums.channel == 10 and drums.is_drum
    assert all(len(t.notes) > 0 for t in score.tracks)
    assert score.key == "C major"
    assert score.chords is not None and len(score.chords) == 4
    assert out.exists() and out.with_name("out.score.json").exists()
    assert {f["kind"] for f in data["files"]} == {"midi", "score"}
    assert score.chords[0].symbol in data["summary"]
    assert [t["name"] for t in data["tracks"]] == ["chords", "bass", "drums"]


@pytest.mark.parametrize("style", ["minimal", "dance", "idol", "rock"])
async def test_backing_style_defaults_exist_in_libcantus(call_tool, tmp_path, style) -> None:
    _, score, _ = await _compose(call_tool, tmp_path, part="backing", style=style)
    assert len(score.tracks) == 3


async def test_progression_in_minor(call_tool, tmp_path: Path) -> None:
    _, score, _ = await _compose(call_tool, tmp_path, part="progression", key="A minor", bars=8)
    assert score.key == "A minor"
    assert score.chords is not None and len(score.chords) == 8
    assert score.chords[-1].end_beat == 32


async def test_bass_follows_given_chords(call_tool, tmp_path: Path) -> None:
    _, score, _ = await _compose(call_tool, tmp_path, part="bass", chords=CHORDS, style="walking")
    bass = _track(score, "bass")
    assert bass.program == 33 and len(bass.notes) > 4
    assert bass.notes[0].pitch % 12 == 0
    assert score.chords is not None and score.chords[0].symbol == "C"


async def test_voicing_from_a_score_source(call_tool, tmp_path: Path) -> None:
    source = {"tracks": [], "chords": CHORDS}
    _, score, _ = await _compose(call_tool, tmp_path, part="voicing", chords=source, style="drop2")
    chords = _track(score, "chords")
    assert len(chords.notes) >= 12
    assert max(n.start_beat for n in chords.notes) == 12


@pytest.mark.parametrize("style", ["standard", "funk", "house"])
async def test_drums(call_tool, tmp_path, style) -> None:
    _, score, _ = await _compose(call_tool, tmp_path, part="drums", style=style, bars=2)
    (drums,) = score.tracks
    assert drums.is_drum and drums.channel == 10
    assert max(n.start_beat for n in drums.notes) < 8


async def test_motif_and_rhythm(call_tool, tmp_path: Path) -> None:
    _, motif, _ = await _compose(call_tool, tmp_path, "m", part="motif", style="wave", bars=2)
    assert len(_track(motif, "motif").notes) >= 1
    _, rhythm, _ = await _compose(call_tool, tmp_path, "r", part="rhythm", ts="3/4", bars=2)
    notes = _track(rhythm, "rhythm").notes
    assert notes and len({n.pitch for n in notes}) == 1
    assert rhythm.time_signatures[0].numerator == 3


async def test_melody_with_and_without_reference(call_tool, tmp_path: Path) -> None:
    _, plain, _ = await _compose(call_tool, tmp_path, "a", part="melody", bars=4)
    assert len(_track(plain, "melody").notes) >= 1
    _, ref, _ = await _compose(call_tool, tmp_path, "b", part="melody", melody=MELODY)
    assert len(_track(ref, "melody").notes) >= 1


async def test_counter_melody_keeps_the_lead(call_tool, tmp_path: Path) -> None:
    _, score, _ = await _compose(call_tool, tmp_path, part="counter_melody", melody=MELODY)
    assert [t.name for t in score.tracks] == ["melody", "counter_melody"]
    assert len(_track(score, "melody").notes) == len(MELODY)
    assert len(_track(score, "counter_melody").notes) >= 1


async def test_counter_melody_with_given_chords(call_tool, tmp_path: Path) -> None:
    _, score, _ = await _compose(
        call_tool, tmp_path, part="counter_melody", melody=MELODY, chords=CHORDS, style="pop"
    )
    assert score.chords is not None and score.chords[1].symbol == "Am7"


async def test_harmonize_returns_chords(call_tool, tmp_path: Path) -> None:
    data, score, _ = await _compose(call_tool, tmp_path, part="harmonize", melody=MELODY)
    assert score.chords
    assert score.key == "C major"
    assert [t.name for t in score.tracks] == ["melody", "chords"]
    assert data["chords"][0]["symbol"] == score.chords[0].symbol


async def test_dry_run_writes_nothing(call_tool, tmp_path: Path) -> None:
    out = tmp_path / "dry.mid"
    data, result = await call_tool(
        "midi_compose", {"part": "backing", "output": str(out), "dry_run": True}
    )
    assert result.is_error is False
    assert not out.exists() and len(data["files"]) == 2


# --- success criterion 7: seed reproducibility ---------------------------------------------


@pytest.mark.parametrize("part", ["backing", "melody", "counter_melody", "harmonize"])
async def test_same_seed_gives_byte_identical_files(call_tool, tmp_path: Path, part) -> None:
    extra: dict[str, Any] = {"melody": MELODY} if part in ("counter_melody", "harmonize") else {}
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _, _, mid1 = await _compose(call_tool, first, part=part, bars=8, seed=12345, **extra)
    _, _, mid2 = await _compose(call_tool, second, part=part, bars=8, seed=12345, **extra)
    assert mid1.read_bytes() == mid2.read_bytes()
    j1 = mid1.with_name("out.score.json").read_bytes()
    j2 = mid2.with_name("out.score.json").read_bytes()
    assert j1 == j2


async def test_different_seeds_differ(call_tool, tmp_path: Path) -> None:
    first = tmp_path / "one"
    second = tmp_path / "two"
    first.mkdir()
    second.mkdir()
    _, _, a = await _compose(call_tool, first, part="drums", bars=4, seed=1, style="funk")
    _, _, b = await _compose(call_tool, second, part="drums", bars=4, seed=2, style="funk")
    assert a.read_bytes() != b.read_bytes()


# --- rejections ----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "args",
    [
        {"part": "bass"},
        {"part": "voicing"},
        {"part": "counter_melody"},
        {"part": "harmonize"},
        {"part": "nonsense"},
        {"part": "backing", "seed": 2**32},
        {"part": "backing", "seed": -1},
        {"part": "backing", "bars": 0},
        {"part": "backing", "bars": 129},
        {"part": "backing", "bpm": 0},
        {"part": "backing", "ts": "4/3"},
        {"part": "backing", "key": "Q major"},
        {"part": "backing", "style": "polka"},
        {"part": "drums", "style": "polka"},
        {"part": "drums", "ts": "3/4"},
        {"part": "backing", "chords": CHORDS},
        {"part": "bass", "chords": CHORDS, "melody": MELODY},
        {"part": "rhythm", "style": "funk"},
        {"part": "bass", "chords": [{"symbol": "Xyz", "startBeat": 0, "endBeat": 4}]},
        {"part": "bass", "chords": [{"symbol": "C", "startBeat": 0, "endBeat": 4}], "style": "x"},
        {"part": "backing", "unknown": 1},
    ],
    ids=lambda a: ",".join(f"{k}={v!s:.12}" for k, v in a.items()),
)
async def test_rejections(call_tool, tmp_path: Path, args: dict[str, Any]) -> None:
    data, result = await call_tool("midi_compose", {"output": str(tmp_path / "x.mid"), **args})
    assert result.is_error, data
    assert not (tmp_path / "x.mid").exists()


async def test_existing_output_needs_overwrite(call_tool, tmp_path: Path) -> None:
    out = tmp_path / "keep.mid"
    out.write_bytes(b"x")
    _, result = await call_tool("midi_compose", {"part": "drums", "output": str(out)})
    assert result.is_error
    assert out.read_bytes() == b"x"


# --- budget --------------------------------------------------------------------------------


@pytest.mark.parametrize("tool", compose.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if b.type == "text")
    assert len(text) <= 20000
