"""theory_analyze, theory_lookup, theory_check and theory_call."""

from __future__ import annotations

from typing import Any

import pytest

from fixtures_score import progression_score
from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.server import build_server
from libsonare_mcp.tools import theory

pytestmark = pytest.mark.anyio

C_G_AM_F = ["C", "G", "Am", "F"]


def _labels(symbols: list[str], bars: int = 1) -> list[dict[str, Any]]:
    return [
        {"symbol": s, "startBeat": i * 4.0 * bars, "endBeat": (i + 1) * 4.0 * bars}
        for i, s in enumerate(symbols)
    ]


def _progression() -> dict[str, Any]:
    return progression_score().to_json()


@pytest.fixture
def call_tool(call_tool):
    """``call_tool`` against a server that lists only the theory tools."""
    server = build_server(theory.tools())

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=server)

    return call


# --- registry ---------------------------------------------------------------------------


def test_tools_listed() -> None:
    defs = {t.name: t for t in theory.tools()}
    assert list(defs) == ["theory_analyze", "theory_lookup", "theory_check", "theory_call"]
    assert all(t.read_only for t in defs.values())


def test_every_field_is_described() -> None:
    for tool in theory.tools():
        schema = tool.input_model.model_json_schema()
        for name, prop in schema["properties"].items():
            assert prop.get("description") or "$ref" in prop or "anyOf" in prop, name
        for def_name, node in schema.get("$defs", {}).items():
            for name, prop in node.get("properties", {}).items():
                assert prop.get("description"), f"{tool.name}.{def_name}.{name}"


# --- theory_analyze ---------------------------------------------------------------------


async def test_analyze_chord_labels_default_aspects(call_tool) -> None:
    chords = _labels([*C_G_AM_F, "C", "G7", "C"])
    data, result = await call_tool("theory_analyze", {"chords": chords})
    assert result.is_error is False, data
    assert data["key"]["name"] == "C major" and data["key"]["rationale"]
    assert [c["symbol"] for c in data["chords"]] == [*C_G_AM_F, "C", "G7", "C"]
    assert [r["roman"] for r in data["roman"]] == ["I", "V", "vi", "IV", "I", "V7", "I"]
    assert {c["type"] for c in data["cadences"]} >= {"half", "plagal", "deceptive"}
    assert all(c["rationale"] for c in data["cadences"])
    assert "undetermined" not in data
    assert data["summary"].startswith("Key C major")


async def test_analyze_notes_reads_the_progression(call_tool) -> None:
    data, result = await call_tool(
        "theory_analyze",
        {
            "source": _progression(),
            "aspects": ["key", "chords", "roman", "reduction", "phrases", "rhythm", "motifs"],
        },
    )
    assert result.is_error is False, data
    assert data["key"]["name"] == "C major" and data["key"]["source"] == "detected"
    assert [c["symbol"] for c in data["chords"]] == C_G_AM_F * 2
    assert [r["roman"] for r in data["roman"]][:4] == ["I", "V", "vi", "IV"]
    assert data["reduction"] and data["reduction"][0]["rationale"]
    assert data["phrases"] and data["phrases"][0]["rationale"]
    assert data["rhythm"]["bars"] == pytest.approx(8.0)
    assert data["rhythm"]["rationale"]
    assert isinstance(data["motifs"], list)


async def test_analyze_modulations_and_alternatives(call_tool) -> None:
    data, _ = await call_tool(
        "theory_analyze",
        {"source": _progression(), "aspects": ["key", "modulations"], "alternatives": True},
    )
    assert data["modulations"][0]["key"] == "C major"
    assert len(data["key"]["alternatives"]) == 3
    assert all(a["rationale"] for a in data["key"]["alternatives"])


async def test_analyze_given_key_and_midi_file(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze",
        {"source": str(fx.smf_two_tracks), "key": "E minor", "aspects": ["key", "rhythm"]},
    )
    assert result.is_error is False, data
    assert data["key"] == {
        "name": "E minor",
        "source": "argument",
        "rationale": "Key given in the request.",
    }
    assert data["rhythm"]["onsets"] == 7  # the bass track only; drums are excluded


async def test_analyze_drums_are_excluded(call_tool) -> None:
    score = _progression()
    base, _ = await call_tool("theory_analyze", {"source": score, "aspects": ["chords"]})
    drums = {
        "name": "kit",
        "isDrum": True,
        "notes": [
            {"pitch": 36 + i % 3, "startBeat": i * 0.5, "durationBeat": 0.25} for i in range(64)
        ],
    }
    with_drums, _ = await call_tool(
        "theory_analyze", {"source": {**score, "tracks": [*score["tracks"], drums]}}
    )
    assert with_drums["chords"] == base["chords"]


async def test_analyze_pages_long_lists(call_tool) -> None:
    data, _ = await call_tool(
        "theory_analyze",
        {"source": _progression(), "aspects": ["chords", "roman"], "limit": 3, "offset": 2},
    )
    assert [c["symbol"] for c in data["chords"]] == ["Am", "F", "C"]
    assert len(data["roman"]) == 3 and data["chords_total"] == 8
    assert data["next_offset"] == 5


async def test_analyze_empty_notes_are_undetermined(call_tool) -> None:
    data, result = await call_tool("theory_analyze", {"source": []})
    assert result.is_error is False
    assert "no notes" in data["summary"]
    assert data["undetermined"] == ["key", "chords", "roman", "cadences"]


async def test_analyze_rejections(call_tool) -> None:
    data, result = await call_tool("theory_analyze", {})
    assert result.is_error and "exactly one of" in data
    data, result = await call_tool(
        "theory_analyze", {"chords": _labels(C_G_AM_F), "aspects": ["rhythm"]}
    )
    assert result.is_error and "read notes" in data
    data, result = await call_tool(
        "theory_analyze", {"chords": [{"symbol": "H#", "startBeat": 0, "endBeat": 4}]}
    )
    assert result.is_error and "H#" in data
    data, result = await call_tool(
        "theory_analyze", {"chords": _labels(C_G_AM_F), "key": "Q major"}
    )
    assert result.is_error and "Q major" in data
    data, result = await call_tool(
        "theory_analyze", {"chords": _labels(C_G_AM_F), "aspects": ["keys"]}
    )
    assert result.is_error


# --- theory_lookup ----------------------------------------------------------------------


async def _lookup(call_tool, query: str, args: dict[str, Any]) -> Any:
    data, result = await call_tool("theory_lookup", {"query": query, "args": args})
    assert result.is_error is False, data
    return data


async def test_lookup_chord_and_identify(call_tool) -> None:
    data = await _lookup(call_tool, "chord", {"symbol": "F#m7b5"})
    assert data["notes"] == ["F#", "A", "C", "E"] and data["quality"] == "m7b5"
    data = await _lookup(call_tool, "identify_chord", {"notes": ["C4", "E4", "G4", "B4"]})
    assert data["candidates"][0]["symbol"] == "Cmaj7" and data["candidates"][0]["exact"]


async def test_lookup_scale_and_key(call_tool) -> None:
    data = await _lookup(call_tool, "scale", {"scale": "D dorian"})
    assert data["notes"] == ["D", "E", "F", "G", "A", "B", "C"]
    data = await _lookup(call_tool, "identify_key", {"notes": ["C", "D", "E", "F", "G", "A", "B"]})
    assert data["candidates"][0]["name"] == "C major"
    data = await _lookup(call_tool, "key_relations", {"key": "A minor"})
    assert (data["relative"], data["parallel"]) == ("C major", "A major")


async def test_lookup_interval_roman_and_transpose(call_tool) -> None:
    data = await _lookup(call_tool, "interval", {"from": "C4", "to": "G4"})
    assert (data["quality"], data["number"], data["semitones"]) == ("P", 5, 7)
    assert data["consonance"] == "perfect consonance"
    data = await _lookup(call_tool, "roman", {"key": "C major", "chord": "G7"})
    assert data["roman"] == "V7" and data["function"] == "dominant"
    data = await _lookup(call_tool, "roman", {"key": "A minor", "roman": "V7"})
    assert data["symbol"] == "E7"
    data = await _lookup(call_tool, "transpose", {"chord": "Am7", "semitones": 2})
    assert data["result"] == "Bm7"
    data = await _lookup(
        call_tool, "transpose", {"note": "Bb3", "semitones": 3, "spelling": "sharp"}
    )
    assert data["result"] == "C#4"


async def test_lookup_chord_scales_and_substitutions(call_tool) -> None:
    data = await _lookup(call_tool, "chord_scales", {"chord": "G7", "limit": 2})
    assert data["scales"][0]["name"] == "mixolydian" and len(data["scales"]) == 2
    data = await _lookup(
        call_tool, "substitutions", {"chord": "G7", "key": "C major", "interchange": True}
    )
    assert data["substitutions"] and {"symbol", "type", "roman"} <= set(data["substitutions"][0])
    assert any(p["symbol"] == "Fm" for p in data["interchange"])


async def test_lookup_convert_instrument_and_tempo(call_tool) -> None:
    data = await _lookup(call_tool, "convert", {"midi": 69})
    assert data["frequency_hz"] == pytest.approx(440.0) and data["names"]["japanese"] == "イ4"
    data = await _lookup(call_tool, "convert", {"note": "ハ4"})
    assert data["midi"] == 60 and data["detected_system"] == "japanese"
    data = await _lookup(call_tool, "convert", {"frequency": 261.63})
    assert data["midi"] == 60 and abs(data["cents_from_nearest_step"]) < 1
    data = await _lookup(call_tool, "convert", {"cents_between": [440, 880]})
    assert data["cents"] == pytest.approx(1200.0)
    data = await _lookup(call_tool, "convert", {"name_system": "Do"})
    assert data["system"] == "italian"
    data = await _lookup(call_tool, "instrument", {"name": "bass4"})
    assert data["range"]["low"] == 28 and data["range"]["low_name"] == "E1"
    data = await _lookup(call_tool, "instrument", {"name": "clarinetBb", "note": "C5"})
    assert data["sounding"] == "Bb4" and data["transposition_semitones"] == -2
    data = await _lookup(call_tool, "tempo_math", {"bpm": 120, "note_value": "1/8."})
    assert data["ms"] == pytest.approx(375.0)
    data = await _lookup(call_tool, "tempo_math", {"bpm": 90})
    assert data["beat_ms"] == pytest.approx(666.6667) and len(data["values"]) == 17


async def test_lookup_rejections(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"query": "chord", "args": {"symbol": "C", "kye": 1}}
    )
    assert result.is_error and "did you mean 'key'" in data
    data, result = await call_tool("theory_lookup", {"query": "chord", "args": {}})
    assert result.is_error and "args.symbol" in data
    data, result = await call_tool("theory_lookup", {"query": "interval", "args": {}})
    assert result.is_error and "exactly one" in data
    data, result = await call_tool(
        "theory_lookup", {"query": "interval", "args": {"semitones": 6.0}}
    )
    assert result.is_error
    data, result = await call_tool("theory_lookup", {"query": "convert", "args": {"note": "ド4"}})
    assert result.is_error and "ド4" in data
    data, result = await call_tool(
        "theory_lookup", {"query": "identify_chord", "args": {"notes": ["C"]}}
    )
    assert result.is_error and "octave" in data
    data, result = await call_tool("theory_lookup", {"query": "chords", "args": {}})
    assert result.is_error
    data, result = await call_tool(
        "theory_lookup", {"query": "instrument", "args": {"name": "clarinet"}}
    )
    assert result.is_error and "clarinetBb" in data


# --- theory_check -----------------------------------------------------------------------


async def _check(call_tool, check: str, args: dict[str, Any], **extra: Any) -> Any:
    data, result = await call_tool("theory_check", {"check": check, "args": args, **extra})
    assert result.is_error is False, data
    return data


async def test_part_writing_detects_parallel_fifths(call_tool) -> None:
    args = {
        "voicings": [["C3", "G3", "E4"], ["D3", "A3", "F4"]],
        "chords": ["C", "Dm"],
        "key": "C major",
    }
    data = await _check(call_tool, "part_writing", args)
    assert [
        (v["kind"], v["voices"], v["from_index"], v["to_index"]) for v in data["violations"]
    ] == [("parallelFifth", [0, 1], 0, 1)]
    assert data["violations"][0]["rationale"]
    # MIDI numbers give the same reading
    midi_args = {**args, "voicings": [[48, 55, 64], [50, 57, 65]]}
    assert (await _check(call_tool, "part_writing", midi_args))["violations"] == data["violations"]


async def test_part_writing_clean_progression(call_tool) -> None:
    data = await _check(
        call_tool,
        "part_writing",
        {
            "voicings": [["C3", "E3", "G3", "C4"], ["B2", "F3", "G3", "D4"]],
            "chords": ["C", "G7"],
            "key": "C major",
        },
    )
    assert data["violations"] == []


_FUX_CF = ["D4", "F4", "E4", "D4", "G4", "F4", "A4", "G4", "F4", "E4", "D4"]


async def test_species_clean_and_faulty(call_tool) -> None:
    good = ["A4", "A4", "G4", "A4", "B4", "C5", "C5", "B4", "D5", "C#5", "D5"]
    data = await _check(
        call_tool,
        "species",
        {"cantus_firmus": _FUX_CF, "counterpoint": good, "species": 1, "key": "D dorian"},
    )
    assert data["violations"] == []
    bad = ["D4", "G4", "E4", "F4", "G4", "F4", "A4", "G4", "F4", "E4", "D4"]
    data = await _check(
        call_tool,
        "species",
        {"cantus_firmus": _FUX_CF, "counterpoint": bad, "species": 1, "key": "D dorian"},
    )
    kinds = {v["kind"] for v in data["violations"]}
    assert {"parallelOctave", "hiddenPerfect"} <= kinds
    assert all(v["rationale"] for v in data["violations"])


async def test_playability_bass_and_drums(call_tool) -> None:
    notes = [
        {"pitch": p, "startBeat": i, "durationBeat": 1} for i, p in enumerate([28, 31, 33, 36])
    ]
    data = await _check(call_tool, "playability", {"source": notes, "instrument": "bass4"})
    assert data["violations"] == [] and data["difficulty"] > 0
    high = [*notes, {"pitch": 90, "startBeat": 5, "durationBeat": 1}]
    data = await _check(
        call_tool, "playability", {"source": high, "instrument": "bass4"}, detail="full"
    )
    (issue,) = data["violations"]
    assert issue["kind"] == "noteOutOfRange" and issue["impossible"] is True
    assert issue["from_index"] == 4 and "placements" in data
    kit = {
        "tracks": [
            {
                "name": "kit",
                "isDrum": True,
                "notes": [
                    {"pitch": p, "startBeat": 0, "durationBeat": 0.1} for p in (36, 38, 42, 46)
                ],
            }
        ]
    }
    data = await _check(call_tool, "playability", {"source": kit, "instrument": "drums"})
    assert [v["kind"] for v in data["violations"]] == ["limbConflict"]


async def test_voice_leading_cost(call_tool) -> None:
    data = await _check(
        call_tool, "voice_leading", {"from": ["C4", "E4", "G4"], "to": ["D4", "F4", "A4"]}
    )
    assert data["cost"] == 5 and [m["semitones"] for m in data["moves"]] == [2, 1, 2]


async def test_check_rejections(call_tool) -> None:
    cases: list[tuple[str, dict[str, Any], str]] = [
        (
            "part_writing",
            {"voicings": [["C3"]], "chords": ["C", "D"], "key": "C major"},
            "one chord",
        ),
        ("part_writing", {"voicings": [["C"]], "chords": ["C"], "key": "C major"}, "octave"),
        ("part_writing", {"voicings": [["C3"]], "chords": ["C"], "ky": "C major"}, "did you mean"),
        (
            "species",
            {
                "cantus_firmus": ["D4", "F4"],
                "counterpoint": ["A4", "G4"],
                "species": 6,
                "key": "D dorian",
            },
            "species",
        ),
        (
            "playability",
            {"source": [{"pitch": 40, "startBeat": 0, "durationBeat": 1}], "instrument": "banjo"},
            "instrument",
        ),
        (
            "playability",
            {"source": [{"pitch": 40, "startBeat": 0, "durationBeat": 1}], "instrument": "drums"},
            "no drum notes",
        ),
        ("voice_leading", {"from": [60, 64, 67], "to": [62, 65]}, "same number"),
    ]
    for check, args, needle in cases:
        data, result = await call_tool("theory_check", {"check": check, "args": args})
        assert result.is_error, (check, data)
        assert needle in data, (check, data)


# --- theory_call ------------------------------------------------------------------------


async def test_call_runs_an_op(call_tool) -> None:
    data, result = await call_tool("theory_call", {"op": "parseNote", "args": ["C#4"]})
    assert result.is_error is False
    assert data["result"] == {"letter": 0, "alter": 1, "octave": 4}
    data, _ = await call_tool("theory_call", {"op": "transposeChordSymbol", "args": ["Am7", 2]})
    assert data["result"] == "Bm7"
    data, _ = await call_tool("theory_call", {"op": "parseNote", "args": ["ハ4"]})
    assert data["result"] == {"letter": 0, "alter": 0, "octave": 4}


async def test_call_maps_library_errors(call_tool) -> None:
    data, result = await call_tool("theory_call", {"op": "parseNote", "args": ["ド4"]})
    assert result.is_error and "INVALID_INPUT" in data and "ド4" in data
    data, result = await call_tool("theory_call", {"op": "parseNote", "args": []})
    assert result.is_error and "INVALID_INPUT" in data


async def test_call_rejects_callback_handle_and_unknown_ops(call_tool) -> None:
    data, result = await call_tool("theory_call", {"op": "Score#map", "args": []})
    assert result.is_error and "callbacks" in data and "theory_analyze" in data
    data, result = await call_tool("theory_call", {"op": "createRng", "args": [1]})
    assert result.is_error and "handles" in data
    data, result = await call_tool("theory_call", {"op": "parseNot", "args": ["C4"]})
    assert result.is_error and "parseNote" in data


# --- budget -----------------------------------------------------------------------------


@pytest.mark.parametrize("tool", theory.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if b.type == "text")
    assert len(text) <= 20000


async def test_analyze_probe_truncates_with_a_cursor(call_tool, fx) -> None:
    tool = next(t for t in theory.tools() if t.name == "theory_analyze")
    data, _ = await call_tool("theory_analyze", tool.budget_probe(fx))
    cut = next(t for t in data["truncated"] if t["field"] == "chords")
    assert cut["returned"] == len(data["chords"]) < cut["total"]
