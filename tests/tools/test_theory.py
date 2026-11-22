"""theory_analyze, theory_check and theory_lookup."""

from __future__ import annotations

import inspect
from typing import Any

import libcantus
import libsonare
import pytest
from pydantic import ValidationError

import fixtures
from libsonare_mcp.core import cantus_ops
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.tools import theory

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.theory",)
C_G_AM_F = ["C", "G", "Am", "F"]
HAS_MIDI_EVENTS = hasattr(libsonare.Project, "midi_events")


def _labels(symbols: list[str]) -> list[dict[str, Any]]:
    return [
        {"symbol": s, "start_ppq": i * 4.0, "end_ppq": (i + 1) * 4.0} for i, s in enumerate(symbols)
    ]


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the theory tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


# --- tool table ---------------------------------------------------------------------------


def test_tool_names_and_flags() -> None:
    defs = {t.name: t for t in theory.tools()}
    assert list(defs) == ["theory_analyze", "theory_check", "theory_lookup"]
    assert all(t.read_only for t in defs.values())


# --- theory_lookup ------------------------------------------------------------------------


async def test_lookup_returns_the_library_result_verbatim(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "parse_chord_symbol", "args": {"text": "Am7"}}
    )
    assert result.is_error is False, data
    assert data["op"] == "parse_chord_symbol"
    assert data["result"] == libcantus.parse_chord_symbol("Am7")
    assert "rootPc" in data["result"]


async def test_lookup_keyword_only_arguments(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup",
        {"op": "transpose_chord_symbol", "args": {"text": "Am7", "semitones": 2, "flats": True}},
    )
    assert result.is_error is False, data
    assert data["result"] == libcantus.transpose_chord_symbol("Am7", 2, flats=True)


async def test_lookup_omitted_positional_is_unset_and_null_is_null(call_tool) -> None:
    omitted, result = await call_tool("theory_lookup", {"op": "midi_to_note", "args": {"midi": 61}})
    assert result.is_error is False, omitted
    assert omitted["result"] == libcantus.midi_to_note(61)
    data, result = await call_tool(
        "theory_lookup", {"op": "midi_to_note", "args": {"midi": 61, "spelling": None}}
    )
    assert result.is_error is True
    assert data.startswith("theory_lookup: libcantus rejected an input")


async def test_lookup_gap_before_a_given_positional_is_unset(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "edo", "args": {"n": 12, "ref_step": 60}}
    )
    assert result.is_error is False, data
    assert data["result"] == libcantus.edo(12, libcantus.UNSET, 60)


def test_bind_arguments_places_unset_and_none() -> None:
    def op(a: Any, b: Any = libcantus.UNSET, c: Any = libcantus.UNSET, /, *, k: Any = None) -> Any:
        return None

    signature = inspect.signature(op)
    assert theory.bind_arguments("t", "op", signature, {"a": 1, "c": None}) == (
        [1, libcantus.UNSET, None],
        {},
    )
    assert theory.bind_arguments("t", "op", signature, {"a": 1, "k": 2}) == ([1], {"k": 2})
    with pytest.raises(
        ToolError, match=r"op needs a\. Pass the arguments of op\(a, b\?, c\?, k\?\)"
    ):
        theory.bind_arguments("t", "op", signature, {"b": 1})


async def test_lookup_variadic_parameter_takes_an_array(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "derive_seed", "args": {"root": 7, "path": ["bass", 2]}}
    )
    assert result.is_error is False, data
    assert data["result"] == libcantus.derive_seed(7, "bass", 2)


async def test_lookup_unknown_op_suggests_close_names(call_tool) -> None:
    data, result = await call_tool("theory_lookup", {"op": "parse_chord_symbl"})
    assert result.is_error is True
    assert "unknown op 'parse_chord_symbl'" in data and "'parse_chord_symbol'" in data


async def test_lookup_excluded_op_names_the_reason(call_tool) -> None:
    data, result = await call_tool("theory_lookup", {"op": "create_rng", "args": {}})
    assert result.is_error is True
    assert cantus_ops.EXCLUDED["create_rng"] in data


async def test_lookup_argument_errors_list_the_signature(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "parse_chord_symbol", "args": {"txt": "C"}}
    )
    assert result.is_error is True
    assert "no parameter 'txt' (did you mean 'text'?)" in data
    assert "parse_chord_symbol(text, system?)" in data
    data, result = await call_tool("theory_lookup", {"op": "parse_chord_symbol"})
    assert result.is_error is True and "parse_chord_symbol needs text" in data


async def test_lookup_library_error_maps_by_code(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "parse_chord_symbol", "args": {"text": "Xq"}}
    )
    assert result.is_error is True
    assert data.startswith("theory_lookup: libcantus rejected an input")


async def test_lookup_full_lists_the_signature(call_tool) -> None:
    data, _ = await call_tool(
        "theory_lookup",
        {"op": "parse_chord_symbol", "args": {"text": "C"}, "detail": "full"},
    )
    assert [p["name"] for p in data["signature"]] == ["text", "system"]
    concise, _ = await call_tool(
        "theory_lookup", {"op": "parse_chord_symbol", "args": {"text": "C"}}
    )
    assert "signature" not in concise


# --- theory_analyze -----------------------------------------------------------------------


async def test_analyze_chord_labels(call_tool) -> None:
    chords = _labels([*C_G_AM_F, "C", "G7", "C"])
    data, result = await call_tool("theory_analyze", {"chords": chords})
    assert result.is_error is False, data
    assert data["key"]["name"] == "C major"
    assert [c["symbol"] for c in data["chords"]] == [*C_G_AM_F, "C", "G7", "C"]
    assert [r["roman"] for r in data["roman"]] == ["I", "V", "vi", "IV", "I", "V7", "I"]
    assert {c["type"] for c in data["cadences"]} >= {"half", "deceptive"}
    assert data["cadences"][0]["position_ppq"] == 4
    assert data["derived_from"] == []
    assert data["summary"].startswith("Key C major")


async def test_analyze_inline_notes(call_tool) -> None:
    data, result = await call_tool(
        "theory_analyze",
        {
            "source": fixtures.progression_notes(),
            "aspects": ["key", "chords", "roman", "reduction", "phrases", "rhythm", "motifs"],
            "detail": "full",
        },
    )
    assert result.is_error is False, data
    assert data["key"]["name"] == "C major" and data["key"]["source"] == "detected"
    assert [c["symbol"] for c in data["chords"]] == ["C", "G", "Am", "F"] * 2
    assert data["chords"][1]["start_ppq"] == 4 and data["chords"][1]["root_pc"] == 7
    assert [r["roman"] for r in data["roman"]][:4] == ["I", "V", "vi", "IV"]
    assert data["reduction"] and data["reduction_count"] >= len(data["reduction"])
    assert data["phrases"][0]["rationale"]
    assert data["rhythm"]["bar_count"] == pytest.approx(8.0)
    assert isinstance(data["motifs"], list)


async def test_analyze_ignores_inline_drums(call_tool) -> None:
    drums = {
        "name": "kit",
        "is_drum": True,
        "notes": [
            {"pitch": 36, "start_ppq": float(i), "length_ppq": 0.5, "velocity": 100}
            for i in range(32)
        ],
    }
    data, result = await call_tool(
        "theory_analyze",
        {"source": [*fixtures.progression_notes(), drums], "aspects": ["rhythm"]},
    )
    assert result.is_error is False, data
    assert data["rhythm"]["onset_count"] == 8


async def test_analyze_given_key_and_meter(call_tool) -> None:
    data, result = await call_tool(
        "theory_analyze",
        {
            "chords": _labels(["Am", "Dm", "E7", "Am"]),
            "key": "A minor",
            "time_signature": {"numerator": 3, "denominator": 4},
            "aspects": ["key", "roman"],
        },
    )
    assert result.is_error is False, data
    assert data["key"] == {
        "name": "A minor",
        "source": "argument",
        "rationale": "Key given in the request.",
    }
    assert [r["roman"] for r in data["roman"]] == ["i", "iv", "V7", "i"]


async def test_analyze_paging(call_tool) -> None:
    chords = _labels(C_G_AM_F * 3)
    data, _ = await call_tool(
        "theory_analyze", {"chords": chords, "aspects": ["chords"], "offset": 2, "limit": 4}
    )
    assert data["chord_count"] == 12 and len(data["chords"]) == 4
    assert data["chords"][0]["symbol"] == "Am" and data["next_offset"] == 6


async def test_analyze_audio_key(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze", {"source": str(fx.song_am), "aspects": ["key"], "alternatives": True}
    )
    assert result.is_error is False, data
    names = [data["key"]["name"], *(a["name"] for a in data["key"]["alternatives"])]
    assert "A minor" in names[:2]
    assert data["key"]["source"] == "audio"
    [derived] = data["derived_from"]
    assert derived["kind"] == "audio" and derived["argument"] == "source"
    assert 0 <= derived["confidence"]["key"] <= 1


async def test_analyze_audio_refuses_note_aspects(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze", {"source": str(fx.song_am), "aspects": ["rhythm"]}
    )
    assert result.is_error is True
    assert "audio_transcribe" in data


async def test_analyze_audio_chords(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze", {"source": str(fx.song_am), "aspects": ["chords", "roman"]}
    )
    assert result.is_error is False, data
    assert [c["symbol"] for c in data["chords"]][:4] == ["Am", "F", "C", "G"]
    assert data["derived_from"][0]["confidence"]["chords"] > 0


@pytest.mark.skipif(HAS_MIDI_EVENTS, reason="this libsonare reads MIDI clip events")
@pytest.mark.parametrize("name", ["smf_two_tracks", "project_song"])
async def test_analyze_references_need_midi_events(call_tool, fx, name) -> None:
    data, result = await call_tool("theory_analyze", {"source": str(getattr(fx, name))})
    assert result.is_error is True
    assert data.startswith("theory_analyze: reading notes needs libsonare Project.midi_events")


@pytest.mark.needs_core
async def test_analyze_smf(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze", {"source": str(fx.smf_two_tracks), "aspects": ["key", "rhythm"]}
    )
    assert result.is_error is False, data
    assert data["rhythm"]["onset_count"] == 7  # the bass track only; drums are excluded
    assert data["derived_from"][0]["kind"] == "midi"
    assert any("changes meter" in w for w in data["warnings"])


@pytest.mark.needs_core
async def test_analyze_project(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_analyze", {"source": str(fx.project_song), "aspects": ["key", "chords"]}
    )
    assert result.is_error is False, data
    assert data["derived_from"][0]["kind"] == "project"
    assert data["chords"]


async def test_analyze_input_rules(call_tool) -> None:
    both = {"source": fixtures.progression_notes(), "chords": _labels(["C"])}
    data, result = await call_tool("theory_analyze", both)
    assert result.is_error is True and "exactly one of source and chords" in data
    data, result = await call_tool(
        "theory_analyze", {"chords": _labels(["C"]), "aspects": ["motifs"]}
    )
    assert result.is_error is True and "need notes" in data
    drum = [{"is_drum": True, "channel": 0, "notes": []}]
    data, result = await call_tool("theory_analyze", {"source": drum})
    assert result.is_error is True and "drum track plays on channel 9" in data
    data, result = await call_tool("theory_analyze", {"source": "/tmp/settings.json"})
    assert result.is_error is True


def test_analyze_note_limit() -> None:
    note = {"pitch": 60, "start_ppq": 0.0, "length_ppq": 1.0, "velocity": 90}
    tracks = [{"notes": [note] * 50_001}, {"notes": [note] * 50_000}]
    with pytest.raises(ValidationError, match="at most 100000 inline notes"):
        theory.AnalyzeArgs.model_validate({"source": tracks})


# --- theory_check -------------------------------------------------------------------------


async def test_check_part_writing_finds_parallel_fifths(call_tool) -> None:
    data, result = await call_tool(
        "theory_check",
        {
            "check": {
                "kind": "partWriting",
                "voicings": [["C3", "G3", "E4"], ["D3", "A3", "F4"]],
                "chords": ["C", "Dm"],
                "key": "C major",
            }
        },
    )
    assert result.is_error is False, data
    assert data["check"] == "partWriting" and data["voicing_count"] == 2
    assert [v["kind"] for v in data["violations"]] == ["parallelFifth"]
    assert data["violations"][0]["from_index"] == 0


async def test_check_species(call_tool) -> None:
    data, result = await call_tool(
        "theory_check",
        {
            "check": {
                "kind": "species",
                "cantus_firmus": ["D4", "F4", "E4", "D4"],
                "counterpoint": ["A4", "A4", "G4", "A4"],
                "species": 1,
                "key": "D dorian",
            }
        },
    )
    assert result.is_error is False, data
    assert data["species"] == 1 and "mode D dorian" in data["summary"]
    assert {v["kind"] for v in data["violations"]} == {"missingCadence"}


async def test_check_playability_inline(call_tool) -> None:
    notes = [
        {"pitch": p, "start_ppq": float(i), "length_ppq": 1.0, "velocity": 90}
        for i, p in enumerate([20, 40, 43, 45])
    ]
    data, result = await call_tool(
        "theory_check",
        {
            "check": {"kind": "playability", "source": [{"notes": notes}], "instrument": "bass4"},
            "detail": "full",
        },
    )
    assert result.is_error is False, data
    assert data["note_count"] == 4
    [issue] = data["violations"]
    assert issue["kind"] == "noteOutOfRange" and issue["note_indices"] == [0]
    assert issue["impossible"] is True
    assert {p["note_index"] for p in data["placements"]} <= {0, 1, 2, 3}


async def test_check_playability_refusals(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_check",
        {"check": {"kind": "playability", "source": str(fx.song_am), "instrument": "bass4"}},
    )
    assert result.is_error is True and "audio_transcribe" in data
    data, result = await call_tool(
        "theory_check",
        {
            "check": {
                "kind": "playability",
                "source": fixtures.progression_notes(),
                "instrument": "bass44",
            }
        },
    )
    assert result.is_error is True and "unknown instrument 'bass44'" in data


@pytest.mark.skipif(HAS_MIDI_EVENTS, reason="this libsonare reads MIDI clip events")
async def test_check_playability_smf_needs_midi_events(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_check",
        {"check": {"kind": "playability", "source": str(fx.smf_two_tracks), "instrument": "bass4"}},
    )
    assert result.is_error is True
    assert "needs libsonare Project.midi_events" in data


@pytest.mark.needs_core
async def test_check_playability_smf(call_tool, fx) -> None:
    data, result = await call_tool(
        "theory_check",
        {"check": {"kind": "playability", "source": str(fx.smf_two_tracks), "instrument": "bass4"}},
    )
    assert result.is_error is False, data
    assert data["note_count"] == 7


async def test_check_voice_leading(call_tool) -> None:
    data, result = await call_tool(
        "theory_check",
        {
            "check": {
                "kind": "voiceLeading",
                "from_voicing": ["C4", "E4", "G4"],
                "to_voicing": [62, 65, 69],
            }
        },
    )
    assert result.is_error is False, data
    assert data["cost"] == libcantus.voice_leading_cost([60, 64, 67], [62, 65, 69])
    assert [m["motion_semitones"] for m in data["moves"]] == [2, 1, 2]
    data, result = await call_tool(
        "theory_check",
        {"check": {"kind": "voiceLeading", "from_voicing": ["C"], "to_voicing": [62]}},
    )
    assert result.is_error is True and "has no octave" in data


async def test_analyze_inline_velocity_is_optional(call_tool) -> None:
    track = {"notes": [{"pitch": 60, "start_ppq": 0.0, "length_ppq": 1.0}]}
    _, result = await call_tool("theory_analyze", {"source": [track], "aspects": ["rhythm"]})
    assert result.is_error is False


@pytest.mark.xfail(
    strict=True,
    reason="libcantus gives a lone sounding pitch class no chord segment, so V to a held tonic "
    "loses its authentic cadence; delete this marker once a libcantus that cadences it is locked",
)
async def test_a_dominant_resolving_to_a_held_tonic_is_an_authentic_cadence(call_tool) -> None:
    notes = [
        *[{"pitch": p, "start_ppq": 0, "length_ppq": 4} for p in (60, 64, 67)],
        *[{"pitch": p, "start_ppq": 4, "length_ppq": 4} for p in (55, 59, 62)],
        {"pitch": 60, "start_ppq": 8, "length_ppq": 8},
    ]
    data, result = await call_tool(
        "theory_analyze",
        {
            "source": [{"name": "p", "notes": notes}],
            "key": "C major",
            "aspects": ["chords", "cadences"],
        },
    )
    assert result.is_error is False, data
    final = [c for c in data["cadences"] if c["position_ppq"] == 8]
    assert [(c["type"], c["from"], c["to"]) for c in final] == [("authentic", "G", "C")]
