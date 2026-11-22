"""Every rejected input class returns an ``isError`` result naming the tool and the fix."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from mcp import types

from libsonare_mcp.core.schema import ToolContext
from libsonare_mcp.server import collect_tools, run_tool

pytestmark = pytest.mark.anyio

TOOLS = {t.name: t for t in collect_tools()}

Args = Callable[[Any, Path], dict[str, Any]]


def _text(result: types.CallToolResult) -> str:
    return next(b.text for b in result.content if isinstance(b, types.TextContent))


def _sine(fx: Any, tmp: Path) -> str:
    return str(fx.sine_440)


def _file(name: str, data: bytes) -> Args:
    def make(fx: Any, tmp: Path) -> dict[str, Any]:
        path = tmp / name
        path.write_bytes(data)
        return {"path": str(path)}

    return make


def _low_rate(fx: Any, tmp: Path) -> dict[str, Any]:
    path = tmp / "low.wav"
    sf.write(path, np.zeros(4000, dtype=np.float32), 4000)
    return {"path": str(path)}


def _with(base: Args, **extra: Any) -> Args:
    return lambda fx, tmp: {**base(fx, tmp), **extra}


def _sine_args(**extra: Any) -> Args:
    return lambda fx, tmp: {"path": _sine(fx, tmp), **extra}


SCORE_NOTE = {"pitch": 60, "startBeat": 0, "durationBeat": 1, "velocity": 90}


def _score(track: dict[str, Any] | None = None, note: dict[str, Any] | None = None) -> dict:
    base = {"name": "t", "channel": 1, "program": 33, "notes": [{**SCORE_NOTE, **(note or {})}]}
    return {"tracks": [{**base, **(track or {})}]}


# (id, tool, argument builder, substrings that must appear in the message)
CASES: list[tuple[str, str, Args, tuple[str, ...]]] = [
    # --- files ---
    ("missing-path", "audio_info", lambda f, t: {"path": "/nonexistent/x.wav"}, ("no such file",)),
    ("missing-midi", "midi_read", lambda f, t: {"source": "/nonexistent/a.mid"}, ("no such file",)),
    ("unsupported-file", "audio_info", _file("notes.txt", b"hello"), ("cannot read", "re-export")),
    ("zero-byte-file", "audio_info", _file("empty.wav", b""), ("empty (0 bytes)", "re-export")),
    (
        "corrupt-file",
        "audio_info",
        _file("junk.wav", bytes(range(256)) * 4),
        ("cannot read", "re-export"),
    ),
    ("sample-rate-below-8000", "audio_info", _low_rate, ("4000 Hz", "8000..384000", "Resample")),
    (
        "non-ascii-missing-path",
        "audio_info",
        lambda f, t: {"path": "/tmp/音声ファイル.wav"},
        ("音声ファイル.wav", "no such file"),
    ),
    # --- time ranges ---
    (
        "range-past-end",
        "audio_analyze",
        _sine_args(range={"start": 0, "end": 10}),
        ("past the end", "3.000 s", "Pass a range inside"),
    ),
    (
        "range-start-after-end",
        "audio_analyze",
        _sine_args(range={"start": 2, "end": 1}),
        ("range.end", "greater than", "Fix the listed arguments"),
    ),
    (
        "range-start-equals-end",
        "audio_analyze",
        _sine_args(range={"start": 1, "end": 1}),
        ("range.end", "greater than"),
    ),
    (
        "range-negative-start",
        "audio_analyze",
        _sine_args(range={"start": -1, "end": 1}),
        ("range.start", "negative"),
    ),
    (
        "range-bad-time-string",
        "audio_analyze",
        _sine_args(range={"start": "abc", "end": 1}),
        ("range.start", "m:ss"),
    ),
    (
        "range-end-missing",
        "audio_analyze",
        _sine_args(range={"start": 0}),
        ("range.end", "required"),
    ),
    # --- numeric bounds ---
    ("limit-2^31", "audio_analyze", _sine_args(limit=2**31), ("limit", "1000")),
    ("limit-zero", "audio_analyze", _sine_args(limit=0), ("limit", "greater than or equal to 1")),
    ("offset-2^31", "audio_analyze", _sine_args(offset=2**31), ("offset", "2147483647")),
    (
        "offset-negative",
        "audio_analyze",
        _sine_args(offset=-1),
        ("offset", "greater than or equal"),
    ),
    (
        "catalog-limit-2^31",
        "music_catalog",
        lambda f, t: {"kind": "processors", "limit": 2**31},
        ("limit", "1000"),
    ),
    (
        "seed-2^32",
        "midi_compose",
        lambda f, t: {"part": "backing", "seed": 2**32},
        ("seed", "4294967295"),
    ),
    (
        "quality-above-one",
        "audio_edit",
        _sine_args(quality=1.5, format="ogg"),
        ("quality", "less than or equal to 1"),
    ),
    (
        "processor-param-out-of-range",
        "audio_process",
        _sine_args(chain=[{"processor": "dynamics.compressor", "params": {"ratio": 0.5}}]),
        ("chain[0]", "ratio"),
    ),
    # --- strict types ---
    (
        "fraction-for-int",
        "audio_analyze",
        _sine_args(key_candidates=2.5),
        ("key_candidates", "integer"),
    ),
    (
        "whole-float-for-int",
        "midi_compose",
        lambda f, t: {"part": "backing", "bars": 4.0},
        ("bars", "integer"),
    ),
    (
        "float-33.0-for-bit-depth",
        "audio_edit",
        _sine_args(bit_depth=33.0),
        ("bit_depth", "16 or 24", "float32"),
    ),
    (
        "float-16.0-for-bit-depth",
        "audio_edit",
        _sine_args(bit_depth=16.0),
        ("bit_depth", "16 or 24"),
    ),
    (
        "float-program-33.0",
        "midi_write",
        lambda f, t: {"score": _score(track={"program": 33.0})},
        ("tracks.0.program", "integer"),
    ),
    (
        "fractional-pitch",
        "midi_write",
        lambda f, t: {"score": _score(note={"pitch": 60.5})},
        ("notes.0.pitch", "integer"),
    ),
    (
        "fractional-velocity",
        "midi_write",
        lambda f, t: {"score": _score(note={"velocity": 96.5})},
        ("notes.0.velocity", "integer"),
    ),
    (
        "fractional-channel",
        "midi_write",
        lambda f, t: {"score": _score(track={"channel": 1.5})},
        ("tracks.0.channel", "integer"),
    ),
    (
        "bool-for-number",
        "midi_compose",
        lambda f, t: {"part": "backing", "bpm": True},
        ("bpm", "number"),
    ),
    (
        "bool-for-int",
        "audio_analyze",
        _sine_args(key_candidates=True),
        ("key_candidates", "integer"),
    ),
    (
        "number-for-bool",
        "audio_analyze",
        _sine_args(chords_seventh=1),
        ("chords_seventh", "boolean"),
    ),
    # --- unknown keys ---
    (
        "unknown-top-level-key",
        "audio_analyze",
        lambda f, t: {"pth": str(f.sine_440)},
        ("unknown argument 'pth'", "did you mean 'path'"),
    ),
    (
        "unknown-key-in-processor-params",
        "audio_process",
        _sine_args(chain=[{"processor": "dynamics.compressor", "params": {"thresholdd": -20}}]),
        ("unknown parameter", "did you mean 'thresholdDb'"),
    ),
    (
        "unknown-processor",
        "audio_process",
        _sine_args(chain=[{"processor": "compressor"}]),
        ("unknown processor", "did you mean 'dynamics.compressor'"),
    ),
    (
        "unknown-key-in-audio-op",
        "audio_edit",
        _sine_args(ops=[{"op": "gain", "db": 1, "dbb": 2}]),
        ("unknown argument 'dbb'", "did you mean 'db'"),
    ),
    (
        "unknown-key-in-midi-op",
        "midi_edit",
        lambda f, t: {
            "source": _score(),
            "ops": [{"op": "transpose", "semitones": 2, "diatonicc": True}],
        },
        ("unknown argument 'diatonicc'", "did you mean 'diatonic'"),
    ),
    (
        "unknown-op-name",
        "audio_edit",
        _sine_args(ops=[{"op": "gian", "db": 2}]),
        ("'gian'", "'gain'"),
    ),
    (
        "unknown-key-in-inline-score",
        "midi_write",
        lambda f, t: {"score": {**_score(), "bogus": 1}},
        ("bogus", "not permitted"),
    ),
    # --- exclusive and conditional fields ---
    (
        "bit-depth-with-quality",
        "audio_edit",
        _sine_args(bit_depth=16, quality=0.5),
        ("bit_depth and quality are mutually exclusive",),
    ),
    (
        "bit-depth-on-lossy-format",
        "audio_edit",
        _sine_args(bit_depth=16, format="mp3"),
        ("bit_depth applies to wav", "not mp3"),
    ),
    # --- lists ---
    (
        "one-file-compare",
        "audio_compare",
        lambda f, t: {"paths": [str(f.sine_440)]},
        ("paths", "at least 2"),
    ),
    ("empty-compare", "audio_compare", lambda f, t: {"paths": []}, ("paths", "at least 2")),
    ("empty-info-paths", "audio_info", lambda f, t: {"paths": []}, ("paths", "at least 1")),
    (
        "one-track-mix",
        "audio_mix",
        lambda f, t: {"tracks": [{"path": str(f.sine_440)}]},
        ("tracks", "at least 2"),
    ),
    ("empty-mix-tracks", "audio_mix", lambda f, t: {"tracks": []}, ("tracks", "at least 2")),
    # --- vocabulary ---
    (
        "non-ascii-chord-name",
        "theory_lookup",
        lambda f, t: {"query": "chord", "args": {"symbol": "ド"}},
        ("not recognised", "Use symbols such as"),
    ),
]


@pytest.mark.parametrize(
    ("tool", "build", "needles"),
    [pytest.param(c[1], c[2], c[3], id=c[0]) for c in CASES],
)
async def test_invalid_input_is_a_fix_it_error(
    tool: str, build: Args, needles: tuple[str, ...], fx, call_tool, tmp_path: Path
) -> None:
    data, result = await call_tool(tool, build(fx, tmp_path))
    assert result.is_error is True, data
    message = _text(result)
    assert message.startswith(f"{tool}:"), message
    for needle in needles:
        assert needle in message, f"{needle!r} not in {message!r}"
    assert len(message.split(". ")) >= 2 or message.rstrip().endswith("."), message


async def test_unknown_tool_lists_valid_names(call_tool) -> None:
    _, result = await call_tool("audio_nfo", {})
    assert result.is_error is True
    assert "audio_info" in _text(result)


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
async def test_non_finite_time_is_rejected(value: float, fx) -> None:
    args = {"path": str(fx.sine_440), "range": {"start": 0, "end": value}}
    result = await run_tool(TOOLS["audio_analyze"], args, ToolContext(tool="audio_analyze"))
    assert result.is_error is True
    message = _text(result)
    assert message.startswith("audio_analyze:")
    assert "finite" in message and "m:ss" in message


async def test_non_finite_time_over_the_wire_is_an_error(fx, call_tool) -> None:
    # The client serialises NaN as null; the server must still answer with isError.
    args = {"path": str(fx.sine_440), "range": {"start": float("nan"), "end": 1}}
    _, result = await call_tool("audio_analyze", args)
    assert result.is_error is True
    assert _text(result).startswith("audio_analyze:")


async def test_lone_surrogate_path_is_rejected(fx) -> None:
    args = {"path": "/tmp/\ud800.wav"}
    result = await run_tool(TOOLS["audio_info"], args, ToolContext(tool="audio_info"))
    assert result.is_error is True
    assert _text(result).startswith("audio_info:")
    assert "path contains an unpaired surrogate" in _text(result)


async def test_non_ascii_path_is_read_as_utf8(fx, call_tool, tmp_path: Path) -> None:
    target = tmp_path / "音声ファイル.wav"
    target.write_bytes(Path(fx.sine_440).read_bytes())
    data, result = await call_tool("audio_info", {"path": str(target)})
    assert result.is_error is False, data
    assert "音声ファイル.wav" in data["summary"]
    assert "0:03.000" in data["summary"]


async def test_boundary_values_that_are_accepted(fx, call_tool) -> None:
    # 2^31 - 1 is the largest offset; 2^32 - 1 the largest seed; time -0 counts as 0.
    data, result = await call_tool("music_catalog", {"kind": "processors", "offset": 2**31 - 1})
    assert result.is_error is False and data["items"] == []
    data, result = await call_tool("midi_compose", {"part": "backing", "seed": 2**32 - 1})
    assert result.is_error is False, data
    data, result = await call_tool(
        "audio_analyze",
        {"path": str(fx.sine_440), "aspects": ["tempo"], "range": {"start": -0.0, "end": 1}},
    )
    assert result.is_error is False, data


@pytest.mark.parametrize("name", sorted(TOOLS))
async def test_empty_arguments_never_raise(name: str, call_tool) -> None:
    # Whatever the tool, `{}` is either valid or an isError result, never an exception.
    _, result = await call_tool(name, {})
    if result.is_error:
        assert _text(result).startswith(f"{name}:")
