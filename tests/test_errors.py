"""Every rejected input class returns an ``isError`` result naming the tool and the fix."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from mcp import types

from libsonare_mcp.core.audio_io import ffmpeg_path
from libsonare_mcp.core.errors import unknown_name_sentence
from libsonare_mcp.core.schema import ToolContext
from libsonare_mcp.server import TOOL_ORDER, build_server, collect_tools, run_tool

pytestmark = pytest.mark.anyio

TOOLS = {t.name: t for t in collect_tools()}

Args = Callable[[Any, Path], dict[str, Any]]


@pytest.fixture(scope="module")
def server() -> Any:
    return build_server()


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


def _sine_args(**extra: Any) -> Args:
    return lambda fx, tmp: {"path": _sine(fx, tmp), **extra}


def _plain_file(name: str, text: str) -> Callable[[Path], str]:
    def make(tmp: Path) -> str:
        path = tmp / name
        path.write_text(text)
        return str(path)

    return make


NOTE = {"pitch": 60, "start_ppq": 0, "length_ppq": 1, "velocity": 90}


def _tracks(track: dict[str, Any] | None = None, note: dict[str, Any] | None = None) -> list:
    base = {"name": "t", "channel": 1, "program": 33, "notes": [{**NOTE, **(note or {})}]}
    return [{**base, **(track or {})}]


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
        "range-start-past-end",
        "audio_analyze",
        _sine_args(range={"start_sec": 5, "end_sec": 10}),
        ("start_sec 5", "not inside the audio", "3.000 s"),
    ),
    (
        "range-start-after-end",
        "audio_analyze",
        _sine_args(range={"start_sec": 2, "end_sec": 1}),
        ("range", "end_sec", "greater than", "Fix the listed arguments"),
    ),
    (
        "range-start-equals-end",
        "audio_analyze",
        _sine_args(range={"start_sec": 1, "end_sec": 1}),
        ("end_sec", "greater than"),
    ),
    (
        "range-negative-start",
        "audio_analyze",
        _sine_args(range={"start_sec": -1, "end_sec": 1}),
        ("range.start_sec", "greater than or equal to 0"),
    ),
    (
        "range-minutes-string",
        "audio_analyze",
        _sine_args(range={"start_sec": "0:01", "end_sec": 2}),
        ("range.start_sec", "valid number"),
    ),
    (
        "range-end-missing",
        "audio_analyze",
        _sine_args(range={"start_sec": 0}),
        ("range.end_sec", "required"),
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
        "tempo-above-limit",
        "project_create",
        lambda f, t: {"inputs": [{"path": str(f.sine_440)}], "tempo_bpm": 1001},
        ("tempo_bpm", "1000"),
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
        _sine_args(n_key_candidates=2.5),
        ("n_key_candidates", "integer"),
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
        "float-program-33.0",
        "midi_write",
        lambda f, t: {"source": _tracks(track={"program": 33.0})},
        ("0.program", "integer"),
    ),
    (
        "fractional-pitch",
        "midi_write",
        lambda f, t: {"source": _tracks(note={"pitch": 60.5})},
        ("notes.0.pitch", "integer"),
    ),
    (
        "fractional-velocity",
        "midi_write",
        lambda f, t: {"source": _tracks(note={"velocity": 96.5})},
        ("notes.0.velocity", "integer"),
    ),
    (
        "fractional-channel",
        "midi_write",
        lambda f, t: {"source": _tracks(track={"channel": 1.5})},
        ("0.channel", "integer"),
    ),
    (
        "bool-for-number",
        "midi_compose",
        lambda f, t: {"part": "backing", "tempo_bpm": True},
        ("tempo_bpm", "number"),
    ),
    (
        "bool-for-int",
        "audio_analyze",
        _sine_args(n_key_candidates=True),
        ("n_key_candidates", "integer"),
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
        _sine_args(ops=[{"op": "gain", "gain_db": 1, "gain_dbb": 2}]),
        ("unknown argument 'gain_dbb'", "did you mean 'gain_db'"),
    ),
    (
        "unknown-key-in-midi-op",
        "midi_edit",
        lambda f, t: {
            "source": _tracks(),
            "ops": [{"op": "transpose", "semitones": 2}],
        },
        ("unknown argument 'semitones'", "did you mean 'shift_semitones'"),
    ),
    (
        "unknown-op-name",
        "audio_edit",
        _sine_args(ops=[{"op": "gian"}]),
        ("'gian'", "'gain'"),
    ),
    (
        "unknown-project-op",
        "project_edit",
        lambda f, t: {"path": str(f.project_song), "ops": [{"op": "addTrak"}]},
        ("'addTrak'", "'addTrack'"),
    ),
    (
        "unknown-key-in-inline-track",
        "midi_write",
        lambda f, t: {"source": _tracks(track={"bogus": 1})},
        ("bogus", "unknown argument"),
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
    (
        "device-record-without-duration",
        "audio_device",
        lambda f, t: {"op": "record"},
        ("duration_sec", "at most 600"),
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
        "empty-project-inputs",
        "project_create",
        lambda f, t: {"inputs": []},
        ("inputs", "at least 1"),
    ),
    (
        "empty-project-ops",
        "project_edit",
        lambda f, t: {"path": str(f.project_song), "ops": []},
        ("ops", "at least 1"),
    ),
    # --- project files ---
    (
        "project-edit-missing-file",
        "project_edit",
        lambda f, t: {
            "path": "/nonexistent/x.sonare.json",
            "ops": [{"op": "addTrack", "kind": "audio", "name": "a"}],
        },
        ("no such file",),
    ),
    (
        "project-render-missing-file",
        "project_render",
        lambda f, t: {"source": "/nonexistent/x.sonare.json"},
        ("no such file",),
    ),
    (
        "project-read-plain-json",
        "project_read",
        lambda f, t: {"path": _plain_file("x.json", "{}")(t)},
        ("not a project file", ".sonare.json"),
    ),
    (
        "project-create-plain-json",
        "project_create",
        lambda f, t: {"inputs": [{"path": _plain_file("x.json", "{}")(t)}]},
        ("not a music reference", ".sonare.json"),
    ),
    (
        "project-edit-output-extension",
        "project_edit",
        lambda f, t: {
            "path": str(f.project_song),
            "ops": [{"op": "addTrack", "kind": "audio", "name": "extra"}],
            "output": str(t / "o.json"),
        },
        ("does not end in .sonare.json",),
    ),
    (
        "project-edit-empty-track-name",
        "project_edit",
        lambda f, t: {
            "path": str(f.project_song),
            "ops": [{"op": "addTrack", "kind": "audio", "name": ""}],
        },
        ("name", "at least 1 character"),
    ),
    # --- vocabulary ---
    (
        "unknown-theory-op",
        "theory_lookup",
        lambda f, t: {"op": "nope", "args": {}},
        ("unknown op 'nope'", "valid names"),
    ),
    (
        "unknown-theory-op-synonym",
        "theory_lookup",
        lambda f, t: {"op": "chord_notes", "args": {}},
        ("unknown op 'chord_notes'", "starting with 'chord'", "'chord_pitch_classes'"),
    ),
    (
        "unknown-device-op",
        "audio_device",
        lambda f, t: {"op": "bogus"},
        ("op", "listDevices"),
    ),
]


@pytest.mark.parametrize(
    ("tool", "build", "needles"),
    [
        pytest.param(
            tool,
            build,
            needles,
            id=case_id,
            marks=pytest.mark.skipif(
                ffmpeg_path() is None, reason="the unsupported-file case requires FFmpeg on PATH"
            )
            if case_id == "unsupported-file"
            else (),
        )
        for case_id, tool, build, needles in CASES
    ],
)
async def test_invalid_input_is_a_fix_it_error(
    tool: str, build: Args, needles: tuple[str, ...], fx, call_tool, server, tmp_path: Path
) -> None:
    data, result = await call_tool(tool, build(fx, tmp_path), server=server)
    assert result.is_error is True, data
    message = _text(result)
    assert message.startswith(f"{tool}:"), message
    for needle in needles:
        assert needle in message, f"{needle!r} not in {message!r}"
    assert len(message.split(". ")) >= 2 or message.rstrip().endswith("."), message


def test_every_case_names_a_registered_tool() -> None:
    assert {c[1] for c in CASES} <= set(TOOL_ORDER)


async def test_unknown_tool_lists_valid_names(call_tool, server) -> None:
    _, result = await call_tool("audio_nfo", {}, server=server)
    assert result.is_error is True
    text = _text(result)
    assert "did you mean 'audio_info'" in text
    assert "?." not in text and ".." not in text


def test_unknown_name_with_no_close_match_counts_the_rest() -> None:
    text = unknown_name_sentence("op", "zzzz", [f"name{i:02d}" for i in range(30)])
    assert text.endswith("name19 and 10 more.")


@pytest.mark.parametrize("value", [float("nan"), float("inf"), float("-inf")])
async def test_non_finite_time_is_rejected(value: float, fx) -> None:
    args = {"path": str(fx.sine_440), "range": {"start_sec": 0, "end_sec": value}}
    result = await run_tool(TOOLS["audio_analyze"], args, ToolContext(tool="audio_analyze"))
    assert result.is_error is True
    message = _text(result)
    assert message.startswith("audio_analyze:")
    assert "end_sec" in message


async def test_non_finite_time_over_the_wire_is_an_error(fx, call_tool, server) -> None:
    # The client serialises NaN as null; the server must still answer with isError.
    args = {"path": str(fx.sine_440), "range": {"start_sec": float("nan"), "end_sec": 1}}
    _, result = await call_tool("audio_analyze", args, server=server)
    assert result.is_error is True
    assert _text(result).startswith("audio_analyze:")


async def test_lone_surrogate_path_is_rejected(fx) -> None:
    args = {"path": "/tmp/\ud800.wav"}
    result = await run_tool(TOOLS["audio_info"], args, ToolContext(tool="audio_info"))
    assert result.is_error is True
    assert _text(result).startswith("audio_info:")
    assert "path contains an unpaired surrogate" in _text(result)


async def test_non_ascii_path_is_read_as_utf8(fx, call_tool, server, tmp_path: Path) -> None:
    target = tmp_path / "音声ファイル.wav"
    target.write_bytes(Path(fx.sine_440).read_bytes())
    data, result = await call_tool("audio_info", {"path": str(target)}, server=server)
    assert result.is_error is False, data
    assert "音声ファイル.wav" in data["summary"]


async def test_boundary_values_that_are_accepted(fx, call_tool, server) -> None:
    # 2^31 - 1 is the largest offset; 2^32 - 1 the largest seed; time -0 counts as 0.
    data, result = await call_tool(
        "music_catalog", {"kind": "processors", "offset": 2**31 - 1}, server=server
    )
    assert result.is_error is False and data["items"] == []
    data, result = await call_tool(
        "midi_compose", {"part": "backing", "seed": 2**32 - 1}, server=server
    )
    assert result.is_error is False, data
    data, result = await call_tool(
        "audio_analyze",
        {
            "path": str(fx.sine_440),
            "aspects": ["tempo"],
            "range": {"start_sec": -0.0, "end_sec": 1},
        },
        server=server,
    )
    assert result.is_error is False, data


@pytest.mark.parametrize("name", TOOL_ORDER)
async def test_empty_arguments_never_raise(name: str, call_tool, server) -> None:
    # Whatever the tool, `{}` is either valid or an isError result, never an exception.
    _, result = await call_tool(name, {}, server=server)
    if result.is_error:
        assert _text(result).startswith(f"{name}:")
