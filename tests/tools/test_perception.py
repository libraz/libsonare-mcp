"""audio_visualize and midi_visualize."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from mcp import types
from PIL import Image

from libsonare_mcp.core.score import Score, TimeSignature
from libsonare_mcp.tools import perception

pytestmark = pytest.mark.anyio

AUDIO_KINDS = (
    "waveform",
    "spectrogram",
    "mel",
    "cqt",
    "chroma",
    "pitch",
    "loudness",
    "tempogram",
    "self_similarity",
    "onsets",
)
MAX_SIDE = 1400
MAX_BYTES = 400 * 1024


def _image(result: types.CallToolResult) -> bytes:
    """The PNG bytes of the single image block."""
    blocks = [b for b in result.content if isinstance(b, types.ImageContent)]
    assert len(blocks) == 1
    assert blocks[0].mime_type == "image/png"
    return base64.b64decode(blocks[0].data)


def _check_png(result: types.CallToolResult) -> Image.Image:
    png = _image(result)
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert len(png) <= MAX_BYTES
    img = Image.open(io.BytesIO(png))
    assert max(img.size) <= MAX_SIDE
    return img


def _score(**extra: Any) -> dict[str, Any]:
    notes = [
        {"pitch": 60 + (i % 7), "startBeat": i * 0.5, "durationBeat": 0.5, "velocity": 90}
        for i in range(16)
    ]
    bass = [
        {"pitch": 40, "startBeat": b * 4.0, "durationBeat": 4.0, "velocity": 80} for b in range(2)
    ]
    return {
        "tracks": [
            {"name": "lead", "notes": notes},
            {"name": "bass", "notes": bass},
        ],
        **extra,
    }


def test_tool_names_and_flags() -> None:
    defs = perception.tools()
    assert [t.name for t in defs] == ["audio_visualize", "midi_visualize"]
    assert all(t.read_only for t in defs)


# --- audio_visualize ---------------------------------------------------------------------


@pytest.mark.parametrize("kind", AUDIO_KINDS)
async def test_every_kind_returns_png_and_meta(kind, fx, call_tool) -> None:
    path = fx.clicks_120 if kind in ("tempogram", "onsets") else fx.progression_c
    data, result = await call_tool("audio_visualize", {"path": str(path), "kind": kind})
    assert not result.is_error, data
    img = _check_png(result)
    assert data["kind"] == kind
    assert data["sample_rate"] == 48000
    view = data["view"]
    assert view["x_range"][0] == 0.0
    assert view["x_range"][1] == pytest.approx(16.0 if kind in ("tempogram", "onsets") else 16.5)
    assert view["image"]["width"] == img.width and view["image"]["height"] == img.height
    assert view["image"]["bytes"] == len(_image(result))
    assert view["seconds_per_pixel"] > 0
    assert "audio_" in data["summary"] and "picture" in data["summary"]
    assert data["warnings"] == []


async def test_spectrogram_meta_axes_and_db_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.sine_440), "kind": "spectrogram"}
    )
    assert not result.is_error, data
    view = data["view"]
    assert view["y_axis"] == {"kind": "hz_log", "lo": 30.0, "hi": 24000.0}
    lo, hi = view["value_range"]
    assert hi - lo == pytest.approx(80.0, abs=0.01)
    assert view["value_label"] == "dB"
    plot_w = view["plot_px"][0]
    assert view["seconds_per_pixel"] == pytest.approx(3.0 / plot_w, rel=1e-3)
    assert data["view"]["analysis"]["n_fft"] == 2048


def test_log_rows_places_a_tone_at_its_frequency() -> None:
    sr, rows, lo, hi = 48000, 384, 30.0, 24000.0
    db = np.full((1025, 5), -100.0, dtype=np.float32)
    db[round(440 * 2048 / sr)] = 0.0
    out = perception.log_rows(db, sr, lo, hi, rows)
    assert out.shape == (rows, 5)
    peak = int(out[:, 0].argmax())
    centre = lo * (hi / lo) ** ((peak + 0.5) / rows)
    assert centre == pytest.approx(440, rel=0.08)
    assert out[:, 0].max() == pytest.approx(0.0, abs=1e-3)


async def test_range_sets_the_time_axis_and_window(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize",
        {
            "path": str(fx.progression_c),
            "kind": "waveform",
            "range": {"start": 2, "end": "0:06"},
        },
    )
    assert not result.is_error, data
    assert data["view"]["x_range"] == [2.0, 6.0]
    assert data["window"] == {"start": 2.0, "end": 6.0}
    assert data["view"]["channels"] == 2


async def test_size_arguments(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize",
        {"path": str(fx.sine_440), "kind": "chroma", "width": 1400, "height": 1400},
    )
    assert not result.is_error, data
    assert _check_png(result).size[0] <= MAX_SIDE
    data, result = await call_tool(
        "audio_visualize",
        {"path": str(fx.sine_440), "kind": "chroma", "width": 600, "height": 300},
    )
    assert _check_png(result).size == (600, 300)
    for bad in ({"width": 239}, {"height": 159}, {"width": 1401}, {"height": 1.5}):
        data, result = await call_tool(
            "audio_visualize", {"path": str(fx.sine_440), "kind": "chroma", **bad}
        )
        assert result.is_error and "audio_visualize" in data


async def test_save_writes_a_new_png(fx, call_tool, output_dir: Path) -> None:
    args = {"path": str(fx.sine_440), "kind": "mel", "save": True}
    data, result = await call_tool("audio_visualize", args)
    assert not result.is_error, data
    (entry,) = data["files"]
    saved = Path(entry["path"])
    assert saved.parent == output_dir and saved.name.startswith("sine_440.visualize.mel")
    assert saved.read_bytes() == _image(result)
    assert entry["kind"] == "image" and entry["bytes"] == saved.stat().st_size
    again, _ = await call_tool("audio_visualize", args)
    assert again["files"][0]["path"] != entry["path"]
    plain, _ = await call_tool("audio_visualize", {**args, "save": False})
    assert "files" not in plain


async def test_long_audio_is_sampled_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.song_3min), "kind": "self_similarity"}
    )
    assert not result.is_error, data
    _check_png(result)
    assert data["view"]["analysis"]["frames"] <= perception.SIMILARITY_FRAMES + 1
    assert any("analysed" in w for w in data["warnings"])


async def test_onsets_marks_the_detected_clicks(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.clicks_120), "kind": "onsets"}
    )
    assert not result.is_error, data
    assert data["view"]["markers_drawn"] == data["view"]["analysis"]["onsets"]
    assert 28 <= data["view"]["markers_drawn"] <= 33


async def test_tempogram_axis_is_bpm(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.clicks_120), "kind": "tempogram"}
    )
    assert not result.is_error, data
    assert data["view"]["y_axis"] == {"kind": "linear", "lo": 30.0, "hi": 300.0}
    assert data["view"]["value_range"] == [0.0, 1.0]


async def test_pitch_curve_of_a_sine(fx, call_tool) -> None:
    data, result = await call_tool("audio_visualize", {"path": str(fx.sine_440), "kind": "pitch"})
    assert not result.is_error, data
    assert data["view"]["analysis"]["voiced_share"] > 0.8
    low, high = data["view"]["y_range"]
    assert low < 440 < high and high / low < 1.5


async def test_rejections(fx, call_tool, tmp_path: Path, monkeypatch) -> None:
    sine = str(fx.sine_440)
    data, result = await call_tool("audio_visualize", {"path": sine, "kind": "spectogram"})
    assert result.is_error and "audio_visualize" in data and "kind" in data
    data, result = await call_tool("audio_visualize", {"path": sine, "kind": "mel", "save": 1})
    assert result.is_error
    data, result = await call_tool("audio_visualize", {"path": sine, "kind": "mel", "extra": 1})
    assert result.is_error
    data, result = await call_tool(
        "audio_visualize", {"path": str(tmp_path / "none.wav"), "kind": "mel"}
    )
    assert result.is_error and "audio_visualize" in data
    data, result = await call_tool(
        "audio_visualize", {"path": sine, "kind": "mel", "range": {"start": 1, "end": 99}}
    )
    assert result.is_error and "length" in data
    data, result = await call_tool(
        "audio_visualize", {"path": sine, "kind": "mel", "range": {"start": 2, "end": 1}}
    )
    assert result.is_error
    # too short for a spectral view, fine as a waveform
    short = {"start": 0, "end": 0.05}
    data, result = await call_tool(
        "audio_visualize", {"path": sine, "kind": "spectrogram", "range": short}
    )
    assert result.is_error and "at least" in data
    data, result = await call_tool(
        "audio_visualize", {"path": sine, "kind": "waveform", "range": short}
    )
    assert not result.is_error, data
    # tempogram window cap
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.song_3min), "kind": "tempogram"}
    )
    assert result.is_error and "at most" in data and "range" in data
    # three channels
    multi = tmp_path / "three.wav"
    sf.write(multi, np.zeros((4800, 3), dtype=np.float32), 48000)
    data, result = await call_tool("audio_visualize", {"path": str(multi), "kind": "waveform"})
    assert result.is_error and "channels" in data


@pytest.mark.parametrize("kind", ["pitch", "cqt", "self_similarity"])
async def test_heavy_kinds_respect_the_heavy_limit(kind, fx, call_tool, monkeypatch) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "5")
    data, result = await call_tool("audio_visualize", {"path": str(fx.progression_c), "kind": kind})
    assert result.is_error and "at most 5 s" in data and "range" in data
    data, result = await call_tool(
        "audio_visualize",
        {"path": str(fx.progression_c), "kind": kind, "range": {"start": 0, "end": 4}},
    )
    assert not result.is_error, data


async def test_pitch_without_voiced_frames_is_explained(call_tool, tmp_path: Path) -> None:
    noise = tmp_path / "noise.wav"
    rng = np.random.default_rng(0)
    sf.write(noise, (rng.standard_normal(48000) * 0.3).astype(np.float32), 48000)
    data, result = await call_tool("audio_visualize", {"path": str(noise), "kind": "pitch"})
    if result.is_error:
        assert "no pitched" in data and "chroma" in data
    else:
        assert data["view"]["analysis"]["voiced_share"] < 0.5


# --- midi_visualize ----------------------------------------------------------------------


async def test_midi_file_returns_png_and_meta(fx, call_tool) -> None:
    data, result = await call_tool("midi_visualize", {"source": str(fx.smf_two_tracks)})
    assert not result.is_error, data
    _check_png(result)
    view = data["view"]
    assert view["notes_drawn"] == 17
    assert view["tracks"] == [0, 1]
    assert view["beat_range"][0] == 0.0 and view["beat_range"][1] == pytest.approx(9.25)
    assert view["pitch_range"][0] <= 34 and view["pitch_range"][1] >= 45
    assert data["beat_range_seconds"][0] == 0.0
    assert [t["name"] for t in data["tracks"]] == ["bass", "drums"]
    assert "midi_read" in data["summary"] and "picture" in data["summary"]


async def test_range_and_track_selection(fx, call_tool) -> None:
    data, result = await call_tool(
        "midi_visualize",
        {
            "source": str(fx.smf_two_tracks),
            "range_beats": {"start_beat": 4, "end_beat": 16},
            "tracks": ["bass"],
        },
    )
    assert not result.is_error, data
    assert data["view"]["beat_range"] == [4.0, 16.0]
    assert data["view"]["tracks"] == [0]
    assert data["view"]["notes_drawn"] == 3
    assert data["beat_range_seconds"] == [2.0, pytest.approx(9.6667, abs=1e-3)]
    data, _ = await call_tool("midi_visualize", {"source": str(fx.smf_two_tracks), "tracks": [1]})
    assert [t["name"] for t in data["tracks"]] == ["drums"]


async def test_chord_strip_sources(call_tool) -> None:
    labelled = _score(chords=[{"symbol": "C", "startBeat": 0, "endBeat": 4}])
    data, result = await call_tool("midi_visualize", {"source": labelled})
    assert not result.is_error, data
    assert data["view"]["chords_source"] == "score" and data["view"]["chords_drawn"] == 1
    data, _ = await call_tool("midi_visualize", {"source": _score()})
    assert data["view"]["chords_source"] == "detected" and data["view"]["chords_drawn"] >= 1
    data, _ = await call_tool("midi_visualize", {"source": labelled, "show_chords": False})
    assert data["view"]["chords_source"] is None and data["view"]["chords_drawn"] == 0
    assert "no chords" in data["summary"]


async def test_inline_note_array_and_save(call_tool, output_dir: Path) -> None:
    notes = [
        {"pitch": 60 + i, "startBeat": float(i), "durationBeat": 1, "velocity": 100}
        for i in range(8)
    ]
    data, result = await call_tool("midi_visualize", {"source": notes, "save": True})
    assert not result.is_error, data
    (entry,) = data["files"]
    saved = Path(entry["path"])
    assert saved.parent == output_dir and saved.suffix == ".png"
    assert saved.read_bytes() == _image(result)
    assert data["view"]["notes_drawn"] == 8


async def test_midi_size_arguments(fx, call_tool) -> None:
    data, result = await call_tool(
        "midi_visualize", {"source": str(fx.smf_two_tracks), "width": 800, "height": 400}
    )
    assert not result.is_error, data
    assert _check_png(result).size == (800, 400)
    data, result = await call_tool(
        "midi_visualize", {"source": str(fx.smf_two_tracks), "width": 100}
    )
    assert result.is_error and "midi_visualize" in data


async def test_midi_rejections(fx, call_tool, tmp_path: Path) -> None:
    src = str(fx.smf_two_tracks)
    data, result = await call_tool("midi_visualize", {"source": src, "tracks": ["bas"]})
    assert result.is_error and "bass" in data
    data, result = await call_tool("midi_visualize", {"source": src, "tracks": []})
    assert result.is_error
    data, result = await call_tool("midi_visualize", {"source": src, "tracks": [9]})
    assert result.is_error and "out of range" in data
    data, result = await call_tool(
        "midi_visualize",
        {"source": src, "range_beats": {"start_beat": 500, "end_beat": 600}},
    )
    assert result.is_error and "no notes" in data
    data, result = await call_tool(
        "midi_visualize", {"source": src, "range_beats": {"start_beat": 5, "end_beat": 5}}
    )
    assert result.is_error
    data, result = await call_tool("midi_visualize", {"source": {"tracks": [{"name": "x"}]}})
    assert result.is_error and "no notes" in data
    data, result = await call_tool("midi_visualize", {"source": str(tmp_path / "none.mid")})
    assert result.is_error and "midi_visualize" in data
    data, result = await call_tool("midi_visualize", {"source": src, "save": "yes"})
    assert result.is_error


def test_bar_lines_follow_the_time_signatures() -> None:
    score = Score(
        time_signatures=[
            TimeSignature(start_beat=0, numerator=3, denominator=4),
            TimeSignature(start_beat=6, numerator=4, denominator=4),
        ]
    )
    assert perception.bar_lines(score, 14.5) == [0.0, 3.0, 6.0, 10.0, 14.0]
    eighths = Score(time_signatures=[TimeSignature(start_beat=0, numerator=6, denominator=8)])
    assert perception.bar_lines(eighths, 6.5) == [0.0, 3.0, 6.0]


# --- budget probes -----------------------------------------------------------------------


@pytest.mark.parametrize("index", [0, 1])
async def test_budget_probe_fits(index, fx, call_tool) -> None:
    tool = perception.tools()[index]
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if isinstance(b, types.TextContent))
    assert len(text) <= 20000
    _check_png(result)
