"""audio_visualize and midi_visualize."""

from __future__ import annotations

import base64
import io
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf
from mcp import types
from PIL import Image

from libsonare_mcp.tools import perception

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.perception",)

AUDIO_KINDS = (
    "waveform",
    "spectrogram",
    "mel",
    "cqt",
    "chroma",
    "pitch",
    "loudness",
    "tempogram",
    "selfSimilarity",
    "onsets",
    "reassigned",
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


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the perception tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _tracks() -> list[dict[str, Any]]:
    notes = [
        {"pitch": 60 + (i % 7), "start_ppq": i * 0.5, "length_ppq": 0.5, "velocity": 90}
        for i in range(16)
    ]
    bass = [
        {"pitch": 40, "start_ppq": b * 4.0, "length_ppq": 4.0, "velocity": 80} for b in range(2)
    ]
    return [{"name": "lead", "notes": notes}, {"name": "bass", "notes": bass}]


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
    assert view["pixel_width_sec"] > 0
    assert "audio_" in data["summary"] and "picture" in data["summary"]
    assert "warnings" not in data


MEL_PROBE_HZ = 3000.0


async def test_mel_rows_are_labelled_with_the_bands_the_spectrogram_used(
    tmp_path, call_tool, monkeypatch
) -> None:
    """A 3 kHz tone peaks in the row whose reported center frequency is 3 kHz.

    Any difference between the layout the spectrogram is computed with and the one its row
    frequencies come from (HTK flag, fmin, fmax, band count) moves the peak off that row.
    """
    sr = 48000
    tone = np.asarray(libsonare.tone(MEL_PROBE_HZ, sr, 2.0, 0.0, 0.5), dtype=np.float32)
    path = tmp_path / "tone_3k.wav"
    sf.write(path, tone, sr)
    drawn: dict[str, Any] = {}
    heatmap = perception.render.heatmap

    def spy(matrix, **kwargs):
        drawn["matrix"], drawn["axis"] = np.asarray(matrix), kwargs["y_axis"]
        return heatmap(matrix, **kwargs)

    monkeypatch.setattr(perception.render, "heatmap", spy)
    data, result = await call_tool(
        "audio_visualize", {"path": str(path), "kind": "mel", "detail": "full"}
    )
    assert not result.is_error, data
    centers = drawn["axis"].rows_hz
    assert len(centers) == drawn["matrix"].shape[0]
    assert data["view"]["analysis"]["band_centers_hz"] == [round(f, 1) for f in centers]
    row = int(np.argmax(drawn["matrix"].mean(axis=1)))
    spacing = centers[row + 1] - centers[row]
    assert abs(centers[row] - MEL_PROBE_HZ) <= spacing, (
        f"the tone peaks in row {row}, labelled {centers[row]:.0f} Hz"
    )


async def test_pcen_replaces_the_db_scale_of_the_mel_view(fx, call_tool) -> None:
    args = {"path": str(fx.progression_c), "kind": "mel", "detail": "full"}
    plain, plain_result = await call_tool("audio_visualize", args)
    pcen, pcen_result = await call_tool("audio_visualize", {**args, "pcen": True})
    assert not pcen_result.is_error, pcen
    assert plain["view"]["value_label"] == "dB"
    assert pcen["view"]["value_label"] == "PCEN" and pcen["view"]["value_range"][0] == 0.0
    assert pcen["view"]["analysis"]["pcen"] is True
    assert _image(pcen_result) != _image(plain_result)


async def test_gamma_draws_a_variable_q_transform(fx, call_tool) -> None:
    args = {"path": str(fx.progression_c), "kind": "cqt", "detail": "full"}
    plain, plain_result = await call_tool("audio_visualize", args)
    vqt, vqt_result = await call_tool("audio_visualize", {**args, "gamma": 30.0})
    assert not vqt_result.is_error, vqt
    assert plain["view"]["analysis"]["gamma_hz"] is None
    assert vqt["view"]["analysis"]["gamma_hz"] == 30.0
    assert _image(vqt_result) != _image(plain_result)


@pytest.mark.parametrize(("option", "kind"), [("pcen", "spectrogram"), ("gamma", "mel")])
async def test_pcen_and_gamma_name_the_kind_they_belong_to(option, kind, fx, call_tool) -> None:
    value = True if option == "pcen" else 10.0
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.sine_440), "kind": kind, option: value}
    )
    assert result.is_error and option in data and "kind" in data


async def test_vectorscope_draws_the_mid_side_plane(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.progression_c), "kind": "vectorscope", "detail": "full"}
    )
    assert not result.is_error, data
    _check_png(result)
    x_lo, x_hi = data["view"]["x_range"]
    assert x_lo == -x_hi and x_hi >= 0.1
    assert data["view"]["value_label"] == "density (dB)"


async def test_phase_scope_reports_the_stereo_correlation(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.progression_c), "kind": "phaseScope", "detail": "full"}
    )
    assert not result.is_error, data
    audio, sr = sf.read(fx.progression_c, dtype="float32")
    expected = libsonare.metering_stereo_correlation(
        np.ascontiguousarray(audio[:, 0]), np.ascontiguousarray(audio[:, 1]), sr
    )
    assert data["view"]["analysis"]["stereo_correlation"] == pytest.approx(expected, abs=0.01)
    assert "density" in data["summary"]


async def test_phase_scope_omits_unmeasured_values_for_silence(tmp_path, call_tool) -> None:
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros((48000, 2), dtype=np.float32), 48000)
    data, result = await call_tool(
        "audio_visualize", {"path": str(path), "kind": "phaseScope", "detail": "full"}
    )
    assert not result.is_error, data
    assert "stereo_correlation" not in data["view"]["analysis"]
    assert "average_abs_angle_rad" not in data["view"]["analysis"]
    assert "correlation not measured, mean absolute angle not measured" in data["summary"]


@pytest.mark.parametrize("kind", ["vectorscope", "phaseScope"])
async def test_scopes_refuse_a_mono_file(kind, fx, call_tool) -> None:
    data, result = await call_tool("audio_visualize", {"path": str(fx.sine_440), "kind": kind})
    assert result.is_error
    assert data.startswith("audio_visualize:") and "stereo" in data


async def test_reassigned_concentrates_a_tone_on_its_frequency(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.sine_440), "kind": "reassigned", "detail": "full"}
    )
    assert not result.is_error, data
    assert data["view"]["y_axis"]["kind"] == "hz_log"
    assert data["view"]["analysis"]["rows"] == "log-spaced frequency cells"


async def test_spectrogram_meta_axes_and_db_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.sine_440), "kind": "spectrogram", "detail": "full"}
    )
    assert not result.is_error, data
    view = data["view"]
    assert view["y_axis"] == {"kind": "hz_log", "range": [30.0, 24000.0]}
    lo, hi = view["value_range"]
    assert hi - lo == pytest.approx(80.0, abs=0.01)
    assert view["value_label"] == "dB"
    plot_w = view["plot_px"][0]
    assert view["pixel_width_sec"] == pytest.approx(3.0 / plot_w, rel=1e-3)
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
            "range": {"start_sec": 2, "end_sec": 6},
            "detail": "full",
        },
    )
    assert not result.is_error, data
    assert data["view"]["x_range"] == [2.0, 6.0]
    assert data["window"] == {"start_sec": 2.0, "end_sec": 6.0}
    assert data["view"]["n_channels"] == 2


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
        "audio_visualize", {"path": str(fx.song_3min), "kind": "selfSimilarity", "detail": "full"}
    )
    assert not result.is_error, data
    _check_png(result)
    assert data["view"]["analysis"]["n_frames"] <= perception.SIMILARITY_FRAMES + 1
    assert any("analyzed" in w for w in data["warnings"])


async def test_onsets_marks_the_detected_clicks(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.clicks_120), "kind": "onsets", "detail": "full"}
    )
    assert not result.is_error, data
    assert data["view"]["n_markers_drawn"] == data["view"]["analysis"]["n_onsets"]
    assert 28 <= data["view"]["n_markers_drawn"] <= 33


async def test_tempogram_axis_is_bpm(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.clicks_120), "kind": "tempogram"}
    )
    assert not result.is_error, data
    assert data["view"]["y_axis"] == {"kind": "linear", "range": [30.0, 300.0]}
    assert data["view"]["value_range"] == [0.0, 1.0]


async def test_pitch_curve_of_a_sine(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize", {"path": str(fx.sine_440), "kind": "pitch", "detail": "full"}
    )
    assert not result.is_error, data
    assert data["view"]["analysis"]["voiced_ratio"] > 0.8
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
        "audio_visualize", {"path": sine, "kind": "mel", "range": {"start_sec": 99, "end_sec": 100}}
    )
    assert result.is_error and "not inside the audio" in data
    data, result = await call_tool(
        "audio_visualize", {"path": sine, "kind": "mel", "range": {"start_sec": 2, "end_sec": 1}}
    )
    assert result.is_error
    # too short for a spectral view, fine as a waveform
    short = {"start_sec": 0, "end_sec": 0.05}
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


@pytest.mark.parametrize("kind", ["pitch", "cqt", "selfSimilarity"])
async def test_heavy_kinds_respect_the_heavy_limit(kind, fx, call_tool, monkeypatch) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "5")
    data, result = await call_tool("audio_visualize", {"path": str(fx.progression_c), "kind": kind})
    assert result.is_error and "at most 5 s" in data and "range" in data
    data, result = await call_tool(
        "audio_visualize",
        {"path": str(fx.progression_c), "kind": kind, "range": {"start_sec": 0, "end_sec": 4}},
    )
    assert not result.is_error, data


async def test_pitch_without_voiced_frames_is_explained(call_tool, tmp_path: Path) -> None:
    noise = tmp_path / "noise.wav"
    rng = np.random.default_rng(0)
    sf.write(noise, (rng.standard_normal(48000) * 0.3).astype(np.float32), 48000)
    data, result = await call_tool(
        "audio_visualize", {"path": str(noise), "kind": "pitch", "detail": "full"}
    )
    if result.is_error:
        assert "no pitched" in data and "chroma" in data
    else:
        assert data["view"]["analysis"]["voiced_ratio"] < 0.5


async def test_concise_view_leaves_out_the_analysis_parameters(fx, call_tool) -> None:
    args = {"path": str(fx.sine_440), "kind": "mel"}
    concise, _ = await call_tool("audio_visualize", args)
    full, _ = await call_tool("audio_visualize", {**args, "detail": "full"})
    assert "analysis" not in concise["view"] and "plot_px" not in concise["view"]
    assert full["view"]["analysis"]["n_mels"] == perception.MEL_BINS
    assert concise["view"]["x_range"] == full["view"]["x_range"]


async def test_window_past_the_end_is_clipped_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_visualize",
        {
            "path": str(fx.sine_440),
            "kind": "waveform",
            "range": {"start_sec": 1, "end_sec": 99},
        },
    )
    assert not result.is_error, data
    assert data["window"] == {"start_sec": 1.0, "end_sec": 3.0}
    assert any("clipped" in w for w in data["warnings"])


# --- midi_visualize ----------------------------------------------------------------------


async def test_inline_tracks_return_png_and_meta(call_tool) -> None:
    data, result = await call_tool("midi_visualize", {"source": _tracks(), "detail": "full"})
    assert not result.is_error, data
    _check_png(result)
    view = data["view"]
    assert view["n_notes_drawn"] == 18
    assert view["tracks"] == [1, 2]
    assert view["range_ppq"] == [0.0, 8.0]
    assert view["pitch_range"][0] <= 39 and view["pitch_range"][1] >= 67
    assert view["pixel_width_ppq"] > 0
    assert [(t["id"], t["name"]) for t in data["tracks"]] == [(1, "lead"), (2, "bass")]
    assert "midi_read" in data["summary"] and "picture" in data["summary"]


async def test_range_and_track_selection(call_tool) -> None:
    data, result = await call_tool(
        "midi_visualize",
        {
            "source": _tracks(),
            "range": {"start_ppq": 4, "end_ppq": 16},
            "track": "bass",
        },
    )
    assert not result.is_error, data
    assert data["view"]["range_ppq"] == [4.0, 16.0]
    assert data["view"]["tracks"] == [2]
    assert data["view"]["n_notes_drawn"] == 1
    data, _ = await call_tool("midi_visualize", {"source": _tracks(), "track": 1})
    assert [t["name"] for t in data["tracks"]] == ["lead"]


async def test_seconds_follow_the_tempo_map(call_tool) -> None:
    data, _ = await call_tool(
        "midi_visualize", {"source": _tracks(), "range": {"start_ppq": 2, "end_ppq": 6}}
    )
    assert data["range_sec"] == [1.0, 3.0]


async def test_chord_strip_is_read_from_the_notes(call_tool) -> None:
    data, result = await call_tool("midi_visualize", {"source": _tracks()})
    assert not result.is_error, data
    assert data["view"]["chords_source"] == "detected" and data["view"]["n_chords_drawn"] >= 1
    data, _ = await call_tool("midi_visualize", {"source": _tracks(), "show_chords": False})
    assert data["view"]["chords_source"] is None and data["view"]["n_chords_drawn"] == 0
    assert "no chords" in data["summary"]


async def test_inline_tracks_and_save(call_tool, output_dir: Path) -> None:
    notes = [
        {"pitch": 60 + i, "start_ppq": float(i), "length_ppq": 1, "velocity": 100} for i in range(8)
    ]
    data, result = await call_tool("midi_visualize", {"source": [{"notes": notes}], "save": True})
    assert not result.is_error, data
    (entry,) = data["files"]
    saved = Path(entry["path"])
    assert saved.parent == output_dir and saved.suffix == ".png"
    assert saved.read_bytes() == _image(result)
    assert data["view"]["n_notes_drawn"] == 8


async def test_midi_size_arguments(call_tool) -> None:
    data, result = await call_tool(
        "midi_visualize", {"source": _tracks(), "width": 800, "height": 400}
    )
    assert not result.is_error, data
    assert _check_png(result).size == (800, 400)
    data, result = await call_tool("midi_visualize", {"source": _tracks(), "width": 100})
    assert result.is_error and "midi_visualize" in data


async def test_midi_rejections(fx, call_tool, tmp_path: Path) -> None:
    source = _tracks()
    data, result = await call_tool("midi_visualize", {"source": source, "track": "bas"})
    assert result.is_error and "bass" in data
    data, result = await call_tool("midi_visualize", {"source": source, "track": 9})
    assert result.is_error and "no track with id 9" in data
    data, result = await call_tool(
        "midi_visualize",
        {"source": source, "range": {"start_ppq": 500, "end_ppq": 600}},
    )
    assert result.is_error and "no notes" in data
    data, result = await call_tool(
        "midi_visualize", {"source": source, "range": {"start_ppq": 5, "end_ppq": 5}}
    )
    assert result.is_error
    data, result = await call_tool("midi_visualize", {"source": [{"name": "x", "notes": []}]})
    assert result.is_error and "no notes" in data
    data, result = await call_tool("midi_visualize", {"source": []})
    assert result.is_error
    data, result = await call_tool("midi_visualize", {"source": str(tmp_path / "none.mid")})
    assert result.is_error and "midi_visualize" in data
    data, result = await call_tool("midi_visualize", {"source": str(fx.sine_440)})
    assert result.is_error and "audio_visualize" in data
    data, result = await call_tool("midi_visualize", {"source": source, "save": "yes"})
    assert result.is_error
    data, result = await call_tool("midi_visualize", {"source": source, "tracks": ["lead"]})
    assert result.is_error


async def test_midi_file_returns_png_and_meta(fx, call_tool) -> None:
    data, result = await call_tool("midi_visualize", {"source": str(fx.smf_two_tracks)})
    assert not result.is_error, data
    _check_png(result)
    view = data["view"]
    assert view["n_notes_drawn"] == 17
    assert view["range_ppq"][0] == 0.0 and view["range_ppq"][1] == pytest.approx(9.25)
    assert [t["name"] for t in data["tracks"]] == ["bass", "drums"]


async def test_project_track_is_drawn(fx, call_tool) -> None:
    data, result = await call_tool(
        "midi_visualize", {"source": str(fx.project_song), "track": "bass"}
    )
    assert not result.is_error, data
    assert data["view"]["n_notes_drawn"] == 64


def test_bar_lines_follow_the_time_signatures() -> None:
    meter = [
        {"start_ppq": 0.0, "numerator": 3, "denominator": 4},
        {"start_ppq": 6.0, "numerator": 4, "denominator": 4},
    ]
    assert perception.bar_lines(meter, 14.5) == [0.0, 3.0, 6.0, 10.0, 14.0]
    eighths = [{"start_ppq": 0.0, "numerator": 6, "denominator": 8}]
    assert perception.bar_lines(eighths, 6.5) == [0.0, 3.0, 6.0]
    pickup = [{"start_ppq": 0.5, "numerator": 4, "denominator": 4}]
    assert perception.bar_lines(pickup, 9.0) == [0.0, 0.5, 4.5, 8.5]
    late = [{"start_ppq": 20.0, "numerator": 3, "denominator": 4}]
    assert perception.bar_lines(late, 20.0) == [0.0, 2.0, 5.0, 8.0, 11.0, 14.0, 17.0, 20.0]


# --- budget probes -----------------------------------------------------------------------


@pytest.mark.parametrize("index", [0, 1])
async def test_budget_probe_fits(index, fx, call_tool) -> None:
    tool = perception.tools()[index]
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if isinstance(b, types.TextContent))
    assert len(text) <= 20000
    _check_png(result)


def test_a_bare_project_file_name_takes_the_project_stem(fx, tmp_path, monkeypatch) -> None:
    target = tmp_path / ".sonare.json"
    target.write_bytes(fx.project_song.read_bytes())
    monkeypatch.setattr(perception, "notes", lambda tool, project, track_id: [])
    assert perception._read_score(str(target)).stem == "project"
