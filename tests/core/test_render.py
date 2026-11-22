from __future__ import annotations

import io
import json
import time
from typing import Any

import numpy as np
import pytest
from PIL import Image

import naming
from libsonare_mcp.core import render
from libsonare_mcp.core.errors import ToolError

RNG = np.random.default_rng(7)
MAX_PX = 1400
MAX_BYTES = 400 * 1024
YA = render.YAxis


def _mel_axis(rows: int) -> render.YAxis:
    """A mel axis whose rows sit at rising center frequencies between 30 Hz and 8 kHz."""
    return YA("mel", 30, 8000, "Hz", tuple(float(f) for f in np.geomspace(35, 7800, rows)))


def _noisy(rows: int, cols: int) -> np.ndarray:
    return RNG.normal(-40.0, 25.0, (rows, cols))


def _notes(count: int) -> list[render.Note]:
    return [
        (float(36 + int(RNG.integers(0, 60))), i * 0.25, 0.25, float(RNG.integers(1, 128)), i % 10)
        for i in range(count)
    ]


def _cases(width: int, height: int) -> dict[str, tuple[bytes, dict]]:
    """One worst-case image per kind: noisy full-resolution inputs."""
    size: Any = {"width": width, "height": height}
    t = np.linspace(0.0, 30.0, 3000)
    hz = YA("hz", 0, 11025, "Hz")
    return {
        "waveform": render.waveform(
            RNG.uniform(-1, 1, (2, 400_000)), 22050, 0.0, title="w", **size
        ),
        "spectrogram": render.heatmap(
            _noisy(1025, 3000), x_range=(0, 30), y_axis=hz, title="s", **size
        ),
        "mel": render.heatmap(
            _noisy(128, 1800), x_range=(0, 30), y_axis=_mel_axis(128), title="m", **size
        ),
        "cqt": render.heatmap(
            _noisy(84, 1800),
            x_range=(0, 30),
            y_axis=YA("notes", 32.7, 4186, "note"),
            title="c",
            **size,
        ),
        "chroma": render.heatmap(
            RNG.random((12, 1800)),
            x_range=(0, 30),
            y_axis=YA("pitch_class"),
            value_range=(0, 1),
            value_label="energy",
            title="h",
            **size,
        ),
        "tempogram": render.heatmap(
            RNG.random((384, 1800)),
            x_range=(0, 30),
            y_axis=YA("linear", 30, 300, "BPM"),
            value_range=(0, 1),
            value_label="strength",
            title="t",
            **size,
        ),
        "self_similarity": render.square_matrix(
            RNG.random((1500, 1500)), x_range=(0, 30), title="q", **size
        ),
        "pitch": render.curves(
            t,
            {"f0": RNG.uniform(80, 900, t.size)},
            y_label="Hz",
            title="p",
            y_scale="notes",
            **size,
        ),
        "loudness": render.curves(
            t, {"momentary": RNG.uniform(-60, 0, t.size)}, y_label="LUFS", title="l", **size
        ),
        "onsets": render.curves(
            t,
            {"strength": RNG.random(t.size)},
            y_label="strength",
            title="o",
            markers=list(np.linspace(0, 30, 900)),
            **size,
        ),
        "piano_roll": render.piano_roll(
            _notes(4000),
            title="r",
            chords=[("C" * 8, float(i), float(i + 1)) for i in range(0, 900, 2)],
            bar_lines=list(range(0, 1000, 4)),
            **size,
        ),
    }


@pytest.mark.parametrize(("width", "height"), [(1200, 480), (1400, 1400), (5000, 9000)])
def test_every_kind_fits_the_image_budget(width: int, height: int) -> None:
    for kind, (png, meta) in _cases(width, height).items():
        img = Image.open(io.BytesIO(png))
        assert img.format == "PNG", kind
        assert max(img.size) <= MAX_PX, kind
        assert len(png) <= MAX_BYTES, kind
        assert meta["image"]["bytes"] == len(png), kind
        assert meta["image"]["width"] == img.width, kind
        json.dumps(meta)


def test_default_size_is_1200_by_480() -> None:
    png, meta = render.heatmap(
        np.linspace(-80, 0, 64 * 64).reshape(64, 64),
        x_range=(0, 5),
        y_axis=YA("hz", 0, 8000),
        title="t",
    )
    assert Image.open(io.BytesIO(png)).size == (1200, 480)
    assert meta["image"]["clamped_to_max_side"] is False


def test_oversize_request_is_clamped_and_reported() -> None:
    _, meta = render.waveform(np.zeros(4000), 8000, 0.0, title="w", width=2000, height=1400)
    assert meta["image"]["width"] == MAX_PX
    assert meta["image"]["clamped_to_max_side"] is True


def test_heatmap_meta_reports_ranges() -> None:
    m = np.full((10, 100), -20.0)
    m[0, 0] = 0.0
    _, meta = render.heatmap(m, x_range=(10.0, 20.0), y_axis=YA("hz", 0, 5000), title="t")
    assert meta["x_range"] == [10.0, 20.0]
    assert meta["value_range"] == [-20.0, 0.0]
    assert meta["matrix_shape"] == [10, 100]
    assert meta["pixel_width_sec"] == pytest.approx(10.0 / meta["plot_px"][0], rel=1e-3)


def test_meta_keys_follow_the_naming_rules() -> None:
    allow = {"width": "pixels", "height": "pixels", "bytes": "file size", "peak": "linear"}
    problems: list[str] = []
    for kind, (_, meta) in _cases(1200, 480).items():
        problems += naming.check_response(kind, meta, allow)
    assert not problems, "\n".join(dict.fromkeys(problems))


def test_heatmap_uses_viridis_ends() -> None:
    m = np.tile(np.linspace(0, 1, 200), (50, 1))
    png, _ = render.heatmap(
        m, x_range=(0, 1), y_axis=YA("linear", 0, 1), title="t", value_range=(0, 1)
    )
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB"))
    cells = {tuple(p) for p in rgb.reshape(-1, 3)}
    assert tuple(render.VIRIDIS[0]) in cells
    assert render.VIRIDIS.shape == (256, 3)


def test_three_minute_spectrogram_is_fast() -> None:
    m = _noisy(1025, 180 * 43)
    start = time.perf_counter()
    render.heatmap(m, x_range=(0, 180), y_axis=YA("hz", 0, 22050), title="t")
    assert time.perf_counter() - start < 1.0


def test_non_finite_values_do_not_break_drawing() -> None:
    m = _noisy(20, 50)
    m[3, 4] = np.nan
    m[5, 6] = np.inf
    render.heatmap(m, x_range=(0, 5), y_axis=YA("hz", 0, 1000), title="t")
    with pytest.raises(ToolError, match=r"no finite values\. "):
        render.heatmap(np.full((4, 4), np.nan), x_range=(0, 1), y_axis=YA("hz", 0, 1), title="t")


def test_waveform_meta_and_mono_input() -> None:
    x = 0.5 * np.sin(np.linspace(0, 200, 44100))
    _, meta = render.waveform(x, 44100, 2.0, title="w")
    assert meta["x_range"] == [2.0, 3.0]
    assert meta["n_channels"] == 1
    assert meta["peak"] == pytest.approx(0.5, abs=1e-3)
    assert meta["amplitude_range"] == [-1.0, 1.0]


def test_waveform_short_input_and_many_channels() -> None:
    render.waveform(np.array([0.0, 0.5, -0.5]), 3, 0.0, title="w")
    with pytest.raises(ToolError, match=r"do not fit in height 200\. "):
        render.waveform(np.zeros((8, 100)), 100, 0.0, title="w", height=200)


def test_curves_handles_nan_gaps_and_markers() -> None:
    t = np.linspace(0, 10, 500)
    f0 = np.full(500, 220.0)
    f0[100:200] = np.nan
    _, meta = render.curves(
        t, {"f0": f0}, y_label="Hz", title="p", y_scale="notes", markers=[1.0, 2.0, 99.0]
    )
    assert meta["n_markers_drawn"] == 2
    assert meta["series"] == ["f0"]
    assert meta["y_range"][0] > 0


def test_curves_rejects_bad_input() -> None:
    t = np.arange(5.0)
    with pytest.raises(ToolError, match=r"has 3 points but t has 5\. "):
        render.curves(t, {"a": [1, 2, 3]}, y_label="y", title="t")
    with pytest.raises(ToolError, match=r"no finite values\. "):
        render.curves(t, {"a": [np.nan] * 5}, y_label="y", title="t")
    with pytest.raises(ToolError, match=r"no series given\. "):
        render.curves(t, {}, y_label="y", title="t")


def test_piano_roll_meta_tracks_and_range() -> None:
    notes: list[render.Note] = [(60, 0, 1, 100, 0), (67, 1, 1, 30, 2), (72, 100, 1, 90, 1)]
    _, meta = render.piano_roll(
        notes, title="r", range_ppq=(0, 4), chords=[("C", 0, 2), ("G", 2, 9)]
    )
    assert meta["n_notes_drawn"] == 2
    assert meta["tracks"] == [0, 2]
    assert meta["n_chords_drawn"] == 2
    assert meta["pitch_range"][0] <= 59 and meta["pitch_range"][1] >= 68
    assert meta["pixel_width_ppq"] == pytest.approx(4 / meta["plot_px"][0], rel=1e-3)


def test_piano_roll_names_tracks_by_id() -> None:
    notes: list[render.Note] = [(60, 0, 1, 100, 7), (67, 1, 1, 90, 9)]
    _, meta = render.piano_roll(notes, title="r", track_names={7: "lead"})
    assert meta["tracks"] == [7, 9]


def test_piano_roll_rejects_empty() -> None:
    with pytest.raises(ToolError, match=r"no notes to draw\. "):
        render.piano_roll([], title="r")
    with pytest.raises(ToolError, match=r"no notes fall in PPQ 10-20\. "):
        render.piano_roll([(60, 0, 1, 90, 0)], title="r", range_ppq=(10, 20))


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"width": 100}, r"width 100 is too small\. "),
        ({"height": 50}, r"height 50 is too small\. "),
        ({"width": 1200.5}, r"is too small\. "),
    ],
)
def test_impossible_sizes_are_rejected(kwargs: dict, message: str) -> None:
    with pytest.raises(ToolError, match=message):
        render.waveform(np.zeros(100), 100, 0.0, title="w", **kwargs)


def test_empty_and_bad_inputs_are_rejected() -> None:
    axis = YA("hz", 0, 1)
    with pytest.raises(ToolError, match=r"expected 2 non-empty dimensions\. "):
        render.heatmap(np.zeros((0, 5)), x_range=(0, 1), y_axis=axis, title="t")
    with pytest.raises(ToolError, match=r"expected 2 non-empty dimensions\. "):
        render.waveform(np.zeros(0), 100, 0.0, title="w")
    with pytest.raises(ToolError, match=r"is empty\. "):
        render.heatmap(np.zeros((2, 2)), x_range=(1, 1), y_axis=axis, title="t")
    with pytest.raises(ToolError, match=r"must be positive for kind 'mel'\. "):
        render.heatmap(np.zeros((2, 2)), x_range=(0, 1), y_axis=YA("mel", 0, 8000), title="t")
    with pytest.raises(ToolError, match=r"needs rows_hz rising and finite\. "):
        render.heatmap(np.zeros((2, 2)), x_range=(0, 1), y_axis=YA("mel", 30, 8000), title="t")
    with pytest.raises(ToolError, match=r"has 3 rows_hz for a matrix of 2 rows\. "):
        render.heatmap(np.zeros((2, 2)), x_range=(0, 1), y_axis=_mel_axis(3), title="t")
    with pytest.raises(ToolError, match=r"sample_rate 0 is invalid\. "):
        render.waveform(np.zeros(10), 0, 0.0, title="w")
