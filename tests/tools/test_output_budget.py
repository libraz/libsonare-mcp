"""Every buffer whose size the caller controls is checked against one output budget first.

The sweep enumerates the audio-writing tools from the registry, so a new one fails here until
its output reaches ``audio_io.check_output_size``. The growth steps (pad, a click's bars, a
render's length, ...) are each refused under their own name, before they allocate.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import audio_io, audio_write
from libsonare_mcp.server import build_server, collect_tools

pytestmark = pytest.mark.anyio

BUDGET_TEXT = "over the output budget of"

WRITERS = sorted(
    t.name
    for t in collect_tools()
    if issubclass(t.input_model, (audio_write.AudioWriteArgs, audio_write.MultiAudioWriteArgs))
)


@pytest.fixture(scope="module")
def server() -> Any:
    return build_server()


@pytest.fixture
def budget(monkeypatch: pytest.MonkeyPatch):
    def set_budget(samples: int) -> None:
        monkeypatch.setenv(audio_io.MAX_OUTPUT_SAMPLES_ENV, str(samples))

    return set_budget


def test_the_default_budget_is_an_hour_of_stereo_at_96_khz(monkeypatch) -> None:
    monkeypatch.delenv(audio_io.MAX_OUTPUT_SAMPLES_ENV, raising=False)
    assert audio_io.max_output_samples() == round(audio_io.max_seconds() * 96000 * 2)


def test_writers_are_enumerated() -> None:
    assert {"audio_edit", "audio_generate", "audio_device", "project_render"} <= set(WRITERS)


@pytest.mark.parametrize("tool", WRITERS)
async def test_every_writer_reaches_the_budget(call_tool, server, fx, budget, tool) -> None:
    probe = next(t for t in collect_tools() if t.name == tool).budget_probe(fx)
    budget(1)
    text, result = await call_tool(tool, probe, server=server)
    assert result.is_error, f"{tool} wrote past a one-sample budget: {text}"
    assert BUDGET_TEXT in text, text
    assert audio_io.MAX_OUTPUT_SAMPLES_ENV in text


def _one_second(tmp_path, channels: int = 1) -> str:
    path = tmp_path / f"one_{channels}.wav"
    sf.write(path, np.zeros((48000, channels), np.float32), 48000, subtype="FLOAT")
    return str(path)


EDIT_GROWTH = [
    ({"op": "pad", "after_sec": 1}, "pad would make 192,000 samples (96,000 frames x 2"),
    ({"op": "repeat", "play_count": 2}, "repeat x2 would make 192,000 samples"),
    ({"op": "resample", "sample_rate": 96000}, "resample to 96000 Hz would make 192,000"),
    ({"op": "timeStretch", "speed_ratio": 0.5}, "timeStretch would make 192,000 samples"),
    (
        {"op": "stretchRegion", "start_sec": 0, "end_sec": 1, "stretch_ratio": 2},
        "stretchRegion would make 192,000 samples",
    ),
]


@pytest.mark.parametrize(("op", "expected"), EDIT_GROWTH, ids=[o["op"] for o, _ in EDIT_GROWTH])
async def test_edit_growth_is_refused_by_name(call_tool, server, tmp_path, budget, op, expected):
    budget(100_000)
    path = _one_second(tmp_path, channels=2)
    text, result = await call_tool("audio_edit", {"path": path, "ops": [op]}, server=server)
    assert result.is_error and expected in text, text


async def test_mono_to_stereo_is_refused_by_name(call_tool, server, tmp_path, budget) -> None:
    budget(60_000)
    ops = [{"op": "channels", "to": "stereo"}]
    text, result = await call_tool(
        "audio_edit", {"path": _one_second(tmp_path), "ops": ops}, server=server
    )
    assert result.is_error and "channels to stereo would make 96,000 samples" in text, text


async def test_click_bars_are_refused_before_synthesis(call_tool, server, budget) -> None:
    budget(100_000)
    args = {"kind": "click", "tempo_bpm": 120, "bar_count": 2, "dry_run": True}
    text, result = await call_tool("audio_generate", args, server=server)
    assert result.is_error and "a click signal would make 192,000 samples" in text, text


async def test_render_length_is_refused_before_the_bounce(call_tool, server, fx, budget) -> None:
    budget(1000)
    args = {"source": str(fx.project_song), "dry_run": True}
    text, result = await call_tool("project_render", args, server=server)
    assert result.is_error and "the render would make" in text, text


async def test_a_record_is_sized_by_its_duration(call_tool, server, budget) -> None:
    budget(47_999)
    args = {"op": "record", "duration_sec": 1, "dry_run": True}
    text, result = await call_tool("audio_device", args, server=server)
    assert result.is_error and "48,000 samples (48,000 frames x 1 channels)" in text, text


SURROUND = {"config": {"target": {"kind": "speakers", "layout": "5.1"}}}


async def test_a_playback_render_is_sized_by_its_target(call_tool, server, tmp_path, budget):
    path = _one_second(tmp_path, channels=2)
    args = {"path": path, "playback_render": SURROUND, "dry_run": True}
    data, result = await call_tool("audio_process", args, server=server)
    assert data["output"]["channels"] == 6, data
    budget(200_000)
    text, result = await call_tool("audio_process", {**args, "dry_run": False}, server=server)
    assert result.is_error, text
    assert "the playback render would make 288,000 samples (48,000 frames x 6" in text, text


async def test_separated_parts_are_sized_before_the_split(call_tool, server, tmp_path, budget):
    budget(400_000)
    args = {"path": _one_second(tmp_path, channels=2), "method": "nmf", "n_components": 5}
    text, result = await call_tool("audio_separate", args, server=server)
    assert result.is_error, text
    assert "5 parts would make 480,000 samples (240,000 frames x 2 channels)" in text, text


async def test_stft_features_are_sized_by_their_own_fft(call_tool, server, tmp_path, budget):
    # 513 rows mean n_fft 1024 and a 256-sample hop: 100 frames are about 26,000 samples.
    path = tmp_path / "stft.npy"
    np.save(path, np.ones((513, 100), np.float32))
    budget(30_000)
    args = {"kind": "fromFeatures", "feature_kind": "stft", "features_path": str(path)}
    text, result = await call_tool("audio_generate", args, server=server)
    assert not result.is_error, text
