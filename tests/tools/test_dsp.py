"""audio_process, audio_master, audio_repair and audio_mix over an in-memory MCP client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import response
from libsonare_mcp.tools import dsp

pytestmark = pytest.mark.anyio


def read(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def loudness(path: str) -> tuple[float, float]:
    """Integrated LUFS (BS.1770 channel sum) and true peak (max over channels) of a file."""
    data, sr = read(path)
    interleaved = np.ascontiguousarray(data.T).reshape(-1)
    lufs = libsonare.lufs_interleaved(interleaved, data.shape[0], sr).integrated_lufs
    peak = max(libsonare.metering_true_peak_db(np.array(row), sr) for row in data)
    return lufs, peak


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


# --- audio_master ---------------------------------------------------------------------------


async def test_master_reaches_target_and_ceiling(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master", {"path": str(fx.song_3min), "target_lufs": -14, "ceiling_db": -1}
    )
    ok(result)
    lufs, peak = loudness(data["files"][0]["path"])
    assert -14.5 <= lufs <= -13.5
    assert peak <= -1.0
    assert data["target_lufs"] == -14 and data["ceiling_db"] == -1
    assert data["before"]["integrated_lufs"] < data["after"]["integrated_lufs"]
    assert set(data["change"]["band_balance_db"]) == {"low", "mid", "high"}


async def test_master_preset_on_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "preset": "pop",
            "target_lufs": -16,
            "range": {"start": 2, "end": "0:10"},
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape[1] == pytest.approx(8 * sr, abs=1)
    assert data["base_preset"] == "pop"
    assert data["window"] == {"start": "0:02.000", "end": "0:10.000"}
    assert "loudness.optimize" in data["stages_run"]


async def test_master_dry_run_suggests_and_writes_nothing(fx, call_tool, output_dir) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "platform": "youtube",
            "reference": str(fx.clicks_120),
            "dry_run": True,
        },
    )
    ok(result)
    assert data["reasons"] and data["chain"]
    assert {p["platform"] for p in data["streaming_preview"]} >= {"Spotify"}
    assert data["reference"]["match_eq_curve"]
    assert data["target_lufs"] == data["reference"]["integrated_lufs"]
    assert not Path(data["output"]["path"]).exists()
    assert not output_dir.exists() or not any(output_dir.iterdir())


async def test_master_rejects_unknown_preset_with_suggestion(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "preset": "popp"})
    assert "'pop'" in error_text(result)


async def test_master_rejects_ceiling_above_zero(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "ceiling_db": 0.5})
    assert "ceiling_db" in error_text(result)


# --- audio_process --------------------------------------------------------------------------


async def test_process_gain_chain_changes_loudness(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {
            "path": str(fx.progression_c),
            "chain": [{"processor": "utility.gain", "params": {"levelDb": -6}}],
        },
    )
    ok(result)
    assert data["chain"][0]["processor"] == "utility.gain"
    assert data["change"]["integrated_lufs"] == pytest.approx(-6, abs=0.1)
    before, _ = loudness(str(fx.progression_c))
    after, _ = loudness(data["files"][0]["path"])
    assert after - before == pytest.approx(-6, abs=0.1)


async def test_process_mono_input_and_empty_chain_with_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [], "range": {"start": 1, "end": 2.5}},
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape == (1, round(1.5 * sr))


async def test_process_rejects_pair_processor(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process",
        {"path": str(fx.progression_c), "chain": [{"processor": "match.applyMatchEq"}]},
    )
    assert "audio_master" in error_text(result)


async def test_process_rejects_unknown_processor_and_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "chain": [{"processor": "eq.parametrc"}]}
    )
    assert "eq.parametric" in error_text(result)
    _, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [{"processor": "utility.gain", "params": {"lvl": 1}}]},
    )
    assert "levelDb" in error_text(result)


async def test_process_rejects_out_of_range_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process",
        {
            "path": str(fx.progression_c),
            "chain": [{"processor": "stereo.imager", "params": {"width": 2.5}}],
        },
    )
    assert "out of range" in error_text(result)


async def test_process_rejects_stereo_only_processor_on_mono(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "chain": [{"processor": "stereo.imager"}]}
    )
    assert "stereo" in error_text(result)


# --- audio_repair ---------------------------------------------------------------------------


async def test_repair_stages_report_repairs(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "stages": [{"stage": "declick"}]}
    )
    ok(result)
    report = data["stage_reports"][0]
    assert report["stage"] == "declick"
    assert report["reports"][0]["repaired_runs"] >= 1
    assert Path(data["files"][0]["path"]).exists()


async def test_repair_auto_applies_recommended_stages(fx, call_tool) -> None:
    data, result = await call_tool("audio_repair", {"path": str(fx.damaged), "auto": True})
    ok(result)
    assert "declick" in [s["stage"] for s in data["stages"]]
    assert data["analysis"]["reasons"]


async def test_repair_preset_on_stereo(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair",
        {"path": str(fx.progression_c), "preset": "vinyl", "range": {"start": 0, "end": 4}},
    )
    ok(result)
    assert data["stages_run"]


async def test_repair_accepts_more_than_two_channels(call_tool, tmp_path) -> None:
    rng = np.random.default_rng(1)
    noise = (rng.standard_normal((4, 48000)) * 0.05).astype(np.float32)
    noise[:, 1000] = 0.9
    path = tmp_path / "quad.wav"
    sf.write(path, noise.T, 48000, subtype="FLOAT")
    data, result = await call_tool(
        "audio_repair", {"path": str(path), "stages": [{"stage": "declick"}]}
    )
    ok(result)
    out, _ = read(data["files"][0]["path"])
    assert out.shape[0] == 4
    _, result = await call_tool("audio_process", {"path": str(path)})
    assert "4 channels" in error_text(result)


async def test_repair_requires_exactly_one_mode(fx, call_tool) -> None:
    _, result = await call_tool("audio_repair", {"path": str(fx.damaged)})
    assert "exactly one" in error_text(result)
    _, result = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "auto": True, "preset": "vinyl"}
    )
    assert "exactly one" in error_text(result)


async def test_repair_rejects_unknown_stage_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_repair",
        {"path": str(fx.damaged), "stages": [{"stage": "denoise", "params": {"reduction": 6}}]},
    )
    text = error_text(result)
    assert "stages[0]" in text and "reductionDb" in text


# --- audio_mix ------------------------------------------------------------------------------


async def test_mix_overlay_with_offset(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_mix",
        {
            "tracks": [
                {"path": str(fx.sine_440), "offset": 14, "gain_db": -6, "pan": -0.5},
                {"path": str(fx.clicks_120)},
            ]
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    sine, _ = read(str(fx.sine_440))
    clicks, _ = read(str(fx.clicks_120))
    assert out.shape == (2, max(14 * sr + sine.shape[1], clicks.shape[1]))
    assert data["after"]["integrated_lufs"] is not None


async def test_mix_sequence_with_crossfade_and_resample(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_mix",
        {
            "tracks": [{"path": str(fx.sine_440)}, {"path": str(fx.lowpassed)}],
            "layout": "sequence",
            "crossfade": 0.5,
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    sine, _ = read(str(fx.sine_440))
    low, low_sr = read(str(fx.lowpassed))
    assert sr == 48000
    expected = sine.shape[1] + round(low.shape[1] * sr / low_sr) - round(0.5 * sr)
    assert out.shape[1] == pytest.approx(expected, abs=2)
    assert any("resampled" in w for w in data["warnings"])


async def test_mix_scene_preset_adds_reverb_tail(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_mix",
        {
            "tracks": [{"path": str(fx.sine_440)}, {"path": str(fx.clicks_120)}],
            "scene_preset": "vocalReverbSend",
        },
    )
    ok(result)
    out, _ = read(data["files"][0]["path"])
    clicks, _ = read(str(fx.clicks_120))
    assert out.shape[1] > clicks.shape[1]


async def test_mix_dry_run_returns_suggestion(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_mix",
        {
            "tracks": [{"path": str(fx.progression_c)}, {"path": str(fx.clicks_120)}],
            "dry_run": True,
        },
    )
    ok(result)
    assert data["suggestion"] and data["suggested_strips"]
    assert not Path(data["output"]["path"]).exists()


async def test_mix_rejections(fx, call_tool) -> None:
    _, result = await call_tool("audio_mix", {"tracks": [{"path": str(fx.sine_440)}]})
    assert "tracks" in error_text(result)
    two = [{"path": str(fx.sine_440)}, {"path": str(fx.sine_440)}]
    _, result = await call_tool("audio_mix", {"tracks": two, "crossfade": 1})
    assert "sequence" in error_text(result)
    _, result = await call_tool("audio_mix", {"tracks": two, "layout": "sequence", "crossfade": 5})
    assert "crossfade" in error_text(result)
    _, result = await call_tool("audio_mix", {"tracks": two, "scene_preset": "vocalReverb"})
    assert "vocalReverbSend" in error_text(result)


# --- response budget ------------------------------------------------------------------------


@pytest.mark.parametrize("tool", dsp.tools(), ids=lambda t: t.name)
async def test_budget_probe(tool, fx, call_tool) -> None:
    _, result = await call_tool(tool.name, tool.budget_probe(fx))
    ok(result)
    assert len(result.content[0].text) <= response.DEFAULT_MAX_CHARS
