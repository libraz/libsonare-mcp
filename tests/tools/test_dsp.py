"""audio_process, audio_master and audio_repair over an in-memory MCP client."""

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

MODULES = ("libsonare_mcp.tools.dsp",)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the dsp tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def read(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def loudness(path: str) -> tuple[float, float]:
    """Integrated LUFS (BS.1770 channel sum) and true peak (max over channels) of a file."""
    data, sr = read(path)
    interleaved = np.ascontiguousarray(data.T).reshape(-1)
    lufs = libsonare.lufs_interleaved(interleaved, data.shape[0], sr).integrated_lufs
    peak = max(libsonare.metering_true_peak_dbtp(np.array(row), sr) for row in data)
    return lufs, peak


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


# --- audio_master ---------------------------------------------------------------------------


async def test_master_reaches_target_and_ceiling(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master", {"path": str(fx.song_3min), "target_lufs": -14, "ceiling_dbtp": -1}
    )
    ok(result)
    lufs, peak = loudness(data["files"][0]["path"])
    assert -14.5 <= lufs <= -13.5
    assert peak <= -1.0
    assert data["target_lufs"] == -14 and data["ceiling_dbtp"] == -1
    assert data["before"]["integrated_lufs"] < data["after"]["integrated_lufs"]
    assert set(data["change"]["band_balance"]) == {"low_db", "mid_db", "high_db"}


async def test_master_preset_on_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "preset": "pop",
            "target_lufs": -16,
            "range": {"start_sec": 2, "end_sec": 10},
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape[1] == pytest.approx(8 * sr, abs=1)
    assert data["base_preset"] == "pop"
    assert data["window"] == {"start_sec": 2.0, "end_sec": 10.0}
    assert "loudness.optimize" in data["stages_run"]


async def test_master_dry_run_suggests_and_writes_nothing(fx, call_tool, output_dir) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "platform": "youtube",
            "reference": str(fx.clicks_120),
            "dry_run": True,
            "detail": "full",
        },
    )
    ok(result)
    assert data["reasons"] and data["chain"]
    assert {p["platform"] for p in data["streaming_preview"]} >= {"Spotify"}
    assert data["reference"]["match_eq_curve"]
    assert data["profile"]["tempo_bpm"] > 0
    assert data["target_lufs"] == data["reference"]["integrated_lufs"]
    assert not Path(data["output"]["path"]).exists()
    assert not output_dir.exists() or not any(output_dir.iterdir())


async def test_master_rejects_unknown_preset_with_suggestion(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "preset": "popp"})
    assert "'pop'" in error_text(result)


async def test_master_rejects_ceiling_above_zero(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "ceiling_dbtp": 0.5})
    assert "ceiling_dbtp" in error_text(result)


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
        {"path": str(fx.sine_440), "chain": [], "range": {"start_sec": 1, "end_sec": 2.5}},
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
        "audio_repair",
        {"path": str(fx.damaged), "stages": [{"stage": "declick"}], "detail": "full"},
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
        {"path": str(fx.progression_c), "preset": "vinyl", "range": {"start_sec": 0, "end_sec": 4}},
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


# --- detail levels, ranges and tool set -----------------------------------------------------


async def test_process_lists_parameters_as_name_value_pairs_only_in_full(fx, call_tool) -> None:
    args = {
        "path": str(fx.progression_c),
        "chain": [{"processor": "utility.gain", "params": {"levelDb": -3}}],
    }
    concise, result = await call_tool("audio_process", args)
    ok(result)
    assert "params" not in concise["chain"][0]
    full, result = await call_tool("audio_process", {**args, "detail": "full"})
    ok(result)
    assert full["chain"][0]["params"] == [{"name": "levelDb", "value": -3}]


async def test_range_end_past_the_file_is_clipped_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "range": {"start_sec": 1, "end_sec": 99}},
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape[1] == pytest.approx(2 * sr, abs=1)
    assert any("clipped" in w for w in data["warnings"])
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "range": {"start_sec": 99, "end_sec": 100}}
    )
    assert "start_sec" in error_text(result)


async def test_repair_enum_parameters_take_their_choice_names(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair",
        {
            "path": str(fx.damaged),
            "stages": [{"stage": "denoise", "params": {"mode": "mmseStsa", "reductionDb": 6}}],
            "detail": "full",
        },
    )
    ok(result)
    assert {"name": "mode", "value": "mmseStsa"} in data["stages"][0]["params"]
    assert data["stage_reports"][0]["stage"] == "denoise"


async def test_module_defines_no_mixing_tool() -> None:
    assert [t.name for t in dsp.tools()] == ["audio_process", "audio_master", "audio_repair"]


# --- response budget ------------------------------------------------------------------------


@pytest.mark.parametrize("tool", dsp.tools(), ids=lambda t: t.name)
async def test_budget_probe(tool, fx, call_tool) -> None:
    _, result = await call_tool(tool.name, tool.budget_probe(fx))
    ok(result)
    assert len(result.content[0].text) <= response.DEFAULT_MAX_CHARS
