"""audio_compare, audio_diagnose and audio_acoustics."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.tools import diagnostics

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.diagnostics",)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the diagnostics tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _issue(data: dict[str, Any], name: str) -> dict[str, Any]:
    return next(i for i in data["issues"] if i["issue"] == name)


def _write(path: Path, samples: np.ndarray, sr: int) -> Path:
    sf.write(path, np.asarray(samples, dtype=np.float32), sr, subtype="FLOAT")
    return path


def _room_ir(directory: Path, seconds: float = 1.0) -> Path:
    """A synthesized 6 x 5 x 3 m room impulse response (absorption 0.2, Eyring RT60 ~0.52 s)."""
    result = libsonare.synthesize_rir(6.0, 5.0, 3.0, sample_rate=48000, absorption=0.2, seed=1)
    ir = np.asarray(result.rir, dtype=np.float32)
    return _write(directory / "room_ir.wav", ir[: int(seconds * 48000) + 1], 48000)


def test_tool_names_and_flags() -> None:
    defs = diagnostics.tools()
    assert [t.name for t in defs] == ["audio_compare", "audio_diagnose", "audio_acoustics"]
    assert all(t.read_only for t in defs)


# --- audio_diagnose -----------------------------------------------------------------------


async def test_diagnose_damaged_finds_clipping_and_clicks(fx, call_tool) -> None:
    data, result = await call_tool("audio_diagnose", {"path": str(fx.damaged)})
    assert not result.is_error, data
    clipping = _issue(data, "clipping")
    # The file is clipped at +/-0.5, not full scale: only the flat-top measure sees it.
    assert clipping["flagged"] is True
    assert clipping["metrics"]["flat_level_ratio"] == pytest.approx(0.5, abs=0.01)
    assert clipping["metrics"]["clipped_samples"] == 0
    clicks = _issue(data, "clicks")
    assert clicks["flagged"] is True
    assert clicks["metrics"]["click_count"] == 5
    assert [s["stage"] for s in data["suggested_stages"]] == ["declick", "decrackle"]


async def test_diagnose_suggested_stages_are_valid_repair_stages(fx, call_tool) -> None:
    data, _ = await call_tool("audio_diagnose", {"path": str(fx.damaged)})
    records = {"declick": libsonare.DeclickStage, "decrackle": libsonare.DecrackleStage}
    stages = [records[s["stage"]](**s["params"]) for s in data["suggested_stages"]]
    assert [s.stage for s in stages] == ["declick", "decrackle"]
    x, sr = sf.read(fx.damaged, dtype="float32")
    repaired = libsonare.mastering_repair_apply([x], sr, stages=stages)
    assert [r.stage for r in repaired.reports] == ["declick", "decrackle"]


async def test_diagnose_lowpassed_reports_the_band_limit(fx, call_tool) -> None:
    data, result = await call_tool("audio_diagnose", {"path": str(fx.lowpassed)})
    assert not result.is_error, data
    # Measured on the file's own 44.1 kHz spectrum; the pink noise stops at 16 kHz.
    assert data["bandwidth"]["limit_hz"] == pytest.approx(16000, abs=500)
    assert data["bandwidth"]["limited"] is True
    assert data["bandwidth"]["nyquist_hz"] == 22050
    assert _issue(data, "bandwidth")["flagged"] is True


async def test_diagnose_clean_tone_is_not_flagged_for_damage(fx, call_tool) -> None:
    data, result = await call_tool("audio_diagnose", {"path": str(fx.sine_440)})
    assert not result.is_error, data
    for name in ("clipping", "clicks", "crackle", "dc_offset", "hum"):
        assert _issue(data, name)["flagged"] is False, name
    assert data["suggested_stages"] == []
    assert _issue(data, "phase")["metrics"]["applicable"] is False


async def test_diagnose_flags_dc_offset(tmp_path, call_tool) -> None:
    t = np.arange(48000 * 2) / 48000
    path = _write(tmp_path / "dc.wav", 0.3 * np.sin(2 * np.pi * 440 * t) + 0.05, 48000)
    data, _ = await call_tool("audio_diagnose", {"path": str(path)})
    dc = _issue(data, "dc_offset")
    assert dc["flagged"] is True
    assert dc["metrics"]["dc_offset_ratio"] == pytest.approx(0.05, abs=0.001)


async def test_diagnose_flags_out_of_phase_stereo(tmp_path, call_tool) -> None:
    t = np.arange(48000 * 2) / 48000
    wave = 0.3 * np.sin(2 * np.pi * 440 * t)
    path = _write(tmp_path / "antiphase.wav", np.stack([wave, -wave], axis=1), 48000)
    data, _ = await call_tool("audio_diagnose", {"path": str(path)})
    phase = _issue(data, "phase")
    assert phase["flagged"] is True
    assert phase["metrics"]["stereo_correlation"] == pytest.approx(-1.0, abs=0.01)
    assert phase["metrics"]["mono_fold_loss_db"] < -30


async def test_diagnose_full_adds_per_channel_detectors(fx, call_tool) -> None:
    data, _ = await call_tool("audio_diagnose", {"path": str(fx.damaged), "detail": "full"})
    (channel,) = data["detectors"]
    assert channel["clicks"]["click_count"] == 5
    assert channel["clipping"]["flat_level_ratio"] == pytest.approx(0.5, abs=0.01)
    assert set(channel) >= {"channel", "noise", "hum", "reverb", "silence"}


async def test_diagnose_range_is_validated(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_diagnose", {"path": str(fx.damaged), "range": {"start_sec": 99, "end_sec": 120}}
    )
    assert result.is_error is True
    assert "start_sec" in data


async def test_diagnose_range_end_is_clipped_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_diagnose", {"path": str(fx.damaged), "range": {"start_sec": 1, "end_sec": 99}}
    )
    assert not result.is_error, data
    assert data["window"]["start_sec"] == 1
    assert any("end_sec" in w for w in data["warnings"])


async def test_diagnose_missing_file(call_tool) -> None:
    data, result = await call_tool("audio_diagnose", {"path": "/no/such/file.wav"})
    assert result.is_error is True
    assert data.startswith("audio_diagnose:")


# --- audio_compare ------------------------------------------------------------------------


def _shifted_copy(source: Path, directory: Path, seconds: float, gain: float) -> Path:
    x, sr = sf.read(source, dtype="float32")
    shifted = np.concatenate([np.zeros(round(seconds * sr), np.float32), x * gain])
    return _write(directory / "shifted.wav", shifted, sr)


async def test_compare_summary_measures_gain_offset_and_null(fx, tmp_path, call_tool) -> None:
    other = _shifted_copy(fx.lowpassed, tmp_path, seconds=0.25, gain=0.5)
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.lowpassed), str(other)], "detail": "full"}
    )
    assert not result.is_error, data
    assert [i["path"] for i in data["inputs"]] == [str(fx.lowpassed), str(other)]
    (diff,) = data["differences"]
    assert diff["loudness_diff_lu"] == pytest.approx(-6.02, abs=0.2)
    # The second file's content is 0.25 s later than the first's.
    assert diff["offset"]["offset_sec"] == pytest.approx(0.25, abs=0.001)
    # Same audio after gain matching and delay compensation: a deep null. The padded copy's
    # integrated loudness reads ~0.1 dB off, which bounds the depth near -39 dB.
    assert diff["null"]["residual_vs_reference_db"] < -30
    assert diff["null"]["applied_gain_db"] == pytest.approx(6.02, abs=0.2)
    assert diff["band_diff_db"]["high_db"] is not None


async def test_compare_distinct_files_leave_a_residual(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.lowpassed), str(fx.damaged), str(fx.sine_440)]}
    )
    assert not result.is_error, data
    assert len(data["differences"]) == 2
    assert all(d["null"]["residual_vs_reference_db"] > -10 for d in data["differences"])


async def test_compare_reference_mode_runs_all_pair_analyses(fx, tmp_path, call_tool) -> None:
    other = _shifted_copy(fx.lowpassed, tmp_path, seconds=0.1, gain=0.5)
    data, result = await call_tool(
        "audio_compare",
        {"paths": [str(other), str(fx.lowpassed)], "mode": "reference", "detail": "full"},
    )
    assert not result.is_error, data
    ref = data["reference"]
    assert set(ref) == {
        "reference_loudness",
        "tonal_balance",
        "tonal_balance_log_bands",
        "match_eq_curve",
        "delay",
    }
    assert ref["reference_loudness"]["gain_to_match_db"] == pytest.approx(6.02, abs=0.2)
    assert ref["delay"]["delay_sec"] == pytest.approx(0.1, abs=0.001)
    assert len(ref["tonal_balance"]) == 4
    assert len(ref["match_eq_curve"]) == diagnostics.EQ_CURVE_POINTS


async def test_compare_concise_reference_omits_the_long_tables(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_compare",
        {"paths": [str(fx.lowpassed), str(fx.damaged)], "mode": "reference"},
    )
    assert "match_eq_curve" not in data["reference"]
    assert "tonal_balance" in data["reference"]


async def test_compare_rejects_a_single_path(fx, call_tool) -> None:
    data, result = await call_tool("audio_compare", {"paths": [str(fx.sine_440)]})
    assert result.is_error is True
    assert "at least 2" in data


async def test_compare_rejects_nine_paths(fx, call_tool) -> None:
    data, result = await call_tool("audio_compare", {"paths": [str(fx.sine_440)] * 9})
    assert result.is_error is True
    assert "at most 8" in data


async def test_compare_reference_needs_exactly_two(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.sine_440)] * 3, "mode": "reference"}
    )
    assert result.is_error is True
    assert "exactly 2" in data


async def test_compare_rejects_the_old_offset_name(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.sine_440)] * 2, "max_offset_seconds": 1.0}
    )
    assert result.is_error is True
    assert "max_offset_sec" in data


async def test_compare_rejects_unknown_mode(fx, call_tool) -> None:
    _, result = await call_tool("audio_compare", {"paths": [str(fx.sine_440)] * 2, "mode": "diff"})
    assert result.is_error is True


# --- audio_acoustics ----------------------------------------------------------------------


async def test_acoustics_ir_matches_the_designed_reverberation(tmp_path, call_tool) -> None:
    path = _room_ir(tmp_path)
    data, result = await call_tool(
        "audio_acoustics", {"path": str(path), "mode": "ir", "detail": "full"}
    )
    assert not result.is_error, data
    # Eyring: 0.161 * 90 m3 / (126 m2 * -ln(1 - 0.2)) = 0.52 s.
    assert data["rt60_sec"] == pytest.approx(0.52, abs=0.08)
    assert len(data["bands"]) == 6
    assert [b["center_hz"] for b in data["bands"]] == [125, 250, 500, 1000, 2000, 4000]
    assert data["bands"][0]["c50_db"] is not None
    assert data["blind"] is False
    assert "warnings" not in data


async def test_acoustics_ir_band_count_follows_the_argument(tmp_path, call_tool) -> None:
    path = _room_ir(tmp_path)
    data, _ = await call_tool("audio_acoustics", {"path": str(path), "n_octave_bands": 3})
    assert len(data["bands"]) == 3


async def test_acoustics_ir_warns_when_the_input_is_not_an_impulse_response(fx, call_tool) -> None:
    data, result = await call_tool("audio_acoustics", {"path": str(fx.sine_440)})
    assert not result.is_error, data
    assert any("impulse response" in w for w in data["warnings"])


async def test_acoustics_estimate_returns_a_room(tmp_path, call_tool) -> None:
    path = _room_ir(tmp_path)
    data, result = await call_tool("audio_acoustics", {"path": str(path), "mode": "estimate"})
    assert not result.is_error, data
    assert data["volume_m3"] > 0
    assert set(data["dimensions"]) == {"length_m", "width_m", "height_m"}
    assert data["confidence"] > 0.5
    assert len(data["bands"]) == 6


async def test_acoustics_estimate_of_silence_says_so(tmp_path, call_tool) -> None:
    path = _write(tmp_path / "silence.wav", np.zeros(48000, np.float32), 48000)
    data, result = await call_tool("audio_acoustics", {"path": str(path), "mode": "estimate"})
    assert not result.is_error, data
    assert data["volume_m3"] is None
    assert any("No measurable decay" in w for w in data["warnings"])


async def test_acoustics_estimate_refuses_audio_over_the_heavy_limit(
    fx, call_tool, monkeypatch
) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "1")
    data, result = await call_tool(
        "audio_acoustics", {"path": str(fx.sine_440), "mode": "estimate"}
    )
    assert result.is_error is True
    assert "range" in data


@pytest.mark.parametrize("bands", [0, 9, 6.5])
async def test_acoustics_rejects_bad_band_counts(fx, call_tool, bands) -> None:
    _, result = await call_tool(
        "audio_acoustics", {"path": str(fx.sine_440), "n_octave_bands": bands}
    )
    assert result.is_error is True


# --- response budget ----------------------------------------------------------------------


@pytest.mark.parametrize("tool", [t.name for t in diagnostics.tools()])
async def test_budget_probe_stays_inside_the_budget(fx, call_tool, tool) -> None:
    definition = next(t for t in diagnostics.tools() if t.name == tool)
    arguments: dict[str, Any] = definition.budget_probe(fx)
    text, result = await call_tool(tool, arguments)
    assert result.is_error is False, text
    body = next(b.text for b in result.content if getattr(b, "text", None) is not None)
    assert len(body) <= 20000


async def test_reference_mode_full_stays_inside_the_budget(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_compare",
        {"paths": [str(fx.song_3min), str(fx.clicks_120)], "mode": "reference", "detail": "full"},
    )
    assert result.is_error is False
    body = next(b.text for b in result.content if getattr(b, "text", None) is not None)
    assert len(body) <= 20000
