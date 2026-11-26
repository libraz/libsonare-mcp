"""audio_compare, audio_diagnose and audio_acoustics."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.tools import compare, diagnose, room

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.compare",
    "libsonare_mcp.tools.diagnose",
    "libsonare_mcp.tools.room",
)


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


def _strict_json(result: Any) -> dict[str, Any]:
    body = result.content[0].text

    def reject_constant(value: str) -> None:
        raise AssertionError(f"response contained the non-JSON value {value}")

    return json.loads(body, parse_constant=reject_constant)


def _room_ir(directory: Path, seconds: float = 1.0) -> Path:
    """A synthesized 6 x 5 x 3 m room impulse response (absorption 0.2, Eyring RT60 ~0.52 s)."""
    result = libsonare.synthesize_rir(6.0, 5.0, 3.0, sample_rate=48000, absorption=0.2, seed=1)
    ir = np.asarray(result.rir, dtype=np.float32)
    return _write(directory / "room_ir.wav", ir[: int(seconds * 48000) + 1], 48000)


def _tools() -> list[Any]:
    return [*compare.tools(), *diagnose.tools(), *room.tools()]


def test_tool_names_and_flags() -> None:
    defs = _tools()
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


def test_unmeasured_reverb_ranks_below_measured_values() -> None:
    assert diagnose._or_lowest(float("nan")) == diagnose._or_lowest(None)
    assert diagnose._or_lowest(-80.0) > diagnose._or_lowest(float("nan"))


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
    # The mono fold cancels to nothing, so it has no level.
    assert phase["metrics"]["mono_fold_loss_db"] is None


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


def _stereo(directory: Path, left: np.ndarray, right: np.ndarray, name: str = "pair.wav") -> Path:
    return _write(directory / name, np.stack([left, right], axis=1), 48000)


async def test_diagnose_mono_compat_check_flags_cancellation(tmp_path, call_tool) -> None:
    t = np.arange(48000 * 2) / 48000
    wave = (0.4 * np.sin(2 * np.pi * 300 * t)).astype(np.float32)
    path = _stereo(tmp_path, wave, -wave)
    data, result = await call_tool(
        "audio_diagnose", {"path": str(path), "checks": ["monoCompat"], "detail": "full"}
    )
    assert not result.is_error, data
    check = data["mono_compat"]
    assert check["applicable"] is True and check["likely_mono_compatible"] is False
    assert check["stereo_correlation"] == pytest.approx(-1.0, abs=0.01)
    assert check["bands"] and set(check["bands"][0]) >= {"low_hz", "high_hz", "stereo_correlation"}
    assert "mastering_profile" not in data


async def test_diagnose_mono_compat_check_skips_a_mono_file(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_diagnose", {"path": str(fx.sine_440), "checks": ["monoCompat"]}
    )
    assert not result.is_error, data
    assert data["mono_compat"] == {"applicable": False}
    assert any("stereo" in w for w in data["warnings"])


async def test_diagnose_mastering_profile_reads_loudness_and_balance(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_diagnose", {"path": str(fx.song_am), "checks": ["masteringProfile"]}
    )
    assert not result.is_error, data
    profile = data["mastering_profile"]
    audio, sr = sf.read(fx.song_am, dtype="float32")
    expected = libsonare.lufs_interleaved(audio.reshape(-1), 2, sr).integrated_lufs
    assert profile["integrated_lufs"] == pytest.approx(expected, abs=0.1)
    assert profile["tempo_bpm"] == pytest.approx(120.0, abs=1.0)
    bands = profile["band_rms_db"]
    assert bands["low"] > bands["high"]
    assert "mono_compat" not in data


async def test_diagnose_clipping_counts_regions_and_reports_the_crest_factor(
    tmp_path, call_tool
) -> None:
    t = np.arange(48000 * 2) / 48000
    wave = np.clip(1.6 * np.sin(2 * np.pi * 200 * t), -1.0, 1.0).astype(np.float32)
    data, result = await call_tool(
        "audio_diagnose", {"path": str(_write(tmp_path / "hot.wav", wave, 48000))}
    )
    assert not result.is_error, data
    metrics = _issue(data, "clipping")["metrics"]
    assert metrics["clipped_region_count"] >= 300
    assert metrics["clipped_ratio"] > 0.1
    assert metrics["crest_factor_db"] < 3.0


async def test_diagnose_silence_reports_the_silent_share(tmp_path, call_tool) -> None:
    t = np.arange(48000) / 48000
    tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    wave = np.concatenate([np.zeros(48000 * 3, np.float32), tone])
    data, result = await call_tool(
        "audio_diagnose", {"path": str(_write(tmp_path / "late.wav", wave, 48000))}
    )
    assert not result.is_error, data
    metrics = _issue(data, "silence")["metrics"]
    assert metrics["silent_frame_ratio"] == pytest.approx(0.75, abs=0.03)
    assert metrics["head_sec"] == pytest.approx(3.0, abs=0.05)


async def test_diagnose_silent_reverb_has_no_channel_rank(tmp_path, call_tool) -> None:
    path = _write(tmp_path / "silence.wav", np.zeros(48000, np.float32), 48000)
    data, result = await call_tool("audio_diagnose", {"path": str(path)})
    assert not result.is_error, data
    reverb = _issue(data, "reverb")
    assert reverb["channel"] is None
    assert "late_decay_ratio_db" not in reverb["metrics"]


async def test_diagnose_stereo_silence_ignores_a_silent_channel(tmp_path, call_tool) -> None:
    t = np.arange(48000 * 2) / 48000
    tone = (0.4 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    right = np.concatenate([np.zeros(72000, np.float32), tone])[: tone.size]
    path = _stereo(tmp_path, np.zeros_like(tone), right)
    data, result = await call_tool("audio_diagnose", {"path": str(path)})
    assert not result.is_error, data
    assert _issue(data, "silence")["metrics"]["head_sec"] == pytest.approx(1.5, abs=0.05)


async def test_diagnose_full_lists_the_noise_floor_per_band(fx, call_tool) -> None:
    data, result = await call_tool("audio_diagnose", {"path": str(fx.damaged), "detail": "full"})
    assert not result.is_error, data
    bands = data["noise_floor_bands"]
    assert bands and all(b["low_hz"] < b["high_hz"] for b in bands)
    assert bands[-1]["high_hz"] == pytest.approx(24000.0, abs=1.0)
    concise, _ = await call_tool("audio_diagnose", {"path": str(fx.damaged)})
    assert "noise_floor_bands" not in concise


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
        {"paths": [str(fx.lowpassed), str(other)], "mode": "reference", "detail": "full"},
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
    sr = data["inputs"][0]["sample_rate"]
    assert ref["delay"]["delay_samples"] == pytest.approx(0.1 * sr, abs=0.001 * sr)
    assert ref["delay"]["delay_samples"] == data["differences"][0]["offset"]["delay_samples"]
    assert len(ref["tonal_balance"]) == 4
    assert len(ref["match_eq_curve"]) == compare.EQ_CURVE_POINTS


async def test_compare_reference_summary_quotes_the_integrated_loudness(fx, call_tool) -> None:
    """The first file is the reference, and the summary's LUFS are the ones inputs reports."""
    args = {"paths": [str(fx.progression_c), str(fx.song_am)], "mode": "reference"}
    data, result = await call_tool("audio_compare", args)
    assert not result.is_error, data
    reference, compared = data["inputs"]
    (diff,) = data["differences"]
    assert (diff["path"], diff["vs"]) == (compared["path"], reference["path"])
    assert data["summary"].startswith(
        f"song_am.wav is {diff['loudness_diff_lu']:+.1f} LU relative to the reference "
        f"progression_c.wav ({compared['integrated_lufs']} vs {reference['integrated_lufs']} LUFS)"
    )


async def test_compare_pair_loudness_is_the_integrated_loudness(fx, call_tool) -> None:
    """The pair analyses meter every channel, so a stereo file's LUFS agree with inputs."""
    args = {"paths": [str(fx.progression_c), str(fx.song_am)], "mode": "reference"}
    data, _ = await call_tool("audio_compare", args)
    reference, compared = data["inputs"]
    loudness = data["reference"]["reference_loudness"]
    assert loudness["source_lufs"] == pytest.approx(compared["integrated_lufs"], abs=0.1)
    assert loudness["reference_lufs"] == pytest.approx(reference["integrated_lufs"], abs=0.1)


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


async def test_compare_align_places_a_late_take_under_the_reference(
    fx, tmp_path, call_tool
) -> None:
    audio, sr = sf.read(fx.progression_c, dtype="float32")
    mono = audio.mean(axis=1)[: 8 * sr]
    reference = _write(tmp_path / "guide.wav", mono, sr)
    take = _write(tmp_path / "take.wav", np.concatenate([np.zeros(sr, np.float32), mono]), sr)
    data, result = await call_tool(
        "audio_compare", {"paths": [str(reference), str(take)], "mode": "align"}
    )
    assert not result.is_error, data
    out = data["alignment"]
    assert out["median_offset_sec"] == pytest.approx(1.0, abs=0.15)
    assert 2 <= len(out["anchors"]) <= compare.CONCISE_ROWS
    assert out["anchor_count"] > len(out["anchors"])
    assert set(out["anchors"][0]) == {"reference_sec", "take_sec"}
    full, _ = await call_tool(
        "audio_compare",
        {"paths": [str(reference), str(take)], "mode": "align", "detail": "full"},
    )
    assert full["alignment"]["anchor_count"] == out["anchor_count"]
    assert len(full["alignment"]["anchors"]) > len(out["anchors"])


async def test_compare_similarity_tells_a_copy_from_another_piece(fx, call_tool) -> None:
    same, result = await call_tool(
        "audio_compare",
        {"paths": [str(fx.progression_c), str(fx.progression_c)], "mode": "similarity"},
    )
    assert not result.is_error, same
    other, _ = await call_tool(
        "audio_compare", {"paths": [str(fx.progression_c), str(fx.sine_440)], "mode": "similarity"}
    )
    assert same["similarity"]["similarity_ratio"] > 0.95
    assert same["similarity"]["matched_ratio"] == 1.0
    assert other["similarity"]["matched_ratio"] < same["similarity"]["matched_ratio"]
    rows = same["similarity"]["best_matches"]
    assert rows[1]["match_time_sec"] == pytest.approx(rows[1]["time_sec"], abs=0.1)


@pytest.mark.parametrize("mode", ["align", "similarity"])
async def test_compare_chroma_modes_need_exactly_two_files(mode, fx, call_tool) -> None:
    paths = [str(fx.sine_440), str(fx.damaged), str(fx.lowpassed)]
    data, result = await call_tool("audio_compare", {"paths": paths, "mode": mode})
    assert result.is_error and "exactly 2 files" in data


async def test_compare_write_ab_writes_a_loudness_matched_blend(fx, call_tool, output_dir) -> None:
    args = {"paths": [str(fx.progression_c), str(fx.song_am)], "mode": "reference"}
    data, result = await call_tool("audio_compare", {**args, "write_ab": True, "ab_mix_ratio": 1.0})
    assert not result.is_error, data
    (entry,) = data["files"]
    written, sr = sf.read(entry["path"], dtype="float32")
    assert Path(entry["path"]).parent == output_dir
    reference, _ = sf.read(fx.progression_c, dtype="float32")
    assert written.shape == reference.shape and sr == 48000
    assert np.allclose(written, reference, atol=2e-3)
    half, _ = await call_tool("audio_compare", {**args, "write_ab": True})
    blend, _ = sf.read(half["files"][0]["path"], dtype="float32")
    assert not np.allclose(blend, reference, atol=2e-3)
    plain, _ = await call_tool("audio_compare", args)
    assert "files" not in plain


async def test_compare_write_ab_belongs_to_reference_mode(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.sine_440), str(fx.damaged)], "write_ab": True}
    )
    assert result.is_error and "write_ab" in data and "reference" in data


async def test_compare_tempo_and_key_come_from_the_shared_derivation(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_compare", {"paths": [str(fx.song_am), str(fx.progression_c)]}
    )
    assert not result.is_error, data
    keys = [i["key"] for i in data["inputs"]]
    assert keys == ["A minor", "C major"]
    assert data["differences"][0]["key_match"] is False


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


async def test_acoustics_ir_warns_when_crest_factor_is_unmeasured(tmp_path, call_tool) -> None:
    path = _write(tmp_path / "silence.wav", np.zeros(48000, np.float32), 48000)
    data, result = await call_tool(
        "audio_acoustics", {"path": str(path), "mode": "ir", "detail": "full"}
    )
    assert not result.is_error, data
    assert any("crest factor is unmeasured" in warning for warning in data["warnings"])
    assert "RT60 not measured" in data["summary"]
    assert all("rt60_sec" not in band for band in data["bands"])
    assert any("RT60 was not measured in the 125 Hz" in w for w in data["warnings"])
    assert _strict_json(result) == data


async def test_acoustics_estimate_returns_a_room(tmp_path, call_tool) -> None:
    path = _room_ir(tmp_path)
    data, result = await call_tool("audio_acoustics", {"path": str(path), "mode": "estimate"})
    assert not result.is_error, data
    assert data["volume_m3"] > 0
    assert set(data["dimensions"]) == {"length_m", "width_m", "height_m"}
    assert data["confidence"] > 0.5
    assert len(data["bands"]) == 6
    assert all("rt60_sec" in band and "absorption_ratio" in band for band in data["bands"])


def _reverberant_take(path: Path, sr: int = 24000) -> Path:
    rng = np.random.default_rng(3)
    dry = np.zeros(sr * 6, dtype=np.float64)
    for start in (0.2, 1.6, 3.0, 4.4):
        first = int(start * sr)
        dry[first : first + sr // 2] = rng.standard_normal(sr // 2) * 0.3
    rir = np.asarray(libsonare.synthesize_rir(sample_rate=sr, absorption=0.05, seed=1).rir)
    size = len(dry) + len(rir)
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(rir, size), size)[: len(dry)]
    return _write(path, wet / np.max(np.abs(wet)) * 0.5, sr)


async def test_acoustics_estimate_omits_fallback_absorption_for_unfit_band(
    tmp_path, call_tool
) -> None:
    path = _reverberant_take(tmp_path / "mixed_bands.wav")
    audio, sr = sf.read(path, dtype="float32")
    blind = libsonare.detect_acoustic(audio, sr, n_octave_bands=8)
    estimate = libsonare.estimate_room(audio, sr, n_octave_bands=8)
    assert blind.rt60 == pytest.approx(1.58, abs=0.03)
    assert np.isnan(blind.rt60_bands[7])
    assert np.isnan(estimate.rt60_bands[7])
    assert estimate.band_absorption[7] == pytest.approx(0.136, abs=0.003)

    data, result = await call_tool(
        "audio_acoustics",
        {"path": str(path), "mode": "estimate", "n_octave_bands": 8, "detail": "full"},
    )
    assert not result.is_error, data
    assert all("rt60_sec" in band and "absorption_ratio" in band for band in data["bands"][:7])
    assert "rt60_sec" not in data["bands"][7]
    assert "absorption_ratio" not in data["bands"][7]
    assert any("RT60 was not measured in the 16000 Hz octave band" in w for w in data["warnings"])
    assert any(
        "Absorption ratio was not measured in the 16000 Hz octave band" in w
        for w in data["warnings"]
    )
    assert _strict_json(result) == data


async def test_acoustics_estimate_of_silence_says_so(tmp_path, call_tool) -> None:
    path = _write(tmp_path / "silence.wav", np.zeros(48000, np.float32), 48000)
    data, result = await call_tool("audio_acoustics", {"path": str(path), "mode": "estimate"})
    assert not result.is_error, data
    assert "volume_m3" not in data
    assert data["dimensions"] == {}
    assert any("no measured volume, length_m, width_m, height_m" in w for w in data["warnings"])
    assert all("rt60_sec" not in band and "absorption_ratio" not in band for band in data["bands"])
    assert any("RT60 was not measured in the 125 Hz" in w for w in data["warnings"])
    assert any("Absorption ratio was not measured in the 125 Hz" in w for w in data["warnings"])
    assert _strict_json(result) == data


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


@pytest.mark.parametrize("tool", [t.name for t in _tools()])
async def test_budget_probe_stays_inside_the_budget(fx, call_tool, tool) -> None:
    definition = next(t for t in _tools() if t.name == tool)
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
