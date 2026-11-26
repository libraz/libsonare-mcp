"""audio_info, audio_analyze, audio_loudness, audio_pitch and audio_features."""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import cache, metering
from libsonare_mcp.core.leadsheet import derive_leadsheet
from libsonare_mcp.tools import analysis, features, loudness, pitch

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.analysis",
    "libsonare_mcp.tools.loudness",
    "libsonare_mcp.tools.pitch",
    "libsonare_mcp.tools.features",
)
ROOTS = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


async def test_analyze_silent_dynamics_omits_unmeasured_values(tmp_path, call_tool) -> None:
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(48000, dtype=np.float32), 48000)
    data, result = await call_tool("audio_analyze", {"path": str(path), "aspects": ["dynamics"]})
    assert not result.is_error, data
    dynamics = data["dynamics"]
    assert {"dynamic_range_db", "crest_factor", "loudness_range_lu"}.isdisjoint(dynamics)
    assert dynamics["peak_db"] is None and dynamics["rms_db"] is None


def _parse_symbol(symbol: str) -> tuple[int, str]:
    """Root pitch class and triad family (maj/min/dim/aug) of a chord symbol."""
    match = re.match(r"^([A-G])([#b]?)(.*)$", symbol)
    assert match, symbol
    root = (ROOTS[match.group(1)] + {"#": 1, "b": -1, "": 0}[match.group(2)]) % 12
    rest = match.group(3)
    if rest.startswith(("dim", "o")):
        return root, "dim"
    if rest.startswith(("aug", "+")):
        return root, "aug"
    if rest.startswith("m") and not rest.startswith("maj"):
        return root, "min"
    return root, "maj"


def _stereo_sine(directory: Path, amplitude: float = 0.1) -> Path:
    sr = 48000
    t = np.arange(sr * 5) / sr
    wave = (amplitude * np.sin(2 * np.pi * 1000 * t)).astype(np.float32)
    path = directory / "stereo_1k.wav"
    sf.write(path, np.stack([wave, wave], axis=1), sr, subtype="FLOAT")
    return path


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the analysis tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


# --- tool table ---------------------------------------------------------------------------


def _tools() -> list[Any]:
    return [*loudness.tools(), *analysis.tools(), *pitch.tools(), *features.tools()]


def test_tool_names_and_flags() -> None:
    defs = _tools()
    assert [t.name for t in defs] == [
        "audio_info",
        "audio_loudness",
        "audio_analyze",
        "audio_pitch",
        "audio_features",
    ]
    assert all(t.read_only for t in defs)


# --- audio_info ---------------------------------------------------------------------------


async def test_info_single_file(fx, call_tool) -> None:
    data, result = await call_tool("audio_info", {"path": str(fx.sine_440)})
    assert not result.is_error
    (entry,) = data["audio"]
    assert entry["container"] == "wav"
    assert entry["sample_rate"] == 48000
    assert entry["n_channels"] == 1
    assert entry["duration_sec"] == pytest.approx(3.0, abs=0.001)
    # A 0.5-amplitude sine: peak -6.02 dB, RMS -9.03 dB.
    assert entry["peak_db"] == pytest.approx(-6.02, abs=0.1)
    assert entry["rms_db"] == pytest.approx(-9.03, abs=0.1)
    assert "stereo_correlation" not in entry
    assert entry["clipped_samples"] == 0


async def test_info_stereo_loudness_sums_channels(fx, call_tool, tmp_path) -> None:
    # BS.1770: a 1 kHz sine of -20 dBFS peak in both channels reads about -20 LUFS.
    path = _stereo_sine(tmp_path)
    data, _ = await call_tool("audio_info", {"path": str(path)})
    (entry,) = data["audio"]
    assert entry["integrated_lufs"] == pytest.approx(-20.0, abs=0.5)
    assert entry["stereo_correlation"] == pytest.approx(1.0, abs=0.001)


async def test_info_detects_clipping(call_tool, tmp_path) -> None:
    t = np.arange(48000) / 48000
    wave = np.clip(2.0 * np.sin(2 * np.pi * 100 * t), -1.0, 1.0).astype(np.float32)
    path = tmp_path / "clipped.wav"
    sf.write(path, wave, 48000, subtype="FLOAT")
    data, _ = await call_tool("audio_info", {"path": str(path), "detail": "full"})
    entry = data["audio"][0]
    assert entry["clipped_samples"] > 1000
    assert entry["clipped_region_count"] >= 190


async def test_info_glob_and_paths(fx, call_tool) -> None:
    pattern = str(fx.directory / "*.wav")
    data, result = await call_tool("audio_info", {"paths": [pattern, str(fx.sine_440)]})
    assert not result.is_error
    names = {Path(e["path"]).name for e in data["audio"]}
    assert "sine_440.wav" in names
    assert len(data["audio"]) == len(names)


async def test_info_bad_file_in_a_list_is_reported_per_entry(fx, call_tool, tmp_path) -> None:
    bad = tmp_path / "broken.wav"
    bad.write_bytes(b"")
    data, result = await call_tool("audio_info", {"paths": [str(fx.sine_440), str(bad)]})
    assert not result.is_error
    assert "error" in data["audio"][1]
    assert data["warnings"]


async def test_info_with_range(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_info", {"path": str(fx.sine_440), "range": {"start_sec": 1.0, "end_sec": 2.0}}
    )
    entry = data["audio"][0]
    assert entry["duration_sec"] == pytest.approx(1.0, abs=0.001)
    assert entry["window"] == {"start_sec": 1.0, "end_sec": 2.0}


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({}, "exactly one of"),
        ({"path": "a.wav", "paths": ["b.wav"]}, "exactly one of"),
        ({"paths": []}, "paths"),
        ({"paths": [f"f{i}.wav" for i in range(51)]}, "paths"),
        ({"path": "/nonexistent/none.wav"}, "no such file"),
    ],
)
async def test_info_rejections(call_tool, arguments, fragment) -> None:
    text, result = await call_tool("audio_info", arguments)
    assert result.is_error
    assert fragment in text


async def test_info_range_end_is_clipped_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_info", {"path": str(fx.sine_440), "range": {"start_sec": 1, "end_sec": 99}}
    )
    assert not result.is_error
    assert data["audio"][0]["duration_sec"] == pytest.approx(2.0, abs=0.001)
    assert any("end_sec" in w for w in data["warnings"])


async def test_info_range_start_past_end(fx, call_tool) -> None:
    text, result = await call_tool(
        "audio_info", {"path": str(fx.sine_440), "range": {"start_sec": 50, "end_sec": 99}}
    )
    assert result.is_error
    assert "start_sec" in text


async def test_info_glob_without_match(call_tool, tmp_path) -> None:
    text, result = await call_tool("audio_info", {"paths": [str(tmp_path / "*.nothing")]})
    assert result.is_error
    assert "matches no files" in text


# --- audio_analyze (success criterion 4) --------------------------------------------------


async def test_analyze_tempo_of_clicks(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_analyze", {"path": str(fx.clicks_120), "aspects": ["tempo", "meter"]}
    )
    assert not result.is_error
    assert data["tempo"]["tempo_bpm"] == pytest.approx(120.0, abs=1.0)
    assert set(data["meter"]) >= {"numerator", "denominator", "confidence"}


async def test_analyze_key_candidates_of_progression(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze", {"path": str(fx.progression_c), "aspects": ["key"], "n_key_candidates": 2}
    )
    names = [c["key"] for c in data["key_candidates"]]
    assert len(names) == 2
    assert "C major" in names
    assert names[0] in ("C major", "A minor")


async def test_analyze_chords_of_progression(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze", {"path": str(fx.progression_c), "aspects": ["chords"]}
    )
    chords = data["chords"]
    expected = [(0, "maj"), (7, "maj"), (9, "min"), (5, "maj")]  # C G Am F, 2 s each

    def detected(t: float) -> tuple[int, str] | None:
        for c in chords:
            if c["start_sec"] <= t < c["end_sec"]:
                return _parse_symbol(c["symbol"])
        return None

    def wanted(t: float) -> tuple[int, str]:
        return expected[int(min(max(t, 0.0), 15.99) // 2) % 4]

    times = np.arange(0.025, 16.0, 0.05)
    hits = sum(
        detected(t) in {wanted(t - 0.25), wanted(t), wanted(t + 0.25)}  # boundaries +-0.25 s
        for t in times
    )
    assert hits / len(times) >= 0.75


async def test_analyze_attaches_bar_and_beat(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze",
        {"path": str(fx.progression_c), "aspects": ["chords", "beats", "sections", "meter"]},
    )
    for row in (*data["chords"], *data["beats"], *data["sections"]):
        assert isinstance(row["bar"], int) and row["bar"] >= 1
        assert isinstance(row["beat"], int) and row["beat"] >= 1
    first = data["chords"][0]
    assert (first["bar"], first["beat"]) == (1, 1)
    assert set(data["chords"][0]) >= {
        "start_sec",
        "end_sec",
        "bar",
        "beat",
        "symbol",
        "confidence",
    }


async def test_analyze_default_aspects(fx, call_tool) -> None:
    data, _ = await call_tool("audio_analyze", {"path": str(fx.progression_c)})
    assert set(data) >= {"summary", "tempo", "meter", "key", "key_candidates", "chords", "sections"}
    assert len(data["key_candidates"]) == 3
    assert "beats" not in data


async def test_analyze_pages_chords(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze",
        {"path": str(fx.progression_c), "aspects": ["chords"], "limit": 2, "offset": 1},
    )
    assert len(data["chords"]) == 2
    (cursor,) = data["truncated"]
    assert cursor["field"] == "chords"
    assert cursor["next_offset"] == 3
    assert cursor["total"] == data["chord_count"]


async def test_analyze_offset_applies_to_the_chosen_list(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_analyze",
        {
            "path": str(fx.progression_c),
            "aspects": ["beats", "chords"],
            "list": "chords",
            "offset": 1,
            "limit": 2,
        },
    )
    assert not result.is_error
    all_chords, _ = await call_tool(
        "audio_analyze", {"path": str(fx.progression_c), "aspects": ["chords"]}
    )
    assert data["chords"] == all_chords["chords"][1:3]
    assert data["beats"][0]["time_sec"] < 1.0
    assert {c["field"] for c in data["truncated"]} >= {"beats", "chords"}


async def test_analyze_offset_past_the_end_returns_total(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze", {"path": str(fx.progression_c), "aspects": ["chords"], "offset": 500}
    )
    assert data["chords"] == []
    (cursor,) = data["truncated"]
    assert cursor["returned"] == 0
    assert cursor["total"] == data["chord_count"] > 0


async def test_analyze_melody_contour_needs_a_resolution(fx, call_tool) -> None:
    quiet, _ = await call_tool(
        "audio_analyze", {"path": str(fx.sine_440), "aspects": ["melody"], "detail": "full"}
    )
    assert "melody_contour" not in quiet
    data, _ = await call_tool(
        "audio_analyze",
        {"path": str(fx.sine_440), "aspects": ["melody"], "resolution": "medium"},
    )
    point = data["melody_contour"][0]
    assert set(point) == {"time_sec", "frequency_hz"}


async def test_analyze_tempo_curve_and_tuning(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze",
        {
            "path": str(fx.clicks_120),
            "aspects": ["tempo", "tuning"],
            "compute_tempo_curve": True,
        },
    )
    assert data["tempo_curve"]
    assert set(data["tempo_curve"][0]) == {"time_sec", "tempo_bpm"}
    assert data["tempo_curve"][0]["tempo_bpm"] == pytest.approx(120.0, abs=5.0)
    assert set(data["tuning"]) == {"tuning_cents", "reference_hz"}


async def test_analyze_range_keeps_file_timeline(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze",
        {
            "path": str(fx.progression_c),
            "aspects": ["chords"],
            "range": {"start_sec": 8, "end_sec": 16},
        },
    )
    assert data["chords"][0]["start_sec"] >= 8.0
    assert any("timeline" in w for w in data["warnings"])


async def test_analyze_full_detail_adds_fields(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_analyze", {"path": str(fx.progression_c), "aspects": ["chords"], "detail": "full"}
    )
    assert {"root", "quality", "roman"} <= set(data["chords"][0])
    assert data["summary"] == next(iter(data.values()))


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({"aspects": ["tempo", "nope"]}, "aspects"),
        ({"aspects": []}, "aspects"),
        ({"aspects": ["tempo", "tempo"]}, "repeat"),
        ({"n_key_candidates": 0}, "n_key_candidates"),
        ({"list": "chords", "aspects": ["tempo"]}, "not part of this request"),
        ({"offset": 1, "aspects": ["beats", "chords"]}, "needs 'list'"),
        ({"list": "melody"}, "list"),
        ({"limit": 1001}, "limit"),
        ({"offset": 2**31}, "offset"),
        ({"chords_seventh": 1}, "chords_seventh"),
        ({"key_candidates": 3}, "key_candidates"),
        ({"resolution": "huge"}, "resolution"),
        ({"bogus": 1}, "bogus"),
    ],
)
async def test_analyze_rejections(fx, call_tool, arguments, fragment) -> None:
    text, result = await call_tool("audio_analyze", {"path": str(fx.sine_440), **arguments})
    assert result.is_error
    assert fragment in text


# --- audio_loudness -----------------------------------------------------------------------


async def test_loudness_meters(fx, call_tool, tmp_path) -> None:
    data, result = await call_tool("audio_loudness", {"path": str(_stereo_sine(tmp_path))})
    assert not result.is_error
    assert data["loudness"]["integrated_lufs"] == pytest.approx(-20.0, abs=0.5)
    assert data["loudness"]["true_peak_dbtp"] == pytest.approx(-20.0, abs=0.3)
    assert set(data["band_balance"]) >= {"low_db", "mid_db", "high_db"}
    assert "momentary_series" not in data


async def test_loudness_previews_all_eight_platforms(fx, call_tool) -> None:
    data, _ = await call_tool("audio_loudness", {"path": str(fx.progression_c)})
    assert len(data["platforms"]) == 8
    assert {p["platform"] for p in data["platforms"]} == {
        "spotify",
        "appleMusic",
        "youtube",
        "amazonMusic",
        "tidal",
        "deezer",
        "broadcastR128",
        "podcast",
    }
    assert {"platform", "normalization_gain_db", "ceiling_risk"} <= set(data["platforms"][0])


async def test_loudness_platform_subset_and_full_detail(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_loudness",
        {"path": str(fx.progression_c), "platforms": ["spotify"], "detail": "full"},
    )
    assert [p["platform"] for p in data["platforms"]] == ["spotify"]
    assert {"crest_factor_db", "stereo_correlation", "dynamic_range_db"} <= set(data["loudness"])


async def test_loudness_band_balance_sees_high_frequencies() -> None:
    sr = 48000
    t = np.arange(sr * 2) / sr
    low = metering.band_balance(np.sin(2 * np.pi * 100 * t), sr)
    high = metering.band_balance(np.sin(2 * np.pi * 10000 * t), sr)
    assert low["low_db"] > -1 and high["high_db"] > -1
    assert high["low_db"] is None or high["low_db"] < -40


@pytest.mark.parametrize("resolution, per_second", [("coarse", 0.5), ("medium", 1), ("fine", 4)])
async def test_loudness_series_resolution(fx, call_tool, resolution, per_second) -> None:
    data, _ = await call_tool(
        "audio_loudness", {"path": str(fx.progression_c), "resolution": resolution}
    )
    series = data["momentary_series"]
    assert set(series[0]) == {"time_sec", "loudness_lufs"}
    span = series[-1]["time_sec"] - series[0]["time_sec"]
    assert len(series) == pytest.approx(span * per_second, abs=2)
    assert data["short_term_series"]


async def test_loudness_rejections(fx, call_tool) -> None:
    text, result = await call_tool("audio_loudness", {"path": str(fx.sine_440), "platforms": ["x"]})
    assert result.is_error and "platforms" in text
    text, result = await call_tool(
        "audio_loudness", {"path": str(fx.sine_440), "resolution": "huge"}
    )
    assert result.is_error and "resolution" in text
    text, result = await call_tool(
        "audio_loudness",
        {"path": str(fx.sine_440), "range": {"start_sec": 0, "end_sec": 0.1}},
    )
    assert result.is_error and "at least" in text


# --- audio_pitch (success criterion 4) ----------------------------------------------------


async def test_pitch_of_sine(fx, call_tool) -> None:
    data, result = await call_tool("audio_pitch", {"path": str(fx.sine_440)})
    assert not result.is_error
    cents = 1200 * math.log2(data["f0"]["median_hz"] / 440.0)
    assert abs(cents) <= 5
    assert data["f0"]["median_note"] == "A4"
    assert data["notes"]
    assert data["notes"][0]["note"] == "A4"
    assert set(data["notes"][0]) >= {"start_sec", "end_sec", "f0_hz", "note_offset_cents"}


async def test_pitch_yin_and_series(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_pitch", {"path": str(fx.sine_440), "method": "yin", "resolution": "medium"}
    )
    cents = 1200 * math.log2(data["f0"]["median_hz"] / 440.0)
    assert abs(cents) <= 10
    # An unvoiced frame has no f0: its point keeps the time and leaves f0_hz out.
    assert all(set(p) in ({"time_sec"}, {"time_sec", "f0_hz"}) for p in data["f0_series"])
    assert any("f0_hz" in p for p in data["f0_series"])


async def test_pitch_deviation_against_key(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_pitch", {"path": str(fx.sine_440), "reference": {"key": "A minor"}}
    )
    assert data["deviation"]["n_matched"] >= 1
    assert abs(data["deviation"]["mean_cents"]) < 5
    assert data["notes"][0]["target"] == "A4"
    data, _ = await call_tool(
        "audio_pitch", {"path": str(fx.sine_440), "reference": {"key": "Eb major"}}
    )
    # A is not in E-flat major; the nearest scale tones (Ab, Bb) are a semitone away.
    assert abs(data["notes"][0]["deviation_cents"]) == pytest.approx(100.0, abs=2)


async def test_pitch_deviation_against_midi(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_pitch",
        {"path": str(fx.sine_440), "reference": {"midi": str(fx.smf_two_tracks), "track": "bass"}},
    )
    assert not result.is_error
    assert "deviation" in data
    text, result = await call_tool(
        "audio_pitch",
        {"path": str(fx.sine_440), "reference": {"midi": str(fx.smf_two_tracks), "track": 3}},
    )
    assert result.is_error
    assert "there is no track with id 3. Pass one of the ids 1, 2" in text


async def test_pitch_pages_notes(fx, call_tool) -> None:
    data, _ = await call_tool("audio_pitch", {"path": str(fx.song_3min), "limit": 3})
    assert len(data["notes"]) == 3
    (cursor,) = data["truncated"]
    assert cursor["field"] == "notes" and cursor["next_offset"] == 3
    rest, _ = await call_tool("audio_pitch", {"path": str(fx.song_3min), "offset": 3})
    assert rest["notes"][0]["start_sec"] >= data["notes"][2]["start_sec"]
    past, _ = await call_tool("audio_pitch", {"path": str(fx.song_3min), "offset": 100000})
    assert past["notes"] == []
    assert past["truncated"][0]["total"] == cursor["total"]


async def test_pitch_unvoiced_audio(fx, call_tool, tmp_path) -> None:
    silent = tmp_path / "silence.wav"
    sf.write(silent, np.zeros(48000, dtype=np.float32), 48000, subtype="FLOAT")
    data, result = await call_tool("audio_pitch", {"path": str(silent)})
    assert not result.is_error
    assert data["notes"] == []
    assert data["warnings"]


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({"method": "bogus"}, "method"),
        ({"f0_min_hz": 500, "f0_max_hz": 400}, "f0_max_hz"),
        ({"f0_min_hz": 5}, "f0_min_hz"),
        ({"fmin": 100}, "fmin"),
        ({"reference": {}}, "exactly one of"),
        ({"reference": {"key": "C major", "midi": "x.mid"}}, "exactly one of"),
        ({"reference": {"key": "not a key"}}, "unknown key"),
        ({"f0_max_hz": 30000}, "f0_max_hz"),
        ({"limit": 0}, "limit"),
    ],
)
async def test_pitch_rejections(fx, call_tool, arguments, fragment) -> None:
    text, result = await call_tool("audio_pitch", {"path": str(fx.sine_440), **arguments})
    assert result.is_error
    assert fragment in text


async def test_pitch_f0_max_above_nyquist(call_tool, tmp_path) -> None:
    path = tmp_path / "low_rate.wav"
    sf.write(path, np.sin(np.arange(16000) * 0.1).astype(np.float32), 8000, subtype="FLOAT")
    text, result = await call_tool("audio_pitch", {"path": str(path), "f0_max_hz": 5000})
    assert result.is_error and "Nyquist" in text


async def test_pitch_heavy_limit(fx, call_tool, monkeypatch) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "1")
    text, result = await call_tool("audio_pitch", {"path": str(fx.sine_440)})
    assert result.is_error and "range" in text
    _, result = await call_tool("audio_pitch", {"path": str(fx.sine_440), "method": "yin"})
    assert not result.is_error


# --- audio_features -----------------------------------------------------------------------


async def test_features_stats(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_features", {"path": str(fx.sine_440), "features": ["centroid", "mfcc", "chroma"]}
    )
    assert not result.is_error
    rows = data["stats"]
    assert {r["feature"] for r in rows} == {"centroid", "mfcc", "chroma"}
    centroid = next(r for r in rows if r["feature"] == "centroid")
    assert set(centroid) == {"feature", "mean", "std", "p10", "p50", "p90"}
    assert centroid["p50"] == pytest.approx(440.0, rel=0.05)
    chroma = {r["row"]: r["mean"] for r in rows if r["feature"] == "chroma"}
    assert max(chroma, key=lambda k: chroma[k]) == "A"
    assert len([r for r in rows if r["feature"] == "mfcc"]) == 20


async def test_features_series_resolution(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_features",
        {
            "path": str(fx.sine_440),
            "features": ["rms", "chroma"],
            "aggregate": "series",
            "resolution": "medium",
        },
    )
    rms = data["series"]["rms"]
    assert set(rms[0]) == {"time_sec", "value"}
    assert len(rms) == pytest.approx(3, abs=1)
    assert len(data["series"]["chroma"][0]["values"]) == 12


@pytest.mark.parametrize("fmt", ["npy", "csv"])
async def test_features_export(fx, call_tool, output_dir, fmt) -> None:
    data, result = await call_tool(
        "audio_features",
        {
            "path": str(fx.sine_440),
            "features": ["mfcc", "tempogram"],
            "aggregate": "export",
            "export_format": fmt,
        },
    )
    assert not result.is_error
    files = {f["feature"]: f for f in data["files"]}
    assert Path(files["mfcc"]["path"]).parent == output_dir
    assert files["mfcc"]["shape"][0] == 20
    assert files["tempogram"]["shape"][0] == 384
    if fmt == "npy":
        assert np.load(files["mfcc"]["path"]).shape == tuple(files["mfcc"]["shape"])
    else:
        header = Path(files["mfcc"]["path"]).read_text().splitlines()[0]
        assert header.startswith("time_sec,mfcc_0")


async def test_features_onset_strength_series_key_is_snake_case(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_features",
        {"path": str(fx.clicks_120), "features": ["onsetStrength"], "aggregate": "series"},
    )
    assert not result.is_error
    assert set(data["series"]) == {"onset_strength"}
    assert data["stats"][0]["feature"] == "onsetStrength"


async def test_features_tempogram_summary_is_bpm(fx, call_tool) -> None:
    data, _ = await call_tool(
        "audio_features", {"path": str(fx.clicks_120), "features": ["tempogram"]}
    )
    (row,) = data["stats"]
    assert row["p50"] == pytest.approx(120.0, abs=3.0)


@pytest.mark.parametrize(
    "arguments, fragment",
    [
        ({"features": ["loudness"]}, "features"),
        ({"features": []}, "features"),
        ({"features": ["mfcc", "mfcc"]}, "repeat"),
        ({"aggregate": "plot"}, "aggregate"),
        ({"resolution": "none", "aggregate": "series"}, "resolution"),
        ({"export_format": "wav"}, "export_format"),
    ],
)
async def test_features_rejections(fx, call_tool, arguments, fragment) -> None:
    text, result = await call_tool("audio_features", {"path": str(fx.sine_440), **arguments})
    assert result.is_error
    assert fragment in text


# --- response budget ----------------------------------------------------------------------


# --- one derivation of tempo and key ------------------------------------------------------


@pytest.mark.parametrize(("name", "key"), [("song_am", "A minor"), ("progression_c", "C major")])
async def test_analyze_and_the_lead_sheet_agree_on_tempo_and_key(name, key, fx, call_tool) -> None:
    cache.reset()
    path = str(getattr(fx, name))
    data, result = await call_tool("audio_analyze", {"path": path, "aspects": ["tempo", "key"]})
    assert not result.is_error, data
    sheet = derive_leadsheet("leadsheet_test", path, ["tempo", "key"])
    assert data["tempo"]["tempo_bpm"] == pytest.approx(
        sheet.tempo_candidates[0]["tempo_bpm"], abs=0.01
    )
    top = sheet.key_candidates[0]
    assert data["key"]["name"] == f"{top['tonic']} {top['mode']}" == key
    assert data["key_candidates"][0]["key"] == key


async def test_key_profile_ranks_the_keys_by_chroma_with_that_profile(fx, call_tool) -> None:
    path = str(fx.progression_c)
    args = {"path": path, "aspects": ["key"], "key_profile": "faraldoEdmm"}
    data, result = await call_tool("audio_analyze", args)
    assert not result.is_error, data
    audio, sr = sf.read(path, dtype="float32")
    top = libsonare.detect_key_candidates(audio.mean(axis=1), sr, profile="faraldoEdmm")[0].key
    assert data["key"]["name"] == top.name != "C major"


async def test_genre_hint_changes_the_runner_up(fx, call_tool) -> None:
    path = str(fx.song_am)
    plain, _ = await call_tool("audio_analyze", {"path": path, "aspects": ["key"]})
    hinted, result = await call_tool(
        "audio_analyze", {"path": path, "aspects": ["key"], "genre_hint": "classical"}
    )
    assert not result.is_error, hinted
    assert plain["key_candidates"][1]["key"] == "C major"
    assert hinted["key_candidates"][1]["key"] != plain["key_candidates"][1]["key"]


async def test_chords_chroma_method_runs_the_standalone_detector(fx, call_tool) -> None:
    path = str(fx.song_am)
    base, _ = await call_tool("audio_analyze", {"path": path, "aspects": ["chords"]})
    nnls, result = await call_tool(
        "audio_analyze", {"path": path, "aspects": ["chords"], "chords_chroma_method": "nnls"}
    )
    assert not result.is_error, nnls
    audio, sr = sf.read(path, dtype="float32")
    expected = libsonare.detect_chords(audio.mean(axis=1), sr, chroma_method="nnls").chords
    assert nnls["chord_count"] == len(expected) != base["chord_count"]


async def test_chords_min_duration_drops_short_chords(fx, call_tool) -> None:
    args = {"path": str(fx.song_am), "aspects": ["chords"]}
    base, _ = await call_tool("audio_analyze", args)
    long_only, result = await call_tool("audio_analyze", {**args, "chords_min_duration_sec": 2.5})
    assert not result.is_error, long_only
    assert long_only["chord_count"] < base["chord_count"]


async def test_chords_functions_name_roman_numerals_and_functions(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_analyze",
        {"path": str(fx.song_am), "aspects": ["key", "chords"], "chords_functions": True},
    )
    assert not result.is_error, data
    assert data["key"]["name"] == "A minor"
    first = data["chords"][:4]
    assert [c["symbol"] for c in first] == ["Am", "F", "C", "G"]
    assert [c["roman"] for c in first] == ["i", "VI", "III", "VII"]
    assert [c["function"] for c in first] == ["tonic", "subdominant", "tonic", "dominant"]


async def test_hits_lists_percussive_events_on_the_beats(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_analyze", {"path": str(fx.clicks_120), "aspects": ["hits"], "detail": "full"}
    )
    assert not result.is_error, data
    assert data["hit_count"] >= 28
    first = data["hits"][0]
    assert set(first) >= {"time_sec", "bar", "beat", "strength", "end_sec", "peak_db"}
    assert first["time_sec"] == pytest.approx(0.5, abs=0.05)
    paged, _ = await call_tool(
        "audio_analyze",
        {"path": str(fx.clicks_120), "aspects": ["hits"], "list": "hits", "offset": 2, "limit": 3},
    )
    assert [h["time_sec"] for h in paged["hits"]] == [h["time_sec"] for h in data["hits"][2:5]]


# --- the new features and pitch detail ----------------------------------------------------

NEW_FEATURE_ROWS = {
    "chromaCqt": 12,
    "chromaCens": 12,
    "nnlsChroma": 12,
    "bassChroma": 12,
    "mfccDelta": 20,
    "spectralFlux": 1,
    "poly": 2,
    "onsetStrengthMulti": 3,
    "plp": 1,
    "fourierTempogram": 193,
    "cyclicTempogram": 60,
    "tempogramRatio": 5,
    "spectrum": 10,
}


@pytest.mark.parametrize("feature", sorted(NEW_FEATURE_ROWS))
async def test_features_new_feature_exports_its_matrix(feature, fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_features",
        {"path": str(fx.progression_c), "features": [feature], "aggregate": "export"},
    )
    assert not result.is_error, data
    (entry,) = data["files"]
    matrix = np.load(entry["path"])
    assert matrix.shape == tuple(entry["shape"])
    assert matrix.shape[0] == NEW_FEATURE_ROWS[feature]
    assert np.isfinite(matrix).all() and matrix.std() > 0


async def test_features_spectrum_bands_follow_the_signal(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_features", {"path": str(fx.sine_440), "features": ["spectrum"]}
    )
    assert not result.is_error, data
    levels = {r["row"]: r["mean"] for r in data["stats"]}
    assert max(levels, key=lambda row: levels[row]) == "band_250_hz"


async def test_features_tempogram_mode_changes_the_matrix(fx, call_tool) -> None:
    def load(mode: str | None):
        args: dict[str, Any] = {
            "path": str(fx.clicks_120),
            "features": ["tempogram"],
            "aggregate": "export",
        }
        if mode:
            args["tempogram_mode"] = mode
        return call_tool("audio_features", args)

    default, _ = await load(None)
    cosine, result = await load("cosine")
    assert not result.is_error, cosine
    again, _ = await load("autocorrelation")
    base = np.load(default["files"][0]["path"])
    assert np.allclose(base, np.load(again["files"][0]["path"]))
    assert not np.allclose(base, np.load(cosine["files"][0]["path"]))


async def test_pitch_note_detail_separates_vibrato_from_the_centre(call_tool, tmp_path) -> None:
    sr = 48000
    t = np.arange(sr * 2) / sr
    freq = 220.0 * 2 ** ((40 / 1200) * np.sin(2 * np.pi * 5.5 * t))
    tone = (0.5 * np.sin(2 * np.pi * np.cumsum(freq) / sr)).astype(np.float32)
    path = tmp_path / "vibrato.wav"
    sf.write(path, tone, sr, subtype="FLOAT")
    plain, _ = await call_tool("audio_pitch", {"path": str(path), "method": "yin"})
    data, result = await call_tool(
        "audio_pitch", {"path": str(path), "method": "yin", "note_pitch_detail": True}
    )
    assert not result.is_error, data
    assert "vibrato_extent_cents" not in plain["notes"][0]
    note = data["notes"][0]
    assert note["center_hz"] == pytest.approx(220.0, rel=0.02)
    assert note["vibrato_extent_cents"] > 15.0


async def test_loudness_playback_program_matches_integrated(fx, call_tool) -> None:
    data, result = await call_tool("audio_loudness", {"path": str(fx.song_am), "detail": "full"})
    assert not result.is_error, data
    levels = data["loudness"]
    assert levels["playback_program_lufs"] == pytest.approx(levels["integrated_lufs"], abs=0.1)
    assert levels["dynamic_range_db"] is not None


@pytest.mark.parametrize("tool", [t.name for t in _tools()])
async def test_budget_probe_stays_inside_the_budget(fx, call_tool, tool) -> None:
    definition = next(t for t in _tools() if t.name == tool)
    arguments: dict[str, Any] = definition.budget_probe(fx)
    text, result = await call_tool(tool, arguments)
    assert result.is_error is False, text
    body = next(b.text for b in result.content if getattr(b, "text", None) is not None)
    assert len(body) <= 20000


def _budget_record(data: dict[str, Any], field: str) -> dict[str, Any]:
    """The ``truncated`` record the response budget wrote for ``field``."""
    returned = len(data[field])
    return next(
        r for r in reversed(data["truncated"]) if r["field"] == field and r["returned"] == returned
    )


async def test_offset_seeds_only_the_named_list(fx, call_tool, monkeypatch) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_RESPONSE_CHARS", "4000")
    data, result = await call_tool(
        "audio_analyze",
        {
            "path": str(fx.song_3min),
            "aspects": ["beats", "chords"],
            "list": "chords",
            "offset": 100,
        },
    )
    assert not result.is_error, data
    beats = _budget_record(data, "beats")
    assert beats["next_offset"] == beats["returned"]


async def test_offset_of_a_single_paged_list_leaves_the_other_lists(
    fx, call_tool, monkeypatch
) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_RESPONSE_CHARS", "4000")
    data, result = await call_tool(
        "audio_pitch", {"path": str(fx.song_am), "resolution": "fine", "offset": 1}
    )
    assert not result.is_error, data
    series = _budget_record(data, "f0_series")
    assert series["next_offset"] == series["returned"]


@pytest.mark.parametrize("seconds", [0.05, 3.0])
async def test_tempo_of_silence_is_a_zero_confidence_primary(call_tool, tmp_path, seconds) -> None:
    silent = tmp_path / "silence.wav"
    sf.write(silent, np.zeros(int(48000 * seconds), dtype=np.float32), 48000, subtype="FLOAT")
    data, result = await call_tool("audio_analyze", {"path": str(silent), "aspects": ["tempo"]})
    assert result.is_error is False, data
    assert data["tempo"]["confidence"] == 0
    assert [c["relation"] for c in data["tempo"]["alternatives"]] == ["primary"]
    assert any("tempo confidence is 0.00" in w for w in data["warnings"])
