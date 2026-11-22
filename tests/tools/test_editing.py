"""audio_edit, audio_split and audio_generate over an in-memory MCP client.

Write-argument combinations of audio_edit (pairwise, strength 2), generated with coverwise:
  factors:
    format           = wav, flac, ogg, opus, mp3, aiff
    depth_or_quality = 16, 24, float32, q0.3, q0.8
    channels         = keep, mono, stereo   (a "channels" op; keep = no op)
    sample_rate      = keep, 44100, 48000
  constraints:
    IF format IN {ogg, opus, mp3} THEN depth_or_quality LIKE "q*"
    IF format IN {wav, aiff} THEN depth_or_quality IN {16, 24, float32}
    IF format = flac THEN depth_or_quality IN {16, 24}
    IF format = opus THEN sample_rate IN {keep, 48000}   (the input is 48 kHz, so keep is valid)
The 23 generated rows cover every valid pair of values (coverage 1.0).
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import audio_io, response
from libsonare_mcp.tools import editing, splitting
from libsonare_mcp.tools import generate as generate_tool

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.editing",
    "libsonare_mcp.tools.splitting",
    "libsonare_mcp.tools.generate",
)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the editing tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


# (format, depth_or_quality, channels, sample_rate)
PAIRWISE_ROWS = [
    ("flac", "16", "mono", "44100"),
    ("mp3", "q0.8", "stereo", "44100"),
    ("ogg", "q0.3", "mono", "keep"),
    ("aiff", "float32", "stereo", "keep"),
    ("wav", "float32", "keep", "44100"),
    ("ogg", "q0.8", "keep", "48000"),
    ("flac", "24", "keep", "keep"),
    ("aiff", "float32", "mono", "48000"),
    ("mp3", "q0.3", "keep", "44100"),
    ("opus", "q0.8", "mono", "keep"),
    ("opus", "q0.3", "keep", "48000"),
    ("wav", "24", "mono", "keep"),
    ("wav", "16", "stereo", "48000"),
    ("aiff", "16", "keep", "44100"),
    ("ogg", "q0.8", "keep", "44100"),
    ("mp3", "q0.3", "mono", "48000"),
    ("ogg", "q0.8", "stereo", "keep"),
    ("aiff", "24", "stereo", "44100"),
    ("ogg", "q0.3", "stereo", "44100"),
    ("opus", "q0.3", "stereo", "48000"),
    ("flac", "24", "stereo", "48000"),
    ("aiff", "16", "keep", "keep"),
    ("mp3", "q0.3", "stereo", "keep"),
]
SUBTYPES = {
    ("wav", "16"): "PCM_16",
    ("wav", "24"): "PCM_24",
    ("wav", "float32"): "FLOAT",
    ("aiff", "16"): "PCM_16",
    ("aiff", "24"): "PCM_24",
    ("aiff", "float32"): "FLOAT",
    ("flac", "16"): "PCM_16",
    ("flac", "24"): "PCM_24",
}
LOSSY_SUBTYPES = {"ogg": "VORBIS", "opus": "OPUS", "mp3": "MPEG_LAYER_III"}
CONTAINERS = {
    "wav": "WAV",
    "flac": "FLAC",
    "ogg": "OGG",
    "opus": "OGG",
    "mp3": "MP3",
    "aiff": "AIFF",
}


def read(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


def peak_frequency(data: np.ndarray, sr: int) -> float:
    spectrum = np.abs(np.fft.rfft(data * np.hanning(len(data))))
    return float(np.fft.rfftfreq(len(data), 1 / sr)[int(np.argmax(spectrum))])


def write_wav(path: Path, data: np.ndarray, sr: int = 48000) -> str:
    sf.write(path, np.asarray(data, np.float32).T, sr, subtype="FLOAT")
    return str(path)


# --- audio_edit: write arguments -------------------------------------------------------------


@pytest.mark.parametrize(("fmt", "dq", "channels", "rate"), PAIRWISE_ROWS)
async def test_edit_conversion_pairwise(fx, call_tool, fmt, dq, channels, rate) -> None:
    args: dict[str, Any] = {"path": str(fx.sine_440), "format": fmt, "ops": []}
    if dq.startswith("q"):
        args["quality"] = float(dq[1:])
    else:
        args["bit_depth"] = int(dq) if dq != "float32" else "float32"
    if channels != "keep":
        args["ops"] = [{"op": "channels", "to": channels}]
    if rate != "keep":
        args["sample_rate"] = int(rate)
    data, result = await call_tool("audio_edit", args)
    ok(result)
    path = data["files"][0]["path"]
    info = sf.info(path)
    assert info.format == CONTAINERS[fmt]
    assert info.subtype == SUBTYPES.get((fmt, dq), LOSSY_SUBTYPES.get(fmt))
    assert info.channels == (2 if channels == "stereo" else 1)
    assert info.samplerate == (48000 if rate == "keep" else int(rate))
    assert abs(info.duration - 3.0) < 0.1
    assert Path(path).name.startswith("sine_440.edit")


async def test_edit_conversion_defaults_to_input_format(fx, call_tool) -> None:
    data, result = await call_tool("audio_edit", {"path": str(fx.sine_440)})
    ok(result)
    assert data["files"][0]["path"].endswith("sine_440.edit.wav")
    assert data["applied"] == []
    assert sf.info(data["files"][0]["path"]).subtype == "FLOAT"


async def test_edit_auto_name_carries_op_summary(fx, call_tool) -> None:
    ops = [
        {"op": "trim", "start_sec": 0.5, "end_sec": 2.5},
        {"op": "fadeIn", "duration_sec": 0.2},
        {"op": "fadeOut", "duration_sec": 0.2},
    ]
    data, result = await call_tool(
        "audio_edit", {"path": str(fx.sine_440), "ops": ops, "format": "mp3"}
    )
    ok(result)
    assert Path(data["files"][0]["path"]).name == "sine_440.edit.trim-fade.mp3"


async def test_edit_dry_run_writes_nothing(fx, call_tool, output_dir) -> None:
    data, result = await call_tool(
        "audio_edit",
        {
            "path": str(fx.sine_440),
            "ops": [{"op": "gain", "gain_db": -6}],
            "format": "flac",
            "dry_run": True,
        },
    )
    ok(result)
    assert data["files"][0]["path"].endswith("sine_440.edit.gain.flac")
    assert not output_dir.exists() or not list(output_dir.iterdir())
    assert data["ops"] == [{"op": "gain", "gain_db": -6}]


async def test_edit_carries_tags_over(tmp_path, call_tool) -> None:
    source = tmp_path / "tagged.flac"
    with sf.SoundFile(str(source), "w", samplerate=48000, channels=1, format="FLAC") as handle:
        handle.title = "Etude"
        handle.artist = "Test"
        handle.write(np.zeros(4800, np.float32))
    data, result = await call_tool("audio_edit", {"path": str(source), "format": "ogg"})
    ok(result)
    with sf.SoundFile(data["files"][0]["path"]) as handle:
        assert handle.title == "Etude"
        assert handle.artist == "Test"


# --- audio_edit: ops -------------------------------------------------------------------------


async def run_ops(call_tool, path: Path, ops: list[dict[str, Any]], **extra: Any):
    data, result = await call_tool("audio_edit", {"path": str(path), "ops": ops, **extra})
    ok(result)
    out, sr = read(data["files"][0]["path"])
    return data, out, sr


async def test_trim_and_cut(fx, call_tool) -> None:
    _, out, sr = await run_ops(
        call_tool, fx.sine_440, [{"op": "trim", "start_sec": 0.5, "end_sec": 2.0}]
    )
    assert out.shape[1] / sr == pytest.approx(1.5, abs=1e-3)
    _, out, sr = await run_ops(
        call_tool, fx.sine_440, [{"op": "cut", "start_sec": 1.0, "end_sec": 1.5}]
    )
    assert out.shape[1] / sr == pytest.approx(2.5, abs=1e-3)


async def test_times_refer_to_the_audio_at_that_point(fx, call_tool) -> None:
    ops = [
        {"op": "trim", "start_sec": 0, "end_sec": 2.0},
        {"op": "trim", "start_sec": 1.0, "end_sec": 1.5},
    ]
    _, out, sr = await run_ops(call_tool, fx.sine_440, ops)
    assert out.shape[1] / sr == pytest.approx(0.5, abs=1e-3)
    ops = [
        {"op": "trim", "start_sec": 0, "end_sec": 2.0},
        {"op": "cut", "start_sec": 1.0, "end_sec": 2.5},
    ]
    _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "ops": ops})
    assert "past the end" in error_text(result)


async def test_fades_shape_the_edges(tmp_path, call_tool) -> None:
    ones = write_wav(tmp_path / "ones.wav", np.full((1, 48000), 0.5))
    ops = [
        {"op": "fadeIn", "duration_sec": 0.25, "curve": "linear"},
        {"op": "fadeOut", "duration_sec": 0.25, "curve": "equalPower"},
    ]
    _, out, _ = await run_ops(call_tool, Path(ones), ops, bit_depth="float32")
    assert out[0, 0] == pytest.approx(0.0, abs=1e-6)
    assert out[0, 6000] == pytest.approx(0.25, abs=1e-3)
    assert out[0, 24000] == pytest.approx(0.5, abs=1e-6)
    assert out[0, 36000 + 6000] == pytest.approx(0.5 * np.cos(0.5 * np.pi / 2), abs=2e-3)
    assert abs(out[0, -1]) < 1e-3


async def test_gain_and_normalize(fx, call_tool) -> None:
    _, out, _ = await run_ops(
        call_tool, fx.sine_440, [{"op": "gain", "gain_db": -6.0206}], bit_depth="float32"
    )
    assert np.max(np.abs(out)) == pytest.approx(0.25, abs=1e-3)
    _, out, _ = await run_ops(
        call_tool,
        fx.sine_440,
        [{"op": "normalize", "mode": "peak", "target_dbfs": -6.0}],
        bit_depth="float32",
    )
    assert 20 * np.log10(np.max(np.abs(out))) == pytest.approx(-6.0, abs=0.01)
    _, out, _ = await run_ops(
        call_tool,
        fx.sine_440,
        [{"op": "normalize", "mode": "rms", "target_dbfs": -20.0}],
        bit_depth="float32",
    )
    assert 20 * np.log10(np.sqrt(np.mean(out**2))) == pytest.approx(-20.0, abs=0.01)


async def test_normalize_lufs_measures_back(fx, call_tool) -> None:
    import libsonare

    _, out, sr = await run_ops(
        call_tool,
        fx.sine_440,
        [{"op": "normalize", "mode": "lufs", "target_lufs": -23}],
        bit_depth="float32",
    )
    lufs = libsonare.lufs_interleaved(
        np.ascontiguousarray(out.T).reshape(-1), 1, sr
    ).integrated_lufs
    assert lufs == pytest.approx(-23.0, abs=0.5)


async def test_resample_and_channel_ops(fx, call_tool) -> None:
    _, out, sr = await run_ops(call_tool, fx.sine_440, [{"op": "resample", "sample_rate": 24000}])
    assert sr == 24000
    assert out.shape[1] == pytest.approx(72000, abs=8)
    _, stereo, _ = await run_ops(call_tool, fx.sine_440, [{"op": "channels", "to": "stereo"}])
    assert stereo.shape[0] == 2 and np.allclose(stereo[0], stereo[1])


async def test_channel_routing(tmp_path, call_tool) -> None:
    left, right = np.full(4800, 0.2, np.float32), np.full(4800, -0.4, np.float32)
    source = Path(write_wav(tmp_path / "lr.wav", np.stack([left, right])))
    _, out, _ = await run_ops(
        call_tool, source, [{"op": "channels", "to": "swap"}], bit_depth="float32"
    )
    assert out[0, 0] == pytest.approx(-0.4) and out[1, 0] == pytest.approx(0.2)
    _, out, _ = await run_ops(
        call_tool, source, [{"op": "channels", "to": "right"}], bit_depth="float32"
    )
    assert out.shape[0] == 1 and out[0, 0] == pytest.approx(-0.4)
    _, out, _ = await run_ops(
        call_tool, source, [{"op": "channels", "to": "mono"}], bit_depth="float32"
    )
    assert out.shape[0] == 1 and out[0, 0] == pytest.approx(-0.1)


async def test_reverse_pad_repeat(tmp_path, call_tool) -> None:
    ramp = np.linspace(0, 1, 4800, dtype=np.float32).reshape(1, -1)
    source = Path(write_wav(tmp_path / "ramp.wav", ramp))
    _, out, _ = await run_ops(call_tool, source, [{"op": "reverse"}], bit_depth="float32")
    assert np.allclose(out[0], ramp[0, ::-1])
    _, out, _ = await run_ops(
        call_tool,
        source,
        [{"op": "pad", "before_sec": 0.1, "after_sec": 0.2}],
        bit_depth="float32",
    )
    assert out.shape[1] == 4800 + 4800 + 9600
    assert np.all(out[0, :4800] == 0) and np.all(out[0, -9600:] == 0)
    _, out, _ = await run_ops(
        call_tool, source, [{"op": "repeat", "play_count": 3}], bit_depth="float32"
    )
    assert out.shape[1] == 3 * 4800 and np.allclose(out[0, 4800:9600], ramp[0])


@pytest.mark.parametrize(
    ("op", "expected"),
    [
        (
            {"op": "pad", "before_sec": 3, "after_sec": 3},
            "pad would make the audio 7 s, over the 5 s limit. Pad less",
        ),
        (
            {"op": "repeat", "play_count": 6},
            "repeat x6 would make the audio 6 s, over the 5 s limit. Use a smaller play_count",
        ),
    ],
    ids=["pad", "repeat"],
)
async def test_growing_ops_are_refused_before_they_allocate(
    tmp_path, call_tool, monkeypatch, op, expected
) -> None:
    source = Path(write_wav(tmp_path / "one.wav", np.zeros((1, 48000), np.float32)))
    monkeypatch.setenv(audio_io.MAX_SECONDS_ENV, "5")
    _, result = await call_tool("audio_edit", {"path": str(source), "ops": [op]})
    assert expected in error_text(result)


async def test_trim_silence_and_dc_remove(tmp_path, call_tool) -> None:
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(24000) / 48000)
    padded = np.concatenate([np.zeros(24000), tone, np.zeros(24000)]).reshape(1, -1)
    source = Path(write_wav(tmp_path / "padded.wav", padded))
    _, out, _ = await run_ops(call_tool, source, [{"op": "trimSilence"}])
    assert abs(out.shape[1] - 24000) < 4096
    biased = Path(write_wav(tmp_path / "biased.wav", (tone + 0.2).reshape(1, -1)))
    data, out, _ = await run_ops(call_tool, biased, [{"op": "dcRemove"}], bit_depth="float32")
    assert abs(float(out.mean())) < 1e-4
    assert data["applied"][0]["offsets"][0] == pytest.approx(0.2, abs=0.01)


async def test_pitch_shift_semitones(fx, call_tool) -> None:
    data, out, sr = await run_ops(
        call_tool, fx.sine_440, [{"op": "pitchShift", "pitch_semitones": 12}]
    )
    assert out.shape[1] == pytest.approx(144000, abs=2048)
    assert peak_frequency(out[0, 24000:120000], sr) == pytest.approx(880, rel=0.02)
    assert data["applied"][0]["pitch_semitones"] == 12


async def test_pitch_shift_to_key_takes_the_shortest_move(fx, call_tool) -> None:
    data, _, _ = await run_ops(call_tool, fx.progression_c, [{"op": "pitchShift", "to_key": "G"}])
    step = data["applied"][0]
    assert step["detected_key"] == "C major"
    assert step["pitch_semitones"] == -5
    data, _, _ = await run_ops(
        call_tool, fx.progression_c, [{"op": "pitchShift", "to_key": "D major"}]
    )
    assert data["applied"][0]["pitch_semitones"] == 2


async def test_pitch_shift_reads_the_key_audio_analyze_reports(fx, call_tool) -> None:
    """song_am is A minor; the plain chroma ranking reads its relative major."""
    data, _, _ = await run_ops(
        call_tool, fx.song_am, [{"op": "pitchShift", "to_key": "B minor"}], bit_depth="float32"
    )
    step = data["applied"][0]
    assert (step["detected_key"], step["pitch_semitones"]) == ("A minor", 2)


async def test_stereo_pitch_shift_warns_about_phase(fx, call_tool) -> None:
    data, _, _ = await run_ops(
        call_tool,
        fx.progression_c,
        [
            {"op": "trim", "start_sec": 0, "end_sec": 3},
            {"op": "pitchShift", "pitch_semitones": 1},
        ],
    )
    assert any("phase" in w for w in data["warnings"])
    data, _, _ = await run_ops(call_tool, fx.sine_440, [{"op": "pitchShift", "pitch_semitones": 1}])
    assert not any("phase" in w for w in data.get("warnings", []))


async def test_time_stretch_targets(fx, call_tool) -> None:
    _, out, sr = await run_ops(call_tool, fx.sine_440, [{"op": "timeStretch", "speed_ratio": 2.0}])
    assert out.shape[1] / sr == pytest.approx(1.5, abs=0.1)
    _, out, sr = await run_ops(call_tool, fx.sine_440, [{"op": "timeStretch", "duration_sec": 6.0}])
    assert out.shape[1] / sr == pytest.approx(6.0, abs=0.1)
    data, out, sr = await run_ops(
        call_tool, fx.clicks_120, [{"op": "timeStretch", "tempo_bpm": 60}]
    )
    assert data["applied"][0]["detected_tempo_bpm"] == pytest.approx(120, abs=1.5)
    assert out.shape[1] / sr == pytest.approx(32.0, rel=0.03)


async def test_trim_silence_lufs_gated_ignores_a_noise_floor(tmp_path, call_tool) -> None:
    rng = np.random.default_rng(5)
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(24000) / 48000)
    floor = lambda n: rng.standard_normal(n) * 1e-3  # noqa: E731  (about -63 LUFS)
    padded = np.concatenate([floor(24000), tone, floor(24000)]).reshape(1, -1)
    source = Path(write_wav(tmp_path / "floor.wav", padded))
    _, peak, _ = await run_ops(
        call_tool, source, [{"op": "trimSilence", "threshold_db": -80}], bit_depth="float32"
    )
    assert peak.shape[1] > 60000
    data, gated, sr = await run_ops(
        call_tool,
        source,
        [{"op": "trimSilence", "mode": "lufsGated", "gate_lufs": -50}],
        bit_depth="float32",
    )
    # The gate measures 400 ms windows, so each edge lands up to one window out.
    assert 24000 <= gated.shape[1] < 50000
    assert data["applied"][0]["mode"] == "lufsGated"
    _, padded_out, _ = await run_ops(
        call_tool,
        source,
        [{"op": "trimSilence", "mode": "lufsGated", "gate_lufs": -50, "padding_sec": 0.1}],
        bit_depth="float32",
    )
    assert padded_out.shape[1] - gated.shape[1] == pytest.approx(2 * 0.1 * sr, abs=2)
    stereo = Path(write_wav(tmp_path / "floor2.wav", np.vstack([padded, padded])))
    _, both, _ = await run_ops(
        call_tool, stereo, [{"op": "trimSilence", "mode": "lufsGated", "gate_lufs": -50}]
    )
    assert both.shape[0] == 2 and abs(both.shape[1] - gated.shape[1]) < 100


async def test_trim_silence_knobs_follow_the_mode(fx, call_tool) -> None:
    for op, needle in (
        ({"op": "trimSilence", "gate_lufs": -50}, "gate_lufs"),
        ({"op": "trimSilence", "mode": "lufsGated", "threshold_db": -50}, "threshold_db"),
    ):
        _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "ops": [op]})
        assert needle in error_text(result)


async def test_channels_fold_surround_with_and_without_lfe(tmp_path, call_tool) -> None:
    six = np.zeros((6, 4800), np.float32)
    six[3] = 0.5
    source = Path(write_wav(tmp_path / "lfe.wav", six))
    _, dropped, _ = await run_ops(
        call_tool, source, [{"op": "channels", "to": "stereo"}], bit_depth="float32"
    )
    assert dropped.shape == (2, 4800) and not dropped.any()
    _, kept, _ = await run_ops(
        call_tool,
        source,
        [{"op": "channels", "to": "stereo", "include_lfe": True}],
        bit_depth="float32",
    )
    assert np.max(np.abs(kept)) == pytest.approx(0.354, abs=0.01)
    _, result = await call_tool(
        "audio_edit",
        {"path": str(source), "ops": [{"op": "channels", "to": "left", "include_lfe": True}]},
    )
    assert "include_lfe" in error_text(result)


async def test_move_region_relocates_a_note(tmp_path, call_tool) -> None:
    sr = 48000
    audio = np.zeros(2 * sr, np.float32)
    audio[sr // 2 : sr // 2 + 1000] = np.sin(np.arange(1000) * 0.3)
    source = Path(write_wav(tmp_path / "note.wav", audio.reshape(1, -1)))
    op = {"op": "moveRegion", "start_sec": 0.4, "end_sec": 0.7, "target_start_sec": 1.2}
    data, out, _ = await run_ops(call_tool, source, [op], bit_depth="float32")
    assert out.shape[1] == 2 * sr
    assert np.argmax(np.abs(out[0])) / sr == pytest.approx(1.3, abs=0.01)
    assert np.max(np.abs(out[0, :sr])) < 0.05
    assert data["applied"][0]["target_start_sec"] == 1.2
    _, result = await call_tool(
        "audio_edit", {"path": str(source), "ops": [{**op, "target_start_sec": 1.9}]}
    )
    assert "past the end" in error_text(result)


async def test_stretch_region_lengthens_only_that_region(tmp_path, call_tool) -> None:
    sr = 48000
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(2 * sr) / sr)
    source = Path(write_wav(tmp_path / "tone.wav", tone.reshape(1, -1)))
    op = {"op": "stretchRegion", "start_sec": 0.4, "end_sec": 0.7, "stretch_ratio": 2.0}
    _, out, _ = await run_ops(call_tool, source, [op], bit_depth="float32")
    assert out.shape[1] / sr == pytest.approx(2.3, abs=0.02)
    assert peak_frequency(out[0, sr : sr + 24000], sr) == pytest.approx(440, abs=10)


async def test_rearrange_rebuilds_from_slices(tmp_path, call_tool) -> None:
    sr = 48000
    t = np.arange(sr) / sr
    halves = np.concatenate([np.sin(2 * np.pi * 440 * t), np.sin(2 * np.pi * 880 * t)]) * 0.5
    source = Path(write_wav(tmp_path / "halves.wav", np.vstack([halves, halves])))
    ops = [
        {
            "op": "rearrange",
            "intervals": [
                {"start_sec": 1.0, "end_sec": 2.0},
                {"start_sec": 0.0, "end_sec": 1.0},
                {"start_sec": 0.0, "end_sec": 0.5},
            ],
            "align_zeros": False,
        }
    ]
    data, out, _ = await run_ops(call_tool, source, ops, bit_depth="float32")
    assert out.shape == (2, 2.5 * sr)
    assert np.array_equal(out[0], out[1])
    assert peak_frequency(out[0, :sr], sr) == pytest.approx(880, abs=2)
    assert peak_frequency(out[0, sr : 2 * sr], sr) == pytest.approx(440, abs=2)
    assert data["applied"][0]["interval_count"] == 3
    snapped = [{**ops[0], "align_zeros": True}]
    _, out, _ = await run_ops(call_tool, source, snapped, bit_depth="float32")
    assert abs(out.shape[1] - 2.5 * sr) < 200
    _, result = await call_tool(
        "audio_edit",
        {
            "path": str(source),
            "ops": [{"op": "rearrange", "intervals": [{"start_sec": 1, "end_sec": 9}]}],
        },
    )
    assert "past the end" in error_text(result)


def hit_track(path: Path, sr: int = 48000) -> str:
    rng = np.random.default_rng(1)
    audio = np.zeros(3 * sr, np.float32)
    for i in range(1, 6):
        audio[i * sr // 2 : i * sr // 2 + 200] = rng.standard_normal(200) * 0.8
    return write_wav(path, audio.reshape(1, -1))


def burst_rms(data: np.ndarray, at: int) -> float:
    return float(np.sqrt(np.mean(data[0, at : at + 200] ** 2)))


async def test_edit_hits_mutes_levels_and_moves_individual_hits(tmp_path, call_tool) -> None:
    sr = 48000
    source = Path(hit_track(tmp_path / "hits.wav"))
    original, _ = read(str(source))
    ops = [
        {
            "op": "editHits",
            "hits": [
                {"hit": 2, "muted": True},
                {"hit": 3, "gain_db": -12},
                {"hit": 1, "time_offset_sec": 0.1},
            ],
        }
    ]
    data, out, _ = await run_ops(call_tool, source, ops, bit_depth="float32")
    assert out.shape == original.shape
    assert burst_rms(out, sr) < 0.1 * burst_rms(original, sr // 2 * 2)
    assert burst_rms(out, sr // 2) < 0.1 * burst_rms(original, sr // 2)
    assert burst_rms(out, sr // 2 + 4800) > 0.5 * burst_rms(original, sr // 2)
    ratio = burst_rms(out, 3 * sr // 2) / burst_rms(original, 3 * sr // 2)
    assert ratio == pytest.approx(0.25, abs=0.08)
    assert burst_rms(out, 2 * sr) == pytest.approx(burst_rms(original, 2 * sr), rel=0.1)
    assert data["applied"][0]["detected_hit_count"] == 5
    _, result = await call_tool(
        "audio_edit",
        {"path": str(source), "ops": [{"op": "editHits", "hits": [{"hit": 9, "muted": True}]}]},
    )
    assert "5 percussive hits" in error_text(result)


@pytest.mark.parametrize(
    ("returned_edit", "input_edit"),
    [
        ({}, {}),
        ({"time_offset_samples": 4800, "gain_db": -6.0}, {"time_offset_sec": 0.1, "gain_db": -6.0}),
    ],
    ids=["identity", "moved_and_quieter"],
)
def test_a_hit_renders_the_same_from_its_bounds_and_edit(
    tmp_path, returned_edit: dict[str, Any], input_edit: dict[str, Any]
) -> None:
    """editHits rebuilds a detected hit from its bounds and edit; the other fields do not matter."""
    sr = 48000
    audio = read(hit_track(tmp_path / "hits.wav"))[0][0]
    events = libsonare.extract_percussive_events(audio, sr)
    hit = events[1]
    returned: list[libsonare.PercussiveEvent] = [*events]
    returned[1] = libsonare.PercussiveEvent(
        hit.onset_sample,
        hit.offset_sample,
        hit.strength,
        hit.peak_amplitude,
        hit.percussive_ratio,
        libsonare.PercussiveEventEdit(**returned_edit),
    )
    rebuilt: list[libsonare.PercussiveEvent | libsonare.PercussiveEventInput] = [*events]
    rebuilt[1] = libsonare.PercussiveEventInput(
        onset_sample=hit.onset_sample,
        offset_sample=hit.offset_sample,
        edit=libsonare.PercussiveEventEditInput(**input_edit),
    )
    a = np.asarray(libsonare.render_percussive_events(audio, sr, returned))
    b = np.asarray(libsonare.render_percussive_events(audio, sr, rebuilt))
    assert np.max(np.abs(a - b)) <= 1e-6


async def test_spectral_edit_changes_only_the_rectangle(tmp_path, call_tool) -> None:
    sr = 48000
    t = np.arange(2 * sr) / sr
    mix = 0.3 * np.sin(2 * np.pi * 440 * t) + 0.3 * np.sin(2 * np.pi * 2000 * t)
    source = Path(write_wav(tmp_path / "mix.wav", mix.reshape(1, -1)))

    def band(data: np.ndarray, low: float, high: float, start: float, end: float) -> float:
        seg = data[0, int(start * sr) : int(end * sr)]
        freqs = np.fft.rfftfreq(len(seg), 1 / sr)
        return float(np.abs(np.fft.rfft(seg))[(freqs > low) & (freqs < high)].max())

    original, _ = read(str(source))
    region = {
        "op": "spectralEdit",
        "start_sec": 0.5,
        "end_sec": 1.5,
        "low_hz": 1500,
        "high_hz": 2500,
        "mode": "mute",
    }
    data, out, _ = await run_ops(call_tool, source, [region], bit_depth="float32")
    assert out.shape == original.shape
    assert band(out, 1500, 2500, 0.5, 1.5) < 0.01 * band(original, 1500, 2500, 0.5, 1.5)
    assert band(out, 400, 480, 0.5, 1.5) == pytest.approx(
        band(original, 400, 480, 0.5, 1.5), rel=0.02
    )
    assert band(out, 1500, 2500, 1.6, 2.0) == pytest.approx(
        band(original, 1500, 2500, 1.6, 2.0), rel=0.02
    )
    assert data["applied"][0]["mode"] == "mute"
    soft = {**region, "mode": "attenuate", "gain_db": -12, "window": "hamming"}
    del soft["mode"]
    _, out, _ = await run_ops(
        call_tool, source, [{**soft, "mode": "attenuate"}], bit_depth="float32"
    )
    ratio = band(out, 1500, 2500, 0.5, 1.5) / band(original, 1500, 2500, 0.5, 1.5)
    assert ratio == pytest.approx(0.25, abs=0.03)


@pytest.mark.parametrize(
    ("change", "needle"),
    [
        ({"high_hz": 30000}, "Nyquist"),
        ({"low_hz": 3000}, "high_hz"),
        ({"gain_db": -6}, "gain_db"),
        ({"end_sec": 9}, "past the end"),
    ],
)
async def test_spectral_edit_rejects(fx, call_tool, change, needle) -> None:
    op = {
        "op": "spectralEdit",
        "start_sec": 0.5,
        "end_sec": 1.5,
        "low_hz": 1000,
        "high_hz": 2000,
        "mode": "mute",
        **change,
    }
    _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "ops": [op]})
    assert needle in error_text(result)


# --- audio_edit: rejections ------------------------------------------------------------------


@pytest.mark.parametrize(
    ("ops", "needle"),
    [
        ([{"op": "trim", "start_sec": 1.0, "end_sec": 9.0}], "past the end"),
        ([{"op": "trim", "start_sec": 2.0, "end_sec": 1.0}], "greater than start_sec"),
        ([{"op": "trim", "start_sec": "0:01", "end_sec": 2.0}], "start_sec"),
        ([{"op": "cut", "start_sec": 0, "end_sec": 3.0}], "whole audio"),
        ([{"op": "fadeIn", "duration_sec": 4.0}], "longer than the audio"),
        ([{"op": "pitchShift"}], "exactly one of"),
        ([{"op": "pitchShift", "pitch_semitones": 1, "to_key": "C"}], "exactly one of"),
        ([{"op": "pitchShift", "to_key": "H major"}], "not a key"),
        ([{"op": "timeStretch", "speed_ratio": 2, "tempo_bpm": 90}], "exactly one of"),
        ([{"op": "timeStretch", "duration_sec": 100}], "outside"),
        ([{"op": "channels", "to": "swap"}], "needs a stereo file"),
        ([{"op": "gain", "gain_db": 100}], "gain_db"),
        ([{"op": "fade_in", "duration_sec": 1}], "fade_in"),
        ([{"op": "normalize", "mode": "lufs", "target_dbfs": -3}], "target_lufs"),
        ([{"op": "normalize", "mode": "peak", "target_lufs": -3}], "target_dbfs"),
        ([{"op": "sepia"}], "sepia"),
        ([{"op": "trim", "start_sec": 0, "end_sec": 1, "extra": 1}], "extra"),
        ([{"op": "pad"}], "before_sec"),
    ],
)
async def test_edit_rejects(fx, call_tool, ops, needle) -> None:
    _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "ops": ops})
    assert needle in error_text(result)


async def test_edit_rejects_write_argument_conflicts(fx, call_tool) -> None:
    for extra in ({"bit_depth": 16, "quality": 0.5}, {"format": "mp3", "bit_depth": 16}):
        _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), **extra})
        assert result.is_error is True
    _, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "bit_depth": 16.0})
    assert result.is_error is True
    _, result = await call_tool(
        "audio_edit", {"path": str(fx.sine_440), "format": "opus", "sample_rate": 44100}
    )
    assert result.is_error is True


async def test_edit_refuses_to_overwrite(fx, call_tool, tmp_path) -> None:
    target = tmp_path / "out.wav"
    args = {"path": str(fx.sine_440), "output": str(target)}
    _, first = await call_tool("audio_edit", args)
    ok(first)
    _, second = await call_tool("audio_edit", args)
    assert "overwrite" in error_text(second)
    _, third = await call_tool("audio_edit", {**args, "overwrite": True})
    ok(third)


async def test_edit_missing_file(call_tool) -> None:
    _, result = await call_tool("audio_edit", {"path": "/nonexistent/none.wav"})
    assert result.is_error is True


# --- audio_split -----------------------------------------------------------------------------


def part_frames(data: dict[str, Any]) -> list[int]:
    return [sf.info(f["path"]).frames for f in data["files"]]


async def test_split_by_times(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_split", {"path": str(fx.sine_440), "by": "times", "times_sec": [1.0, 2.0]}
    )
    ok(result)
    names = [Path(f["path"]).name for f in data["files"]]
    assert names == [f"sine_440.split.00{i}.wav" for i in (1, 2, 3)]
    assert part_frames(data) == [48000, 48000, 48000]
    assert [p["start_sec"] for p in data["parts"]] == [0.0, 1.0, 2.0]


async def test_split_by_silence(tmp_path, call_tool) -> None:
    tone = 0.5 * np.sin(2 * np.pi * 440 * np.arange(24000) / 48000)
    gap = np.zeros(48000)
    source = write_wav(
        tmp_path / "takes.wav", np.concatenate([tone, gap, tone, gap, tone]).reshape(1, -1)
    )
    data, result = await call_tool("audio_split", {"path": source, "by": "silence", "top_db": 40})
    ok(result)
    assert len(data["files"]) == 3
    assert all(abs(n - 24000) < 4096 for n in part_frames(data))


async def test_split_by_sections_keeps_all_audio(fx, call_tool) -> None:
    data, result = await call_tool("audio_split", {"path": str(fx.progression_c), "by": "sections"})
    ok(result)
    assert len(data["files"]) >= 2
    assert sum(part_frames(data)) == sf.info(str(fx.progression_c)).frames


async def test_split_by_bars_and_beats(fx, call_tool) -> None:
    total = sf.info(str(fx.clicks_120)).frames
    # 120 BPM: a beat is 0.5 s. The detector may miss the first click, so the beat count is
    # not asserted; the grid spacing and the trailing-remainder rule are.
    for every in (8, 12):
        data, result = await call_tool(
            "audio_split",
            {
                "path": str(fx.clicks_120),
                "by": "beats",
                "every_count": every,
                "prefix": f"b{every}",
            },
        )
        ok(result)
        durations = [p["duration_sec"] for p in data["parts"]]
        assert len(durations) >= 2
        assert sum(part_frames(data)) == total
        # The first file ends on the grid; none but the first may be shorter than `every` beats.
        assert all(d >= every * 0.5 - 0.15 for d in durations[1:])
        assert all(d == pytest.approx(every * 0.5, abs=0.15) for d in durations[1:-1])
    data, result = await call_tool(
        "audio_split",
        {"path": str(fx.clicks_120), "by": "bars", "every_count": 2, "prefix": "bars"},
    )
    ok(result)
    assert len(data["files"]) >= 2
    assert sum(part_frames(data)) == total


async def test_split_warns_on_low_meter_confidence(fx, call_tool, monkeypatch) -> None:
    import dataclasses

    import libsonare

    from libsonare_mcp.core import cache

    real = libsonare.analyze
    calls: list[int] = []

    def weak(*args: Any, **kwargs: Any) -> Any:
        calls.append(1)
        result = real(*args, **kwargs)
        meter = dataclasses.replace(result.time_signature, confidence=0.2)
        return dataclasses.replace(result, time_signature=meter)

    cache.reset()
    monkeypatch.setattr(libsonare, "analyze", weak)
    data, result = await call_tool(
        "audio_split",
        {"path": str(fx.clicks_120), "by": "beats", "every_count": 8, "dry_run": True},
    )
    ok(result)
    assert calls
    assert any("meter confidence is 0.20" in w for w in data["warnings"])


async def test_split_is_all_or_nothing(fx, call_tool, output_dir) -> None:
    args = {"path": str(fx.sine_440), "by": "times", "times_sec": [1.0, 2.0]}
    _, first = await call_tool("audio_split", args)
    ok(first)
    before = sorted(p.name for p in output_dir.iterdir())
    _, second = await call_tool("audio_split", args)
    assert "overwrite" in error_text(second).lower() or "exist" in error_text(second).lower()
    assert sorted(p.name for p in output_dir.iterdir()) == before


async def test_split_dry_run_and_prefix(fx, call_tool, output_dir, tmp_path) -> None:
    out = tmp_path / "parts"
    data, result = await call_tool(
        "audio_split",
        {
            "path": str(fx.sine_440),
            "by": "times",
            "times_sec": [1.5],
            "output_dir": str(out),
            "prefix": "take",
            "dry_run": True,
        },
    )
    ok(result)
    assert [Path(f["path"]).name for f in data["files"]] == [
        "take.split.001.wav",
        "take.split.002.wav",
    ]
    assert not out.exists()


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ({"by": "times"}, "needs 'times_sec'"),
        ({"by": "times", "times_sec": [9.0]}, "not inside"),
        ({"by": "times", "times_sec": [2.0, 1.0]}, "increasing"),
        ({"by": "times", "times_sec": [0]}, "greater than 0"),
        ({"by": "times", "times_sec": ["0:01"]}, "times_sec"),
        ({"by": "silence", "times_sec": [1.0]}, "applies only"),
        ({"by": "bars", "top_db": 30}, "applies only"),
        ({"by": "beats", "from_bar": 2}, "applies only"),
        ({"by": "bars", "from_bar": 999}, "past the last"),
        ({"by": "beats", "every_count": 500}, "not enough"),
        ({"by": "silence", "top_db": 0}, "top_db"),
    ],
)
async def test_split_rejects(fx, call_tool, extra, needle) -> None:
    path = fx.clicks_120 if extra["by"] in ("bars", "beats") else fx.sine_440
    _, result = await call_tool("audio_split", {"path": str(path), **extra})
    assert needle in error_text(result)


def take_file(path: Path, spans: list[tuple[float, float]], seconds: float, sr: int = 22050) -> str:
    audio = np.zeros(round(seconds * sr), np.float32)
    rng = np.random.default_rng(len(spans))
    for start, end in spans:
        first, last = round(start * sr), round(end * sr)
        audio[first:last] = rng.standard_normal(last - first).astype(np.float32) * 0.3
    return write_wav(path, audio.reshape(1, -1), sr)


async def test_split_takes_are_cut_at_their_common_silences(tmp_path, call_tool) -> None:
    sr = 22050
    first = take_file(tmp_path / "a.wav", [(0.5, 2.0), (3.0, 5.5)], 6.0)
    second = take_file(tmp_path / "b.wav", [(0.8, 2.2), (3.2, 5.0)], 5.0)
    data, result = await call_tool(
        "audio_split", {"paths": [first, second], "by": "silence", "top_db": 40}
    )
    ok(result)
    assert len(data["parts"]) == 2 and len(data["files"]) == 4
    names = [Path(f["path"]).name for f in data["files"]]
    assert names[0] == "a.split.001-take1.wav" and names[1] == "a.split.001-take2.wav"
    assert [p["start_sec"] for p in data["parts"]] == pytest.approx([0.464, 2.972], abs=0.01)
    one_a, one_b = (sf.read(f["path"])[0] for f in data["files"][:2])
    assert len(one_a) == len(one_b)
    assert len(one_a) == pytest.approx(data["parts"][0]["duration_sec"] * sr, abs=sr / 1000)
    assert set(data["silence"]) == {
        "silence_ceiling_db",
        "max_signal_interval_count",
        "min_signal_interval_count",
    }
    assert data["silence"]["max_signal_interval_count"] == 2


async def test_split_takes_rejects(tmp_path, call_tool) -> None:
    low = take_file(tmp_path / "low.wav", [(0.2, 1.0)], 2.0, 22050)
    high = take_file(tmp_path / "high.wav", [(0.2, 1.0)], 2.0, 44100)
    _, result = await call_tool("audio_split", {"paths": [low, high], "by": "silence"})
    assert "Hz" in error_text(result) and "resample" in error_text(result)
    for args, needle in (
        ({"paths": [low, low], "by": "times", "times_sec": [1]}, "by='silence'"),
        ({"path": low, "paths": [low, low], "by": "silence"}, "exactly one"),
        ({"by": "silence"}, "exactly one"),
        ({"paths": [low], "by": "silence"}, "paths"),
    ):
        _, result = await call_tool("audio_split", args)
        assert needle in error_text(result)


# --- audio_generate --------------------------------------------------------------------------


async def generate(call_tool, **args: Any):
    data, result = await call_tool("audio_generate", {"detail": "full", **args})
    ok(result)
    return data, *read(data["files"][0]["path"])


async def test_generate_tone(call_tool) -> None:
    data, out, sr = await generate(
        call_tool,
        kind="tone",
        duration_sec=1.0,
        frequency_hz=1000,
        amplitude=0.4,
        bit_depth="float32",
    )
    assert sr == 48000 and out.shape == (1, 48000)
    assert peak_frequency(out[0], sr) == pytest.approx(1000, abs=2)
    assert np.max(np.abs(out)) == pytest.approx(0.4, abs=0.01)
    assert Path(data["files"][0]["path"]).name == "tone.generate.wav"


async def test_generate_chirp_sweeps_up(call_tool) -> None:
    _, out, sr = await generate(
        call_tool, kind="chirp", duration_sec=2.0, fmin_hz=200, fmax_hz=4000, linear=True
    )
    first = peak_frequency(out[0, : sr // 4], sr)
    last = peak_frequency(out[0, -sr // 4 :], sr)
    assert first < 1500 < last


async def test_generate_noise_is_seeded_and_colored(call_tool) -> None:
    _, a, sr = await generate(
        call_tool, kind="noise", duration_sec=1.0, seed=7, bit_depth="float32"
    )
    _, b, _ = await generate(call_tool, kind="noise", duration_sec=1.0, seed=7, bit_depth="float32")
    _, c, _ = await generate(call_tool, kind="noise", duration_sec=1.0, seed=8, bit_depth="float32")
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    _, pink, _ = await generate(
        call_tool, kind="noise", duration_sec=2.0, color="pink", seed=1, bit_depth="float32"
    )
    spectrum = np.abs(np.fft.rfft(pink[0])) ** 2
    freqs = np.fft.rfftfreq(pink.shape[1], 1 / sr)
    low = spectrum[(freqs > 100) & (freqs < 200)].mean()
    high = spectrum[(freqs > 3200) & (freqs < 6400)].mean()
    # Pink noise falls 3 dB per octave: 5 octaves between the bands.
    assert 10 * np.log10(low / high) == pytest.approx(15, abs=3)


async def test_generate_click_accents_downbeats(call_tool) -> None:
    data, out, sr = await generate(
        call_tool,
        kind="click",
        tempo_bpm=120,
        bar_count=2,
        accent_db=6,
        bit_depth="float32",
    )
    assert out.shape[1] / sr == pytest.approx(4.0, abs=1e-3)
    beat = sr // 2
    peaks = [float(np.max(np.abs(out[0, i * beat : i * beat + 2400]))) for i in range(8)]
    assert peaks[0] / peaks[1] == pytest.approx(2.0, rel=0.05)
    assert peaks[4] / peaks[5] == pytest.approx(2.0, rel=0.05)
    assert peaks[1] == pytest.approx(peaks[2], rel=0.05)
    assert data["signal"]["beat_count"] == 8
    assert data["signal"]["time_signature"] == {"numerator": 4, "denominator": 4}


async def test_generate_click_follows_the_beat_unit(call_tool) -> None:
    data, out, sr = await generate(
        call_tool,
        kind="click",
        tempo_bpm=120,
        time_signature={"numerator": 6, "denominator": 8},
        bar_count=1,
        bit_depth="float32",
    )
    # 6/8 at 120 quarter notes per minute: six eighth-note clicks, 0.25 s apart.
    assert out.shape[1] / sr == pytest.approx(1.5, abs=1e-3)
    eighth = sr // 4
    peaks = [float(np.max(np.abs(out[0, i * eighth : i * eighth + 2400]))) for i in range(6)]
    assert min(peaks) > 0 and peaks[0] / peaks[1] == pytest.approx(2.0, rel=0.05)
    assert data["signal"]["beat_count"] == 6


async def test_generate_silence_and_room_impulse_response(call_tool) -> None:
    _, out, _ = await generate(
        call_tool, kind="silence", duration_sec=0.5, sample_rate=44100, bit_depth="float32"
    )
    assert out.shape == (1, 22050) and not out.any()
    data, ir, sr = await generate(
        call_tool,
        kind="roomIr",
        length_m=6,
        width_m=4,
        height_m=3,
        absorption=0.3,
        seed=2,
        bit_depth="float32",
    )
    assert ir.shape[1] > 1000 and sr == 48000
    assert data["signal"]["room_m"] == [6.0, 4.0, 3.0]
    _, trimmed, _ = await generate(
        call_tool, kind="roomIr", duration_sec=0.1, output=None, bit_depth="float32"
    )
    assert trimmed.shape[1] == 4800


def high_to_low_db(ir: np.ndarray, sr: int) -> float:
    power = np.abs(np.fft.rfft(ir[0])) ** 2
    freqs = np.fft.rfftfreq(ir.shape[1], 1 / sr)
    return float(10 * np.log10(power[freqs > 4000].sum() / power[freqs < 500].sum()))


async def test_generate_room_material_preset_absorbs_highs(call_tool) -> None:
    common = {"kind": "roomIr", "duration_sec": 1.0, "seed": 1, "bit_depth": "float32"}
    bare, plain, sr = await generate(call_tool, **common)
    data, carpet, _ = await generate(call_tool, **common, material_preset="carpet")
    assert (
        data["signal"]["material_preset"] == "carpet"
        and bare["signal"]["material_preset"] == "none"
    )
    assert high_to_low_db(plain, sr) - high_to_low_db(carpet, sr) > 10


async def test_generate_room_like_a_recording_takes_the_measured_room(tmp_path, call_tool) -> None:
    sr = 48000
    rng = np.random.default_rng(3)
    dry = np.zeros(sr * 6)
    for start in (0.2, 1.6, 3.0, 4.4):
        dry[int(start * sr) : int(start * sr) + sr // 2] = rng.standard_normal(sr // 2) * 0.3
    rir = np.asarray(libsonare.synthesize_rir(sample_rate=sr, absorption=0.05, seed=1).rir)
    size = len(dry) + len(rir)
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(rir, size), size)[: len(dry)]
    source = write_wav(tmp_path / "wet.wav", (wet / np.max(np.abs(wet)) * 0.5).reshape(1, -1))
    estimate = libsonare.estimate_room(read(source)[0][0], sr)
    data, ir, _ = await generate(call_tool, kind="roomIr", like=source, bit_depth="float32")
    assert data["signal"]["room_m"] == pytest.approx(
        [estimate.length_m, estimate.width_m, estimate.height_m], abs=1e-2
    )
    assert data["signal"]["room_m"] != [7.0, 5.0, 3.0] and ir.shape[1] > 1000
    _, result = await call_tool("audio_generate", {"kind": "roomIr", "like": source, "length_m": 5})
    assert "length_m" in error_text(result)


async def test_generate_room_ir_like_a_silent_take_is_refused(tmp_path, call_tool) -> None:
    source = write_wav(tmp_path / "silence.wav", np.zeros((1, 48000)))
    _, result = await call_tool("audio_generate", {"kind": "roomIr", "like": source})
    assert result.is_error
    text = error_text(result)
    assert "no measurable dimensions" in text and '"like"' in text


@pytest.mark.parametrize("feature", ["stft", "mel", "mfcc", "cqt", "vqt"])
async def test_generate_from_features_rebuilds_the_tone(tmp_path, call_tool, feature) -> None:
    sr = 22050
    tone = (0.5 * np.sin(2 * np.pi * 440 * np.arange(2 * sr) / sr)).astype(np.float32)
    matrix = {
        "stft": lambda: libsonare.stft(tone, sr).magnitude,
        "mel": lambda: libsonare.mel_spectrogram(tone, sr).power,
        "mfcc": lambda: libsonare.mfcc(tone, sr).coefficients,
        "cqt": lambda: libsonare.cqt(tone, sr).magnitude,
        "vqt": lambda: libsonare.vqt(tone, sr).magnitude,
    }[feature]()
    path = tmp_path / f"{feature}.npy"
    np.save(path, np.asarray(matrix, np.float32))
    data, out, rate = await generate(
        call_tool,
        kind="fromFeatures",
        features_path=str(path),
        feature_kind=feature,
        sample_rate=sr,
        bit_depth="float32",
    )
    assert rate == sr and out.shape[1] == pytest.approx(2 * sr, abs=1024)
    # cqt, vqt and mfcc keep about a semitone of resolution.
    tolerance = 5 if feature in ("stft", "mel") else 40
    assert peak_frequency(out[0, sr // 2 : sr // 2 + sr], sr) == pytest.approx(440, abs=tolerance)
    assert data["signal"]["feature_kind"] == feature


async def test_generate_from_features_rejects(tmp_path, call_tool) -> None:
    good = tmp_path / "ok.npy"
    np.save(good, np.ones((1025, 10), np.float32))
    flat = tmp_path / "flat.npy"
    np.save(flat, np.ones(10, np.float32))
    text = tmp_path / "ok.csv"
    text.write_text("1,2\n")
    base = {"kind": "fromFeatures", "feature_kind": "stft"}
    for args, needle in (
        ({**base, "features_path": str(flat)}, "2-D"),
        ({**base, "features_path": str(text)}, ".npy"),
        ({**base}, "features_path"),
        ({**base, "features_path": str(good), "duration_sec": 1}, "duration_sec"),
        ({**base, "features_path": str(good), "gamma": 0.5}, "gamma"),
        ({**base, "features_path": str(tmp_path / "none.npy")}, "no such file"),
    ):
        _, result = await call_tool("audio_generate", args)
        assert needle in error_text(result)


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        ({"kind": "tone"}, "needs 'duration_sec'"),
        ({"kind": "click"}, "needs 'bar_count' or 'duration_sec'"),
        (
            {"kind": "click", "tempo_bpm": 20, "bar_count": 10000},
            "10000 bars of 4/4 at 20 BPM last 120000 s, over the 600 s limit",
        ),
        ({"kind": "tone", "duration_sec": 1, "frequency_hz": 30000}, "Nyquist"),
        ({"kind": "chirp", "duration_sec": 1, "fmin_hz": 5000, "fmax_hz": 100}, "below fmax_hz"),
        ({"kind": "tone", "duration_sec": 1, "tempo_bpm": 100}, "applies only to kind click"),
        ({"kind": "noise", "duration_sec": 1, "seed": 2**32}, "seed"),
        ({"kind": "roomIr", "length_m": 5, "source": [9, 1, 1]}, "inside the room"),
        ({"kind": "roomIr", "absorption": 1.0}, "absorption"),
        ({"kind": "tone", "duration_sec": 1, "format": "opus", "sample_rate": 44100}, "opus"),
        ({"kind": "tone", "duration_sec": 10000}, "duration_sec"),
    ],
)
async def test_generate_rejects(call_tool, args, needle) -> None:
    _, result = await call_tool("audio_generate", args)
    assert needle in error_text(result)


# --- response budget -------------------------------------------------------------------------


@pytest.mark.parametrize(
    "tool", [*editing.tools(), *splitting.tools(), *generate_tool.tools()], ids=lambda t: t.name
)
async def test_budget_probe_fits(fx, call_tool, tool) -> None:
    _, result = await call_tool(tool.name, tool.budget_probe(fx))
    ok(result)
    text = result.content[0].text
    assert len(text) <= response.max_chars()
    assert len(text) <= 20000


def test_tool_names_and_metadata() -> None:
    tools = [*editing.tools(), *splitting.tools(), *generate_tool.tools()]
    assert [t.name for t in tools] == ["audio_edit", "audio_split", "audio_generate"]
    assert tools[0].title == "Convert or edit audio"
    assert all(t.read_only is False for t in tools)


async def test_detail_levels_add_the_input_and_signal_facts(fx, call_tool) -> None:
    concise, result = await call_tool("audio_edit", {"path": str(fx.sine_440)})
    ok(result)
    full, result = await call_tool("audio_edit", {"path": str(fx.sine_440), "detail": "full"})
    ok(result)
    assert "input" not in concise
    assert full["input"]["duration_sec"] == pytest.approx(3.0, abs=0.05)
    assert full["input"]["channel_count"] == 1
    data, result = await call_tool("audio_generate", {"kind": "tone", "duration_sec": 0.1})
    ok(result)
    assert data["signal"] == {"kind": "tone"}


async def test_split_reads_beats_from_the_shared_full_analysis(
    fx, tmp_path, call_tool, monkeypatch
) -> None:
    from libsonare_mcp.core import leadsheet

    calls: list[int] = []
    real = leadsheet.full_analysis

    def counted(mono: Any, sample_rate: int, **options: Any) -> Any:
        calls.append(sample_rate)
        return real(mono, sample_rate, **options)

    monkeypatch.setattr(leadsheet, "full_analysis", counted)
    source = tmp_path / "song.wav"
    source.write_bytes(fx.song_am.read_bytes())
    _, result = await call_tool("audio_split", {"path": str(source), "by": "beats"})
    ok(result)
    assert len(calls) == 1


# The tool scales its default source and listener positions to the room itself only because
# it reports them and the library does not return the placement it resolves for omitted
# ones. Once the library returns that placement, report it, delete the scaling and this test.
@pytest.mark.parametrize(
    "room_m", [(7.0, 5.0, 3.0), (12.0, 8.0, 4.0), (9.0, 3.5, 2.7), (2.5, 2.0, 2.2)]
)
def test_room_default_positions_follow_the_library_placement(room_m) -> None:
    length, width, height = room_m
    args = generate_tool.GenerateArgs.model_validate(
        {"kind": "roomIr", "length_m": length, "width_m": width, "height_m": height}
    )
    ours = libsonare.synthesize_rir(
        *room_m, source=args.source_pos(), listener=args.listener_pos(), sample_rate=48000, seed=0
    )
    library = libsonare.synthesize_rir(*room_m, sample_rate=48000, seed=0)
    a, b = np.asarray(ours.rir), np.asarray(library.rir)
    assert len(a) == len(b)
    # Rounding of equal positions moves taps by up to 2e-5 of the peak; a 1 cm move, by ~1.
    assert np.max(np.abs(a - b)) <= 1e-3 * np.max(np.abs(b))
