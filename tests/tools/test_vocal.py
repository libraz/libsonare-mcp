"""audio_separate, audio_vocal and audio_transcribe over an in-memory MCP client."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import score
from libsonare_mcp.tools import vocal

pytestmark = pytest.mark.anyio

SR = 44100
MAX_CHARS = 20000


def voice(midis: list[float], dur: float = 0.6, detune: float = 0.0, vibrato: float = 0.0):
    """A vocal-like line: harmonic tones with a soft attack, optional detune and vibrato."""
    parts = []
    for m in midis:
        t = np.arange(int(dur * SR)) / SR
        f = (
            440
            * 2 ** ((m + detune - 69) / 12)
            * (1 + 0.004 * vibrato * np.sin(2 * np.pi * 5.5 * t))
        )
        ph = 2 * np.pi * np.cumsum(f) / SR
        s = 0.4 * np.sin(ph) + 0.15 * np.sin(2 * ph) + 0.08 * np.sin(3 * ph)
        s *= np.minimum(1, np.minimum(t / 0.03, (dur - t) / 0.03))
        parts.append(s)
    return np.concatenate(parts).astype(np.float32)


def write_wav(path: Path, data: np.ndarray, sr: int = SR) -> str:
    sf.write(path, np.asarray(data, np.float32).T, sr, subtype="FLOAT")
    return str(path)


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


def read_mono(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return data.mean(axis=1), sr


def median_cents(data: np.ndarray, sr: int, midi: float, start: float, end: float) -> float:
    """Median pitch of a window in cents relative to a MIDI note, from pYIN."""
    pitch = libsonare.pitch_pyin(data[int(start * sr) : int(end * sr)], sr)
    f0 = np.array(pitch.f0)[np.array(pitch.voiced_flag)]
    return float(1200 * np.log2(np.median(f0) / (440 * 2 ** ((midi - 69) / 12))))


@pytest.fixture
def melody_file(tmp_path: Path) -> str:
    """C4 D4 E4 G4, 0.6 s each, 40 cents sharp, mono 44.1 kHz."""
    return write_wav(tmp_path / "take.wav", voice([60, 62, 64, 67], detune=0.4, vibrato=1.0))


@pytest.fixture
def mix_file(tmp_path: Path) -> str:
    """A 440 Hz tone with 120 BPM clicks over it, 4 s."""
    n = SR * 4
    tone = 0.3 * np.sin(2 * np.pi * 440 * np.arange(n) / SR)
    clicks = np.zeros(n)
    for beat in range(8):
        i = int(beat * 0.5 * SR)
        clicks[i : i + 200] = np.hanning(200) * 0.8
    return write_wav(tmp_path / "mix.wav", tone + clicks)


# --- audio_separate -------------------------------------------------------------------------


async def test_separate_hpss_parts_add_up(mix_file, call_tool) -> None:
    data, result = await call_tool("audio_separate", {"path": mix_file})
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["harmonic", "percussive"]
    assert len(data["files"]) == 2
    assert all(Path(f["path"]).name.startswith("mix.separate.") for f in data["files"])
    harmonic, sr = read_mono(data["files"][0]["path"])
    percussive, _ = read_mono(data["files"][1]["path"])
    original, _ = read_mono(mix_file)
    assert np.max(np.abs(harmonic + percussive - original)) < 1e-3
    spectrum = np.abs(np.fft.rfft(harmonic * np.hanning(len(harmonic))))
    assert abs(np.fft.rfftfreq(len(harmonic), 1 / sr)[int(np.argmax(spectrum))] - 440) < 5
    assert data["parts"][0]["energy_share"] > 0.5
    assert any("not vocal, drum or bass stems" in w for w in data["warnings"])


async def test_separate_hpss_with_residual_has_a_live_residual(mix_file, call_tool) -> None:
    data, result = await call_tool("audio_separate", {"path": mix_file, "with_residual": True})
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["harmonic", "percussive", "residual"]
    residual, _ = read_mono(data["files"][2]["path"])
    assert float(np.max(np.abs(residual))) > 1e-4


async def test_separate_nmf_components_sum_to_input(mix_file, call_tool) -> None:
    args = {
        "path": mix_file,
        "method": "nmf",
        "components": 3,
        "format": "wav",
        "bit_depth": "float32",
    }
    data, result = await call_tool("audio_separate", args)
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["component-1", "component-2", "component-3"]
    total = sum(read_mono(f["path"])[0] for f in data["files"])
    original, _ = read_mono(mix_file)
    assert np.max(np.abs(total - original)) < 5e-3
    assert abs(sum(p["energy_share"] for p in data["parts"]) - 1.0) < 1e-3


async def test_separate_keeps_stereo_for_hpss_and_downmixes_nmf(tmp_path, mix_file, call_tool):
    mono, _ = read_mono(mix_file)
    stereo = write_wav(tmp_path / "wide.wav", np.stack([mono, 0.5 * mono]))
    data, result = await call_tool("audio_separate", {"path": stereo})
    ok(result)
    assert data["files"][0]["channels"] == 2
    data, result = await call_tool("audio_separate", {"path": stereo, "method": "nmf"})
    ok(result)
    assert data["files"][0]["channels"] == 1
    assert any("mono downmix" in w for w in data["warnings"])


async def test_separate_range_and_prefix(mix_file, call_tool, tmp_path) -> None:
    args = {
        "path": mix_file,
        "range": {"start": 1.0, "end": 2.5},
        "output_dir": str(tmp_path / "parts"),
        "prefix": "cut",
    }
    data, result = await call_tool("audio_separate", args)
    ok(result)
    assert data["files"][0]["path"] == str(tmp_path / "parts" / "cut.separate.harmonic.wav")
    assert abs(data["files"][0]["duration"] - 1.5) < 0.01


async def test_separate_dry_run_writes_nothing(mix_file, call_tool, output_dir) -> None:
    data, result = await call_tool("audio_separate", {"path": mix_file, "dry_run": True})
    ok(result)
    assert len(data["files"]) == 2
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_separate_rejections(mix_file, call_tool, monkeypatch) -> None:
    _, result = await call_tool(
        "audio_separate", {"path": mix_file, "method": "nmf", "with_residual": True}
    )
    assert "with_residual" in error_text(result)
    _, result = await call_tool("audio_separate", {"path": mix_file, "components": 1})
    assert "components" in error_text(result)
    _, result = await call_tool(
        "audio_separate", {"path": mix_file, "range": {"start": 0, "end": 9}}
    )
    assert "past the end" in error_text(result)
    _, result = await call_tool("audio_separate", {"path": mix_file, "stems": 4})
    assert "stems" in error_text(result)
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "2")
    text = error_text((await call_tool("audio_separate", {"path": mix_file}))[1])
    assert "range" in text and "audio_separate" in text


async def test_separate_refuses_to_overwrite(mix_file, call_tool, tmp_path) -> None:
    args = {"path": mix_file, "output_dir": str(tmp_path / "o"), "prefix": "p"}
    ok((await call_tool("audio_separate", args))[1])
    assert "already exist" in error_text((await call_tool("audio_separate", args))[1])
    ok((await call_tool("audio_separate", {**args, "overwrite": True}))[1])


# --- audio_vocal ----------------------------------------------------------------------------


async def test_autotune_pulls_a_sharp_take_onto_the_scale(melody_file, call_tool) -> None:
    args = {"path": melody_file, "mode": "autotune", "autotune": {"key": "C major"}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    before, sr = read_mono(melody_file)
    after, _ = read_mono(data["files"][0]["path"])
    assert len(after) == len(before)
    for midi, start in zip([60, 62, 64, 67], [0.1, 0.7, 1.3, 1.9], strict=True):
        sharp = median_cents(before, sr, midi, start, start + 0.4)
        fixed = median_cents(after, sr, midi, start, start + 0.4)
        assert abs(sharp - 40) < 15
        assert abs(fixed) < 15
    stats = data["pitch_change_cents"]
    assert 20 < stats["mean_abs_cents"] < 60
    assert stats["median_cents"] < 0
    assert data["key_used"].startswith("C")
    assert Path(data["files"][0]["path"]).name == "take.vocal.autotune.wav"


async def test_autotune_detects_the_key_by_default(melody_file, call_tool) -> None:
    data, result = await call_tool("audio_vocal", {"path": melody_file, "mode": "autotune"})
    ok(result)
    assert data["applied"]["key"] == "detect"
    assert "key_confidence" in data
    assert data["pitch_change_cents"]["voiced_frames"] > 50


async def test_autotune_strength_zero_changes_nothing(melody_file, call_tool) -> None:
    args = {"path": melody_file, "mode": "autotune", "autotune": {"strength": 0.0}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["pitch_change_cents"]["max_abs_cents"] < 15


@pytest.fixture
def reference_file(tmp_path: Path) -> str:
    """D4 E4 F#4 A4 at 120 BPM (1.2 beats = 0.6 s per note), as a score JSON."""
    notes = [
        score.Note(pitch=p, start_beat=1.2 * i, duration_beat=1.2)
        for i, p in enumerate([62, 64, 66, 69])
    ]
    piece = score.Score(tracks=[score.Track(name="melody", notes=notes)])
    path = tmp_path / "melody.mid"
    path.write_bytes(score.write_smf(piece))
    return str(path)


async def test_tune_to_midi_follows_the_reference(melody_file, reference_file, call_tool) -> None:
    args = {
        "path": melody_file,
        "mode": "tune_to_midi",
        "tune_to_midi": {"reference": reference_file, "max_correction_semitones": 3},
    }
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["notes_found"] == 4
    assert data["notes_assigned"] == 4
    assert data["reference_notes"] == 4
    after, sr = read_mono(data["files"][0]["path"])
    for midi, start in zip([62, 64, 66, 69], [0.1, 0.7, 1.3, 1.9], strict=True):
        assert abs(median_cents(after, sr, midi, start, start + 0.4)) < 25
    assert 150 < data["pitch_change_cents"]["mean_abs_cents"] < 350


async def test_tune_to_midi_unmatched_policy_mute(tmp_path, melody_file, call_tool) -> None:
    short = score.Score(
        tracks=[
            score.Track(name="m", notes=[score.Note(pitch=62, start_beat=0, duration_beat=1.2)])
        ]
    )
    ref = tmp_path / "short.mid"
    ref.write_bytes(score.write_smf(short))
    opts = {"reference": str(ref), "unmatched_policy": "mute"}
    data, result = await call_tool(
        "audio_vocal", {"path": melody_file, "mode": "tune_to_midi", "tune_to_midi": opts}
    )
    ok(result)
    assert data["notes_assigned"] == 1
    after, sr = read_mono(data["files"][0]["path"])
    # Away from the note edges, where the library's short fades sit.
    for start, end in [(0.7, 1.1), (1.3, 1.7), (1.9, 2.3)]:
        assert float(np.max(np.abs(after[int(start * sr) : int(end * sr)]))) < 1e-3
    assert float(np.max(np.abs(after[: int(0.5 * sr)]))) > 0.1


async def test_tune_to_midi_misaligned_reference_warns(tmp_path, melody_file, call_tool) -> None:
    late = score.Score(
        tracks=[score.Track(name="m", notes=[score.Note(pitch=62, start_beat=40, duration_beat=1)])]
    )
    ref = tmp_path / "late.mid"
    ref.write_bytes(score.write_smf(late))
    opts = {"reference": str(ref)}
    data, result = await call_tool(
        "audio_vocal", {"path": melody_file, "mode": "tune_to_midi", "tune_to_midi": opts}
    )
    ok(result)
    assert data["notes_assigned"] == 0
    assert any("overlapped a reference note" in w for w in data["warnings"])


async def test_voice_change_pitch_shift_is_measured(melody_file, call_tool) -> None:
    args = {
        "path": melody_file,
        "mode": "voice_change",
        "voice_change": {"pitch_semitones": 3.0, "formant_factor": 1.0},
    }
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert abs(data["pitch_change_cents"]["median_cents"] - 300) < 40
    assert data["applied"] == {"pitch_semitones": 3.0, "formant_factor": 1.0}


async def test_voice_change_preset(melody_file, call_tool) -> None:
    args = {
        "path": melody_file,
        "mode": "voice_change",
        "voice_change": {"preset": "deep-narrator"},
    }
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["applied"] == {"preset": "deep-narrator"}
    after, _ = read_mono(data["files"][0]["path"])
    assert len(after) == len(read_mono(melody_file)[0])
    assert float(np.max(np.abs(after))) > 0.01


async def test_vocal_range_stereo_and_dry_run(tmp_path, melody_file, call_tool, output_dir) -> None:
    mono, _ = read_mono(melody_file)
    stereo = write_wav(tmp_path / "duo.wav", np.stack([mono, mono]))
    args = {"path": stereo, "mode": "autotune", "range": {"start": 0.0, "end": 1.2}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["files"][0]["channels"] == 1
    assert abs(data["files"][0]["duration"] - 1.2) < 0.01
    assert any("mono downmix" in w for w in data["warnings"])
    before = sorted(output_dir.iterdir())
    data, result = await call_tool("audio_vocal", {**args, "dry_run": True})
    ok(result)
    assert data["summary"].startswith("Would apply autotune")
    assert sorted(output_dir.iterdir()) == before


async def test_vocal_rejections(melody_file, reference_file, call_tool) -> None:
    base = {"path": melody_file}
    cases = [
        ({"mode": "tune_to_midi"}, "needs its 'tune_to_midi' options"),
        ({"mode": "voice_change"}, "needs its 'voice_change' options"),
        ({"mode": "autotune", "voice_change": {"preset": "x"}}, "apply to mode"),
        ({"mode": "autotune", "autotune": {"key": "H major"}}, "key"),
        ({"mode": "autotune", "autotune": {"strength": 1.5}}, "strength"),
        ({"mode": "autotune", "autotune": {"retune": 5}}, "retune"),
        ({"mode": "voice_change", "voice_change": {}}, "preset"),
        (
            {"mode": "voice_change", "voice_change": {"preset": "x", "pitch_semitones": 1}},
            "excludes",
        ),
        ({"mode": "voice_change", "voice_change": {"formant_factor": 2.0}}, "formant_factor"),
        ({"mode": "voice_change", "voice_change": {"pitch_semitones": 30}}, "pitch_semitones"),
        (
            {"mode": "voice_change", "voice_change": {"preset": "deep-narrater"}},
            "deep-narrator",
        ),
        (
            {"mode": "tune_to_midi", "tune_to_midi": {"reference": reference_file, "track": 3}},
            "track 3 does not exist",
        ),
        (
            {"mode": "tune_to_midi", "tune_to_midi": {"reference": "/no/such/ref.mid"}},
            "/no/such/ref.mid",
        ),
        ({"mode": "autotune", "range": {"start": 1, "end": 99}}, "past the end"),
    ]
    for extra, needle in cases:
        _, result = await call_tool("audio_vocal", {**base, **extra})
        assert needle in error_text(result), extra


# --- audio_transcribe -----------------------------------------------------------------------


def read_score(path: str) -> score.Score:
    import json

    return score.Score.model_validate(json.loads(Path(path).read_text()))


async def test_transcribe_melody_to_midi_and_score(melody_file, call_tool) -> None:
    data, result = await call_tool("audio_transcribe", {"path": melody_file, "tempo_bpm": 120})
    ok(result)
    assert data["note_count"] == 4
    assert data["tempo_bpm"] == 120.0 and data["tempo_source"] == "given"
    assert [n["pitch"] for n in data["notes"]] == [60, 62, 64, 67]
    assert [n["name"] for n in data["notes"]] == ["C4", "D4", "E4", "G4"]
    assert data["pitch_range"]["lowest"] == {"pitch": 60, "name": "C4"}
    assert data["pitch_range"]["highest"]["name"] == "G4"
    for row, start in zip(data["notes"], [0.0, 1.2, 2.4, 3.6], strict=True):
        assert abs(row["start_beat"] - start) < 0.15
        assert abs(row["start"] - start / 2) < 0.08
    midi_file, score_file = (f["path"] for f in data["files"])
    assert midi_file.endswith("take.transcribe.mid") and score_file.endswith(".score.json")
    from_midi = score.read_smf(Path(midi_file).read_bytes())
    from_json = read_score(score_file)
    for piece in (from_midi, from_json):
        assert [n.pitch for n in piece.tracks[0].notes] == [60, 62, 64, 67]
        assert abs(piece.tempo[0].bpm - 120) < 0.01


async def test_transcribe_detects_tempo_when_absent(melody_file, call_tool) -> None:
    data, result = await call_tool("audio_transcribe", {"path": melody_file})
    ok(result)
    assert data["tempo_source"] == "detected"
    assert data["tempo_bpm"] > 0
    assert data["note_count"] == 4
    assert any("tempo was detected" in w for w in data["warnings"])


async def test_transcribe_quantize_snaps_to_grid(melody_file, call_tool) -> None:
    args = {"path": melody_file, "tempo_bpm": 120, "quantize": "1/4"}
    data, result = await call_tool("audio_transcribe", args)
    ok(result)
    for row in data["notes"]:
        assert abs(row["start_beat"] - round(row["start_beat"])) < 1e-6
    saved = read_score(data["files"][1]["path"])
    assert all(float(n.start_beat).is_integer() for n in saved.tracks[0].notes)
    assert data["quantize"] == "1/4"


async def test_transcribe_detail_pages_the_note_table(tmp_path, call_tool) -> None:
    path = write_wav(tmp_path / "scale.wav", voice([60 + (i % 7) for i in range(30)], dur=0.25))
    data, result = await call_tool("audio_transcribe", {"path": path, "tempo_bpm": 240})
    ok(result)
    assert data["note_count"] == 30
    assert len(data["notes"]) == vocal.CONCISE_ROWS
    assert data["truncated"][0]["field"] == "notes"
    assert data["truncated"][0]["total"] == 30
    data, result = await call_tool(
        "audio_transcribe", {"path": path, "tempo_bpm": 240, "detail": "full", "overwrite": True}
    )
    ok(result)
    assert len(data["notes"]) == 30 and "truncated" not in data


async def test_transcribe_polyphonic_finds_both_voices(tmp_path, call_tool) -> None:
    both = voice([60], dur=2.0) + voice([67], dur=2.0)
    path = write_wav(tmp_path / "dyad.wav", both)
    data, result = await call_tool(
        "audio_transcribe", {"path": path, "polyphonic": True, "tempo_bpm": 120}
    )
    ok(result)
    pitches = {n["pitch"] for n in data["notes"]}
    assert {60, 67} <= pitches


async def test_transcribe_range_and_output_path(melody_file, call_tool, tmp_path) -> None:
    out = tmp_path / "res" / "late.mid"
    args = {
        "path": melody_file,
        "tempo_bpm": 120,
        "range": {"start": 1.2, "end": 1.8},
        "output": str(out),
    }
    data, result = await call_tool("audio_transcribe", args)
    ok(result)
    assert data["note_count"] == 1 and data["notes"][0]["pitch"] == 64
    assert out.exists() and (tmp_path / "res" / "late.score.json").exists()


async def test_transcribe_silence_writes_an_empty_score(tmp_path, call_tool) -> None:
    path = write_wav(tmp_path / "silence.wav", np.zeros(SR * 2))
    data, result = await call_tool("audio_transcribe", {"path": path, "tempo_bpm": 100})
    ok(result)
    assert data["note_count"] == 0 and data["notes"] == []
    assert "pitch_range" not in data
    assert any("no notes were detected" in w for w in data["warnings"])
    assert read_score(data["files"][1]["path"]).tracks == []


async def test_transcribe_dry_run_and_rejections(melody_file, call_tool, output_dir, tmp_path):
    data, result = await call_tool("audio_transcribe", {"path": melody_file, "dry_run": True})
    ok(result)
    assert len(data["files"]) == 2
    assert not output_dir.exists() or not list(output_dir.iterdir())
    cases = [
        ({"quantize": "1/5"}, "not a grid"),
        ({"tempo_bpm": 0}, "tempo_bpm"),
        ({"tempo_bpm": 5000}, "tempo_bpm"),
        ({"output": str(tmp_path / "x.json")}, "must end in '.mid'"),
        ({"range": {"start": 0, "end": 99}}, "past the end"),
        ({"polyphonic": "yes"}, "polyphonic"),
        ({"format": "wav"}, "format"),
    ]
    for extra, needle in cases:
        _, result = await call_tool("audio_transcribe", {"path": melody_file, **extra})
        assert needle in error_text(result), extra


async def test_transcribe_refuses_to_overwrite(melody_file, call_tool, tmp_path) -> None:
    args = {"path": melody_file, "tempo_bpm": 120, "output": str(tmp_path / "t.mid")}
    ok((await call_tool("audio_transcribe", args))[1])
    assert "exists" in error_text((await call_tool("audio_transcribe", args))[1])
    ok((await call_tool("audio_transcribe", {**args, "overwrite": True}))[1])


# --- registry and response budget -----------------------------------------------------------


def test_registry_names_and_descriptions() -> None:
    tools = vocal.tools()
    assert [t.name for t in tools] == ["audio_separate", "audio_vocal", "audio_transcribe"]
    assert all(not t.read_only for t in tools)
    assert "NOT" in tools[0].description and "stem" in tools[0].description


@pytest.mark.parametrize("tool", vocal.tools(), ids=lambda t: t.name)
async def test_budget_probe(tool, fx, call_tool) -> None:
    _, result = await call_tool(tool.name, tool.budget_probe(fx))
    ok(result)
    assert len(result.content[0].text) <= MAX_CHARS
