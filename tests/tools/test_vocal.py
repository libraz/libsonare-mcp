"""audio_separate, audio_vocal and audio_transcribe over an in-memory MCP client."""

from __future__ import annotations

import json
import shutil
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import project
from libsonare_mcp.tools import separate, transcribe, vocal

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.separate",
    "libsonare_mcp.tools.vocal",
    "libsonare_mcp.tools.transcribe",
    "libsonare_mcp.tools.project",
    "libsonare_mcp.tools.project_edit",
)

SR = 44100
NOTE_SEC = 0.6
MELODY = [60, 62, 64, 67]
CONTEXT_TEMPO = [{"start_ppq": 0.0, "bpm": 90.0}, {"start_ppq": 3.0, "bpm": 150.0}]
CONTEXT_METER = [{"start_ppq": 0.0, "numerator": 3, "denominator": 4}]


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists the vocal and project tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def voice(midis: Sequence[float], dur: float = NOTE_SEC, detune: float = 0.0) -> np.ndarray:
    """A vocal-like line: harmonic tones with a soft attack and optional detune."""
    parts = []
    for m in midis:
        t = np.arange(int(dur * SR)) / SR
        ph = 2 * np.pi * 440 * 2 ** ((m + detune - 69) / 12) * t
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


def median_midi(data: np.ndarray, sr: int, start: float, end: float) -> float:
    pitch = libsonare.pitch_pyin(data[int(start * sr) : int(end * sr)], sr)
    f0 = np.asarray(pitch.f0)[np.asarray(pitch.voiced_flag, dtype=bool)]
    return float(69 + 12 * np.log2(np.median(f0) / 440.0))


def note_window(index: int) -> tuple[float, float]:
    return index * NOTE_SEC + 0.15, (index + 1) * NOTE_SEC - 0.15


def melody_smf(path: Path, midis: list[int]) -> str:
    """A one-track .mid at 120 BPM whose notes sit on the sung notes' seconds."""
    p = libsonare.Project()
    p.set_sample_rate(SR)
    p.set_tempo_segments([{"start_ppq": 0.0, "bpm": 120.0}])
    track = p.add_track("midi", name="melody")
    p.set_track_midi_destination(track, track)
    beat = NOTE_SEC * 2.0
    clip = p.add_clip(track, 0.0, beat * len(midis), is_midi=True)
    events = []
    for i, m in enumerate(midis):
        events.append(libsonare.Project.midi_note_on(i * beat, 0, 0, m, 100))
        events.append(libsonare.Project.midi_note_off((i + 1) * beat - 0.05, 0, 0, m))
    p.set_midi_events(clip, sorted(events, key=lambda e: e.ppq))
    path.write_bytes(p.export_smf())
    return str(path)


@pytest.fixture
def melody(tmp_path: Path) -> str:
    return write_wav(tmp_path / "melody.wav", voice(MELODY))


# --- audio_separate -------------------------------------------------------------------------


async def test_separate_hpss_with_residual(call_tool, fx, tmp_path) -> None:
    args = {"path": str(fx.clicks_120), "with_residual": True, "output_dir": str(tmp_path)}
    data, result = await call_tool("audio_separate", args)
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["harmonic", "percussive", "residual"]
    assert sum(p["energy_ratio"] for p in data["parts"]) == pytest.approx(1.0, abs=1e-3)
    for entry in data["files"]:
        assert Path(entry["path"]).is_file()


async def test_separate_nmf_components_and_dry_run(call_tool, melody, tmp_path) -> None:
    args = {"path": melody, "method": "nmf", "n_components": 3, "output_dir": str(tmp_path)}
    data, result = await call_tool("audio_separate", {**args, "dry_run": True})
    ok(result)
    assert len(data["files"]) == 3
    assert not any(Path(f["path"]).exists() for f in data["files"])
    data, result = await call_tool("audio_separate", args)
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["component-1", "component-2", "component-3"]


async def test_separate_rejects_residual_with_nmf(call_tool, melody) -> None:
    args = {"path": melody, "method": "nmf", "with_residual": True}
    _, result = await call_tool("audio_separate", args)
    assert "with_residual applies to method 'hpss' only" in error_text(result)


async def test_separate_nnfilter_background_and_foreground(call_tool, melody, tmp_path) -> None:
    path = write_wav(tmp_path / "loop.wav", np.tile(voice(MELODY), 3))
    args = {"path": path, "method": "nnFilter", "aggregate": "mean", "output_dir": str(tmp_path)}
    data, result = await call_tool("audio_separate", args)
    ok(result)
    assert [p["part"] for p in data["parts"]] == ["background", "foreground"]
    assert any("Griffin-Lim" in w for w in data["warnings"])
    frames = sf.info(path).frames
    for entry in data["files"]:
        info = sf.info(entry["path"])
        assert info.frames == frames
    background, _ = read_mono(data["files"][0]["path"])
    assert float(np.max(np.abs(background))) > 1e-3


async def test_separate_nmf_init_and_stereo(call_tool, tmp_path) -> None:
    left, right = voice(MELODY), voice(MELODY[::-1])
    path = write_wav(tmp_path / "stereo.wav", np.stack([left, right]))
    for init in ("random", "nndsvd"):
        args = {
            "path": path,
            "method": "nmf",
            "n_components": 2,
            "nmf_init": init,
            "output_dir": str(tmp_path / init),
        }
        data, result = await call_tool("audio_separate", args)
        ok(result)
        assert not any("mono" in w for w in data.get("warnings", [])), data
        parts = [sf.read(f["path"], dtype="float32", always_2d=True)[0] for f in data["files"]]
        assert all(p.shape[1] == 2 for p in parts)
        # The components add back up to the stereo input.
        total = np.sum(np.stack(parts), axis=0)
        assert np.max(np.abs(total[:, 0] - left)) < 0.05
        assert np.max(np.abs(total[:, 1] - right)) < 0.05


# --- audio_vocal ----------------------------------------------------------------------------


async def test_vocal_auto_tune_named_key(call_tool, tmp_path) -> None:
    path = write_wav(tmp_path / "flat.wav", voice(MELODY, detune=-0.4))
    args = {"path": path, "mode": "autoTune", "auto_tune": {"key": "C major", "retune_speed_ms": 0}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["key"]["name"] == "C major"
    out, sr = read_mono(data["files"][0]["path"])
    assert median_midi(out, sr, *note_window(2)) == pytest.approx(64.0, abs=0.15)
    assert data["pitch_change_cents"]["median_cents"] > 20


async def test_vocal_auto_tune_to_one_midi_pitch(call_tool, melody) -> None:
    args = {"path": melody, "mode": "autoTune", "auto_tune": {"target_midi": 64.0}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    out, sr = read_mono(data["files"][0]["path"])
    for index in (0, 3):
        assert median_midi(out, sr, *note_window(index)) == pytest.approx(64.0, abs=0.2)
    both = {"path": melody, "mode": "autoTune", "auto_tune": {"target_midi": 64, "key": "C major"}}
    _, result = await call_tool("audio_vocal", both)
    assert "target_midi and key exclude each other" in error_text(result)


async def test_vocal_tune_to_midi(call_tool, melody, tmp_path) -> None:
    reference = melody_smf(tmp_path / "ref.mid", [60, 62, 65, 67])
    args = {"path": melody, "mode": "tuneToMidi", "tune_to_midi": {"reference": reference}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["n_assigned"] >= 3 and data["n_reference_notes"] == 4
    out, sr = read_mono(data["files"][0]["path"])
    assert median_midi(out, sr, *note_window(2)) == pytest.approx(65.0, abs=0.2)


async def test_vocal_tune_to_midi_needs_a_midi_reference(call_tool, melody) -> None:
    args = {"path": melody, "mode": "tuneToMidi", "tune_to_midi": {"reference": melody}}
    _, result = await call_tool("audio_vocal", args)
    assert "is not a .mid/.midi file" in error_text(result)


async def test_vocal_voice_change(call_tool, melody) -> None:
    args = {"path": melody, "mode": "voiceChange", "voice_change": {"pitch_semitones": 12.0}}
    data, result = await call_tool("audio_vocal", args)
    ok(result)
    assert data["pitch_change_cents"]["median_cents"] == pytest.approx(1200, abs=30)
    preset = {"path": melody, "mode": "voiceChange", "voice_change": {"preset": "brightIdol"}}
    _, result = await call_tool("audio_vocal", preset)
    ok(result)
    bad = {"path": melody, "mode": "voiceChange", "voice_change": {"preset": "nope"}}
    _, result = await call_tool("audio_vocal", bad)
    assert "nope" in error_text(result)


def _vocoder_document(**dsp: Any) -> dict[str, Any]:
    doc = json.loads(libsonare.realtime_voice_changer_preset_json("vocoderStrings"))
    doc["dsp"] |= dsp
    return doc


async def test_vocal_voice_change_config(call_tool, melody) -> None:
    preset = {"path": melody, "mode": "voiceChange", "voice_change": {"preset": "vocoderStrings"}}
    loud, result = await call_tool("audio_vocal", preset)
    ok(result)
    quiet_doc = _vocoder_document(outputGainDb=-18)
    quiet, result = await call_tool(
        "audio_vocal",
        {"path": melody, "mode": "voiceChange", "voice_change": {"config": quiet_doc}},
    )
    ok(result)
    a, _ = read_mono(loud["files"][0]["path"])
    b, _ = read_mono(quiet["files"][0]["path"])
    assert float(np.sqrt(np.mean(b**2))) < 0.5 * float(np.sqrt(np.mean(a**2)))
    bad = {"config": {"schemaVersion": 4, "dsp": "loud"}}
    _, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "voiceChange", "voice_change": bad}
    )
    assert "voice_change.config is not a voice changer document" in error_text(result)
    both = {"preset": "vocoderStrings", "config": quiet_doc}
    _, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "voiceChange", "voice_change": both}
    )
    assert "exclude each other" in error_text(result)


async def test_vocal_voice_change_plays_midi_notes(call_tool, melody, tmp_path) -> None:
    reference = melody_smf(tmp_path / "carrier.mid", [72, 74, 76, 79])
    base = {"path": melody, "mode": "voiceChange"}
    plain, result = await call_tool(
        "audio_vocal", {**base, "voice_change": {"preset": "vocoderStrings"}}
    )
    ok(result)
    played, result = await call_tool(
        "audio_vocal",
        {**base, "voice_change": {"preset": "vocoderStrings", "midi": reference}},
    )
    ok(result)
    assert played["n_midi_notes"] == 4
    a, _ = read_mono(plain["files"][0]["path"])
    b, _ = read_mono(played["files"][0]["path"])
    assert a.shape == b.shape
    assert not np.allclose(a, b, atol=1e-3)
    manual = {"pitch_semitones": 2.0, "midi": reference}
    _, result = await call_tool("audio_vocal", {**base, "voice_change": manual})
    assert "midi needs a preset or a config" in error_text(result)


async def test_vocal_edit_notes_lists_then_edits(call_tool, melody) -> None:
    listing, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "editNotes", "dry_run": True}
    )
    ok(result)
    rows = listing["notes"]
    assert [round(r["pitch"]) for r in rows] == MELODY
    assert rows[1]["start_sec"] == pytest.approx(NOTE_SEC, abs=0.06)
    assert not Path(listing["files"][0]["path"]).exists()
    edits = [
        {"note_index": 1, "target_midi": 65.0},
        {"note_index": 3, "muted": True},
    ]
    data, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "editNotes", "edit_notes": {"edits": edits}}
    )
    ok(result)
    assert data["n_edited"] == 2
    assert "setClipSource" in data["next"]
    out, sr = read_mono(data["files"][0]["path"])
    assert median_midi(out, sr, *note_window(1)) == pytest.approx(65.0, abs=0.15)
    assert median_midi(out, sr, *note_window(0)) == pytest.approx(60.0, abs=0.15)
    start, end = note_window(3)
    assert float(np.max(np.abs(out[int(start * sr) : int(end * sr)]))) < 1e-3


async def test_vocal_edit_notes_polyphonic(call_tool, tmp_path) -> None:
    chord = voice([60] * 4, dur=0.6) + voice([67] * 4, dur=0.6)
    path = write_wav(tmp_path / "chord.wav", 0.6 * chord)
    base = {"path": path, "mode": "editNotes"}
    listing, result = await call_tool(
        "audio_vocal", {**base, "edit_notes": {"polyphonic": True}, "dry_run": True}
    )
    ok(result)
    rows = listing["notes"]
    assert {round(r["pitch"]) for r in rows} >= {60, 67}
    high = next(r["note_index"] for r in rows if round(r["pitch"]) == 67)
    edits = [{"note_index": high, "muted": True}]
    data, result = await call_tool(
        "audio_vocal", {**base, "edit_notes": {"polyphonic": True, "edits": edits}}
    )
    ok(result)
    assert data["n_edited"] == 1
    out, _ = read_mono(data["files"][0]["path"])
    before, _ = read_mono(path)
    assert out.shape == before.shape
    assert not np.allclose(out, before, atol=1e-3)
    unsupported = [{"note_index": 0, "vibrato_scale": 0.5}]
    _, result = await call_tool(
        "audio_vocal", {**base, "edit_notes": {"polyphonic": True, "edits": unsupported}}
    )
    assert "vibrato_scale is not available with polyphonic: true" in error_text(result)


@pytest.mark.parametrize(
    ("options", "needle"),
    [
        ({"edits": [{"note_index": 40, "transpose_semitones": 2.0}]}, "note_index 40 does not"),
        ({"edits": [{"note_index": 0}]}, "the edit changes nothing"),
        ({"edits": [{"note_index": 0, "amount": 0.5}]}, "only together with target_midi"),
        ({"edits": []}, "needs edit_notes.edits"),
        (
            {"edits": [{"note_index": 0, "formant_shift_semitones": 20.0}]},
            "outside libsonare's",
        ),
    ],
)
async def test_vocal_edit_notes_rejects(call_tool, melody, options, needle) -> None:
    args = {"path": melody, "mode": "editNotes", "edit_notes": options}
    _, result = await call_tool("audio_vocal", args)
    assert needle in error_text(result)


async def test_vocal_edit_notes_into_project_refuses_without_core(
    call_tool, melody, fx, tmp_path
) -> None:
    if hasattr(libsonare.Project, "add_audio_source"):
        pytest.skip("this libsonare provides Project.add_audio_source")
    edits = [{"note_index": 2, "transpose_semitones": 1.0}]
    data, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "editNotes", "edit_notes": {"edits": edits}}
    )
    ok(result)
    song = tmp_path / "song.sonare.json"
    shutil.copyfile(fx.project_song, song)
    before = song.read_bytes()
    op = {"op": "setClipSource", "clip": 1, "path": data["files"][0]["path"]}
    _, result = await call_tool("project_edit", {"path": str(song), "ops": [op]})
    text = error_text(result)
    assert text.startswith("project_edit: ops[0] (setClipSource):")
    assert "needs libsonare Project.add_audio_source" in text
    assert song.read_bytes() == before


@pytest.mark.needs_core
async def test_vocal_edit_notes_into_project(call_tool, melody, fx, tmp_path) -> None:
    edits = [{"note_index": 2, "transpose_semitones": 1.0}]
    data, result = await call_tool(
        "audio_vocal", {"path": melody, "mode": "editNotes", "edit_notes": {"edits": edits}}
    )
    ok(result)
    edited = data["files"][0]["path"]
    song = tmp_path / "song.sonare.json"
    shutil.copyfile(fx.project_song, song)
    op = {"op": "setClipSource", "clip": 1, "path": edited}
    _, result = await call_tool("project_edit", {"path": str(song), "ops": [op]})
    ok(result)
    p = project.load("test", song).project
    assert str(Path(edited).resolve()) in {s.name_or_uri for s in p.sources()}


async def test_vocal_rejects_options_of_another_mode(call_tool, melody) -> None:
    args = {"path": melody, "mode": "autoTune", "edit_notes": {"edits": []}}
    _, result = await call_tool("audio_vocal", args)
    assert "'edit_notes' options do not apply to mode 'autoTune'" in error_text(result)


# --- audio_transcribe -----------------------------------------------------------------------


def context_project(fx: Any, tmp_path: Path) -> Path:
    """project_song with a two-segment tempo map and 3/4."""
    path = tmp_path / "context.sonare.json"
    shutil.copyfile(fx.project_song, path)
    loaded = project.load("test", path)
    loaded.project.set_tempo_segments(CONTEXT_TEMPO)
    loaded.project.set_time_signatures(CONTEXT_METER)
    project.save("test", loaded)
    return path


def note_starts(data: dict[str, Any]) -> list[float]:
    return [n["start_sec"] for n in data["notes"]]


async def test_transcribe_with_context_uses_its_tempo_map(call_tool, melody, fx, tmp_path) -> None:
    context = context_project(fx, tmp_path)
    out = tmp_path / "melody.mid"
    data, result = await call_tool(
        "audio_transcribe", {"path": melody, "context": str(context), "output": str(out)}
    )
    ok(result)
    assert data["tempo_source"] == "context"
    assert data["files"] == [{"path": str(out), "kind": "midi", "format": "mid"}]
    written = libsonare.Project()
    written.import_smf(out.read_bytes())
    ctx = project.load("test", context).project
    # SMF stores microseconds per quarter note, so a tempo comes back to about 1e-6.
    got, want = project.read_tempo(written), project.read_tempo(ctx)
    assert [sorted(r) for r in got] == [sorted(r) for r in want]
    for g, w in zip(got, want, strict=True):
        assert g == pytest.approx(w, rel=1e-6)
    assert project.read_time_signatures(written) == project.read_time_signatures(ctx)
    assert [n["pitch"] for n in data["notes"]] == MELODY
    expected = [i * NOTE_SEC for i in range(len(MELODY))]
    assert note_starts(data) == pytest.approx(expected, abs=0.06)


@pytest.mark.parametrize("tempo", [{"tempo_bpm": 120.0}, {}], ids=["given", "derived"])
async def test_transcribe_of_silence_writes_an_empty_file(call_tool, tmp_path, tempo) -> None:
    path = write_wav(tmp_path / "quiet.wav", np.zeros(SR * 3))
    out = tmp_path / "quiet.mid"
    data, result = await call_tool("audio_transcribe", {"path": path, "output": str(out), **tempo})
    ok(result)
    assert data["note_count"] == 0 and data["notes"] == []
    assert "No notes were found" in data["summary"] and out.exists()


async def test_transcribe_range_keeps_file_times(call_tool, melody) -> None:
    window = {"start_sec": 2 * NOTE_SEC, "end_sec": 4 * NOTE_SEC}
    data, result = await call_tool(
        "audio_transcribe", {"path": melody, "tempo_bpm": 120.0, "range": window}
    )
    ok(result)
    assert [n["pitch"] for n in data["notes"]] == MELODY[2:]
    assert note_starts(data) == pytest.approx([2 * NOTE_SEC, 3 * NOTE_SEC], abs=0.06)


async def test_transcribe_quantize_ppq(call_tool, tmp_path) -> None:
    path = write_wav(tmp_path / "late.wav", np.concatenate([np.zeros(SR // 10), voice(MELODY)]))
    data, result = await call_tool(
        "audio_transcribe", {"path": path, "tempo_bpm": 120.0, "quantize_ppq": 0.5}
    )
    ok(result)
    # At 120 BPM a 0.5 PPQ grid is 0.25 s.
    for start in note_starts(data):
        assert start / 0.25 == pytest.approx(round(start / 0.25), abs=0.01)


async def test_transcribe_with_tempo_bpm_writes_that_tempo(call_tool, melody, tmp_path) -> None:
    out = tmp_path / "t.mid"
    data, result = await call_tool(
        "audio_transcribe", {"path": melody, "tempo_bpm": 100.0, "output": str(out)}
    )
    ok(result)
    written = libsonare.Project()
    written.import_smf(out.read_bytes())
    assert project.read_tempo(written)[0]["tempo_bpm"] == pytest.approx(100.0, rel=1e-6)
    assert [n["pitch"] for n in data["notes"]] == MELODY
    assert [t.target_midi for t in libsonare.note_targets_from_smf(out.read_bytes())] == MELODY


async def test_transcribe_dry_run_writes_nothing(call_tool, melody, output_dir) -> None:
    data, result = await call_tool(
        "audio_transcribe", {"path": melody, "tempo_bpm": 100.0, "dry_run": True}
    )
    ok(result)
    assert data["files"][0]["path"].endswith("melody.transcribe.mid")
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_transcribe_accepts_a_midi_suffix(call_tool, melody, tmp_path) -> None:
    out = str(tmp_path / "melody.midi")
    args = {"path": melody, "tempo_bpm": 100.0, "output": out, "dry_run": True}
    data, result = await call_tool("audio_transcribe", args)
    ok(result)
    assert data["files"][0]["path"] == out


@pytest.mark.parametrize(
    ("extra", "needle"),
    [
        ({"context": "SMF"}, "is not a project file"),
        ({"context": "PROJECT", "tempo_bpm": 90.0}, "context and tempo_bpm exclude each other"),
        ({"output": "x.json"}, "must end in .mid"),
        ({"output": "x.txt"}, "change the extension"),
    ],
)
async def test_transcribe_rejects(call_tool, melody, fx, extra, needle) -> None:
    named = {"SMF": str(fx.smf_two_tracks), "PROJECT": str(fx.project_song)}
    extra = {k: named.get(v, v) if isinstance(v, str) else v for k, v in extra.items()}
    _, result = await call_tool("audio_transcribe", {"path": melody, **extra})
    assert needle in error_text(result)


# --- registry -------------------------------------------------------------------------------


def test_registry() -> None:
    from libsonare_mcp.server import TOOL_ORDER

    names = [t.name for t in [*separate.tools(), *vocal.tools(), *transcribe.tools()]]
    assert names == ["audio_separate", "audio_vocal", "audio_transcribe"]
    assert set(names) <= set(TOOL_ORDER)
