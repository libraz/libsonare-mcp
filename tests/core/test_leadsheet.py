from __future__ import annotations

from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

from fixtures import song_am_beats
from libsonare_mcp.core import audio_io, cache, leadsheet
from libsonare_mcp.core import project as proj
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.leadsheet import (
    COMPONENTS,
    PPQ_DIGITS,
    Leadsheet,
    derive_leadsheet,
    full_analysis,
    ranked_keys,
    tempo_candidates,
)

TOOL = "leadsheet_test"
MAX_MEDIAN_DEVIATION_SEC = 0.030


@pytest.fixture(autouse=True)
def fresh_cache():
    cache.reset()
    yield
    cache.reset()


def test_song_am_tempo_key_chords(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.song_am), ["tempo", "key", "chords"])
    assert sheet.kind == "audio"
    # A lead-in segment may precede the detected tempo; the detected tempo is the last one.
    assert sheet.tempo_segments[-1]["tempo_bpm"] == pytest.approx(120.0, abs=1.0)
    assert sheet.tempo_candidates[0]["label"] == "primary"
    top_two = [(k["tonic"], k["mode"]) for k in sheet.key_candidates[:2]]
    assert ("A", "minor") in top_two
    assert sheet.key_segments[0]["start_sec"] == 0.0
    assert set(sheet.confidence) == {"tempo", "key", "chords"}
    assert all(0.0 <= v <= 1.0 for v in sheet.confidence.values())
    assert [c["symbol"] for c in sheet.chord_segments[:4]] == ["Am", "F", "C", "G"]
    assert sheet.first_beat_sec is not None and sheet.first_beat_sec < 0.1
    assert sheet.time_signatures == () and sheet.section_segments == ()


@pytest.mark.parametrize(
    ("name", "tonic", "mode"), [("song_am", "A", "minor"), ("progression_c", "C", "major")]
)
def test_key_candidates_lead_with_the_full_analysis_key(
    fx, name: str, tonic: str, mode: str
) -> None:
    sheet = derive_leadsheet(TOOL, str(getattr(fx, name)), ["key"])
    assert [(k["tonic"], k["mode"]) for k in sheet.key_candidates[:1]] == [(tonic, mode)]
    assert sheet.key_segments[0]["tonic"] == tonic
    assert "correlation" not in sheet.key_segments[0]
    # No candidate appears twice.
    pairs = [(k["tonic_pc"], k["mode"]) for k in sheet.key_candidates]
    assert len(pairs) == len(set(pairs))


def test_explicit_key_profile_ranks_by_chroma_alone(fx) -> None:
    audio = audio_io.load_audio(TOOL, str(fx.song_am))
    mono, sr = audio.mono(), audio.sample_rate
    analysis = full_analysis(mono, sr)
    plain = ranked_keys(mono, sr, analysis)
    chroma_only = ranked_keys(mono, sr, analysis, profile="krumhanslSchmuckler")
    assert (plain[0]["tonic"], plain[0]["mode"]) == ("A", "minor")
    assert (chroma_only[0]["tonic"], chroma_only[0]["mode"]) == ("C", "major")


def test_tempo_candidates_are_the_scratch_projects(fx) -> None:
    audio = audio_io.load_audio(TOOL, str(fx.song_am))
    rows = tempo_candidates(audio.mono(), audio.sample_rate)
    assert [r["label"] for r in rows] == ["primary", "half", "double"]
    sheet = derive_leadsheet(TOOL, str(fx.song_am), ["tempo"])
    assert sheet.tempo_candidates == rows


def test_song_am_meter_and_sections_carry_no_confidence(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.song_am), ["meter", "sections"])
    assert sheet.time_signatures == ({"start_ppq": 0.0, "numerator": 4, "denominator": 4},)
    assert sheet.section_segments and all("label" in s for s in sheet.section_segments)
    assert sheet.confidence == {}
    assert sheet.tempo_segments == ()


def test_tempo_and_meter_use_the_scratch_project_without_full_analysis(fx, monkeypatch) -> None:
    def unexpected_analysis(*args, **kwargs):
        pytest.fail("tempo and meter should come from the scratch project")

    monkeypatch.setattr(leadsheet, "full_analysis", unexpected_analysis)
    audio = audio_io.load_audio(TOOL, str(fx.song_am_offset))
    with libsonare.Project() as scratch:
        scratch.set_sample_rate(audio.sample_rate)
        scratch.auto_tempo(audio.mono(), audio.sample_rate, apply_time_signatures=True)
        expected = proj.read_time_signatures(scratch)[0]
    sheet = derive_leadsheet(TOOL, str(fx.song_am_offset), ["tempo", "meter"])
    [meter] = sheet.time_signatures
    assert meter == pytest.approx(expected, abs=10**-PPQ_DIGITS)
    assert sheet.tempo_segments


def test_tempo_candidate_out_of_range_is_refused(fx) -> None:
    with pytest.raises(ToolError, match=r"tempo_candidate 5 does not exist.*tempo_bpm"):
        derive_leadsheet(TOOL, str(fx.song_am), ["tempo"], tempo_candidate=5)


def test_smf_tempo_map_and_meter(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.smf_two_tracks), ["tempo", "meter", "key"])
    assert sheet.kind == "midi"
    assert [(s["start_ppq"], round(s["tempo_bpm"])) for s in sheet.tempo_segments] == [
        (0.0, 120),
        (6.0, 90),
    ]
    assert [(s["numerator"], s["denominator"]) for s in sheet.time_signatures] == [(3, 4), (4, 4)]
    assert sheet.key_segments == ()
    assert any(w.startswith("key ") for w in sheet.warnings)


def test_project_tempo_map(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.project_song), ["tempo", "meter"])
    assert sheet.kind == "project"
    assert sheet.tempo_segments == ({"start_ppq": 0.0, "tempo_bpm": 120.0},)
    assert sheet.time_signatures == ({"start_ppq": 0.0, "numerator": 4, "denominator": 4},)


def test_project_annotation_readers_preserve_annotations(fx, tmp_path: Path) -> None:
    path = tmp_path / "annotated.sonare.json"
    loaded = proj.load(TOOL, fx.project_song)
    loaded.project.annotate_keys(
        [{"start_ppq": 0.0, "end_ppq": 4.0, "tonic_pc": 9, "mode": "minor"}]
    )
    loaded.project.annotate_chords(
        [{"start_ppq": 0.0, "end_ppq": 4.0, "root_pc": 9, "quality": "minor"}]
    )
    loaded.project.annotate_sections([{"start_ppq": 0.0, "end_ppq": 4.0, "label": "intro"}])
    proj.save(TOOL, loaded, output=str(path))

    sheet = derive_leadsheet(TOOL, str(path), ["key", "chords", "sections"])
    assert sheet.key_segments[0]["tonic_pc"] == 9
    assert sheet.chord_segments[0]["quality"] == "minor"
    assert sheet.section_segments[0]["label"] == "intro"


def test_a_json_that_is_not_a_project_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "notes.json"
    path.write_text("{}")
    with pytest.raises(ToolError, match="not a music reference"):
        derive_leadsheet(TOOL, str(path), ["tempo"])


def test_second_call_is_a_cache_hit(fx, monkeypatch: pytest.MonkeyPatch) -> None:
    first = derive_leadsheet(TOOL, str(fx.song_am), ["tempo"])

    def refuse(*_args: object, **_kwargs: object) -> None:
        raise AssertionError("the second call analysed the audio again")

    monkeypatch.setattr(libsonare.Project, "analyze_tempo", refuse)
    assert derive_leadsheet(TOOL, str(fx.song_am), ["tempo"]) is first
    with pytest.raises(AssertionError, match="again"):
        derive_leadsheet(TOOL, str(fx.song_am), ["tempo"], tempo_candidate=1)


def test_components_order_does_not_split_the_cache(fx) -> None:
    a = derive_leadsheet(TOOL, str(fx.smf_two_tracks), ["meter", "tempo"])
    assert derive_leadsheet(TOOL, str(fx.smf_two_tracks), ["tempo", "meter"]) is a
    assert isinstance(a, Leadsheet) and set(COMPONENTS) >= {"tempo", "meter"}


def test_audio_segments_carry_ppq(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.song_am), ["tempo", "chords"])
    assert "start_ppq" in sheet.chord_segments[1], sheet.warnings
    lead_in = sheet.tempo_segments[-1]["start_ppq"]
    assert sheet.chord_segments[1]["start_ppq"] == pytest.approx(4.0 + lead_in, abs=0.1)
    assert not sheet.warnings


def test_audio_positions_keep_ppq_digits(fx) -> None:
    sheet = derive_leadsheet(TOOL, str(fx.song_am), list(COMPONENTS))
    tables = (sheet.tempo_segments, sheet.chord_segments, sheet.key_segments)
    positions = [v for rows in tables for r in rows for k, v in r.items() if k.endswith("_ppq")]
    assert positions and all(round(v, PPQ_DIGITS) == v for v in positions), positions


def _onsets(x: np.ndarray, sr: int) -> np.ndarray:
    env = np.abs(x)
    threshold = 0.1 * env.max()
    rising = np.flatnonzero((env[1:] >= threshold) & (env[:-1] < threshold))
    out: list[float] = []
    last = -sr
    for i in rising:
        if i - last > 0.4 * sr:
            out.append(i / sr)
            last = i
    return np.array(out)


def test_derived_tempo_map_is_in_phase_with_a_late_first_beat(fx) -> None:
    """Notes on integer PPQs of the derived map sound on the beats of a song starting at 0.13 s."""
    sheet = derive_leadsheet(TOOL, str(fx.song_am_offset), ["tempo"])
    loaded = proj.new_project(48000)
    proj.set_tempo_segments_keep_audio(TOOL, loaded.project, sheet.tempo_segments)
    track = proj.add_midi_track(loaded.project, "probe")
    clip = loaded.project.add_clip(track, 0.0, 60.0, is_midi=True)
    events = []
    for k in range(60):
        events.append(libsonare.midi_note_on(float(k), 0, 0, 60, 100))
        events.append(libsonare.midi_note_off(k + 0.25, 0, 0, 60))
    loaded.project.set_midi_events(clip, events)
    rendered = proj.bounce(TOOL, loaded).channels.T
    truth = np.array(song_am_beats(0.13))
    onsets = _onsets(rendered.mean(axis=1), 48000)
    deviations = [np.min(np.abs(truth - t)) for t in onsets if t < truth[-1]]
    median = float(np.median(deviations))
    assert median <= MAX_MEDIAN_DEVIATION_SEC, (
        f"integer-PPQ notes sound {1000 * median:.1f} ms (median) off the beats; derived map "
        f"{sheet.tempo_segments}"
    )


def _unaccented_clicks(path: Path, bpm: float, first_sec: float, seconds: float, sr: int) -> Path:
    beats = list(np.arange(first_sec, seconds - 0.05, 60.0 / bpm))
    samples = np.asarray(libsonare.clicks(beats, sr, round(sr * seconds), 1000.0, 0.05))
    sf.write(path, samples.astype(np.float32), sr)
    return path


@pytest.mark.parametrize(
    "source",
    [{"clicks": (120.0, 0.13, 24.0, 44100)}, {"song_am": 0.13}],
    ids=["unaccented_clicks_120bpm", "song_am_offset"],
)
def test_derived_meter_matches_the_analysis_meter(fx, tmp_path, source) -> None:
    if "clicks" in source:
        path = _unaccented_clicks(tmp_path / "clicks.wav", *source["clicks"])
    else:
        path = fx.song_am_offset
    sheet = derive_leadsheet(TOOL, str(path), ["meter"])
    buffer = audio_io.load_audio(TOOL, str(path))
    analysis = full_analysis(buffer.mono(), buffer.sample_rate).time_signature
    derived = [(s["numerator"], s["denominator"]) for s in sheet.time_signatures]
    assert derived == [(analysis.numerator, analysis.denominator)]
