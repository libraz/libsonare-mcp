from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import cache, project_midi
from libsonare_mcp.core import project as proj
from libsonare_mcp.core.errors import ToolError

TOOL = "project_test"
SR = 48000
BPM = 120.0
SEC_PER_PPQ = 60.0 / BPM


@pytest.fixture(autouse=True)
def fresh_cache():
    cache.reset()
    yield
    cache.reset()


def write_tone(path: Path, hz: float = 220.0, seconds: float = 2.0) -> Path:
    t = np.arange(round(SR * seconds)) / SR
    tone = (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32)
    sf.write(path, np.stack([tone, tone]).T, SR, subtype="FLOAT")
    return path


def audio_project(directory: Path, audio: Path) -> Path:
    """A project with one audio clip on ``audio`` (2 s at 120 BPM = 4 PPQ), saved."""
    loaded = proj.new_project(SR)
    loaded.project.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    track = loaded.project.add_track("audio", name="tone")
    proj.add_audio_clip(TOOL, loaded.project, track, str(audio), 0.0, length_ppq=4.0)
    return proj.save(TOOL, loaded, output=str(directory / "tone.sonare.json"))


def note_events(pitches: list[int], beats: int = 8) -> list[libsonare.ProjectMidiEvent]:
    events: list[libsonare.ProjectMidiEvent] = []
    for beat in range(beats):
        for pitch in pitches:
            events.append(libsonare.midi_note_on(float(beat), 0, 0, pitch, 100))
            events.append(libsonare.midi_note_off(beat + 0.75, 0, 0, pitch))
    return sorted(events, key=lambda e: e.ppq)


def midi_project(parts: list[tuple[list[int], int]]) -> proj.LoadedProject:
    """One MIDI track per ``(pitches, program)``, all on channel 0, through the helpers."""
    loaded = proj.new_project(SR)
    loaded.project.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    for index, (pitches, program) in enumerate(parts):
        track = proj.add_midi_track(loaded.project, f"part{index}")
        clip = loaded.project.add_clip(track, 0.0, 8.0, is_midi=True)
        loaded.project.set_midi_events(clip, note_events(pitches))
        loaded.project.set_program(clip, program, channel=0)
    return loaded


def corr(a: np.ndarray, b: np.ndarray) -> float:
    n = min(len(a), len(b))
    x, y = a[:n].astype(np.float64).ravel(), b[:n].astype(np.float64).ravel()
    return float(np.dot(x, y) / np.sqrt(np.dot(x, x) * np.dot(y, y)))


# --- references --------------------------------------------------------------------------


def test_reference_kind_by_name(tmp_path: Path) -> None:
    names = {"a.wav": "audio", "b.MID": "midi", "c.midi": "midi", "d.sonare.json": "project"}
    for name, kind in names.items():
        (tmp_path / name).write_bytes(b"x")
        assert proj.reference_kind(TOOL, str(tmp_path / name)) == (kind, tmp_path / name)
    for name in ("e.json", "f.Sonare.JSON"):
        (tmp_path / name).write_bytes(b"{}")
        with pytest.raises(ToolError, match="not a music reference"):
            proj.reference_kind(TOOL, str(tmp_path / name))


# --- load --------------------------------------------------------------------------------


def test_json_holds_no_pcm(fx) -> None:
    audio_bytes = (fx.project_song.parent / "song_am.wav").stat().st_size
    assert fx.project_song.stat().st_size < 64 * 1024 < audio_bytes
    loaded = proj.load(TOOL, fx.project_song, full=True)
    assert len(loaded.project.to_json_bytes()) < 64 * 1024


def test_loose_load_reads_an_unresolved_project(fx) -> None:
    loaded = proj.load(TOOL, str(fx.project_song))
    assert not loaded.full
    assert loaded.mtime_ns == fx.project_song.stat().st_mtime_ns
    assert [t.name for t in loaded.project.tracks()] == ["song", "bass"]
    assert len(loaded.project.unresolved_audio_sources()) == 1


def test_load_refuses_a_file_that_is_not_a_project(tmp_path: Path) -> None:
    path = tmp_path / "song.json"
    path.write_bytes(b"{}")
    with pytest.raises(ToolError, match=r"not a project file.*\.sonare\.json"):
        proj.load(TOOL, path)


def test_load_refuses_a_scene_with_an_unread_insert_parameter(tmp_path: Path) -> None:
    with libsonare.Project() as project:
        document = json.loads(project.to_json())
    document["scene"] = {
        "version": 2,
        "strips": [
            {
                "id": "vocal",
                "inserts": [
                    {"slot": "post", "processor": "eq.parametric", "params": {"bogusKey": 1}}
                ],
            }
        ],
    }
    path = tmp_path / "unread-insert.sonare.json"
    path.write_text(json.dumps(document), encoding="utf-8")

    with pytest.raises(libsonare.SonareError) as refused:
        libsonare.Project.from_json(json.dumps(document))
    assert refused.value.code is libsonare.ErrorCode.INVALID_FORMAT
    with pytest.raises(
        ToolError,
        match=r"scene\.strips\[0\]\.inserts\[0\]\.params\.bogusKey",
    ):
        proj.load(TOOL, path)


@pytest.mark.parametrize("content", [b"not json at all", b'{"hello": 1}', b"[1, 2]", b""])
def test_load_refuses_an_unreadable_project(tmp_path: Path, content: bytes) -> None:
    path = tmp_path / "bad.sonare.json"
    path.write_bytes(content)
    with pytest.raises(
        ToolError, match=r"bad\.sonare\.json is not a readable project file"
    ) as info:
        proj.load(TOOL, path)
    assert "WAV" not in str(info.value)


def test_full_load_resolves_only_referenced_sources(tmp_path: Path) -> None:
    audio = write_tone(tmp_path / "tone.wav")
    loaded = proj.new_project(SR)
    p = loaded.project
    p.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    track = p.add_track("audio")
    orphaned = p.add_clip(track, 0.0, 4.0, source_uri=str(tmp_path / "gone.wav"))
    kept = proj.add_audio_clip(TOOL, p, track, str(audio), 4.0, length_ppq=4.0)
    p.set_clip_source(orphaned, next(c.source_id for c in p.clips() if c.id == kept))
    path = proj.save(TOOL, loaded, output=str(tmp_path / "orphan.sonare.json"))

    full = proj.load(TOOL, path, full=True)
    unresolved = [s.name_or_uri for s in full.project.unresolved_audio_sources()]
    assert unresolved == [str(tmp_path / "gone.wav")]
    assert np.max(np.abs(proj.bounce(TOOL, full).channels)) > 0.1
    sources = {s["uri"]: s for s in proj.summary(full.project)["sources"]}
    assert sources[str(tmp_path / "gone.wav")]["orphan"] is True
    assert sources[str(audio)] | {"orphan": False, "hash_match": True} == sources[str(audio)]


def test_full_load_refuses_a_missing_referenced_source(tmp_path: Path) -> None:
    audio = write_tone(tmp_path / "tone.wav")
    path = audio_project(tmp_path, audio)
    audio.unlink()
    with pytest.raises(ToolError, match=rf"source 1 \({audio}\) is missing.*relinkSource"):
        proj.load(TOOL, path, full=True)


def test_full_load_refuses_a_changed_source(tmp_path: Path) -> None:
    audio = write_tone(tmp_path / "tone.wav")
    path = audio_project(tmp_path, audio)
    write_tone(audio, hz=330.0)
    with pytest.raises(ToolError, match=rf"source 1 \({audio}\) changed.*relinkSource"):
        proj.load(TOOL, path, full=True)


def test_full_load_refuses_vocal_edits(fx, monkeypatch: pytest.MonkeyPatch) -> None:
    # A real vocal-edit dependency needs a committed vocal render; the refusal only reads
    # whether the list is empty.
    monkeypatch.setattr(libsonare.Project, "vocal_edit_dependencies", lambda self: (object(),))
    with pytest.raises(ToolError, match="vocal edits"):
        proj.load(TOOL, fx.project_song, full=True)


# --- save --------------------------------------------------------------------------------


def test_save_in_place_and_mtime_guard(tmp_path: Path) -> None:
    path = audio_project(tmp_path, write_tone(tmp_path / "tone.wav"))
    loaded = proj.load(TOOL, path)
    loaded.project.rename_track(1, "renamed")
    assert proj.save(TOOL, loaded) == path
    assert [t.name for t in proj.load(TOOL, path).project.tracks()] == ["renamed"]

    stale = proj.load(TOOL, path)
    st = path.stat()
    os.utime(path, ns=(st.st_atime_ns, st.st_mtime_ns + 1_000_000_000))
    with pytest.raises(ToolError, match="another call wrote it first"):
        proj.save(TOOL, stale)
    assert not [p for p in tmp_path.iterdir() if p.name.startswith(".")]


@pytest.mark.parametrize("name", ["copy.json", "copy.Sonare.JSON", "copy.sonare.json.bak"])
def test_save_refuses_an_output_without_the_project_suffix(tmp_path: Path, name: str) -> None:
    loaded = proj.new_project(SR)
    with pytest.raises(ToolError, match=r"does not end in \.sonare\.json"):
        proj.save(TOOL, loaded, output=str(tmp_path / name))


def test_save_to_another_output(tmp_path: Path) -> None:
    path = audio_project(tmp_path, write_tone(tmp_path / "tone.wav"))
    loaded = proj.load(TOOL, path)
    other = tmp_path / "other.sonare.json"
    assert proj.save(TOOL, loaded, output=str(other)) == other
    with pytest.raises(ToolError, match="already exists"):
        proj.save(TOOL, loaded, output=str(other))
    assert proj.save(TOOL, loaded, output=str(other), overwrite=True) == other


def test_new_project_needs_an_output(tmp_path: Path) -> None:
    with pytest.raises(ToolError, match="'output'"):
        proj.save(TOOL, proj.new_project(SR))


# --- building and rendering --------------------------------------------------------------


def test_add_audio_clip_records_path_and_hash(tmp_path: Path) -> None:
    audio = write_tone(tmp_path / "tone.wav")
    loaded = proj.new_project(SR)
    track = loaded.project.add_track("audio")
    proj.add_audio_clip(TOOL, loaded.project, track, str(audio), 0.0, length_ppq=4.0)
    (source,) = loaded.project.sources()
    assert source.name_or_uri == str(audio)
    assert source.content_hash == proj.file_sha256(audio)


def test_add_midi_track_routes_to_its_own_destination() -> None:
    loaded = proj.new_project(SR)
    ids = [proj.add_midi_track(loaded.project, n) for n in ("a", "b")]
    assert [t.midi_destination_id for t in loaded.project.tracks()] == ids


def test_import_smf_tracks_keeps_the_maps_and_splits_destinations(fx) -> None:
    loaded = proj.new_project(SR)
    p = loaded.project
    p.set_tempo_segments([{"start_ppq": 0.0, "bpm": 100.0}])
    p.set_time_signatures([{"start_ppq": 0.0, "numerator": 6, "denominator": 8}])
    audio = p.add_track("audio")
    created = proj.import_smf_tracks(TOOL, p, str(fx.smf_two_tracks))
    assert audio not in created and len(created) == 2
    assert [t.midi_destination_id for t in p.tracks() if t.id in created] == created
    assert proj.read_tempo(p) == [{"start_ppq": 0.0, "tempo_bpm": 100.0}]
    assert proj.read_time_signatures(p) == [{"start_ppq": 0.0, "numerator": 6, "denominator": 8}]


def test_import_smf_tracks_into_an_empty_map_takes_the_file_tempo(fx) -> None:
    p = proj.new_project(SR).project
    proj.import_smf_tracks(TOOL, p, str(fx.smf_two_tracks))
    assert [round(s["tempo_bpm"]) for s in proj.read_tempo(p)] == [120, 90]


def test_gm_default_bounce_is_not_silent() -> None:
    result = proj.bounce(TOOL, midi_project([([60, 64, 67], 0)]))
    audio = result.channels
    assert result.sample_rate == SR
    assert audio.shape[0] == 2
    assert audio.shape[1] > 0
    assert np.max(np.abs(audio)) > 0.05


def test_two_tracks_keep_their_own_programs() -> None:
    low, high = [43], [76]
    mix = proj.bounce(TOOL, midi_project([(low, 33), (high, 73)])).channels.T
    alone = (
        proj.bounce(TOOL, midi_project([(low, 33)])).channels.T,
        proj.bounce(TOOL, midi_project([(high, 73)])).channels.T,
    )
    swapped = (
        proj.bounce(TOOL, midi_project([(low, 73)])).channels.T,
        proj.bounce(TOOL, midi_project([(high, 33)])).channels.T,
    )
    n = min(len(mix), *(len(a) for a in (*alone, *swapped)))
    own = corr(mix[:n], alone[0][:n] + alone[1][:n])
    other = corr(mix[:n], swapped[0][:n] + swapped[1][:n])
    assert own > 0.95, f"mix vs the solo renders: {own:.3f}"
    assert own > other + 0.2, f"own programs {own:.3f}, swapped programs {other:.3f}"


def test_bounce_refuses_a_project_without_clips() -> None:
    loaded = proj.new_project(SR)
    proj.add_midi_track(loaded.project, "empty")
    with pytest.raises(ToolError, match="no clips"):
        proj.bounce(TOOL, loaded)


def test_bounce_refuses_a_loose_load(fx) -> None:
    with pytest.raises(ToolError, match="without its audio"):
        proj.bounce(TOOL, proj.load(TOOL, fx.project_song))


def test_render_of_an_smf_project_ends_a_bounded_tail_after_the_last_note(tmp_path: Path) -> None:
    notes = [
        {"pitch": 36, "start_ppq": float(i), "length_ppq": 0.5, "velocity": 90, "channel": 0}
        for i in range(16)
    ]
    part = project_midi.MidiPart(name="bass", channel=0, program=33, notes=notes)
    smf = tmp_path / "bass.mid"
    smf.write_bytes(
        project_midi.smf_bytes(
            [part],
            [{"start_ppq": 0.0, "tempo_bpm": BPM}],
            [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}],
        )
    )
    loaded = proj.new_project(SR)
    proj.import_smf_tracks(TOOL, loaded.project, str(smf))
    result = proj.bounce(TOOL, loaded)
    assert result.sample_rate == SR
    seconds = result.channels.shape[1] / result.sample_rate
    last_clip_end = 15.5 * SEC_PER_PPQ
    assert seconds == pytest.approx(last_clip_end + proj.SF2_TAIL_SEC, abs=1.0 / SR)
    assert 7.75 <= seconds <= 8.0 + proj.SF2_TAIL_SEC


def test_render_frames_include_the_count_in() -> None:
    p = midi_project([([60], 0)]).project
    plain = proj.render_frames(p, None)
    counted = proj.render_frames(p, 1)
    assert plain == round((8.0 * SEC_PER_PPQ + proj.SF2_TAIL_SEC) * SR)
    assert counted - plain == round(4 * SEC_PER_PPQ * SR)


def test_bounce_renders_the_project_song(fx) -> None:
    result = proj.bounce(TOOL, proj.load(TOOL, fx.project_song, full=True))
    assert result.sample_rate == SR
    audio = result.channels
    assert audio.shape[0] == 2
    assert audio.shape[1] >= 32 * SR
    assert np.max(np.abs(audio)) > 0.1


def test_tempo_change_without_audio_clips_keeps_midi_ppq() -> None:
    loaded = midi_project([([60], 0)])
    warnings = proj.set_tempo_segments_keep_audio(
        TOOL, loaded.project, [{"start_ppq": 0.0, "tempo_bpm": 90.0}]
    )
    assert warnings == []
    assert proj.read_tempo(loaded.project) == [{"start_ppq": 0.0, "tempo_bpm": 90.0}]
    assert [(c.start_ppq, c.length_ppq) for c in loaded.project.clips()] == [(0.0, 8.0)]


# --- summary -----------------------------------------------------------------------------


def test_summary_of_the_project_song(fx) -> None:
    out = proj.summary(proj.load(TOOL, fx.project_song).project)
    song, bass = out["tracks"]
    assert song | {"kind": "audio", "gain_db": 0.0, "mute": False} == song
    assert "instrument" not in song
    assert bass["destination"] == bass["id"]
    assert bass["instrument"]["kind"] == "gmDefault"
    (source, _) = out["sources"]
    assert source | {"resolved": True, "hash_match": True, "orphan": False} == source
    assert out["tempo"] == [{"start_ppq": 0.0, "tempo_bpm": 120.0, "start_sec": 0.0}]
    assert out["time_signatures"] == [
        {"start_ppq": 0.0, "numerator": 4, "denominator": 4, "start_sec": 0.0}
    ]
    assert {c["kind"] for c in out["clips"]} == {"audio", "midi"}
    assert out["keys"] == []
    assert out["chords"] == []
    assert out["sections"] == []
    assert out["automation"] == []
    assert out["scene"] is None
    assert all("channel_strip_ref" in t["route"] for t in out["tracks"])
    assert all("output_target" in t["route"] for t in out["tracks"])
    for clip in out["clips"]:
        assert clip["start_sec"] == pytest.approx(clip["start_ppq"] * SEC_PER_PPQ, abs=1e-4)
        assert clip["length_sec"] == pytest.approx(clip["length_ppq"] * SEC_PER_PPQ, abs=1e-4)


def test_missing_entries_collapse_into_one_warning() -> None:
    assert proj.missing_entries_warning([]) == []
    (warning,) = proj.missing_entries_warning([("clip fades", "A.b"), ("mixer scene", "C.d")])
    assert warning.endswith("clip fades (needs A.b), mixer scene (needs C.d)")


# --- project edit semantics ---------------------------------------------------------------


def test_tempo_change_with_audio_clips_keeps_their_seconds(fx) -> None:
    loaded = proj.load(TOOL, fx.project_song)
    p = loaded.project
    audio = next(c for c in p.clips() if c.source_kind == "audio")
    to_sec = proj.ppq_to_seconds_fn(p)
    before = (to_sec(audio.start_ppq), to_sec(audio.start_ppq + audio.length_ppq))
    warnings = proj.set_tempo_segments_keep_audio(TOOL, p, [{"start_ppq": 0.0, "tempo_bpm": 90.0}])
    assert proj.read_tempo(p) == [{"start_ppq": 0.0, "tempo_bpm": 90.0}]
    moved = next(c for c in p.clips() if c.id == audio.id)
    to_sec = proj.ppq_to_seconds_fn(p)
    after = (to_sec(moved.start_ppq), to_sec(moved.start_ppq + moved.length_ppq))
    assert after == pytest.approx(before, abs=1e-3)
    assert len(warnings) == 1


def test_default_audio_clip_length_plays_the_rest_of_the_file(tmp_path: Path) -> None:
    loaded = proj.new_project(SR)
    loaded.project.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    track = loaded.project.add_track("audio")
    clip = proj.add_audio_clip(
        TOOL, loaded.project, track, str(write_tone(tmp_path / "t.wav", seconds=2.0)), 4.0
    )
    placed = next(c for c in loaded.project.clips() if c.id == clip)
    assert placed.length_ppq == pytest.approx(2.0 / SEC_PER_PPQ, abs=1e-3)


# --- behaviour waiting for core entries --------------------------------------------------


def test_tempo_change_keeps_audio_seconds(tmp_path: Path) -> None:
    audio = write_tone(tmp_path / "tone.wav", seconds=4.0)
    loaded = proj.new_project(SR)
    p = loaded.project
    p.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    track = p.add_track("audio")
    clip = proj.add_audio_clip(TOOL, p, track, str(audio), 2.0)
    before = proj.summary(p)["clips"][0]
    warnings = proj.set_tempo_segments_keep_audio(TOOL, p, [{"start_ppq": 0.0, "tempo_bpm": 90.0}])
    after = next(c for c in proj.summary(p)["clips"] if c["id"] == clip)
    assert after["start_sec"] == pytest.approx(before["start_sec"], abs=1e-6)
    assert after["length_sec"] == pytest.approx(4.0, abs=1e-3)
    assert after["start_ppq"] == pytest.approx(1.5, abs=1e-4)
    assert len(warnings) == 1


def test_midi_clip_from_smf_runs_to_the_bar_end(fx) -> None:
    p = proj.new_project(SR).project
    p.set_time_signatures([{"start_ppq": 0.0, "numerator": 4, "denominator": 4}])
    track = proj.add_midi_track(p, "bass")
    clip = proj.add_midi_clip_from_smf(TOOL, p, track, str(fx.smf_two_tracks), 4.0, smf_track=0)
    placed = next(c for c in p.clips() if c.id == clip)
    assert (placed.start_ppq, placed.length_ppq) == (4.0, 12.0)
    pitches = [n["pitch"] for n in project_midi.notes(TOOL, p, track)]
    assert pitches == [36, 43, 41, 36, 38, 36, 43]


def test_replace_notes_round_trips() -> None:
    p = midi_project([([60], 0)]).project
    new = [{"pitch": 62, "start_ppq": 1.0, "length_ppq": 0.5, "velocity": 90, "channel": 0}]
    project_midi.replace_notes(TOOL, p, 1, new)
    assert [{k: n[k] for k in new[0]} for n in project_midi.notes(TOOL, p, 1)] == new


@pytest.mark.parametrize(
    ("tempo", "meter"),
    [
        (
            [{"start_ppq": 0.5, "bpm": 100.0}],
            [{"start_ppq": 0.5, "numerator": 3, "denominator": 4}],
        ),
        ([{"start_ppq": 0.0, "bpm": 120.0}], []),
    ],
    ids=["pickup", "meterless"],
)
def test_smf_round_trip_starts_tempo_at_zero_and_preserves_meter(tempo, meter) -> None:
    p = proj.new_project(SR).project
    p.set_tempo_segments(tempo)
    p.set_time_signatures(meter)
    proj.add_midi_track(p, "bass")
    back = libsonare.Project()
    back.import_smf(p.export_smf())
    assert back.tempo_segments() == [{"start_ppq": 0.0, "bpm": tempo[0]["bpm"], "end_bpm": 0.0}]
    assert back.time_signatures() == meter


def test_meterless_smf_import_clears_the_project_meter() -> None:
    source = proj.new_project(SR).project
    proj.add_midi_track(source, "bass")
    target = proj.new_project(SR).project
    target.set_time_signatures([{"start_ppq": 0.0, "numerator": 3, "denominator": 4}])
    target.import_smf(source.export_smf())
    assert target.time_signatures() == []


def test_suggest_mix_routes_tracks_and_stores_the_scene(tmp_path: Path, fx) -> None:
    shutil.copy(fx.project_song, tmp_path / "song.sonare.json")
    loaded = proj.load(TOOL, tmp_path / "song.sonare.json", full=True)
    result, warnings = proj.suggest_mix(TOOL, loaded)
    assert [t.strip_id for t in result.tracks] == ["track1", "track2"]
    assert all(isinstance(w, str) for w in warnings)
    stored = json.loads(loaded.project.to_json_bytes())["scene"]
    assert {s["id"] for s in stored["strips"]} >= {"track1", "track2"}


def test_suggest_mix_route_and_scene_read_back(tmp_path: Path, fx) -> None:
    shutil.copy(fx.project_song, tmp_path / "song.sonare.json")
    loaded = proj.load(TOOL, tmp_path / "song.sonare.json", full=True)
    proj.suggest_mix(TOOL, loaded)
    out = proj.summary(loaded.project)
    assert [t["route"]["channel_strip_ref"] for t in out["tracks"]] == ["track1", "track2"]
    assert out["scene"]


def test_inline_parts_assign_channels_and_build_a_project() -> None:
    from libsonare_mcp.core.schema import InlineNote, InlineTrack

    tracks = [
        InlineTrack(notes=[InlineNote(pitch=60, start_ppq=0.0, length_ppq=1.0)]),
        InlineTrack(is_drum=True, notes=[InlineNote(pitch=36, start_ppq=0.0, length_ppq=0.5)]),
        InlineTrack(name="lead", program=40, notes=[]),
    ]
    parts = project_midi.inline_parts(TOOL, tracks)
    assert [(p.name, p.channel, p.program) for p in parts] == [
        ("track 1", 0, 0),
        ("track 2", 9, 0),
        ("lead", 1, 40),
    ]
    assert parts[0].notes[0]["velocity"] == 96
    data = project_midi.smf_bytes(
        parts, [{"start_ppq": 0.0, "tempo_bpm": 90.0}], [project_midi.DEFAULT_BAR]
    )
    back = libsonare.Project()
    back.import_smf(data)
    assert round(back.tempo_segments()[0]["bpm"], 3) == 90.0
    assert len(back.tracks()) == 3


def test_inline_parts_refuses_exhausted_pitched_channels() -> None:
    from libsonare_mcp.core.schema import InlineTrack

    tracks = [InlineTrack(notes=[]) for _ in range(16)]
    parts = project_midi.inline_parts("midi_write", tracks[:15])
    assert [part.channel for part in parts] == [*range(9), *range(10, 16)]
    with pytest.raises(ToolError) as exc:
        project_midi.inline_parts("midi_write", tracks)
    assert str(exc.value) == (
        "midi_write: at most 15 pitched tracks without a channel. Give channels explicitly."
    )


# --- timing, rendering keywords, sample banks and scenes ----------------------------------


def test_ppq_to_seconds_follows_the_tempo_map() -> None:
    p = proj.new_project(SR).project
    p.set_tempo_segments([{"start_ppq": 0.0, "bpm": 120.0}, {"start_ppq": 4.0, "bpm": 60.0}])
    sec = proj.ppq_to_seconds_fn(p)
    assert sec(2.0) == pytest.approx(1.0, abs=1 / SR)
    assert sec(6.0) == pytest.approx(4.0, abs=1 / SR)
    assert proj.seconds_to_ppq_fn(p)(4.0) == pytest.approx(6.0, abs=2 / SR)


def test_sample_bank_has_one_zone_per_file(tmp_path: Path) -> None:
    zone = {
        "root_key": 57,
        "key_lo": 0,
        "key_hi": 127,
        "vel_lo": 1,
        "vel_hi": 127,
        "tune_cents": 0.0,
        "gain": 1.0,
        "loop_mode": "none",
        "loop_start": 0,
        "loop_end": 0,
    }
    tones = [write_tone(tmp_path / f"t{i}.wav", hz) for i, hz in enumerate((220.0, 440.0))]
    bank = proj.sample_bank(TOOL, [{**zone, "path": str(t)} for t in tones])
    try:
        assert bank.sample_count == 2 and bank.set_count == 1
    finally:
        bank.close()


def test_write_scene_stores_a_valid_document_and_refuses_a_bad_one() -> None:
    p = proj.new_project(SR).project
    scene = {"version": 2, "strips": [{"id": "lead", "faderDb": -3.0}]}
    assert proj.write_scene(TOOL, p, scene) == []
    stored = p.mixer_scene()
    assert stored is not None
    assert [strip["id"] for strip in stored["strips"]] == ["lead"]
    with pytest.raises(ToolError, match=r"mixer scene: .*Fix the scene field it names"):
        proj.write_scene(TOOL, p, {"version": 2, "strips": "nope"})
    assert p.mixer_scene() == stored


def test_read_scene_returns_none_when_the_project_has_no_scene() -> None:
    p = proj.new_project(SR).project
    assert p.mixer_scene() is None
    assert proj.read_scene(p) is None


def test_set_mixer_scene_reports_typed_argument_paths() -> None:
    p = proj.new_project(SR).project
    scene = {"version": 2, "strips": [{"id": "lead", "faderDB": -3.0}]}
    with pytest.raises(libsonare.SonareValueError, match=r"scene\.strips\[0\]\.faderDB"):
        p.set_mixer_scene(scene)
    assert p.mixer_scene() is None


def test_bar_end_closes_the_pickup_bar_at_the_first_signature() -> None:
    meter = [{"start_ppq": 0.5, "numerator": 3, "denominator": 4}]
    assert project_midi.pickup_start_ppq(meter) == -2.5
    assert project_midi.bar_end_ppq(meter, 0.2) == 0.5
    assert project_midi.bar_end_ppq(meter, 0.5) == 3.5
    assert project_midi.bar_end_ppq(meter, 1.0) == 3.5
    assert project_midi.pickup_start_ppq([]) == 0.0
