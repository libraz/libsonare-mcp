"""Synthetic test inputs, generated at test time so no binary lives in the repository.

Each entry of ``GENERATORS`` writes one file into the given directory and returns its
path. The musical inputs are built as libsonare Projects: one MIDI track per part, each on
its own destination, bounced through the SoundFont-less GM fallback bank.
"""

from __future__ import annotations

import hashlib
import struct
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import soundfile as sf
from libsonare import ProjectSf2InstrumentBinding, Sf2InstrumentConfig

SR = 48000
BPM = 120.0
SEC_PER_PPQ = 60.0 / BPM
BAR_PPQ = 4.0
TAIL_SEC = 0.5
PEAK = 0.8

GM_PIANO = 0
GM_FINGER_BASS = 33
DRUM_CHANNEL = 9

# (bass root, pad triad) per bar.
_AM_F_C_G = [
    (45, (57, 60, 64)),  # Am
    (41, (57, 60, 65)),  # F
    (48, (55, 60, 64)),  # C
    (43, (55, 59, 62)),  # G
]
_C_G_AM_F = [
    (48, (60, 64, 67)),  # C
    (43, (62, 67, 71)),  # G
    (45, (60, 64, 69)),  # Am
    (41, (60, 65, 69)),  # F
]


@dataclass(frozen=True)
class _Note:
    pitch: int
    start_ppq: float
    length_ppq: float
    velocity: int


@dataclass(frozen=True)
class _Part:
    name: str
    program: int
    channel: int
    notes: list[_Note]


def _write(path: Path, samples: np.ndarray, sr: int) -> Path:
    sf.write(path, np.asarray(samples, dtype=np.float32).T, sr, subtype="FLOAT")
    return path


def _existing(directory: Path, name: str, make: Callable[[Path], Path]) -> Path:
    path = directory / name
    return path if path.exists() else make(directory)


def _bass_part(chords: Sequence[tuple[int, tuple[int, ...]]], bars: int, at_ppq: float) -> _Part:
    """The chord root on every beat, three quarters of a beat long."""
    notes = [
        _Note(chords[bar % len(chords)][0], at_ppq + bar * BAR_PPQ + beat, 0.75, 100)
        for bar in range(bars)
        for beat in range(4)
    ]
    return _Part("bass", GM_FINGER_BASS, 0, notes)


def _pad_part(chords: Sequence[tuple[int, tuple[int, ...]]], bars: int, at_ppq: float) -> _Part:
    """The triad held for the whole bar."""
    notes = [
        _Note(pitch, at_ppq + bar * BAR_PPQ, BAR_PPQ, 70)
        for bar in range(bars)
        for pitch in chords[bar % len(chords)][1]
    ]
    return _Part("pad", GM_PIANO, 0, notes)


def _events(part: _Part) -> list[libsonare.ProjectMidiEvent]:
    events: list[libsonare.ProjectMidiEvent] = []
    for n in part.notes:
        events.append(libsonare.midi_note_on(n.start_ppq, 0, part.channel, n.pitch, n.velocity))
        events.append(libsonare.midi_note_off(n.start_ppq + n.length_ppq, 0, part.channel, n.pitch))
    return sorted(events, key=lambda e: e.ppq)


def _project(parts: Sequence[_Part], tempo: Sequence[dict[str, float]]) -> libsonare.Project:
    """A Project with one MIDI track per part, each routed to the destination of its id."""
    project = libsonare.Project()
    project.set_sample_rate(SR)
    project.set_tempo_segments(tempo)
    for part in parts:
        track = project.add_track("midi", name=part.name)
        project.set_track_midi_destination(track, track)
        end_ppq = max(n.start_ppq + n.length_ppq for n in part.notes)
        length_ppq = BAR_PPQ * np.ceil(end_ppq / BAR_PPQ)
        clip = project.add_clip(track, 0.0, float(length_ppq), is_midi=True)
        project.set_midi_events(clip, _events(part))
        project.set_program(clip, part.program, channel=part.channel)
    return project


def _bounce(parts: Sequence[_Part], seconds: float) -> np.ndarray:
    """Render ``parts`` at 120 BPM in 4/4 to ``seconds`` of stereo, peak-normalized."""
    project = _project(parts, [{"start_ppq": 0.0, "bpm": BPM}])
    project.set_time_signatures([{"start_ppq": 0.0, "numerator": 4, "denominator": 4}])
    bindings = [
        ProjectSf2InstrumentBinding(destination_id=track.id, instrument=Sf2InstrumentConfig())
        for track in project.tracks()
    ]
    result = project.bounce(sf2_instruments=bindings, total_frames=round(seconds * SR))
    assert result.sample_rate == SR
    audio = result.channels.T
    return audio * (PEAK / float(np.max(np.abs(audio))))


def sine_440(directory: Path) -> Path:
    """3 s mono 440 Hz sine at 48 kHz, amplitude 0.5."""
    samples = np.asarray(libsonare.tone(440.0, SR, 3.0, 0.0, 0.5), dtype=np.float32)
    return _write(directory / "sine_440.wav", samples, SR)


def clicks_120(directory: Path) -> Path:
    """Clicks on every beat at 120 BPM, 4/4, 8 bars (16 s), mono 48 kHz."""
    beats = [i * 0.5 for i in range(32)]
    samples = np.asarray(libsonare.clicks(beats, SR, SR * 16, 1000.0, 0.05), dtype=np.float32)
    return _write(directory / "clicks_120.wav", samples * 0.8, SR)


def damaged(directory: Path) -> Path:
    """5 s mono: 220 Hz sine + white noise at -30 dB, hard-clipped at +/-0.5, with 5 clicks."""
    rng = np.random.default_rng(7)
    t = np.arange(SR * 5) / SR
    x = 0.9 * np.sin(2 * np.pi * 220.0 * t)
    x += rng.standard_normal(t.size) * 10 ** (-30 / 20) * 0.9
    x = np.clip(x, -0.5, 0.5)
    for k in range(5):
        at = int(SR * (0.7 + k * 0.9))
        x[at : at + 3] = [0.95, -0.95, 0.95]
    return _write(directory / "damaged.wav", x, SR)


def lowpassed(directory: Path) -> Path:
    """5 s mono pink noise at 44.1 kHz with everything above 16 kHz removed."""
    sr = 44100
    rng = np.random.default_rng(11)
    n = sr * 5
    spectrum = np.fft.rfft(rng.standard_normal(n))
    freqs = np.fft.rfftfreq(n, 1 / sr)
    shaping = np.zeros_like(freqs)
    shaping[1:] = 1 / np.sqrt(freqs[1:])
    shaping[freqs > 16000] = 0.0
    x = np.fft.irfft(spectrum * shaping, n)
    x *= 0.5 / np.max(np.abs(x))
    return _write(directory / "lowpassed.wav", x, sr)


def song_am_beats(first_beat_sec: float = 0.0, bars: int = 16) -> list[float]:
    """The true beat times of ``song_am``: ``first_beat_sec + 0.5 * i`` seconds."""
    return [first_beat_sec + SEC_PER_PPQ * i for i in range(bars * 4)]


def song_am(directory: Path, first_beat_sec: float = 0.0, bars: int = 16) -> Path:
    """120 BPM A minor, Am-F-C-G one bar each, bass (GM 33) on every beat and a piano pad.

    ``first_beat_sec`` of silence precede the first beat; the beat grid is
    :func:`song_am_beats`. Stereo 48 kHz, ``bars`` * 2 s + ``first_beat_sec`` + 0.5 s tail.
    """
    name = "song_am.wav" if first_beat_sec == 0.0 else f"song_am_{first_beat_sec:.2f}s.wav"
    if bars != 16:
        name = name.replace(".wav", f"_{bars}bars.wav")
    path = directory / name
    # project_song references this file by hash, so an existing copy is never rewritten.
    if path.exists():
        return path
    at_ppq = first_beat_sec / SEC_PER_PPQ
    parts = [_bass_part(_AM_F_C_G, bars, at_ppq), _pad_part(_AM_F_C_G, bars, at_ppq)]
    audio = _bounce(parts, first_beat_sec + bars * BAR_PPQ * SEC_PER_PPQ + TAIL_SEC)
    sf.write(path, audio, SR, subtype="FLOAT")
    return path


def progression_c(directory: Path) -> Path:
    """C-G-Am-F twice at 120 BPM, bass and piano pad: 16 s + 0.5 s tail, stereo 48 kHz."""
    parts = [_bass_part(_C_G_AM_F, 8, 0.0), _pad_part(_C_G_AM_F, 8, 0.0)]
    path = directory / "progression_c.wav"
    sf.write(path, _bounce(parts, 8 * BAR_PPQ * SEC_PER_PPQ + TAIL_SEC), SR, subtype="FLOAT")
    return path


def song_3min(directory: Path) -> Path:
    """``song_am``'s 16 bars looped to exactly 3 minutes, stereo 48 kHz."""
    music, _ = sf.read(_existing(directory, "song_am.wav", song_am), dtype="float32")
    block = music[: round(16 * BAR_PPQ * SEC_PER_PPQ * SR)]
    total = SR * 180
    song = np.tile(block, (total // len(block) + 1, 1))[:total]
    path = directory / "song_3min.wav"
    sf.write(path, song, SR, subtype="FLOAT")
    return path


def smf_two_tracks(directory: Path) -> Path:
    """Bass (ch 1, program 33) and drums (ch 10); 3/4 at 120 BPM, then 4/4 at 90 from beat 6."""
    bass = [
        _Note(p, b, 0.75, 100)
        for b, p in [(0, 36), (1, 43), (2, 41), (3, 36), (4.5, 38), (6, 36), (8, 43)]
    ]
    drums = [_Note(36 if b % 2 == 0 else 38, float(b), 0.25, 110) for b in range(10)]
    project = _project(
        [_Part("bass", GM_FINGER_BASS, 1, bass), _Part("drums", 0, DRUM_CHANNEL, drums)],
        [{"start_ppq": 0.0, "bpm": 120.0}, {"start_ppq": 6.0, "bpm": 90.0}],
    )
    project.set_time_signatures(
        [
            {"start_ppq": 0.0, "numerator": 3, "denominator": 4},
            {"start_ppq": 6.0, "numerator": 4, "denominator": 4},
        ]
    )
    path = directory / "smf_two_tracks.mid"
    path.write_bytes(project.export_smf())
    return path


def progression_notes() -> list[dict[str, Any]]:
    """C-G-Am-F twice at 120 BPM in 4/4 as one inline piano track, one bar per chord."""
    notes: list[dict[str, Any]] = []
    for bar in range(8):
        bass, triad = _C_G_AM_F[bar % 4]
        start = bar * BAR_PPQ
        for pitch, velocity in [(bass, 90), *((p, 80) for p in triad)]:
            notes.append(
                {
                    "pitch": pitch,
                    "start_ppq": start,
                    "length_ppq": BAR_PPQ,
                    "velocity": velocity,
                }
            )
    return [{"name": "piano", "program": GM_PIANO, "channel": 0, "is_drum": False, "notes": notes}]


def project_song(directory: Path) -> Path:
    """``song.sonare.json``: an audio track playing ``song_am`` and a "bass" MIDI track.

    The audio source is referenced by its absolute path and carries the file's sha256; no
    PCM is stored in the project.
    """
    audio_path = _existing(directory, "song_am.wav", song_am).resolve()
    info = sf.info(str(audio_path))
    project = libsonare.Project()
    project.set_sample_rate(SR)
    project.set_tempo_segments([{"start_ppq": 0.0, "bpm": BPM}])
    project.set_time_signatures([{"start_ppq": 0.0, "numerator": 4, "denominator": 4}])
    audio_track = project.add_track("audio", name="song")
    clip = project.add_clip(
        audio_track, 0.0, info.duration / SEC_PER_PPQ, source_uri=str(audio_path)
    )
    source = next(c.source_id for c in project.clips() if c.id == clip)
    digest = hashlib.sha256(audio_path.read_bytes()).hexdigest()
    project.set_audio_source_metadata(source, content_hash=digest, external_stem_role=None)
    bass = _bass_part(_AM_F_C_G, 16, 0.0)
    track = project.add_track("midi", name=bass.name)
    project.set_track_midi_destination(track, track)
    midi_clip = project.add_clip(track, 0.0, 16 * BAR_PPQ, is_midi=True)
    project.set_midi_events(midi_clip, _events(bass))
    project.set_program(midi_clip, bass.program, channel=bass.channel)
    path = directory / "song.sonare.json"
    path.write_bytes(project.to_json_bytes())
    return path


def hrtf_left_ear(directory: Path) -> Path:
    """``left_ear.shrf``: a SHRF v1 HRTF set that feeds every direction to the left ear only.

    One elevation row of four azimuths, float32, no ITD; each left HRIR is a unit impulse and
    each right HRIR is silent. Layout as libsonare's ``src/playback/shrf_format.h`` states it.
    """
    taps, n_az, n_el = 32, 4, 1
    header = struct.pack(
        "<4sHBBIHHHHffff", b"SHRF", 1, 0, 0, SR, taps, n_az, n_el, 0, 360.0 / n_az, 0.0, 10.0, 1.0
    )
    hrir = np.zeros((n_el, n_az, 2, taps), dtype="<f4")
    hrir[:, :, 0, 0] = 1.0
    path = directory / "left_ear.shrf"
    path.write_bytes(header + np.zeros(n_el * n_az, dtype="<f4").tobytes() + hrir.tobytes())
    return path


GENERATORS: dict[str, Callable[[Path], Path]] = {
    "sine_440": sine_440,
    "clicks_120": clicks_120,
    "damaged": damaged,
    "lowpassed": lowpassed,
    "progression_c": progression_c,
    "song_am": song_am,
    "song_am_offset": partial(song_am, first_beat_sec=0.13),
    "song_3min": song_3min,
    "smf_two_tracks": smf_two_tracks,
    "project_song": project_song,
    "hrtf_left_ear": hrtf_left_ear,
}
