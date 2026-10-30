"""Score-based test inputs built through ``core.score``.

Each generator writes one file into the given directory and returns its path.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import numpy as np
import soundfile as sf

from fixtures import clicks_120
from libsonare_mcp.core.score import Note, Score, Track, render_audio, write_smf

SR = 48000

# Root-position triads over a bass note, one bar (2 s at 120 BPM) each.
_PROGRESSION = [
    (48, (60, 64, 67)),  # C
    (43, (62, 67, 71)),  # G
    (45, (60, 64, 69)),  # Am
    (41, (60, 65, 69)),  # F
]


def progression_score() -> Score:
    """C-G-Am-F twice at 120 BPM in 4/4, one bar per chord, as one piano track."""
    notes: list[Note] = []
    for bar in range(8):
        bass, triad = _PROGRESSION[bar % 4]
        start = bar * 4.0
        notes.append(Note(pitch=bass, start_beat=start, duration_beat=4.0, velocity=90))
        notes.extend(Note(pitch=p, start_beat=start, duration_beat=4.0, velocity=80) for p in triad)
    return Score(tracks=[Track(name="piano", channel=1, program=0, notes=notes)])


def _existing(directory: Path, name: str, make: Callable[[Path], Path]) -> Path:
    path = directory / name
    return path if path.exists() else make(directory)


def progression_c(directory: Path) -> Path:
    """The progression rendered with the 'acoustic-piano' preset: 16 s + 0.5 s tail, stereo."""
    audio = render_audio(
        "fixtures", progression_score(), {"*": "acoustic-piano"}, SR, tail_seconds=0.5
    )
    path = directory / "progression_c.wav"
    sf.write(path, audio.T, SR, subtype="FLOAT")
    return path


def song_3min(directory: Path) -> Path:
    """progression_c over clicks_120, looped to exactly 3 minutes, stereo 48 kHz."""
    music, _ = sf.read(_existing(directory, "progression_c.wav", progression_c), dtype="float32")
    clicks, _ = sf.read(_existing(directory, "clicks_120.wav", clicks_120), dtype="float32")
    bar_block = SR * 16
    loop = music[:bar_block] + 0.3 * clicks[:bar_block, None]
    total = SR * 180
    song = np.tile(loop, (total // bar_block + 1, 1))[:total]
    path = directory / "song_3min.wav"
    sf.write(path, song, SR, subtype="FLOAT")
    return path


def smf_two_tracks(directory: Path) -> Path:
    """Bass (ch 1, program 33) and drums (ch 10); 3/4 at 120 BPM, then 4/4 at 90 from beat 6."""
    bass = [
        Note(pitch=p, start_beat=b, duration_beat=0.75, velocity=100)
        for b, p in [(0, 36), (1, 43), (2, 41), (3, 36), (4.5, 38), (6, 36), (8, 43)]
    ]
    drums = [
        Note(pitch=36 if b % 2 == 0 else 38, start_beat=b, duration_beat=0.25, velocity=110)
        for b in [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0]
    ]
    score = Score.model_validate(
        {
            "tempo": [{"startBeat": 0, "bpm": 120}, {"startBeat": 6, "bpm": 90}],
            "timeSignatures": [
                {"startBeat": 0, "numerator": 3, "denominator": 4},
                {"startBeat": 6, "numerator": 4, "denominator": 4},
            ],
            "tracks": [
                Track(name="bass", channel=1, program=33, notes=bass),
                Track(name="drums", is_drum=True, notes=drums),
            ],
        }
    )
    path = directory / "smf_two_tracks.mid"
    path.write_bytes(write_smf(score))
    return path


GENERATORS: dict[str, Callable[[Path], Path]] = {
    "progression_c": progression_c,
    "song_3min": song_3min,
    "smf_two_tracks": smf_two_tracks,
}
