"""Synthetic audio inputs, generated at test time so no binary lives in the repository.

Each generator writes one file into the given directory and returns its path.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import libsonare
import numpy as np
import soundfile as sf

SR = 48000


def _write(path: Path, samples: np.ndarray, sr: int) -> Path:
    sf.write(path, np.asarray(samples, dtype=np.float32).T, sr, subtype="FLOAT")
    return path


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


GENERATORS: dict[str, Callable[[Path], Path]] = {
    "sine_440": sine_440,
    "clicks_120": clicks_120,
    "damaged": damaged,
    "lowpassed": lowpassed,
}
