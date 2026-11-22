"""Measurement conventions the tools report against.

The BS.1770 meter windows and the edges of the low / mid / high band balance. Every tool
that reports a momentary or short-term level, or a band balance, uses these values.
"""

from __future__ import annotations

import numpy as np

MOMENTARY_WINDOW_SEC = 0.4
SHORT_TERM_WINDOW_SEC = 3.0
METER_HOP_SEC = 0.1
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0


def average_spectrum(
    mono: np.ndarray, sample_rate: int, n_fft: int
) -> tuple[np.ndarray, np.ndarray]:
    """Frequencies and the Hann-windowed average power per bin at the file's own rate."""
    x = np.asarray(mono, dtype=np.float32)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    window = np.hanning(n_fft).astype(np.float32)
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2]
    power = np.zeros(n_fft // 2 + 1, dtype=np.float64)
    for i in range(0, frames.shape[0], 256):
        power += (np.abs(np.fft.rfft(frames[i : i + 256] * window, axis=1)) ** 2).sum(axis=0)
    return np.fft.rfftfreq(n_fft, 1.0 / sample_rate), power / frames.shape[0]
