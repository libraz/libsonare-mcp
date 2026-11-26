"""Measurement conventions the tools report against.

The BS.1770 meter windows and the low / mid / high band balance. Every tool that reports
a momentary or short-term level uses these windows, and every band balance comes from
``band_balance``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import libsonare
import numpy as np

from . import audio_io
from .response import num

MOMENTARY_WINDOW_SEC = 0.4
SHORT_TERM_WINDOW_SEC = 3.0
METER_HOP_SEC = 0.1
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0


def lufs(channels: np.ndarray, sample_rate: int) -> Any:
    """The core's BS.1770 loudness of ``(channels, frames)`` planes (channel sum)."""
    return libsonare.lufs_interleaved(audio_io.interleave(channels), len(channels), sample_rate)


def true_peak_db(channels: Sequence[np.ndarray] | np.ndarray, sample_rate: int) -> float:
    """The highest true peak (dBTP) over the channels (rows)."""
    return max(libsonare.metering_true_peak_dbtp(audio_io.as_f32(c), sample_rate) for c in channels)


def clipped_samples(channels: Sequence[np.ndarray] | np.ndarray, sample_rate: int) -> int:
    """Clipped samples summed over the channels (rows)."""
    audios = (libsonare.Audio.from_buffer(audio_io.as_f32(c), sample_rate) for c in channels)
    return sum(int(a.detect_clipping().clipped_samples) for a in audios)


def peak_db(channels: Sequence[np.ndarray] | np.ndarray, sample_rate: int) -> float:
    """The highest sample peak over the channels (rows); -inf for digital silence."""
    level = max(libsonare.metering_peak_db(audio_io.as_f32(c), sample_rate) for c in channels)
    return level if math.isfinite(level) else -math.inf


def rms_db(channels: Sequence[np.ndarray] | np.ndarray, sample_rate: int) -> float:
    """RMS level of the channels together (mean power); -inf for digital silence.

    The core meters one channel at a time, so the per-channel levels are combined in power;
    a channel at -inf contributes no power.
    """
    levels = [libsonare.metering_rms_db(audio_io.as_f32(c), sample_rate) for c in channels]
    finite = [v for v in levels if math.isfinite(v)]
    if not finite:
        return -math.inf
    # Relative levels keep the strongest channel's power in the float32 range.
    reference = max(finite)
    total = float(np.sum(libsonare.db_to_power([level - reference for level in finite])))
    return reference + audio_io.power_db(total / len(levels))


def crest_db(channels: Sequence[np.ndarray] | np.ndarray, sample_rate: int) -> float | None:
    """Peak over RMS of the channels together, or None when no signal was measured.

    The core computes mono and stereo; for more channels the peak and mean-power RMS form the
    same measure.
    """
    rows = [audio_io.as_f32(c) for c in channels]
    if len(rows) == 1:
        level = libsonare.metering_crest_factor_db(rows[0], sample_rate)
    elif len(rows) == 2:
        level = libsonare.metering_crest_factor_db_stereo(rows[0], rows[1], sample_rate)
    else:
        peak, rms = peak_db(rows, sample_rate), rms_db(rows, sample_rate)
        level = peak - rms if math.isfinite(peak) and math.isfinite(rms) else None
    return level if level is None or math.isfinite(level) else None


def grid_db(values: np.ndarray, *, power: bool, top_db: float, ref: float = 1.0) -> np.ndarray:
    """A power or magnitude grid of any shape in dB through the library's conversion."""
    grid = np.asarray(values, dtype=np.float32)
    convert = libsonare.power_to_db if power else libsonare.amplitude_to_db
    flat = convert(grid.ravel(), ref=ref, top_db=top_db)
    return np.asarray(flat, dtype=np.float32).reshape(grid.shape)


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


BAND_EDGE_KEYS = ("low_band_max_hz", "high_band_min_hz")


def _share_db(part: float, total: float) -> float:
    # A zero total means every band is empty too: no energy, not an undefined ratio.
    return audio_io.power_db(part / total) if total > 0 else -math.inf


def band_balance(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """The low / mid / high band balance every tool reports.

    ``low_db``, ``mid_db`` and ``high_db`` are each band's share of the total spectral power
    in dB: below ``LOW_BAND_HZ``, from ``LOW_BAND_HZ`` to ``HIGH_BAND_HZ`` inclusive, and above
    ``HIGH_BAND_HZ``. The power is the Hann STFT average at the file's own sample rate
    (4096-point frames from 32 kHz up, 2048 below, half overlap), so content above 11 kHz
    counts. ``tilt_db`` is ``high_db - low_db``. A band with no power reads ``None`` (-inf),
    and so does a tilt that needs it.
    """
    freqs, power = average_spectrum(mono, sample_rate, 4096 if sample_rate >= 32000 else 2048)
    total = float(power.sum())
    low = _share_db(float(power[freqs < LOW_BAND_HZ].sum()), total)
    mid = _share_db(float(power[(freqs >= LOW_BAND_HZ) & (freqs <= HIGH_BAND_HZ)].sum()), total)
    high = _share_db(float(power[freqs > HIGH_BAND_HZ].sum()), total)
    return {
        "low_band_max_hz": LOW_BAND_HZ,
        "high_band_min_hz": HIGH_BAND_HZ,
        "low_db": num(low, 2),
        "mid_db": num(mid, 2),
        "high_db": num(high, 2),
        # An empty band makes the tilt infinite; silence reads as silent either way.
        "tilt_db": num(high - low, 2) if math.isfinite(low) and math.isfinite(high) else None,
    }
