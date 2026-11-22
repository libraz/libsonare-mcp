"""Helpers shared by the audio_process, audio_master and audio_repair tools.

Every tool reports integrated loudness, true peak, loudness range and the low / mid / high
band balance before and after, measured on the processed buffer at its own rate. Channel
planes are writable contiguous float32 rows because libsonare wraps buffers in place.
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import libsonare
import numpy as np
from pydantic import Field

from . import audio_io
from .audio_io import AudioBuffer, AudioWriteArgs
from .metering import HIGH_BAND_HZ, LOW_BAND_HZ
from .schema import ToolContext
from .timefmt import TimeRange

BAND_FRAME = 8192

RANGE_FIELD = Field(
    default=None,
    description=(
        "Only process this window {start_sec, end_sec}; the output contains just the window. "
        "An end_sec past the end is clipped (reported in warnings). Default: the whole file."
    ),
)


def writable(row: Sequence[float] | np.ndarray) -> np.ndarray:
    """A writable contiguous float32 copy of one channel (libsonare wraps buffers in place)."""
    return np.array(row, dtype=np.float32, copy=True)


def planes(data: np.ndarray) -> list[np.ndarray]:
    """Writable contiguous float32 rows."""
    return [writable(row) for row in np.atleast_2d(data)]


def stack(rows: Sequence[Sequence[float] | np.ndarray]) -> np.ndarray:
    return np.stack([np.asarray(row, dtype=np.float32) for row in rows])


def r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _band_balance(mono: np.ndarray, sample_rate: int) -> dict[str, float | None]:
    """Share of spectral power below 250 Hz, 250 Hz..4 kHz and above 4 kHz, in dB."""
    frames = max(1, len(mono) // BAND_FRAME)
    padded = np.zeros(frames * BAND_FRAME, dtype=np.float64)
    usable = min(len(mono), padded.size)
    padded[:usable] = mono[:usable]
    blocks = padded.reshape(frames, BAND_FRAME) * np.hanning(BAND_FRAME)
    power = (np.abs(np.fft.rfft(blocks, axis=1)) ** 2).sum(axis=0)
    freqs = np.fft.rfftfreq(BAND_FRAME, 1.0 / sample_rate)
    total = float(power.sum())
    bands = {
        "low": power[freqs < LOW_BAND_HZ].sum(),
        "mid": power[(freqs >= LOW_BAND_HZ) & (freqs <= HIGH_BAND_HZ)].sum(),
        "high": power[freqs > HIGH_BAND_HZ].sum(),
    }
    return {
        f"{name}_db": (r(10 * np.log10(value / total)) if total > 0 and value > 0 else None)
        for name, value in bands.items()
    }


def measure(data: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Integrated LUFS (BS.1770 channel sum), true peak, LRA and band balance."""
    data = np.atleast_2d(np.asarray(data, dtype=np.float32))
    interleaved = audio_io.interleave(data)
    loud = libsonare.lufs_interleaved(interleaved, data.shape[0], sample_rate)
    peak = max(libsonare.metering_true_peak_dbtp(row, sample_rate) for row in planes(data))
    return {
        "integrated_lufs": r(loud.integrated_lufs),
        "true_peak_dbtp": r(peak),
        "loudness_range_lu": r(loud.loudness_range_lu),
        "band_balance": _band_balance(audio_io.mono(data), sample_rate),
    }


def _diff(after: Any, before: Any) -> Any:
    if isinstance(after, dict) and isinstance(before, dict):
        return {k: _diff(after[k], before.get(k)) for k in after}
    if isinstance(after, int | float) and isinstance(before, int | float):
        return round(after - before, 2)
    return None


def report(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {"before": before, "after": after, "change": _diff(after, before)}


def loudness_sentence(report: dict[str, Any]) -> str:
    b, a = report["before"], report["after"]
    return (
        f"Loudness {b['integrated_lufs']} -> {a['integrated_lufs']} LUFS, true peak "
        f"{b['true_peak_dbtp']} -> {a['true_peak_dbtp']} dBTP."
    )


def load(
    tool: str,
    path: str,
    window: TimeRange | None,
    warnings: list[str] | None = None,
    *,
    multichannel: bool = False,
) -> AudioBuffer:
    buffer = audio_io.load_range(tool, path, window, warnings)
    audio_io.require_channels(tool, buffer, allow_multichannel=multichannel)
    return buffer


def window_json(buffer: AudioBuffer) -> dict[str, Any] | None:
    if buffer.window is None:
        return None
    start, end = buffer.window
    return {"start_sec": start, "end_sec": end}


def named(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Scalar processor parameters as ``{name, value}`` pairs (catalog names are data)."""
    return [
        {"name": name, "value": value}
        for name, value in params.items()
        if isinstance(value, bool | int | float | str)
    ]


def substitution_warning(count: int, warnings: list[str]) -> None:
    if count > 0:
        warnings.append(f"{count} non-finite samples were replaced with silence by the processor")


def write(
    tool: str,
    args: AudioWriteArgs,
    data: np.ndarray,
    sample_rate: int,
    source: AudioBuffer,
    stem: str,
    tag: str,
    warnings: list[str],
) -> dict[str, Any]:
    if float(np.max(np.abs(data), initial=0.0)) > 1.0:
        warnings.append(
            "the output has samples above 0 dBFS; integer and lossy formats clip them. Lower "
            "the gain or finish with audio_master"
        )
    return audio_io.write_audio_output(
        tool, args, data, sample_rate, source=source.info, stem=stem, tag=tag, warnings=warnings
    )


def master_call(
    planes: list[np.ndarray],
    sample_rate: int,
    preset: str,
    overrides: dict[str, Any],
    ctx: ToolContext,
    progress: Callable[[float, str | None], None],
) -> Any:
    name: Any = preset
    if len(planes) == 2:
        return libsonare.master_audio_stereo(
            planes[0],
            planes[1],
            sample_rate,
            preset=name,
            overrides=overrides,
            on_progress=progress,
            cancel=ctx.cancelled,
        )
    return libsonare.master_audio(
        planes[0],
        sample_rate,
        preset=name,
        overrides=overrides,
        on_progress=progress,
        cancel=ctx.cancelled,
    )


def result_audio(result: Any) -> np.ndarray:
    if hasattr(result, "left"):
        return stack([result.left, result.right])
    return stack([result.samples])


@functools.cache
def enum_names(processor: str) -> dict[str, dict[int, str]]:
    """Choice names by number for each enum parameter of a catalog processor."""
    for entry in libsonare.capability_catalog().processors:
        if entry.id == processor:
            return {
                p.name: {c.value: c.name for c in p.choices or ()}
                for p in entry.params
                if p.type == "enum"
            }
    return {}
