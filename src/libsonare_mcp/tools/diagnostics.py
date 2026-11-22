"""File comparison, defect diagnosis and room acoustics (#8-#10), all read-only.

audio_compare measures every file the same way and reports differences against the first
(summary) or runs the five reference pair analyses (reference); the pair analyses, the
offset and the null residual work on mono downmixes. audio_diagnose runs libsonare's repair
detectors per channel and reports the worst channel per issue; its suggested_stages are the
library's own recommendation reshaped for audio_repair. The bandwidth limit is measured on
the file's own sample-rate STFT: the highest frequency whose smoothed average spectrum is
within 60 dB of that spectrum's peak. audio_acoustics reads an impulse response or
estimates a room from a recording.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, cache, jobs, leadsheet
from ..core.errors import ToolError
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

COMPARE = "audio_compare"
DIAGNOSE = "audio_diagnose"
ACOUSTICS = "audio_acoustics"

MIN_COMPARE_FILES = 2
MAX_COMPARE_FILES = 8
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
# Shortest audio for which a tempo and key estimate is attempted.
MIN_MUSIC_SECONDS = 1.0
BANDWIDTH_DROP_DB = 60.0
BANDWIDTH_FFT = 4096
BANDWIDTH_SMOOTH_BINS = 9
BANDWIDTH_MIN_HZ = 20.0
# A limit below this share of Nyquist counts as a band limit.
BANDWIDTH_LIMITED_SHARE = 0.9
DC_OFFSET_FLAG = 0.005
FLAT_RUNS_FLAG = 10
MONO_FOLD_LOSS_FLAG_DB = -3.0
SILENCE_FLAG_SECONDS = 1.0
EQ_CURVE_POINTS = 48
# Crest factor (dB) under which an input is unlikely to be an impulse response.
IR_MIN_CREST_DB = 12.0
OCTAVE_BAND_FIRST_HZ = 125.0
NOISE_FFT = 1024
# Anchors and best matches listed in a concise alignment or similarity answer.
CONCISE_ROWS = 24
SIMILARITY_FRAMES = 1500
SIMILARITY_HOP_FLOOR = 512
# Best-match affinity from which a frame counts as matched.
SIMILARITY_MATCH_FLOOR = 0.8
REPAIR_STAGES = ("declip", "declick", "decrackle", "dehum", "denoise", "dereverb")

RANGE_HELP = (
    "Analyse only this window ({start_sec, end_sec}, in seconds); an end_sec past the file "
    "length is clipped. Omit for the whole file."
)
NAMING_ALLOW: dict[str, str] = {
    "confidence": "estimator score in [0, 1]",
    "tempo_confidence": "estimator score in [0, 1]",
    "key_confidence": "estimator score in [0, 1]",
    "stereo_correlation": "correlation coefficient in [-1, 1]",
    "volume_m3": "room volume in cubic metres; the unit list has no volume unit",
    "bit_depth": "bits per sample, a count of bits",
}


def _num(value: Any, digits: int = 3) -> float | None:
    """Round a number; non-finite and missing values become ``None``."""
    if value is None:
        return None
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _db(power: float) -> float | None:
    return _num(10.0 * math.log10(power), 2) if power > 0 else None


def _plain(value: Any, digits: int = 4) -> Any:
    """JSON-able copy of a detector result: dataclasses, arrays and floats rounded."""
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        value = dataclasses.asdict(value)
    if isinstance(value, dict):
        return {k: _plain(v, digits) for k, v in value.items()}
    if isinstance(value, (list, tuple, np.ndarray)):
        return [_plain(v, digits) for v in value]
    if isinstance(value, (bool, np.bool_)):
        return bool(value)
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, (float, np.floating)):
        return _num(value, digits)
    return value


async def _load(
    ctx: ToolContext,
    path: str,
    window: TimeRange | None,
    warnings: list[str],
    *,
    multichannel: bool = False,
) -> audio_io.AudioBuffer:
    """Decode (and slice) an input and check its channel count.

    A window clipped to the file length is reported in ``warnings``.
    """
    buffer = await jobs.run_blocking(audio_io.load_range, ctx.tool, path, window, warnings, ctx=ctx)
    audio_io.require_channels(ctx.tool, buffer, allow_multichannel=multichannel)
    return buffer


def _cached(buffer: audio_io.AudioBuffer, function: str, args: dict[str, Any], compute: Callable):
    return cache.analysis_cache().get_or_compute(buffer.key, function, args, buffer.window, compute)


def _vector(samples: np.ndarray) -> Any:
    return cast(Any, np.ascontiguousarray(samples, dtype=np.float32))


def _window_json(buffer: audio_io.AudioBuffer) -> dict[str, float] | None:
    if buffer.window is None:
        return None
    return {"start_sec": round(buffer.window[0], 3), "end_sec": round(buffer.window[1], 3)}


def _average_spectrum(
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


def band_balance(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Spectral power below 250 Hz, 250 Hz-4 kHz and above 4 kHz, in dB of the total."""
    freqs, power = _average_spectrum(mono, sample_rate, 4096 if sample_rate >= 32000 else 2048)
    masks = {
        "low": freqs < LOW_BAND_HZ,
        "mid": (freqs >= LOW_BAND_HZ) & (freqs <= HIGH_BAND_HZ),
        "high": freqs > HIGH_BAND_HZ,
    }
    total = float(power.sum())
    out: dict[str, Any] = {"low_band_max_hz": LOW_BAND_HZ, "high_band_min_hz": HIGH_BAND_HZ}
    for name, mask in masks.items():
        part = float(power[mask].sum())
        out[f"{name}_db"] = _db(part / total) if total > 0 else None
    return out


def bandwidth_limit(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """The highest frequency within 60 dB of the average spectrum's (smoothed) peak."""
    freqs, power = _average_spectrum(mono, sample_rate, BANDWIDTH_FFT)
    nyquist = sample_rate / 2.0
    out: dict[str, Any] = {"nyquist_hz": nyquist, "drop_db": BANDWIDTH_DROP_DB}
    level = 10.0 * np.log10(np.maximum(power, 1e-30))
    pad = BANDWIDTH_SMOOTH_BINS // 2
    smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(level, pad, mode="edge"), BANDWIDTH_SMOOTH_BINS
        ),
        axis=1,
    )
    usable = freqs >= BANDWIDTH_MIN_HZ
    peak = float(smooth[usable].max())
    if peak < -200.0:
        return {**out, "limit_hz": None, "limited": False, "peak_db": None}
    above = np.nonzero(usable & (smooth >= peak - BANDWIDTH_DROP_DB))[0]
    limit = float(freqs[above[-1]])
    return {
        **out,
        "limit_hz": round(limit, 1),
        "limited": limit < BANDWIDTH_LIMITED_SHARE * nyquist,
        "peak_db": _num(peak, 1),
    }


# --- #8 audio_compare -------------------------------------------------------------------

CompareMode = Literal["summary", "reference", "align", "similarity"]


class CompareArgs(DetailArgs):
    paths: list[str] = Field(
        min_length=MIN_COMPARE_FILES,
        max_length=MAX_COMPARE_FILES,
        description=(
            f"{MIN_COMPARE_FILES} to {MAX_COMPARE_FILES} audio files. In summary mode the "
            "first file is the baseline the others are compared against; in reference mode "
            "the second file is the reference."
        ),
    )
    mode: CompareMode = Field(
        default="summary",
        description=(
            "'summary': meters, band balance, tempo and key per file plus differences, "
            "time offset and null residual against the first file. 'reference': exactly two "
            "files; runs the five reference pair analyses (loudness match, tonal balance, "
            "log-band balance, match-EQ curve, delay) of the first file against the second. "
            "'align': exactly two files [reference, take]; anchors that place the take under "
            "the reference timeline, from their chroma. 'similarity': exactly two files; how "
            "well each stretch of the first file is matched by the second, from chroma "
            "(pitch content only, not timbre)."
        ),
    )
    write_ab: bool = Field(
        default=False,
        description=(
            "With mode reference: also write a loudness-matched blend of the two files, for "
            "listening to them against each other (path in 'files')."
        ),
    )
    ab_mix_ratio: float = Field(
        default=0.5,
        ge=0.0,
        le=1.0,
        description=(
            "With write_ab: share of the reference in the blend; 0 is the first file alone and "
            "1 the reference alone."
        ),
    )
    max_offset_sec: float = Field(
        default=5.0,
        gt=0.0,
        le=60.0,
        description=(
            "Largest time offset between the files that the offset search looks for, in "
            "seconds (0 to 60). A larger offset than this is reported as 0."
        ),
    )
    range: TimeRange | None = Field(
        default=None, description=f"{RANGE_HELP} The same window is cut from every file."
    )

    @field_validator("paths")
    @classmethod
    def _nonblank(cls, value: list[str]) -> list[str]:
        if any(not p.strip() for p in value):
            raise ValueError("paths must not contain empty entries")
        return value


def _interleaved(buffer: audio_io.AudioBuffer) -> Any:
    return cast(Any, np.ascontiguousarray(buffer.channels.T).reshape(-1))


def _meters(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    sr = buffer.sample_rate
    channels = [libsonare.Audio.from_buffer(_vector(c), sr) for c in buffer.channels]
    lufs = libsonare.lufs_interleaved(_interleaved(buffer), buffer.n_channels, sr)
    mono_audio = audio_io.to_sonare(buffer)
    out: dict[str, Any] = {
        "integrated_lufs": _num(lufs.integrated_lufs, 2),
        "loudness_range_lu": _num(lufs.loudness_range_lu, 2),
        "true_peak_dbtp": _num(max(a.true_peak_dbtp() for a in channels), 2),
        "sample_peak_db": _num(max(a.peak_db() for a in channels), 2),
        "rms_db": _num(mono_audio.rms_db(), 2),
        "crest_factor_db": _num(mono_audio.crest_factor_db(), 2),
        "clipped_samples": sum(int(a.detect_clipping().clipped_samples) for a in channels),
        "stereo_correlation": None,
    }
    if buffer.n_channels == 2:
        left, right = (_vector(c) for c in buffer.channels)
        out["stereo_correlation"] = _num(libsonare.metering_stereo_correlation(left, right, sr))
    return out


def _music(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    """Tempo and key estimates; ``None`` fields when the audio is too short."""
    out: dict[str, Any] = {
        "tempo_bpm": None,
        "tempo_confidence": None,
        "key": None,
        "key_confidence": None,
    }
    if buffer.duration < MIN_MUSIC_SECONDS:
        return out
    mono, sr = buffer.mono(), buffer.sample_rate
    tempo = leadsheet.tempo_candidates(mono, sr)
    if tempo:
        out["tempo_bpm"] = _num(tempo[0]["tempo_bpm"], 2)
        out["tempo_confidence"] = _num(tempo[0]["confidence"], 2)
    keys = leadsheet.ranked_keys(mono, sr, leadsheet.full_analysis(mono, sr))
    out["key"] = f"{keys[0]['tonic']} {keys[0]['mode']}"
    out["key_confidence"] = _num(keys[0]["confidence"], 2)
    return out


def _input_row(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    meters = _cached(buffer, "audio_compare.meters", {}, lambda: _meters(buffer))
    music = _cached(buffer, "audio_compare.music", {}, lambda: _music(buffer))
    balance = _cached(
        buffer, "audio_compare.bands", {}, lambda: band_balance(buffer.mono(), buffer.sample_rate)
    )
    return {
        "path": str(buffer.info.path),
        "duration_sec": _num(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "n_channels": buffer.n_channels,
        **meters,
        **music,
        "band_balance": balance,
    }


_CONCISE_DROP = ("loudness_range_lu", "sample_peak_db", "crest_factor_db", "clipped_samples")


def _diff(a: float | None, b: float | None, digits: int = 2) -> float | None:
    return None if a is None or b is None else _num(a - b, digits)


def _delay_samples(
    source: np.ndarray, reference: np.ndarray, sr: int, ref_sr: int, max_offset_sec: float
) -> int:
    result = libsonare.mastering_analyze_pair(
        "match.estimateReferenceDelaySamples",
        _vector(source),
        _vector(reference),
        sr,
        {"maxAbsDelay": max(1, round(max_offset_sec * sr))},
        reference_sample_rate=ref_sr,
    )
    return int(cast(Any, result).delay_samples)


def _null_residual(
    source: np.ndarray, reference: np.ndarray, sr: int, ref_sr: int, delay: int
) -> dict[str, Any]:
    """Difference RMS after matching loudness and compensating the delay."""
    match = libsonare.mastering_ab_match_loudness(
        _vector(source), _vector(reference), sr, reference_sample_rate=ref_sr
    )
    src = np.asarray(match.samples, dtype=np.float64)
    ref = np.asarray(audio_io.resample_channels(reference[np.newaxis], ref_sr, sr)[0], np.float64)
    # Aligned source[n] = source[n - delay]; negative delay advances the source.
    if delay < 0:
        src = src[-delay:]
    elif delay > 0:
        ref = ref[delay:]
    n = min(src.size, ref.size)
    if n == 0:
        raise ToolError(
            f"{COMPARE}: the files do not overlap after delay compensation. Compare files that "
            "share content, or raise max_offset_sec only if they do."
        )
    diff = src[:n] - ref[:n]
    residual = float(np.sqrt(np.mean(diff**2)))
    ref_rms = float(np.sqrt(np.mean(ref[:n] ** 2)))
    floor = 1e-12
    residual_db = 20.0 * math.log10(max(residual, floor))
    ref_db = 20.0 * math.log10(max(ref_rms, floor))
    return {
        "applied_gain_db": _num(match.applied_gain_db, 2),
        "residual_rms_db": _num(residual_db, 2),
        "residual_vs_reference_db": _num(residual_db - ref_db, 2),
        "compared_sec": _num(n / sr, 3),
    }


def _pair_row(
    base: audio_io.AudioBuffer,
    other: audio_io.AudioBuffer,
    base_row: dict[str, Any],
    row: dict[str, Any],
    max_offset_sec: float,
) -> dict[str, Any]:
    sr, ref_sr = other.sample_rate, base.sample_rate
    source, reference = other.mono(), base.mono()
    delay = _delay_samples(source, reference, sr, ref_sr, max_offset_sec)
    return {
        "path": row["path"],
        "vs": base_row["path"],
        "loudness_diff_lu": _diff(row["integrated_lufs"], base_row["integrated_lufs"]),
        "true_peak_diff_db": _diff(row["true_peak_dbtp"], base_row["true_peak_dbtp"]),
        "band_diff_db": {
            f"{k}_db": _diff(row["band_balance"][f"{k}_db"], base_row["band_balance"][f"{k}_db"])
            for k in ("low", "mid", "high")
        },
        "tempo_diff_bpm": _diff(row["tempo_bpm"], base_row["tempo_bpm"]),
        "key_match": (
            None if row["key"] is None or base_row["key"] is None else row["key"] == base_row["key"]
        ),
        # Positive: this file's content comes later than the same content in the baseline.
        "offset": {"delay_samples": -delay, "offset_sec": _num(-delay / sr, 5)},
        "null": _null_residual(source, reference, sr, ref_sr, delay),
    }


def _eq_curve(result: Any) -> list[dict[str, float | None]]:
    """The match-EQ curve resampled to log-spaced points."""
    freqs = np.asarray(result.frequencies, dtype=float)
    gains = np.asarray(result.gain_db, dtype=float)
    if freqs.size == 0:
        return []
    grid = np.geomspace(freqs[0], freqs[-1], EQ_CURVE_POINTS)
    values = np.interp(grid, freqs, gains)
    return [
        {"frequency_hz": round(float(f), 1), "gain_db": _num(g, 2)}
        for f, g in zip(grid, values, strict=True)
    ]


def _pair_analyses(
    base: audio_io.AudioBuffer, other: audio_io.AudioBuffer, max_offset_sec: float
) -> dict[str, Any]:
    """All five reference pair analyses of ``base`` (source) against ``other`` (reference)."""
    sr, ref_sr = base.sample_rate, other.sample_rate

    def run(name: Any, params: dict[str, Any] | None = None) -> Any:
        return libsonare.mastering_analyze_pair(
            name,
            _vector(base.mono()),
            _vector(other.mono()),
            sr,
            params,
            reference_sample_rate=ref_sr,
        )

    loudness = run("match.referenceLoudness")
    balance = run("match.tonalBalance")
    log_bands = run("match.tonalBalanceLogBands")
    eq = run("match.matchEqCurve")
    delay = run(
        "match.estimateReferenceDelaySamples", {"maxAbsDelay": max(1, round(max_offset_sec * sr))}
    )

    def band_rows(result: Any) -> list[dict[str, Any]]:
        return [
            {
                "low_hz": _num(b.low_hz, 1),
                "high_hz": _num(b.high_hz, 1),
                "source_db": _num(b.source_db, 2),
                "reference_db": _num(b.reference_db, 2),
                "deviation_db": _num(b.deviation_db, 2),
            }
            for b in result.bands
        ]

    return {
        "reference_loudness": {
            "source_lufs": _num(loudness.source_lufs, 2),
            "reference_lufs": _num(loudness.reference_lufs, 2),
            "gain_to_match_db": _num(loudness.gain_to_match_db, 2),
        },
        "tonal_balance": band_rows(balance),
        "tonal_balance_log_bands": band_rows(log_bands),
        "match_eq_curve": _eq_curve(eq),
        "delay": {
            "delay_samples": int(delay.delay_samples),
            "delay_sec": _num(-int(delay.delay_samples) / sr, 5),
        },
    }


async def _compare(args: CompareArgs, ctx: ToolContext) -> ToolResult:
    if args.mode != "summary" and len(args.paths) != 2:
        raise ToolError(
            f"{COMPARE}: {args.mode} mode compares exactly 2 files, received {len(args.paths)}. "
            "Pass two paths, or use mode 'summary' for 2 to 8 files."
        )
    if args.write_ab and args.mode != "reference":
        raise ToolError(
            f"{COMPARE}: write_ab belongs to mode 'reference', received mode '{args.mode}'. "
            "Set mode to 'reference' or drop write_ab."
        )
    warnings: list[str] = []
    buffers = []
    for i, path in enumerate(args.paths):
        buffers.append(await _load(ctx, path, args.range, warnings, multichannel=True))
        await ctx.progress(0.1 * (i + 1) / len(args.paths), "decode")
    if buffers[0].info.path is not None:
        ctx.stem = buffers[0].info.path.stem
    if args.mode in ("align", "similarity"):
        return await _compare_chroma(args, ctx, buffers, warnings)
    if any(b.n_channels > 1 for b in buffers):
        warnings.append(
            "Meters use every channel; band balance, tempo, key, offset, null residual and "
            "the pair analyses use mono downmixes."
        )
    if any(b.duration < MIN_MUSIC_SECONDS for b in buffers):
        warnings.append(
            f"Tempo and key are skipped for audio shorter than {MIN_MUSIC_SECONDS:g} s."
        )

    def work() -> dict[str, Any]:
        rows = [_input_row(b) for b in buffers]
        if args.mode == "reference":
            pair = _pair_analyses(buffers[0], buffers[1], args.max_offset_sec)
            row = _pair_row(buffers[1], buffers[0], rows[1], rows[0], args.max_offset_sec)
            return {"rows": rows, "pair": pair, "differences": [row]}
        diffs = [
            _pair_row(buffers[0], b, rows[0], r, args.max_offset_sec)
            for b, r in zip(buffers[1:], rows[1:], strict=True)
        ]
        return {"rows": rows, "differences": diffs}

    out = await jobs.run_blocking(work, ctx=ctx)
    rows = out["rows"]
    if args.detail == "concise":
        rows = [
            {k: v for k, v in r.items() if k not in _CONCISE_DROP and k != "stereo_correlation"}
            for r in rows
        ]
    data: dict[str, Any] = {
        "summary": _compare_summary(args, out, rows),
        "inputs": rows,
        "differences": out["differences"],
    }
    if args.mode == "reference":
        pair = dict(out["pair"])
        if args.detail == "concise":
            del pair["tonal_balance_log_bands"]
            del pair["match_eq_curve"]
        data["reference"] = pair
        if args.write_ab:
            data["files"] = [await _write_ab(args, ctx, buffers, warnings)]
    window = _window_json(buffers[0])
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _stereo_pair(buffer: audio_io.AudioBuffer) -> tuple[Any, Any]:
    """Left and right planes; a mono file feeds both, further channels are left out."""
    left = _vector(buffer.channels[0])
    return left, _vector(buffer.channels[1 if buffer.n_channels > 1 else 0])


async def _write_ab(
    args: CompareArgs,
    ctx: ToolContext,
    buffers: list[audio_io.AudioBuffer],
    warnings: list[str],
) -> dict[str, Any]:
    """The first file, level-matched to the reference, blended with the reference."""
    first, reference = buffers

    def work() -> tuple[np.ndarray, int]:
        sr, ref_sr = first.sample_rate, reference.sample_rate
        src_l, src_r = _stereo_pair(first)
        ref_l, ref_r = _stereo_pair(reference)
        matched = libsonare.mastering_ab_match_loudness_stereo(
            src_l, src_r, ref_l, ref_r, sr, reference_sample_rate=ref_sr
        )
        blend = libsonare.mastering_apply_pair_processor_stereo(
            "match.abCrossfade",
            _vector(matched.left),
            _vector(matched.right),
            ref_l,
            ref_r,
            sr,
            {"mix": args.ab_mix_ratio},
            reference_sample_rate=ref_sr,
        )
        return np.stack([blend.left, blend.right]), blend.sample_rate

    channels, sr = await jobs.run_blocking(work, ctx=ctx)
    if first.n_channels > 2 or reference.n_channels > 2:
        warnings.append("The blend uses the first two channels of each file.")
    return audio_io.write_audio_output(
        COMPARE,
        audio_io.AudioWriteArgs(),
        channels,
        sr,
        source=first.info,
        stem=ctx.stem or "audio",
        tag=audio_io.output_tag(COMPARE, "ab"),
        warnings=warnings,
    )


def _thin(rows: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """At most ``count`` rows, evenly spaced."""
    if len(rows) <= count:
        return rows
    return [rows[round(i * (len(rows) - 1) / (count - 1))] for i in range(count)]


def _alignment(
    first: audio_io.AudioBuffer, take: audio_io.AudioBuffer, full: bool
) -> dict[str, Any]:
    sr = first.sample_rate
    result = libsonare.align_take_to_reference(
        cast(Any, first.mono()),
        cast(Any, take.mono()),
        sr,
        take_sample_rate=take.sample_rate,
    )
    anchors = [
        {"reference_sec": _num(ref / sr, 3), "take_sec": _num(src / sr, 3)}
        for ref, src in result.anchors
    ]
    offsets = [(src - ref) / sr for ref, src in result.anchors]
    fit = result.alignment
    return {
        "anchor_count": len(anchors),
        "median_offset_sec": _num(float(np.median(offsets)), 3),
        "mean_residual_frames": _num(fit.mean_residual_frames, 2),
        "reference_frames": fit.reference_frames,
        "take_frames": fit.take_frames,
        "anchors": anchors if full else _thin(anchors, CONCISE_ROWS),
    }


def _similarity(
    first: audio_io.AudioBuffer, other: audio_io.AudioBuffer, full: bool
) -> dict[str, Any]:
    hop_sec = max(first.duration, other.duration) / SIMILARITY_FRAMES

    def chroma(buffer: audio_io.AudioBuffer) -> tuple[np.ndarray, float]:
        hop = max(SIMILARITY_HOP_FLOOR, round(hop_sec * buffer.sample_rate))
        found = libsonare.chroma_cqt(cast(Any, buffer.mono()), buffer.sample_rate, hop_length=hop)
        return np.asarray(found.features, dtype=np.float32), hop / buffer.sample_rate

    (fx, step_x), (fy, step_y) = chroma(first), chroma(other)
    matrix = np.asarray(
        libsonare.segment_cross_similarity(fx, fy, metric="cosine", mode="affinity"),
        dtype=np.float32,
    )
    best = matrix.max(axis=1)
    where = matrix.argmax(axis=1)
    rows = [
        {
            "time_sec": _num(i * step_x, 3),
            "match_time_sec": _num(int(where[i]) * step_y, 3),
            "similarity_ratio": _num(best[i], 3),
        }
        for i in range(best.size)
    ]
    return {
        "similarity_ratio": _num(best.mean(), 3),
        "matched_ratio": _num((best >= SIMILARITY_MATCH_FLOOR).mean(), 3),
        "frame_hop_sec": _num(step_x, 4),
        "best_matches": rows if full else _thin(rows, CONCISE_ROWS),
    }


async def _compare_chroma(
    args: CompareArgs,
    ctx: ToolContext,
    buffers: list[audio_io.AudioBuffer],
    warnings: list[str],
) -> ToolResult:
    """The align and similarity modes: two files measured on their chroma."""
    for buffer in buffers:
        audio_io.check_heavy(COMPARE, buffer)
    full = args.detail == "full"
    first, other = buffers
    await ctx.progress(0.2, args.mode)
    if args.mode == "align":
        out = await jobs.run_blocking(_alignment, first, other, full, ctx=ctx)
        shift = out["median_offset_sec"]
        summary = (
            f"{out['anchor_count']} anchors place the take under the reference; the take's "
            f"content sits a median {shift} s later than the reference's."
        )
        key = "alignment"
    else:
        out = await jobs.run_blocking(_similarity, first, other, full, ctx=ctx)
        summary = (
            f"{out['matched_ratio']:.0%} of the first file has a close match in the second "
            f"(mean best-match similarity {out['similarity_ratio']})."
        )
        key = "similarity"
    warnings.append("Chroma carries pitch content only; timbre and level differences are ignored.")
    data: dict[str, Any] = {
        "summary": summary,
        "inputs": [
            {
                "path": str(b.info.path),
                "duration_sec": _num(b.duration, 3),
                "sample_rate": b.sample_rate,
                "n_channels": b.n_channels,
            }
            for b in buffers
        ],
        key: out,
    }
    window = _window_json(first)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _compare_summary(args: CompareArgs, out: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    names = [r["path"].rsplit("/", 1)[-1] for r in rows]
    if args.mode == "reference":
        ref = out["pair"]["reference_loudness"]
        delay = out["pair"]["delay"]["delay_sec"]
        return (
            f"{names[0]} is {-ref['gain_to_match_db']:+.1f} LU relative to the reference "
            f"{names[1]} ({ref['source_lufs']} vs {ref['reference_lufs']} LUFS); "
            f"its content is {delay} s later than the reference."
        )
    loud = [
        f"{n} {d['loudness_diff_lu']:+.1f} LU"
        for n, d in zip(names[1:], out["differences"], strict=True)
        if d["loudness_diff_lu"] is not None
    ]
    return (
        f"Compared {len(rows) - 1} file(s) against {names[0]}"
        + (f": loudness {', '.join(loud)}." if loud else ".")
        + " Offsets and null residuals are in differences."
    )


def _compare_probe(fx: Fixtures) -> dict[str, Any]:
    files = [fx.sine_440, fx.clicks_120, fx.damaged, fx.lowpassed]
    return {"paths": [str(p) for p in files + files], "mode": "summary", "detail": "full"}


# --- #9 audio_diagnose ------------------------------------------------------------------


DiagnoseCheck = Literal["monoCompat", "masteringProfile"]


class DiagnoseArgs(DetailArgs):
    path: str = Field(description="Audio file to inspect (any channel count).")
    checks: list[DiagnoseCheck] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Extra checks beyond the defect scan: monoCompat (stereo files: how the mix "
            "survives a fold to mono, overall and per band) and masteringProfile (loudness, "
            "spectral balance and dynamics as the mastering assistant reads them). Omit for "
            "the defect scan alone."
        ),
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)


_DETECTORS: tuple[tuple[str, Callable[..., Any]], ...] = (
    ("clicks", libsonare.mastering_repair_detect_clicks),
    ("noise", libsonare.mastering_repair_detect_noise_floor),
    ("clipping", libsonare.mastering_repair_detect_clipping),
    ("crackle", libsonare.mastering_repair_detect_crackle),
    ("hum", libsonare.mastering_repair_detect_hum),
    ("reverb", libsonare.mastering_repair_detect_reverb),
    ("trim", libsonare.mastering_repair_detect_trim_range),
)


def _run_detectors(
    buffer: audio_io.AudioBuffer, ctx: ToolContext
) -> tuple[list[dict[str, Any]], Any]:
    """Per-channel detector results and the planar repair analysis."""
    sr = buffer.sample_rate
    planes = [_vector(c) for c in buffer.channels]
    per_channel: list[dict[str, Any]] = []
    total = len(planes) * len(_DETECTORS) + 1
    done = 0
    progress = jobs.thread_progress(ctx, 0.0, 0.9)
    for plane in planes:
        found: dict[str, Any] = {}
        for name, detect in _DETECTORS:
            found[name] = detect(plane, sr)
            done += 1
            progress(done / total, "detect")
        found["clip_regions"] = libsonare.metering_detect_clipping(plane, sr)
        per_channel.append(found)
    return per_channel, libsonare.mastering_repair_analyze(planes, sr)


def _worst(
    per_channel: list[dict[str, Any]], severity: Callable[[dict[str, Any]], float]
) -> tuple[int, dict[str, Any]]:
    index = max(range(len(per_channel)), key=lambda i: severity(per_channel[i]))
    return index, per_channel[index]


def _clip_metrics(clip: Any, n: int, regions: Any) -> dict[str, Any]:
    return {
        "clipped_samples": clip.clipped_samples,
        "clipped_run_count": clip.run_count,
        "clipped_region_count": len(regions.regions),
        "clipped_ratio": _num(regions.clipping_ratio, 6),
        "flat_top_run_count": clip.flat_run_count,
        "longest_flat_run_samples": clip.longest_flat_run_samples,
        "flat_top_ratio": _num(clip.flat_sample_count / n, 4),
        "flat_level_ratio": _num(clip.flat_level, 4),
    }


def _click_metrics(click: Any) -> dict[str, Any]:
    return {
        "click_count": click.count,
        "clicks_per_sec": _num(click.per_second, 2),
        "longest_run_samples": click.longest_run_samples,
    }


def _crackle_metrics(crackle: Any) -> dict[str, Any]:
    return {
        "crackle_samples": crackle.sample_count,
        "crackles_per_sec": _num(crackle.per_second, 2),
    }


def _noise_metrics(noise: Any) -> dict[str, Any]:
    return {"floor_dbfs": _num(noise.floor_dbfs, 1)}


def _hum_metrics(hum: Any) -> dict[str, Any]:
    return {
        "fundamental_hz": _num(hum.fundamental_hz, 1),
        "prominence_ratio": _num(hum.fundamental_prominence, 2),
    }


def _reverb_metrics(reverb: Any) -> dict[str, Any]:
    return {"late_decay_ratio_db": _num(reverb.late_decay_ratio_db, 2)}


def _silence_metrics(head: int, tail: int, sr: int) -> dict[str, Any]:
    return {"head_sec": _num(head / sr, 3), "tail_sec": _num(tail / sr, 3)}


def _suggested_stages(analysis: Any, warnings: list[str]) -> list[dict[str, Any]]:
    stages = []
    for entry in analysis.recommended:
        if entry.stage not in REPAIR_STAGES:
            warnings.append(
                f"The analysis recommended an unknown stage {entry.stage!r}; it is left out."
            )
            continue
        params = {
            f.name: _plain(getattr(entry, f.name), 6)
            for f in dataclasses.fields(entry)
            if f.name != "stage" and getattr(entry, f.name) is not None
        }
        stages.append({"stage": entry.stage, "params": params})
    return stages


def _reason(analysis: Any, stage: str) -> str | None:
    for line in analysis.explanation:
        if line.startswith(stage):
            return line
    return None


def _phase(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    if buffer.n_channels != 2:
        return {"applicable": False, "reason": "needs a stereo file"}
    sr = buffer.sample_rate
    left, right = (_vector(c) for c in buffer.channels)
    corr = libsonare.metering_stereo_correlation(left, right, sr)
    width = libsonare.metering_stereo_width(left, right, sr)
    p_left = float(np.mean(left.astype(np.float64) ** 2))
    p_right = float(np.mean(right.astype(np.float64) ** 2))
    p_mid = float(np.mean(((left.astype(np.float64) + right) / 2.0) ** 2))
    mean_power = (p_left + p_right) / 2.0
    fold = 10.0 * math.log10(max(p_mid, 1e-30) / mean_power) if mean_power > 0 else None
    ms = 20.0 * math.log10(width) if math.isfinite(width) and width > 0 else None
    return {
        "applicable": True,
        "stereo_correlation": _num(corr),
        "side_to_mid_db": _num(ms, 2),
        "mono_fold_loss_db": _num(fold, 2),
        "flagged": bool(corr < 0 or (fold is not None and fold < MONO_FOLD_LOSS_FLAG_DB)),
    }


def _head_tail(per_channel: list[dict[str, Any]], n: int, joint: Any | None) -> tuple[int, int]:
    """Samples of leading and trailing silence.

    A stereo file uses the kept range of the stereo trim detector; otherwise the shortest
    per channel is what the file has.
    """
    if joint is not None:
        return joint.first, n - joint.last_exclusive
    head = min(d["trim"].first for d in per_channel)
    tail = min(n - d["trim"].last_exclusive for d in per_channel)
    return head, tail


def _crest_db(buffer: audio_io.AudioBuffer) -> float:
    sr = buffer.sample_rate
    if buffer.n_channels == 2:
        left, right = (_vector(c) for c in buffer.channels)
        return libsonare.metering_crest_factor_db_stereo(left, right, sr)
    return libsonare.metering_crest_factor_db(_vector(buffer.mono()), sr)


def _noise_bands(noise: Any, sr: int) -> list[dict[str, Any]]:
    """The noise floor per band on the detector's grid; bands narrower than a bin are left out."""
    bins = libsonare.mastering_repair_noise_band_bins(sr, NOISE_FFT)
    return [
        {
            "low_hz": _num(bins[k] * sr / NOISE_FFT, 1),
            "high_hz": _num(min(bins[k + 1] * sr / NOISE_FFT, sr / 2), 1),
            "floor_dbfs": _num(level, 1),
        }
        for k, level in enumerate(noise.band_floor_dbfs)
        if bins[k] != bins[k + 1]
    ]


def _mono_compat(buffer: audio_io.AudioBuffer, warnings: list[str]) -> dict[str, Any]:
    """The library's mono-fold check, overall and per log-spaced band."""
    if buffer.n_channels != 2:
        warnings.append("monoCompat needs a stereo file and was skipped.")
        return {"applicable": False}
    sr = buffer.sample_rate
    left, right = (_vector(c) for c in buffer.channels)
    whole = libsonare.mastering_analyze_stereo("stereo.monoCompatCheck", left, right, sr)
    bands = libsonare.mastering_analyze_stereo("stereo.monoCompatCheckLogBands", left, right, sr)
    return {
        "applicable": True,
        "likely_mono_compatible": bool(cast(Any, whole).likely_mono_compatible),
        "stereo_correlation": _num(cast(Any, whole).correlation),
        "side_to_mid_ratio": _num(cast(Any, whole).width),
        "mono_peak_db": _db(cast(Any, whole).mono_peak ** 2),
        "side_rms_db": _db(cast(Any, whole).side_rms ** 2),
        "bands": [
            {
                "low_hz": _num(b.low_hz, 1),
                "high_hz": _num(b.high_hz, 1),
                "stereo_correlation": _num(b.correlation),
                "side_rms_db": _db(b.side_rms**2),
            }
            for b in cast(Any, bands).bands
        ],
    }


def _mastering_profile(buffer: audio_io.AudioBuffer, warnings: list[str]) -> dict[str, Any]:
    """The mastering assistant's reading of loudness, spectral balance and dynamics."""
    sr = buffer.sample_rate
    if buffer.n_channels == 2:
        left, right = (_vector(c) for c in buffer.channels)
        profile = libsonare.mastering_audio_profile_stereo(left, right, sr)
    else:
        if buffer.n_channels > 2:
            warnings.append("masteringProfile read the mono downmix of the channels.")
        profile = libsonare.mastering_audio_profile(_vector(buffer.mono()), sr)
    loud, spec, dyn = profile.loudness, profile.spectral, profile.dynamics
    return {
        "tempo_bpm": _num(profile.bpm, 2),
        "tempo_confidence": _num(profile.bpm_confidence, 2),
        "integrated_lufs": _num(loud.integrated_lufs, 2),
        "loudness_range_lu": _num(loud.loudness_range_lu, 2),
        "true_peak_dbtp": _num(loud.true_peak_dbtp, 2),
        "crest_factor_db": _num(loud.crest_factor_db, 2),
        "band_rms_db": {
            "sub": _num(spec.sub_rms_db, 1),
            "low": _num(spec.low_rms_db, 1),
            "low_mid": _num(spec.low_mid_rms_db, 1),
            "mid": _num(spec.mid_rms_db, 1),
            "high_mid": _num(spec.high_mid_rms_db, 1),
            "high": _num(spec.high_rms_db, 1),
            "air": _num(spec.air_rms_db, 1),
        },
        "centroid_hz": _num(spec.centroid_hz, 1),
        "rolloff_hz": _num(spec.rolloff_hz, 1),
        "flatness_ratio": _num(spec.flatness, 6),
        "short_term_loudness_spread_lu": _num(dyn.short_term_lufs_std, 2),
        "attacks_per_sec": _num(dyn.attack_per_second, 2),
        "sustain_ratio": _num(dyn.sustain_ratio, 3),
    }


_CHECKS: dict[str, Callable[[audio_io.AudioBuffer, list[str]], dict[str, Any]]] = {
    "monoCompat": _mono_compat,
    "masteringProfile": _mastering_profile,
}


def _issues(
    buffer: audio_io.AudioBuffer,
    per_channel: list[dict[str, Any]],
    analysis: Any,
    stages: list[dict[str, Any]],
    phase: dict[str, Any],
    bandwidth: dict[str, Any],
    dc: list[float],
    silent_ratio: float,
    joint_trim: Any | None,
    crest_db: float,
) -> list[dict[str, Any]]:
    sr = buffer.sample_rate
    suggested = {s["stage"] for s in stages}
    n = buffer.frames
    rows: list[dict[str, Any]] = []

    def stage_issue(
        issue: str,
        stage: str,
        key: str,
        severity: Callable[[Any], float],
        metrics: Callable[[Any], dict[str, Any]],
    ) -> None:
        ch, found = _worst(per_channel, lambda d: severity(d[key]))
        rows.append(
            {
                "issue": issue,
                "flagged": stage in suggested,
                "channel": ch,
                "metrics": metrics(found[key]),
                "fix": f"audio_repair stage '{stage}'" if stage in suggested else None,
                "note": _reason(analysis, stage) if stage not in suggested else None,
            }
        )

    ch, found = _worst(
        per_channel, lambda d: d["clipping"].clipped_samples + d["clipping"].flat_sample_count
    )
    clip = found["clipping"]
    clip_metrics = {
        **_clip_metrics(clip, n, found["clip_regions"]),
        "crest_factor_db": _num(crest_db, 2),
    }
    clipped = clip.clipped_samples > 0 or clip.flat_run_count >= FLAT_RUNS_FLAG
    rows.append(
        {
            "issue": "clipping",
            "flagged": clipped,
            "channel": ch,
            "metrics": clip_metrics,
            "fix": "audio_repair stage 'declip'" if "declip" in suggested else None,
            "note": None if "declip" in suggested or not clipped else _reason(analysis, "declip"),
        }
    )
    stage_issue("clicks", "declick", "clicks", lambda c: c.count, _click_metrics)
    stage_issue("crackle", "decrackle", "crackle", lambda c: c.per_second, _crackle_metrics)
    stage_issue("noise", "denoise", "noise", lambda c: c.floor_dbfs, _noise_metrics)
    stage_issue("hum", "dehum", "hum", lambda c: c.fundamental_prominence, _hum_metrics)
    worst_dc = max(range(len(dc)), key=lambda i: abs(dc[i]))
    rows.append(
        {
            "issue": "dc_offset",
            "flagged": abs(dc[worst_dc]) > DC_OFFSET_FLAG,
            "channel": worst_dc,
            "metrics": {"dc_offset_ratio": _num(dc[worst_dc], 6)},
            "fix": "audio_edit op 'dc_remove'" if abs(dc[worst_dc]) > DC_OFFSET_FLAG else None,
            "note": None,
        }
    )
    rows.append(
        {
            "issue": "phase",
            "flagged": bool(phase.get("flagged")),
            "channel": None,
            "metrics": {k: v for k, v in phase.items() if k != "flagged"},
            "fix": None,
            "note": "Negative correlation or a large mono-fold loss means cancellation in mono."
            if phase.get("flagged")
            else None,
        }
    )
    rows.append(
        {
            "issue": "bandwidth",
            "flagged": bool(bandwidth["limited"]),
            "channel": None,
            "metrics": bandwidth,
            "fix": None,
            "note": "Content above the limit is missing (low-pass or lossy source)."
            if bandwidth["limited"]
            else None,
        }
    )
    ch, found = _worst(per_channel, lambda d: d["reverb"].late_decay_ratio_db)
    rows.append(
        {
            "issue": "reverb",
            "flagged": "dereverb" in suggested,
            "channel": ch,
            "metrics": _reverb_metrics(found["reverb"]),
            "fix": "audio_repair stage 'dereverb'" if "dereverb" in suggested else None,
            "note": "Measurement only: a higher (less negative) ratio means more sustain; "
            "dereverb is never recommended automatically.",
        }
    )
    head, tail = _head_tail(per_channel, n, joint_trim)
    long_silence = max(head, tail) / sr > SILENCE_FLAG_SECONDS
    rows.append(
        {
            "issue": "silence",
            "flagged": long_silence,
            "channel": None,
            "metrics": {
                **_silence_metrics(head, tail, sr),
                "silent_frame_ratio": _num(silent_ratio, 4),
            },
            "fix": "audio_edit op 'trim_silence'" if long_silence else None,
            "note": None,
        }
    )
    return rows


def _channel_detectors(found: dict[str, Any], n: int, sr: int) -> dict[str, Any]:
    """One channel's detector results under the response's own key names."""
    trim = found["trim"]
    return {
        "clipping": _clip_metrics(found["clipping"], n, found["clip_regions"]),
        "clicks": _click_metrics(found["clicks"]),
        "crackle": _crackle_metrics(found["crackle"]),
        "noise": _noise_metrics(found["noise"]),
        "hum": _hum_metrics(found["hum"]),
        "reverb": _reverb_metrics(found["reverb"]),
        "silence": _silence_metrics(trim.first, n - trim.last_exclusive, sr),
    }


def _diagnose_summary(rows: list[dict[str, Any]], stages: list[dict[str, Any]]) -> str:
    flagged = [r["issue"] for r in rows if r["flagged"]]
    if not flagged:
        return "No defects were flagged."
    text = f"Flagged: {', '.join(flagged)}."
    if stages:
        text += f" Suggested repair stages: {', '.join(s['stage'] for s in stages)}."
    else:
        text += " No repair stage is suggested."
    return text


async def _diagnose(args: DiagnoseArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await _load(ctx, args.path, args.range, warnings, multichannel=True)
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem

    def work() -> dict[str, Any]:
        per_channel, analysis = _cached(
            buffer, "audio_diagnose.detect", {}, lambda: _run_detectors(buffer, ctx)
        )
        sr = buffer.sample_rate
        dc = [float(libsonare.metering_dc_offset(_vector(c), sr)) for c in buffer.channels]
        stages = _suggested_stages(analysis, warnings)
        bandwidth = _cached(
            buffer, "audio_diagnose.bandwidth", {}, lambda: bandwidth_limit(buffer.mono(), sr)
        )
        phase = _phase(buffer)
        joint = None
        if buffer.n_channels == 2:
            left, right = (_vector(c) for c in buffer.channels)
            joint = libsonare.mastering_repair_detect_trim_range_stereo(left, right, sr)
        silent_ratio = libsonare.metering_silence_ratio(_vector(buffer.mono()), sr)
        rows = _issues(
            buffer,
            per_channel,
            analysis,
            stages,
            phase,
            bandwidth,
            dc,
            silent_ratio,
            joint,
            _crest_db(buffer),
        )
        _, found = _worst(per_channel, lambda d: d["noise"].floor_dbfs)
        out = {
            "rows": rows,
            "stages": stages,
            "reasons": list(analysis.explanation),
            "per_channel": per_channel,
            "lufs": analysis.integrated_lufs,
            "noise_bands": _noise_bands(found["noise"], sr),
        }
        for check in args.checks or ():
            out[check] = _CHECKS[check](buffer, warnings)
        return out

    out = await jobs.run_blocking(work, ctx=ctx)
    if any(r["flagged"] and r["issue"] == "clipping" and r["fix"] is None for r in out["rows"]):
        warnings.append(
            "Clipping is flagged but declip is not suggested: louder audio shares the "
            "clipped level, so repairing at it would alter unclipped material."
        )
    data: dict[str, Any] = {
        "summary": _diagnose_summary(out["rows"], out["stages"]),
        "issues": out["rows"],
        "suggested_stages": out["stages"],
        "reasons": out["reasons"],
        "bandwidth": next(r["metrics"] for r in out["rows"] if r["issue"] == "bandwidth"),
        "n_channels": buffer.n_channels,
        "sample_rate": buffer.sample_rate,
    }
    if args.detail == "full":
        data["detectors"] = [
            {"channel": i, **_channel_detectors(found, buffer.frames, buffer.sample_rate)}
            for i, found in enumerate(out["per_channel"])
        ]
        data["integrated_lufs"] = _num(out["lufs"], 2)
        data["noise_floor_bands"] = out["noise_bands"]
    for check, key in (("monoCompat", "mono_compat"), ("masteringProfile", "mastering_profile")):
        if check in out:
            data[key] = out[check]
    window = _window_json(buffer)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _diagnose_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.damaged), "detail": "full"}


# --- #10 audio_acoustics ----------------------------------------------------------------

AcousticsMode = Literal["ir", "estimate"]


class AcousticsArgs(DetailArgs):
    path: str = Field(description="Audio file: an impulse response (mode ir) or a recording.")
    mode: AcousticsMode = Field(
        default="ir",
        description=(
            "'ir': the file is a measured or synthesized room impulse response; returns RT60, "
            "EDT, C50, C80, D50 overall and per octave band. 'estimate': the file is any "
            "recording (speech, music) or an impulse response; estimates the equivalent room "
            "(volume, dimensions, absorption, direct-to-reverberant ratio) blindly, which is "
            "slow on long files."
        ),
    )
    n_octave_bands: int = Field(
        default=6,
        ge=1,
        le=8,
        description=(
            "Octave bands to report, starting at 125 Hz and doubling: 6 covers 125 Hz to 4 kHz, "
            "8 reaches 16 kHz. Range 1 to 8."
        ),
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)


def _band_rows(
    rt60: np.ndarray,
    edt: np.ndarray | None,
    c50: np.ndarray | None,
    c80: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows = []
    for i, value in enumerate(rt60):
        rows.append(
            {
                "band_index": i,
                "center_hz": OCTAVE_BAND_FIRST_HZ * 2**i,
                "rt60_sec": _num(value),
                "edt_sec": _num(edt[i]) if edt is not None and i < len(edt) else None,
                "c50_db": _num(c50[i], 2) if c50 is not None and i < len(c50) else None,
                "c80_db": _num(c80[i], 2) if c80 is not None and i < len(c80) else None,
            }
        )
    return rows


def _ir_result(buffer: audio_io.AudioBuffer, bands: int) -> dict[str, Any]:
    warnings: list[str] = []
    mono = buffer.mono()
    crest = libsonare.metering_crest_factor_db(_vector(mono), buffer.sample_rate)
    if crest < IR_MIN_CREST_DB:
        warnings.append(
            f"The input has a crest factor of {crest:.1f} dB, which is unlike an impulse "
            "response; the values may be meaningless. Use mode 'estimate' for recordings."
        )
    result = libsonare.analyze_impulse_response(_vector(mono), buffer.sample_rate, bands)
    if not result.is_blind and result.confidence < 0.5:
        warnings.append(
            f"Low confidence ({result.confidence:.2f}): the decay could not be fitted well."
        )
    return {
        "rt60_sec": _num(result.rt60),
        "edt_sec": _num(result.edt),
        "c50_db": _num(result.c50, 2),
        "c80_db": _num(result.c80, 2),
        "d50_ratio": _num(result.d50),
        "confidence": _num(result.confidence, 2),
        "blind": bool(result.is_blind),
        "bands": _band_rows(
            result.rt60_bands, result.edt_bands, result.c50_bands, result.c80_bands
        ),
        "warnings": warnings,
    }


def _estimate_result(buffer: audio_io.AudioBuffer, bands: int) -> dict[str, Any]:
    warnings: list[str] = []
    result = libsonare.estimate_room(
        _vector(buffer.mono()), buffer.sample_rate, n_octave_bands=bands
    )
    rows = _band_rows(result.rt60_bands, None, None, None)
    for row, absorption in zip(rows, result.band_absorption, strict=False):
        row["absorption_ratio"] = _num(absorption)
    if not math.isfinite(result.volume):
        warnings.append(
            "No measurable decay was found (silence, or a recording without a fittable "
            "reverb tail); the room could not be estimated."
        )
    return {
        "volume_m3": _num(result.volume, 1),
        "dimensions": {
            "length_m": _num(result.length_m, 2),
            "width_m": _num(result.width_m, 2),
            "height_m": _num(result.height_m, 2),
        },
        "drr_db": _num(result.drr_db, 2),
        "confidence": _num(result.confidence, 2),
        "bands": rows,
        "warnings": warnings,
    }


def _acoustics_summary(mode: str, out: dict[str, Any]) -> str:
    if mode == "ir":
        return (
            f"RT60 {out['rt60_sec']} s, EDT {out['edt_sec']} s, C50 {out['c50_db']} dB, "
            f"C80 {out['c80_db']} dB (confidence {out['confidence']})."
        )
    if out["volume_m3"] is None:
        return "The room could not be estimated: no measurable decay."
    dims = out["dimensions"]
    return (
        f"Equivalent room of about {out['volume_m3']} m3 ({dims['length_m']} x {dims['width_m']} "
        f"x {dims['height_m']} m), direct-to-reverberant ratio {out['drr_db']} dB, "
        f"confidence {out['confidence']}. The shape is a prior-anchored guess, not a measurement."
    )


async def _acoustics(args: AcousticsArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await _load(ctx, args.path, args.range, warnings, multichannel=True)
    if args.mode == "estimate":
        audio_io.check_heavy(ACOUSTICS, buffer)
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem
    if buffer.n_channels > 1:
        warnings.append("The channels were averaged to mono.")
    compute = _ir_result if args.mode == "ir" else _estimate_result
    await ctx.progress(0.1, "analysing")

    def work() -> dict[str, Any]:
        return _cached(
            buffer,
            f"audio_acoustics.{args.mode}",
            {"bands": args.n_octave_bands},
            lambda: compute(buffer, args.n_octave_bands),
        )

    out = dict(await jobs.run_blocking(work, ctx=ctx))
    warnings.extend(out.pop("warnings"))
    data: dict[str, Any] = {"summary": _acoustics_summary(args.mode, out), "mode": args.mode}
    data.update(out)
    if args.detail == "concise":
        keep = ("band_index", "center_hz", "rt60_sec", "absorption_ratio")
        data["bands"] = [{k: v for k, v in b.items() if k in keep} for b in out["bands"]]
    window = _window_json(buffer)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _acoustics_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.sine_440), "mode": "ir", "n_octave_bands": 8, "detail": "full"}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=COMPARE,
            title="Compare audio files",
            description=(
                "Compares 2 to 8 audio files: loudness (LUFS, true peak), band balance, tempo "
                "and key per file, then the differences against the first file, the time offset "
                "between them and a null residual (what is left after matching loudness and "
                "aligning the delay, so a value near silence means the files are the same "
                "audio). In reference mode it takes exactly two files and runs the full "
                "reference analysis (loudness match, tonal balance, match-EQ curve, delay) of "
                "the first against the second, as when checking a mix against a reference "
                "track or an original against a mastered copy, and can write a level-matched "
                "blend of the two (write_ab) for listening. Mode align gives the anchors that "
                "place a take under a reference, and mode similarity shows how well the second "
                "file matches each stretch of the first; both read chroma, so pitch content "
                "only. Do not use it for one file "
                "(audio_info, audio_loudness) or to change anything (audio_master matches a "
                "reference). Example: "
                '{"paths": ["mix.wav", "reference.wav"], "mode": "reference"}.'
            ),
            input_model=CompareArgs,
            handler=_compare,
            read_only=True,
            truncatable=(
                "alignment.anchors",
                "similarity.best_matches",
                "reference.match_eq_curve",
                "reference.tonal_balance_log_bands",
                "differences",
                "inputs",
            ),
            budget_probe=_compare_probe,
        ),
        ToolDef(
            name=DIAGNOSE,
            title="Diagnose audio problems",
            description=(
                "Finds problems in a recording: clipping (including flat-topped plateaus below "
                "full scale), clicks and pops, crackle, background noise level, mains hum, "
                "reverberation, DC offset, phase problems and mono compatibility, a band limit "
                "(low-pass or lossy source), and leading or trailing silence; checks adds a "
                "mono-fold analysis and the mastering assistant's profile. Each issue is "
                "flagged with its measurements and a fix, and suggested_stages can be passed "
                "unchanged to audio_repair. Use it before repairing, or to ask 'what is wrong "
                "with this file'. Do not use it for loudness or tempo (audio_loudness, "
                "audio_analyze) or to fix the file (audio_repair). Example: "
                '{"path": "old_recording.wav"}.'
            ),
            input_model=DiagnoseArgs,
            handler=_diagnose,
            read_only=True,
            truncatable=("detectors", "issues"),
            budget_probe=_diagnose_probe,
        ),
        ToolDef(
            name=ACOUSTICS,
            title="Measure room acoustics",
            description=(
                "Measures room acoustics: from an impulse response it reports reverberation "
                "time (RT60), early decay time, clarity (C50, C80) and definition (D50) per "
                "octave band; from any recording it estimates the equivalent room (volume, "
                "dimensions, absorption, direct-to-reverberant ratio) blindly, which can take "
                "tens of seconds on a long file. Use it to judge a room, a reverb or a "
                "convolution impulse. Do not use it to add or remove reverb (audio_process, "
                "audio_repair) or to make an impulse response (audio_generate kind roomIr). "
                'Example: {"path": "hall_ir.wav", "mode": "ir", "n_octave_bands": 6}.'
            ),
            input_model=AcousticsArgs,
            handler=_acoustics,
            read_only=True,
            truncatable=("bands",),
            budget_probe=_acoustics_probe,
        ),
    ]
