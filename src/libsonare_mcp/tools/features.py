"""Spectral, timbre, chroma and tempogram features of one audio file: audio_features.

The tool is read-only and uses the mono downmix at the file's own sample rate. Times in results
are seconds on the file's own timeline, even when a `range` was analysed.
"""

from __future__ import annotations

import csv
import itertools
import re
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast, get_args

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, jobs, metering, paths, render
from ..core.pitch import PITCH_CLASS_NAMES
from ..core.response import (
    SeriesResolution,
    num,
    series_grid,
    summary_first,
)
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
    no_repeats,
)
from ..core.timefmt import TimeRange

NAMING_ALLOW: dict[str, str] = {
    "mean": "statistic in the feature's own unit",
    "std": "statistic in the feature's own unit",
    "p10": "statistic in the feature's own unit",
    "p50": "statistic in the feature's own unit",
    "p90": "statistic in the feature's own unit",
    "value": "feature value in the feature's own unit, which varies by feature",
}


HOP = 512


Feature = Literal[
    "centroid",
    "bandwidth",
    "rolloff",
    "flatness",
    "contrast",
    "zcr",
    "rms",
    "mfcc",
    "chroma",
    "tonnetz",
    "onsetStrength",
    "tempogram",
    "chromaCqt",
    "chromaCens",
    "nnlsChroma",
    "bassChroma",
    "mfccDelta",
    "spectralFlux",
    "poly",
    "onsetStrengthMulti",
    "plp",
    "fourierTempogram",
    "cyclicTempogram",
    "tempogramRatio",
    "spectrum",
]
FEATURE_NAMES: tuple[str, ...] = get_args(Feature)
DEFAULT_FEATURES: list[Feature] = ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]
TONNETZ_LABELS = ["fifth_x", "fifth_y", "minor_x", "minor_y", "major_x", "major_y"]
TEMPO_BPM_RANGE = (30.0, 300.0)
TEMPOGRAM_WIN = 384
# Frames of lag window at this rate or below; above it the window grows to cover the same time.
TEMPOGRAM_WIN_RATE = 48000
TEMPOGRAMS = ("tempogram", "tempogramRatio")
# Tempograms whose statistics and series are reduced to the strongest tempo per frame.
COMPACTED_TEMPOGRAMS = ("tempogram", "fourierTempogram")
# Octave bands of the spectrum feature: lower edges from 31.25 Hz, as many as fit below Nyquist.
SPECTRUM_FIRST_BAND_HZ = 31.25
SPECTRUM_N_FFT = 2048


class FeaturesArgs(DetailArgs):
    path: str = Field(description="Audio file to compute features for.")
    features: list[Feature] = Field(
        default_factory=lambda: list(DEFAULT_FEATURES),
        min_length=1,
        description=(
            "Features: centroid, bandwidth, rolloff, flatness, contrast, zcr, rms, mfcc, "
            "mfccDelta, chroma, chromaCqt, chromaCens, nnlsChroma, bassChroma, tonnetz, "
            "onsetStrength, onsetStrengthMulti, spectralFlux, poly, plp, tempogram, "
            "fourierTempogram, cyclicTempogram, tempogramRatio, spectrum (octave-band level in "
            f"dB over time, floored {render.DB_RANGE:g} dB below its loudest cell like the mel "
            "view). Defaults to centroid, bandwidth, rolloff, flatness, zcr, rms."
        ),
    )
    tempogram_mode: libsonare.TempogramMode | None = Field(
        default=None,
        description=(
            "Tempogram method for tempogram: autocorrelation or cosine. Omit for the "
            "library default (autocorrelation)."
        ),
    )
    aggregate: Literal["stats", "series", "export"] = Field(
        default="stats",
        description=(
            "stats: mean/std/p10/p50/p90 per feature (and per row for mfcc, chroma, ...); "
            "series: values over time at 'resolution'; export: write the full matrices to files."
        ),
    )
    resolution: SeriesResolution = Field(
        default="medium",
        description="Series density for aggregate series: coarse 0.5, medium 1, fine 4 points/s.",
    )
    export_format: Literal["npy", "csv"] = Field(
        default="npy",
        description="File type for aggregate export: npy (float32 array, rows x frames) or csv.",
    )
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP)

    _unique = field_validator("features")(no_repeats)


def _series_key(feature: str) -> str:
    """The snake_case response key of a lowerCamel feature token."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", feature).lower()


def _matrix(values: Any) -> np.ndarray:
    """``values`` as a float32 ``(rows, frames)`` array; a vector becomes one row."""
    arr = np.asarray(values, dtype=np.float32)
    return arr.reshape(1, -1) if arr.ndim == 1 else arr


def _spectrum_bands(buffer: audio_io.AudioBuffer) -> tuple[np.ndarray, list[str]]:
    """Octave-band levels in dB (rows) of each ``HOP`` frame, from ``metering_spectrum``.

    The scale is the mel view's: dB re 1, floored ``render.DB_RANGE`` below the loudest cell.
    """
    sr = buffer.sample_rate
    mono = np.pad(buffer.mono(), (0, SPECTRUM_N_FFT))
    edges = [e for e in (SPECTRUM_FIRST_BAND_HZ * 2.0**i for i in range(16)) if e < sr / 2]
    n = max(1, -(-buffer.frames // HOP))
    power = np.stack(
        [
            np.asarray(
                libsonare.metering_spectrum(
                    cast(Any, mono[i * HOP : i * HOP + SPECTRUM_N_FFT]), sr, n_fft=SPECTRUM_N_FFT
                ).power,
                dtype=np.float64,
            )
            for i in range(n)
        ]
    )
    freqs = np.fft.rfftfreq(SPECTRUM_N_FFT, 1.0 / sr)
    bounds = [*edges, sr / 2 + 1.0]
    rows = []
    for low, high in itertools.pairwise(bounds):
        band = power[:, (freqs >= low) & (freqs < high)].sum(axis=1)
        rows.append(band)
    db = metering.grid_db(np.asarray(rows), power=True, top_db=render.DB_RANGE)
    return db, [f"band_{e:g}_hz" for e in edges]


def _tempogram_window(sr: int) -> int:
    """Lag window in frames: at least the time it spans at ``TEMPOGRAM_WIN_RATE``."""
    return max(TEMPOGRAM_WIN, round(TEMPOGRAM_WIN * sr / TEMPOGRAM_WIN_RATE))


def _feature_matrix(
    buffer: audio_io.AudioBuffer, name: str, tempogram_mode: str | None = None
) -> tuple[np.ndarray, list[str]]:
    """Feature as a ``(rows, frames)`` array with row labels, at hop 512 and the file's own rate."""
    sr = buffer.sample_rate
    audio = audio_io.to_sonare(buffer)
    mono = cast(Any, buffer.mono())
    simple: dict[str, Callable[[], Any]] = {
        "centroid": audio.spectral_centroid,
        "bandwidth": audio.spectral_bandwidth,
        "rolloff": audio.spectral_rolloff,
        "flatness": audio.spectral_flatness,
        "zcr": audio.zero_crossing_rate,
        "rms": audio.rms_energy,
        "onsetStrength": audio.onset_strength,
    }
    if name in simple:
        return _matrix(simple[name]()), [name]
    if name == "contrast":
        matrix = np.asarray(libsonare.spectral_contrast(mono, sr), np.float32)
        return matrix, [f"band_{i}" for i in range(matrix.shape[0])]
    if name == "mfcc":
        matrix = _matrix(audio.mfcc().coefficients)
        return matrix, [f"mfcc_{i}" for i in range(matrix.shape[0])]
    if name in ("chroma", "tonnetz"):
        chroma = audio.chroma()
        if name == "chroma":
            return _matrix(chroma.features), list(PITCH_CLASS_NAMES)
        return _matrix(libsonare.tonnetz(chroma.features)), TONNETZ_LABELS
    chromas: dict[str, Callable[..., Any]] = {
        "chromaCqt": libsonare.chroma_cqt,
        "chromaCens": libsonare.chroma_cens,
        "bassChroma": libsonare.bass_chroma,
    }
    if name in chromas:
        return _matrix(chromas[name](mono, sr, hop_length=HOP).features), list(PITCH_CLASS_NAMES)
    if name == "nnlsChroma":
        return _matrix(libsonare.nnls_chroma(mono, sr, hop_length=HOP)), list(PITCH_CLASS_NAMES)
    if name == "mfccDelta":
        matrix = _matrix(libsonare.mel_delta(_matrix(audio.mfcc().coefficients)))
        return matrix, [f"mfcc_delta_{i}" for i in range(matrix.shape[0])]
    if name == "spectralFlux":
        return _matrix(libsonare.spectral_flux(mono, sr, hop_length=HOP)), [name]
    if name == "poly":
        matrix = _matrix(libsonare.poly_features(mono, sr, hop_length=HOP))
        return matrix, [f"coefficient_{i}" for i in range(matrix.shape[0])]
    if name == "onsetStrengthMulti":
        matrix = _matrix(libsonare.onset_strength_multi(mono, sr, hop_length=HOP))
        return matrix, [f"band_{i}" for i in range(matrix.shape[0])]
    if name == "spectrum":
        return _spectrum_bands(buffer)
    envelope = audio.onset_strength()
    window = _tempogram_window(sr)
    if name == "plp":
        return _matrix(libsonare.plp(envelope, sr, HOP)), [name]
    if name == "fourierTempogram":
        matrix = _matrix(libsonare.fourier_tempogram(envelope, sr, HOP, window))
        return matrix, [f"bin_{i}" for i in range(matrix.shape[0])]
    if name == "cyclicTempogram":
        matrix = _matrix(libsonare.cyclic_tempogram(envelope, sr, HOP, window))
        return matrix, [f"bin_{i}" for i in range(matrix.shape[0])]
    mode: dict[str, Any] = {} if tempogram_mode is None else {"mode": tempogram_mode}
    base = libsonare.tempogram(envelope, sr, HOP, window, **mode)
    if name == "tempogramRatio":
        ratios = np.asarray(libsonare.tempogram_ratio(base, sr, HOP), dtype=np.float32)
        return ratios.reshape(-1, 1), [f"factor_{i}" for i in range(ratios.size)]
    matrix = _matrix(base)
    return matrix, [f"lag_{i}" for i in range(matrix.shape[0])]


def _compact(
    name: str, matrix: np.ndarray, labels: list[str], sr: int
) -> tuple[np.ndarray, list[str]]:
    """Statistics/series form: a tempogram is reduced to its strongest tempo per frame."""
    if name not in COMPACTED_TEMPOGRAMS:
        return matrix, labels
    rows = np.arange(matrix.shape[0])
    with np.errstate(divide="ignore"):
        if name == "tempogram":
            bpm = 60.0 * sr / (HOP * rows)
        else:
            bpm = 60.0 * rows * sr / (HOP * _tempogram_window(sr))
    allowed = (bpm >= TEMPO_BPM_RANGE[0]) & (bpm <= TEMPO_BPM_RANGE[1])
    best = np.argmax(np.where(allowed[:, None], matrix, -np.inf), axis=0)
    return bpm[best].astype(np.float32).reshape(1, -1), ["tempo_bpm"]


def _stats_rows(name: str, matrix: np.ndarray, labels: list[str]) -> list[dict[str, Any]]:
    rows = []
    for label, values in zip(labels, matrix, strict=True):
        p10, p50, p90 = np.nanpercentile(values, [10, 50, 90])
        row: dict[str, Any] = {"feature": name}
        if matrix.shape[0] > 1:
            row["row"] = label
        row.update(
            mean=num(np.nanmean(values), 4),
            std=num(np.nanstd(values), 4),
            p10=num(p10, 4),
            p50=num(p50, 4),
            p90=num(p90, 4),
        )
        rows.append(row)
    return rows


def _write_export(
    tool: str,
    stem: str,
    name: str,
    matrix: np.ndarray,
    labels: list[str],
    times: np.ndarray,
    fmt: str,
) -> Path:
    target = paths.resolve_output(
        tool, None, stem=stem, tag=f"features.{name}", ext=fmt, overwrite=False
    )

    def write(tmp: Path) -> None:
        if fmt == "npy":
            with tmp.open("wb") as handle:
                np.save(handle, matrix.astype(np.float32, copy=False))
            return
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["time_sec", *labels])
            for i, t in enumerate(times):
                writer.writerow([f"{t:.4f}", *(f"{v:.6g}" for v in matrix[:, i])])

    return paths.atomic_write(tool, target, write)


def _features_blocking(
    buffer: audio_io.AudioBuffer, args: FeaturesArgs, stem: str, ctx: ToolContext
) -> dict[str, Any]:
    report = jobs.thread_progress(ctx)
    tool = "audio_features"
    sr = buffer.sample_rate
    offset = audio_io.window_offset(buffer)
    stats: list[dict[str, Any]] = []
    series: dict[str, list[dict[str, Any]]] = {}
    files: list[dict[str, Any]] = []
    exported: list[Path] = []
    try:
        for i, name in enumerate(args.features):
            report(i / len(args.features), f"computing {name}")

            def compute(n: str = name) -> Any:
                return _feature_matrix(buffer, n, args.tempogram_mode)

            if name in TEMPOGRAMS:
                matrix, labels = compute()
            else:
                matrix, labels = audio_io.cached(
                    buffer, "audio_features", {"feature": name}, compute
                )
            times = np.arange(matrix.shape[1]) * HOP / sr
            small, small_labels = _compact(name, matrix, labels, sr)
            stats.extend(_stats_rows(name, small, small_labels))
            if args.aggregate == "series":
                grid = series_grid(times, args.resolution)
                points = []
                for j in grid:
                    t = num(times[j] + offset, 3)
                    if small.shape[0] == 1:
                        points.append({"time_sec": t, "value": num(small[0, j], 4)})
                    else:
                        points.append({"time_sec": t, "values": [num(v, 4) for v in small[:, j]]})
                series[_series_key(name)] = points
            elif args.aggregate == "export":
                path = _write_export(
                    tool, stem, name, matrix, labels, times + offset, args.export_format
                )
                exported.append(path)
                files.append(
                    {
                        "path": str(path),
                        "kind": "features",
                        "format": args.export_format,
                        "feature": name,
                        "shape": [int(matrix.shape[0]), int(matrix.shape[1])],
                    }
                )
    except BaseException:
        for path in exported:
            path.unlink(missing_ok=True)
        raise
    kinds = ", ".join(args.features)
    if args.aggregate == "export":
        summary = (
            f"Wrote {len(files)} feature files ({args.export_format}): rows are dimensions, "
            f"columns are frames of {HOP / sr * 1000:.1f} ms."
        )
    elif args.aggregate == "series":
        summary = f"Series for {kinds} at {args.resolution} resolution; time_sec is in seconds."
    else:
        summary = f"Statistics (mean, std, p10, p50, p90) of {kinds} over the audio."
    data: dict[str, Any] = {
        "summary": summary,
        "feature_hop_sec": num(HOP / sr, 6),
        "n_frames": int(np.ceil(buffer.frames / HOP)),
        "stats": stats,
    }
    if series:
        data["series"] = series
    if files:
        data["files"] = files
    notes: list[str] = []
    if set(COMPACTED_TEMPOGRAMS) & set(args.features):
        notes.append(
            "tempogram and fourierTempogram statistics and series show the strongest tempo "
            "(BPM) per frame; export writes the full matrix"
        )
    if "tempogramRatio" in args.features:
        notes.append("tempogramRatio is one value per tempo factor for the whole audio")
    if notes:
        data["warnings"] = notes
    return data


async def _features_handler(args: FeaturesArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = audio_io.accept_loaded(
        ctx,
        await jobs.run_blocking(
            audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
        ),
    )
    stem = ctx.stem or "audio"
    data = await jobs.run_blocking(_features_blocking, buffer, args, stem, ctx, ctx=ctx)
    return ToolResult(summary_first(data, warnings))


def _features_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "features": list(FEATURE_NAMES),
        "aggregate": "series",
        "resolution": "fine",
        "detail": "full",
    }


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="audio_features",
            title="Extract audio features (MFCC, chroma, spectral)",
            description=(
                "Computes music-information-retrieval features at the file's own sample rate: "
                "spectral centroid, bandwidth, rolloff, flatness and contrast, zero-crossing "
                "rate, RMS, MFCC and its deltas, four chroma variants, tonnetz, onset strength "
                "(also per band), spectral flux, polynomial features, PLP, several tempogram "
                "forms and an octave-band spectrum over time. Returns "
                "statistics (mean, std, p10, p50, p90), a time series at a chosen resolution, "
                "or exports the full matrices as npy or csv files in the output directory for "
                "further processing. Use it for brightness/timbre comparisons and as input to "
                "your own scripts. Do not use it for loudness (audio_loudness), tempo or key "
                "(audio_analyze) or to look at a spectrogram (audio_visualize). Example: "
                '{"path": "take.wav", "features": ["mfcc", "chroma"], "aggregate": '
                '"export", "export_format": "csv"}.'
            ),
            input_model=FeaturesArgs,
            handler=_features_handler,
            read_only=True,
            truncatable=(*(f"series.{_series_key(name)}" for name in FEATURE_NAMES), "stats"),
            budget_probe=_features_probe,
        ),
    ]
