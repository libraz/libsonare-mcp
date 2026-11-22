"""Measurement and analysis of one audio file: info, analyze, loudness, pitch, features.

All five tools are read-only. Measurements use every channel (BS.1770 channel summing for
loudness, per-channel peaks); music analysis uses the mono downmix at the file's own
sample rate. Times in results are seconds on the file's own timeline, even when a `range`
was analysed; bar and beat numbers count from the start of the analysed range. Heavy
results are cached by file identity in ``core.cache.analysis_cache``.

Bar/beat positions come from the analysis beat grid, extended backwards to the start of the
audio and forwards to its end, so every time maps to a bar and beat; a grid with fewer than
two beats yields ``null`` instead.
"""

from __future__ import annotations

import bisect
import csv
import glob
import itertools
import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, cache, catalog, jobs, leadsheet, paths
from ..core.errors import ToolError, is_library_error
from ..core.schema import (
    DetailArgs,
    Fixtures,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange, format_time

# --- shared helpers ---------------------------------------------------------------------

Resolution = Literal["none", "coarse", "medium", "fine"]
SeriesResolution = Literal["coarse", "medium", "fine"]
POINTS_PER_SECOND: dict[str, float] = {"coarse": 0.5, "medium": 1.0, "fine": 4.0}
HOP = 512
MAX_PATHS = 50
DEFAULT_LIMIT = 200
NAMING_ALLOW: dict[str, str] = {
    "bar": "1-based bar number, a position index",
    "beat": "1-based beat number inside the bar, a position index",
    "confidence": "estimator score in [0, 1]",
    "correlation": "correlation coefficient in [-1, 1]",
    "strength": "raw onset-envelope value, scale depends on the material",
    "energy_level": "relative section energy in [0, 1]",
    "pitch_range_octaves": "span of the melody in octaves; the unit list has no octave unit",
    "pitch_stability": "score in [0, 1]",
    "brightness": "timbre score in [0, 1]",
    "warmth": "timbre score in [0, 1]",
    "density": "timbre score in [0, 1]",
    "roughness": "timbre score in [0, 1]",
    "complexity": "timbre score in [0, 1]",
    "crest_factor": "peak-to-RMS amplitude ratio",
    "syncopation": "score in [0, 1]",
    "pattern_regularity": "score in [0, 1]",
    "tempo_stability": "score in [0, 1]",
    "stereo_correlation": "correlation coefficient in [-1, 1]",
    "stereo_width": "side-to-mid amplitude ratio",
    "stability": "f0 stability of a note in [0, 1]",
    "bit_depth": "bits per sample, a count of bits",
    "size_bytes": "file size; the unit list has no byte unit",
    "mean": "statistic in the feature's own unit",
    "std": "statistic in the feature's own unit",
    "p10": "statistic in the feature's own unit",
    "p50": "statistic in the feature's own unit",
    "p90": "statistic in the feature's own unit",
    "value": "feature value in the feature's own unit, which varies by feature",
}
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
RANGE_HELP = (
    "Analyse only this window ({start_sec, end_sec}, in seconds); times in the result stay on "
    "the file's own timeline. Omit for the whole file."
)
RESOLUTION_HELP = (
    "Time-series density: none returns summary statistics only; coarse 0.5, medium 1 and "
    "fine 4 points per second return a list of points with time_sec and the measured value."
)
LOW_CONFIDENCE = 0.5


def _num(value: Any, digits: int = 3) -> float | None:
    """Round a number; non-finite and missing values become ``None``."""
    if value is None:
        return None
    number = float(value)
    return round(number, digits) if math.isfinite(number) else None


def _note_name(midi: int) -> str:
    return f"{NOTE_NAMES[midi % 12]}{midi // 12 - 1}"


def _hz_to_midi(hz: float) -> float:
    return 69.0 + 12.0 * math.log2(hz / 440.0)


def _mean_power_db(levels_db: Sequence[float]) -> float:
    """Combine per-channel dB levels into one level by averaging power."""
    return 10.0 * math.log10(sum(10 ** (v / 10.0) for v in levels_db) / len(levels_db))


def _pick(obj: Any, names: Sequence[str], digits: int = 3) -> dict[str, Any]:
    """Selected numeric/text attributes of a library result object."""
    out: dict[str, Any] = {}
    for name in names:
        value = getattr(obj, name, None)
        out[name] = (
            _num(value, digits)
            if isinstance(value, float) and not isinstance(value, bool)
            else value
        )
    return out


def _series_grid(times: np.ndarray, resolution: str) -> np.ndarray:
    """Indices into ``times`` closest to a regular grid at the resolution's rate."""
    step = 1.0 / POINTS_PER_SECOND[resolution]
    grid = np.arange(times[0], times[-1] + 1e-9, step)
    pos = np.interp(grid, times, np.arange(times.size))
    return np.clip(np.rint(pos).astype(int), 0, times.size - 1)


def _series(
    times: np.ndarray,
    values: np.ndarray,
    resolution: str,
    offset: float,
    value_key: str,
    digits: int = 3,
) -> list[dict[str, Any]]:
    """``[{time_sec, <value_key>}]`` resampled to the resolution; ``offset`` moves the time
    onto the file timeline."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.size == 0:
        return []
    return [
        {"time_sec": round(float(times[i] + offset), 3), value_key: _num(values[i], digits)}
        for i in _series_grid(times, resolution)
    ]


def _window_offset(buffer: audio_io.AudioBuffer) -> float:
    return buffer.window[0] if buffer.window else 0.0


def _page(
    items: list[Any], offset: int, limit: int, field: str, truncated: list[dict[str, Any]]
) -> list[Any]:
    """The ``offset``/``limit`` slice of ``items``.

    Records a cursor when more remain, and the total when ``offset`` is past the end.
    """
    page = items[offset : offset + limit]
    record: dict[str, Any] = {"field": field, "returned": len(page), "total": len(items)}
    if offset + len(page) < len(items):
        truncated.append({**record, "next_offset": offset + len(page)})
    elif offset > 0 and not page:
        truncated.append(record)
    return page


def _summary_first(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    """``data`` with ``summary`` first and ``warnings`` (the caller's, then its own) last."""
    merged = [*warnings, *data.pop("warnings", [])]
    out = {"summary": data.pop("summary"), **data}
    if merged:
        out["warnings"] = merged
    return out


async def _load(
    ctx: ToolContext,
    path: str,
    window: TimeRange | None,
    warnings: list[str],
    *,
    multichannel: bool = False,
    heavy: bool = False,
) -> audio_io.AudioBuffer:
    """Decode (and slice) an input, name the response spill after it, check its limits.

    A window clipped to the file length is reported in ``warnings``.
    """
    buffer = await jobs.run_blocking(audio_io.load_range, ctx.tool, path, window, warnings, ctx=ctx)
    audio_io.require_channels(ctx.tool, buffer, allow_multichannel=multichannel)
    if heavy:
        audio_io.check_heavy(ctx.tool, buffer)
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem
    return buffer


def _cached(buffer: audio_io.AudioBuffer, function: str, args: dict[str, Any], compute: Callable):
    return cache.analysis_cache().get_or_compute(buffer.key, function, args, buffer.window, compute)


def _channel_audio(buffer: audio_io.AudioBuffer) -> list[libsonare.Audio]:
    return [
        libsonare.Audio.from_buffer(cast(Any, np.ascontiguousarray(ch)), buffer.sample_rate)
        for ch in buffer.channels
    ]


def _interleaved(buffer: audio_io.AudioBuffer) -> Any:
    return cast(Any, np.ascontiguousarray(buffer.channels.T).reshape(-1))


# --- beat grid: seconds -> bar and beat -------------------------------------------------


class BeatGrid:
    """Maps a time to a 1-based ``(bar, beat)`` using the analysis beats and downbeats.

    The grid is extended backwards (by the median beat interval, then to a bar boundary) so
    the first bar starts at or before the start of the audio, and forwards to its end.
    """

    def __init__(
        self,
        beats: Sequence[float],
        downbeats: Sequence[int],
        numerator: int,
        duration: float,
    ) -> None:
        self.valid = len(beats) >= 2
        self.beats: list[float] = []
        self.starts: list[int] = []
        if not self.valid:
            return
        numerator = max(1, numerator)
        times = [float(t) for t in beats]
        interval = float(np.median(np.diff(times)))
        if interval <= 0:
            self.valid = False
            return
        lead = 0
        while times[0] - lead * interval > 0.25 * interval:
            lead += 1
        first_down = (downbeats[0] if downbeats else 0) + lead
        lead += (-first_down) % numerator
        front = [times[0] - k * interval for k in range(lead, 0, -1)]
        tail = []
        while times[-1] + len(tail) * interval < duration:
            tail.append(times[-1] + (len(tail) + 1) * interval)
        self.beats = front + times + tail
        actual = [d + lead for d in downbeats] if downbeats else [lead]
        starts = [actual[0] - j * numerator for j in range(actual[0] // numerator, 0, -1)]
        starts += actual
        while starts[-1] + numerator < len(self.beats):
            starts.append(starts[-1] + numerator)
        self.starts = starts

    def locate(self, t: float) -> tuple[int | None, int | None]:
        """The ``(bar, beat)`` containing second ``t``, or ``(None, None)`` without a grid."""
        if not self.valid:
            return None, None
        index = max(0, bisect.bisect_right(self.beats, t) - 1)
        bar = bisect.bisect_right(self.starts, index)
        if bar == 0:
            return 1, 1
        return bar, index - self.starts[bar - 1] + 1

    def tag(self, t: float) -> dict[str, Any]:
        """``{bar, beat}`` for a slice-relative time, as a response fragment."""
        bar, beat = self.locate(t)
        return {"bar": bar, "beat": beat}


# --- #3 audio_info ----------------------------------------------------------------------


class InfoArgs(DetailArgs):
    path: str | None = Field(
        default=None, description="Audio file to inspect; give either 'path' or 'paths'."
    )
    paths: list[str] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PATHS,
        description=(
            f"Several files or glob patterns (for example '~/Music/*.wav'), at most {MAX_PATHS} "
            "files after expansion. A file that cannot be read is reported in its own entry."
        ),
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @model_validator(mode="after")
    def _one_source(self) -> InfoArgs:
        if (self.path is None) == (self.paths is None):
            raise ValueError("give exactly one of 'path' or 'paths'")
        return self


def _expand_inputs(tool: str, args: InfoArgs) -> list[str]:
    raw = [args.path] if args.path is not None else list(args.paths or [])
    found: list[str] = []
    for item in raw:
        resolved = paths.expand(tool, item)
        if any(c in str(resolved) for c in "*?["):
            files = [
                m for m in sorted(glob.glob(str(resolved), recursive=True)) if Path(m).is_file()
            ]
            if not files:
                raise ToolError(
                    f"{tool}: the pattern {item} matches no files. Check the directory and "
                    "the pattern."
                )
            found.extend(files)
        else:
            found.append(str(resolved))
    unique = list(dict.fromkeys(found))
    if len(unique) > MAX_PATHS:
        raise ToolError(
            f"{tool}: {len(unique)} files match; at most {MAX_PATHS} are inspected at once. "
            "Narrow the pattern or split the list."
        )
    return unique


INFO_FULL_ONLY = ("tags", "size_bytes", "dc_offset_ratio", "silence_ratio", "clipped_region_count")


def _measure_levels(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    sr = buffer.sample_rate
    auds = _channel_audio(buffer)
    planes = [cast(Any, np.ascontiguousarray(ch, dtype=np.float32)) for ch in buffer.channels]
    clip_total = 0
    clip_regions = 0
    for a in auds:
        report = a.detect_clipping()
        clip_total += int(report.clipped_samples)
        clip_regions += len(report.regions)
    out: dict[str, Any] = {
        "peak_db": _num(max(libsonare.metering_peak_db(p, sr) for p in planes), 2),
        "rms_db": _num(_mean_power_db([libsonare.metering_rms_db(p, sr) for p in planes]), 2),
        "true_peak_dbtp": _num(max(a.true_peak_dbtp() for a in auds), 2),
        "dc_offset_ratio": _num(max(abs(a.dc_offset()) for a in auds), 6),
        "clipped_samples": clip_total,
        "clipped_region_count": clip_regions,
        "silence_ratio": _num(audio_io.to_sonare(buffer).silence_ratio(), 4),
        "stereo_correlation": None,
    }
    if buffer.duration >= 0.4:
        lufs = libsonare.lufs_interleaved(_interleaved(buffer), buffer.n_channels, sr)
        out["integrated_lufs"] = _num(lufs.integrated_lufs, 2)
    else:
        out["integrated_lufs"] = None
    if buffer.n_channels == 2:
        left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
        out["stereo_correlation"] = _num(libsonare.metering_stereo_correlation(left, right, sr), 3)
    return out


def _file_report(
    tool: str, path: str, window: TimeRange | None, full: bool, notes: list[str]
) -> dict[str, Any]:
    buffer = audio_io.load_range(tool, path, window, notes)
    levels = _cached(buffer, "audio_info.levels", {}, lambda: _measure_levels(buffer))
    info = buffer.info
    size = info.path.stat().st_size if info.path else None
    entry: dict[str, Any] = {
        "path": str(info.path),
        "container": info.format,
        "codec": info.subtype or info.format,
        "bit_depth": info.bit_depth,
        "duration_sec": _num(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "n_channels": buffer.n_channels,
        "size_bytes": size,
        "tags": dict(info.tags),
        **levels,
    }
    if not full:
        for name in INFO_FULL_ONLY:
            del entry[name]
    if buffer.window:
        entry["range"] = {"start_sec": buffer.window[0], "end_sec": buffer.window[1]}
    if buffer.duration < 0.4:
        notes.append("shorter than 0.4 s: integrated loudness is not measurable")
    return entry


def _info_summary(entries: list[dict[str, Any]]) -> str:
    ok = [e for e in entries if "error" not in e]
    if len(entries) > 1:
        bad = len(entries) - len(ok)
        return f"Inspected {len(ok)} of {len(entries)} files" + (
            f" ({bad} could not be read)." if bad else "."
        )
    e = ok[0]
    layout = {1: "mono", 2: "stereo"}.get(e["n_channels"], f"{e['n_channels']} ch")
    parts = [
        f"{Path(e['path']).name}: {e['codec']} in {e['container']}, "
        f"{format_time(e['duration_sec'])}",
        f"{e['sample_rate']} Hz {layout}.",
    ]
    if e["integrated_lufs"] is not None:
        parts.append(f"Integrated {e['integrated_lufs']} LUFS,")
    parts.append(f"true peak {e['true_peak_dbtp']} dBTP, sample peak {e['peak_db']} dBFS.")
    if e["clipped_samples"]:
        parts.append(f"{e['clipped_samples']} clipped samples.")
    return " ".join(parts)


async def _info_handler(args: InfoArgs, ctx: ToolContext) -> ToolResult:
    files = _expand_inputs(ctx.tool, args)
    ctx.stem = Path(files[0]).stem
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    full = args.detail == "full"
    for i, name in enumerate(files):
        await ctx.progress(i / len(files), f"measuring {Path(name).name}")
        notes: list[str] = []
        try:
            entries.append(
                await jobs.run_blocking(
                    _file_report, ctx.tool, name, args.range, full, notes, ctx=ctx
                )
            )
        except ToolError as exc:
            if len(files) == 1:
                raise
            entries.append({"path": name, "error": str(exc)})
            warnings.append(str(exc))
        warnings.extend(f"{Path(name).name}: {note}" for note in notes)
    if all("error" in e for e in entries):
        raise ToolError(entries[0]["error"])
    data: dict[str, Any] = {"summary": _info_summary(entries), "audio": entries}
    if warnings:
        data["warnings"] = warnings
    return ToolResult(data)


def _info_probe(fx: Fixtures) -> dict[str, Any]:
    names = ("sine_440", "clicks_120", "damaged", "lowpassed", "progression_c", "song_3min")
    return {"paths": [str(getattr(fx, name)) for name in names]}


# --- #4 audio_analyze -------------------------------------------------------------------

Aspect = Literal[
    "tempo",
    "beats",
    "onsets",
    "meter",
    "key",
    "chords",
    "sections",
    "melody",
    "tuning",
    "timbre",
    "dynamics",
    "rhythm",
    "hits",
]
ASPECTS: tuple[str, ...] = tuple(Aspect.__args__)  # type: ignore[attr-defined]
DEFAULT_ASPECTS: list[Aspect] = ["tempo", "meter", "key", "chords", "sections"]
PagedList = Literal["beats", "onsets", "chords", "tempoCurve", "hits"]
MAX_OFFSET = 2**31 - 1


class AnalyzeArgs(DetailArgs):
    path: str = Field(description="Audio file to analyse (wav, mp3, flac, ogg, opus, aiff, m4a).")
    aspects: list[Aspect] = Field(
        default_factory=lambda: list(DEFAULT_ASPECTS),
        min_length=1,
        description=(
            "What to report: tempo, beats, onsets, meter, key, chords, sections, melody, "
            "tuning, timbre, dynamics, rhythm, hits (percussive events with strength). "
            "Defaults to tempo, meter, key, chords, sections."
        ),
    )
    n_key_candidates: int = Field(
        default=3, ge=1, le=24, description="How many ranked key candidates to return (1-24)."
    )
    chords_seventh: bool = Field(
        default=False,
        description="Name seventh/extended chords (Cmaj7, G9); false reduces chords to triads.",
    )
    detect_chord_inversions: bool = Field(
        default=False, description="Detect inversions and write slash chords (C/E)."
    )
    chords_chroma_method: libsonare.ChordChromaMethod | None = Field(
        default=None,
        description=(
            "Chroma the chord detector reads: stft, nnls or cqt. Giving this or "
            "chords_min_duration_sec runs the standalone chord detector instead of the full "
            "analysis (its default is cqt); omit both for the analysis chords."
        ),
    )
    chords_min_duration_sec: float | None = Field(
        default=None,
        gt=0.0,
        le=30.0,
        description="Shortest chord kept, in seconds (standalone detector; its default is 0.3).",
    )
    chords_functions: bool = Field(
        default=False,
        description=(
            "Add each chord's roman numeral and harmonic function (tonic, subdominant, "
            "dominant, ...) relative to the reported key."
        ),
    )
    key_profile: libsonare.KeyProfile | None = Field(
        default=None,
        description=(
            "Key-profile table for the key estimate: krumhanslSchmuckler, temperley, shaath, "
            "faraldoEdmt, faraldoEdma, faraldoEdmm or bellmanBudge. Giving it or genre_hint "
            "ranks the keys by chroma alone; omit both for the full analysis key."
        ),
    )
    genre_hint: libsonare.GenreHint | None = Field(
        default=None,
        description=(
            "Genre prior for the key estimate: auto, edm, electronic, dance, pop, classical or "
            "jazz. See key_profile for how it changes the ranking."
        ),
    )
    compute_tempo_curve: bool = Field(
        default=False,
        description="Also return the local tempo at every beat, for material whose tempo moves.",
    )
    paged_list: PagedList | None = Field(
        default=None,
        alias="list",
        description=(
            "Which list 'offset' pages through: beats, onsets, chords, tempoCurve or hits. Omit it "
            "when only one of these lists is requested; the other lists start at their first "
            "item and obey 'limit'."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First item to return of the list chosen by 'list'; past the end returns "
        "an empty list and its total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=1000,
        description=(
            "Maximum items per paged list (beats, onsets, chords, tempoCurve, hits), 1-1000."
        ),
    )
    resolution: Resolution = Field(
        default="none",
        description=RESOLUTION_HELP + " With the melody aspect it returns melody_contour.",
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @field_validator("aspects")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("aspects must not repeat")
        return value


def _paged_names(args: AnalyzeArgs) -> list[str]:
    """The lists this request returns that ``offset`` and ``limit`` page."""
    names = [n for n in ("beats", "onsets", "chords", "hits") if n in args.aspects]
    if "tempo" in args.aspects and args.compute_tempo_curve:
        names.append("tempoCurve")
    return names


def _check_paging(args: AnalyzeArgs) -> None:
    names = _paged_names(args)
    if args.paged_list is not None and args.paged_list not in names:
        raise ToolError(
            f"audio_analyze: list {args.paged_list!r} is not part of this request "
            f"(returned lists: {', '.join(names) or 'none'}). Request its aspect or name "
            "another list."
        )
    if args.paged_list is None and args.offset > 0 and len(names) != 1:
        raise ToolError(
            f"audio_analyze: offset {args.offset} needs 'list' when "
            f"{'no' if not names else 'several'} paged lists are returned "
            f"({', '.join(names) or 'none'}). Name the list to page through."
        )


def _run_analysis(buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext) -> Any:
    key = {
        "seventh": args.chords_seventh,
        "inversions": args.detect_chord_inversions,
        "curve": args.compute_tempo_curve,
    }

    def compute() -> Any:
        ctx.progress_from_thread(0.2, "analysing")
        return leadsheet.full_analysis(
            buffer.mono(),
            buffer.sample_rate,
            use_triads_only=not args.chords_seventh,
            detect_chord_inversions=args.detect_chord_inversions,
            compute_tempo_curve=args.compute_tempo_curve,
        )

    return _cached(buffer, "analyze", key, compute)


def _key_name(row: dict[str, Any]) -> str:
    return f"{row['tonic']} {row['mode']}"


def _chord_source(buffer: audio_io.AudioBuffer, args: AnalyzeArgs, result: Any) -> list[Any]:
    """The analysis chords, or the standalone detector's when a chord option asks for it."""
    options = {
        "chroma_method": args.chords_chroma_method,
        "min_duration_sec": args.chords_min_duration_sec,
    }
    given = {k: v for k, v in options.items() if v is not None}
    if not given:
        return list(result.chords)
    key = {**given, "seventh": args.chords_seventh, "inversions": args.detect_chord_inversions}
    return list(
        _cached(
            buffer,
            "detect_chords",
            key,
            lambda: (
                libsonare.detect_chords(
                    cast(Any, buffer.mono()),
                    buffer.sample_rate,
                    use_triads_only=not args.chords_seventh,
                    detect_inversions=args.detect_chord_inversions,
                    **given,
                ).chords
            ),
        )
    )


def _chord_functions(chords: list[Any], key: dict[str, Any]) -> list[Any]:
    """Functional labels of ``chords`` in ``key``, one per chord."""
    found = libsonare.chord_functions(chords, (libsonare.PitchClass(key["tonic_pc"]), key["mode"]))
    return list(found) if len(found) == len(chords) else []


def _downbeat_indices(result: Any) -> list[int]:
    """Indices into ``result.beats`` of the beats that open a bar."""
    if not result.beats or not result.downbeats:
        return []
    times = np.array([b.time_sec for b in result.beats])
    return [int(np.argmin(np.abs(times - d.time_sec))) for d in result.downbeats]


def _analyze_blocking(
    buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext
) -> dict[str, Any]:
    result = _run_analysis(buffer, args, ctx)
    aspects = set(args.aspects)
    full = args.detail == "full"
    offset = _window_offset(buffer)
    beat_times = [b.time_sec for b in result.beats]
    grid = BeatGrid(
        beat_times,
        _downbeat_indices(result),
        result.time_signature.numerator,
        buffer.duration,
    )
    data: dict[str, Any] = {}
    warnings: list[str] = []
    truncated: list[dict[str, Any]] = []

    def page(rows: list[Any], token: str, key: str | None = None) -> list[Any]:
        start = args.offset if args.paged_list in (None, token) else 0
        return _page(rows, start, args.limit, key or token, truncated)

    def at(t: float) -> dict[str, Any]:
        return {"time_sec": round(t + offset, 3), **grid.tag(t)}

    if not grid.valid:
        warnings.append("no beat grid was found, so bar and beat are null")
    if buffer.window:
        warnings.append(
            f"times are on the file's timeline; bar numbers count from {format_time(offset)}"
        )

    mono, sr = buffer.mono(), buffer.sample_rate
    if "tempo" in aspects:
        found_tempo = _cached(
            buffer, "tempo_candidates", {}, lambda: leadsheet.tempo_candidates(mono, sr)
        )
        best = found_tempo[0]
        candidates = [
            {
                "tempo_bpm": _num(c["tempo_bpm"], 2),
                "confidence": _num(c["confidence"]),
                "relation": c["label"],
            }
            for c in found_tempo
        ]
        tempo: dict[str, Any] = {
            "tempo_bpm": _num(best["tempo_bpm"], 2),
            "confidence": _num(best["confidence"]),
            "alternatives": candidates if full else candidates[:3],
        }
        data["tempo"] = tempo
        if best["confidence"] < LOW_CONFIDENCE:
            warnings.append(
                f"tempo confidence is {best['confidence']:.2f}; check half and double time "
                f"({best['tempo_bpm'] / 2:.1f} / {best['tempo_bpm'] * 2:.1f} BPM)"
            )
        if args.compute_tempo_curve:
            curve = [
                {"time_sec": round(t + offset, 3), "tempo_bpm": _num(b, 2)}
                for t, b in zip(beat_times, result.beat_local_bpm, strict=False)
            ]
            data["tempo_curve"] = page(curve, "tempoCurve", "tempo_curve")
    if "meter" in aspects:
        ts = result.time_signature
        meter: dict[str, Any] = {
            "numerator": ts.numerator,
            "denominator": ts.denominator,
            "confidence": _num(ts.confidence),
        }
        if full:
            meter["alternatives"] = [
                {
                    "numerator": c.numerator,
                    "denominator": c.denominator,
                    "confidence": _num(c.confidence),
                }
                for c in result.time_signature_candidates
            ]
        data["meter"] = meter
        if ts.confidence < LOW_CONFIDENCE:
            warnings.append(
                f"meter {ts.numerator}/{ts.denominator} has low confidence ({ts.confidence:.2f}); "
                "bar and beat numbers are approximate"
            )
    if "beats" in aspects:
        rows = []
        for b in result.beats:
            row = at(b.time_sec)
            if full:
                row["strength"] = _num(b.strength)
            rows.append(row)
        data["beats"] = page(rows, "beats")
    if "onsets" in aspects:
        onsets = _cached(buffer, "onsets", {}, lambda: audio_io.to_sonare(buffer).detect_onsets())
        data["onsets"] = page([at(float(t)) for t in onsets], "onsets")
    keys: list[dict[str, Any]] = []
    if "key" in aspects or args.chords_functions:
        keys = list(
            _cached(
                buffer,
                "ranked_keys",
                {"profile": args.key_profile, "genre_hint": args.genre_hint},
                lambda: leadsheet.ranked_keys(
                    mono, sr, result, profile=args.key_profile, genre_hint=args.genre_hint
                ),
            )
        )
    if "key" in aspects:
        data["key"] = {"name": _key_name(keys[0]), "confidence": _num(keys[0]["confidence"])}
        data["key_candidates"] = [
            {
                "key": _key_name(c),
                "confidence": _num(c["confidence"]),
                "correlation": _num(c["correlation"]),
            }
            for c in keys[: args.n_key_candidates]
        ]
        if keys[0]["confidence"] < LOW_CONFIDENCE:
            warnings.append(
                f"key confidence is {keys[0]['confidence']:.2f}; compare key_candidates "
                "(relative major/minor pairs are easily confused)"
            )
    if "chords" in aspects:
        chords = _chord_source(buffer, args, result)
        functions = _chord_functions(chords, keys[0]) if args.chords_functions else []
        rows = []
        for index, c in enumerate(chords):
            row = {
                "start_sec": round(c.start_sec + offset, 3),
                "end_sec": round(c.end_sec + offset, 3),
                **grid.tag(c.start_sec),
                "symbol": c.name or f"{c.root_name}:{c.quality}",
                "confidence": _num(c.confidence),
            }
            if full:
                row.update(root=c.root_name, quality=c.quality, bass=c.bass_name)
                # The standalone detector's chords carry no numeral; chords_functions adds it.
                row["roman"] = getattr(c, "roman_numeral", None) or None
            if functions:
                row["roman"] = functions[index].roman_numeral or None
                row["function"] = functions[index].function
            rows.append(row)
        data["chords"] = page(rows, "chords")
        data["chord_count"] = len(chords)
    if "sections" in aspects:
        rows = []
        for s in result.sections:
            row = {
                "type": s.type,
                "start_sec": round(s.start_sec + offset, 3),
                "end_sec": round(s.end_sec + offset, 3),
                **grid.tag(s.start_sec),
            }
            if full:
                row.update(energy_level=_num(s.energy_level), confidence=_num(s.confidence))
            rows.append(row)
        data["sections"] = rows
        data["form"] = result.form
    if "hits" in aspects:
        events = _cached(buffer, "hits", {}, lambda: libsonare.extract_percussive_events(mono, sr))
        rows = []
        for h in events:
            row = {**at(h.onset_sample / sr), "strength": _num(h.strength)}
            if full:
                row.update(
                    end_sec=_num(h.offset_sample / sr + offset),
                    peak_db=_num(20.0 * math.log10(max(h.peak_amplitude, 1e-9)), 1),
                    percussive_ratio=_num(h.percussive_ratio),
                )
            rows.append(row)
        data["hits"] = page(rows, "hits")
        data["hit_count"] = len(events)
    if "melody" in aspects:
        m = result.melody
        data["melody"] = {
            "pitch_range_octaves": _num(m.pitch_range_octaves),
            "pitch_stability": _num(m.pitch_stability),
            "mean_frequency_hz": _num(m.mean_frequency_hz, 2),
            "vibrato_rate_hz": _num(m.vibrato_rate_hz, 2),
        }
        if args.resolution != "none" and m.points:
            times = np.array([p.time_sec for p in m.points])
            freqs = np.array(
                [np.nan if p.frequency_hz is None else p.frequency_hz for p in m.points]
            )
            data["melody_contour"] = _series(
                times, freqs, args.resolution, offset, "frequency_hz", 2
            )
    if "tuning" in aspects:
        data["tuning"] = {
            "tuning_cents": _num(result.tuning_cents, 1),
            "reference_hz": _num(libsonare.tuning_to_reference_hz(result.tuning_cents), 2),
        }
    if "timbre" in aspects:
        data["timbre"] = _pick(
            result.timbre, ("brightness", "warmth", "density", "roughness", "complexity")
        )
    if "dynamics" in aspects:
        data["dynamics"] = _pick(
            result.dynamics,
            (
                "dynamic_range_db",
                "peak_db",
                "rms_db",
                "crest_factor",
                "loudness_range_lu",
                "is_compressed",
            ),
        )
    if "rhythm" in aspects:
        data["rhythm"] = _pick(
            result.rhythm, ("syncopation", "groove_type", "pattern_regularity", "tempo_stability")
        )

    data["summary"] = _analyze_summary(data)
    if truncated:
        data["truncated"] = truncated
    data["warnings"] = warnings
    return data


def _analyze_summary(data: dict[str, Any]) -> str:
    parts = []
    if "tempo" in data:
        t = data["tempo"]
        parts.append(f"tempo {t['tempo_bpm']} BPM (confidence {t['confidence']})")
    if "meter" in data:
        m = data["meter"]
        parts.append(f"meter {m['numerator']}/{m['denominator']} ({m['confidence']})")
    if "key" in data:
        parts.append(f"key {data['key']['name']} ({data['key']['confidence']})")
    if "chord_count" in data:
        parts.append(f"{data['chord_count']} chords")
    if "sections" in data:
        parts.append(f"{len(data['sections'])} sections")
    for name in ("beats", "onsets", "hits"):
        if name in data:
            parts.append(f"{len(data[name])} {name} listed")
    text = ", ".join(parts) if parts else "analysis done"
    return f"Analysis: {text}. Estimates carry confidence; see warnings and alternatives."


async def _analyze_handler(args: AnalyzeArgs, ctx: ToolContext) -> ToolResult:
    _check_paging(args)
    warnings: list[str] = []
    buffer = await _load(ctx, args.path, args.range, warnings)
    await ctx.progress(0.1, "decoded")
    data = await jobs.run_blocking(_analyze_blocking, buffer, args, ctx, ctx=ctx)
    return ToolResult(_summary_first(data, warnings))


def _analyze_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "aspects": list(ASPECTS),
        "n_key_candidates": 24,
        "chords_seventh": True,
        "detect_chord_inversions": True,
        "compute_tempo_curve": True,
        "chords_chroma_method": "cqt",
        "chords_functions": True,
        "key_profile": "temperley",
        "genre_hint": "pop",
        "list": "chords",
        "limit": 1000,
        "resolution": "fine",
        "detail": "full",
    }


# --- #5 audio_loudness ------------------------------------------------------------------

# Public normalization targets: (integrated LUFS target, true-peak ceiling dBTP).
PLATFORM_TARGETS: dict[str, tuple[float, float]] = {
    "spotify": (-14.0, -1.0),
    "appleMusic": (-16.0, -1.0),
    "youtube": (-14.0, -1.0),
    "amazonMusic": (-14.0, -2.0),
    "tidal": (-14.0, -1.0),
    "deezer": (-15.0, -1.0),
    "broadcastR128": (-23.0, -1.0),
    "podcast": (-16.0, -1.0),
}
Platform = Literal[
    "spotify",
    "appleMusic",
    "youtube",
    "amazonMusic",
    "tidal",
    "deezer",
    "broadcastR128",
    "podcast",
]
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
METER_HOP = 0.1
MOMENTARY_WINDOW = 0.4
SHORT_TERM_WINDOW = 3.0


class LoudnessArgs(DetailArgs):
    path: str = Field(description="Audio file to measure (mono or stereo).")
    platforms: list[Platform] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Streaming/broadcast targets to preview: spotify, appleMusic, youtube, "
            "amazonMusic, tidal, deezer, broadcastR128, podcast. Omit for all eight."
        ),
    )
    resolution: Resolution = Field(default="none", description=RESOLUTION_HELP)
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @field_validator("platforms")
    @classmethod
    def _unique(cls, value: list[str] | None) -> list[str] | None:
        if value is not None and len(set(value)) != len(value):
            raise ValueError("platforms must not repeat")
        return value


def band_balance(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Share of spectral power below 250 Hz, 250 Hz-4 kHz and above 4 kHz, in dB of the total.

    Measured with a Hann STFT at the file's own sample rate, so content above 11 kHz counts.
    """
    n_fft = 4096 if sample_rate >= 32000 else 2048
    x = np.asarray(mono, dtype=np.float32)
    if x.size < n_fft:
        x = np.pad(x, (0, n_fft - x.size))
    window = np.hanning(n_fft).astype(np.float32)
    freqs = np.fft.rfftfreq(n_fft, 1.0 / sample_rate)
    masks = {
        "low": freqs < LOW_BAND_HZ,
        "mid": (freqs >= LOW_BAND_HZ) & (freqs <= HIGH_BAND_HZ),
        "high": freqs > HIGH_BAND_HZ,
    }
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2]
    power = {k: 0.0 for k in masks}
    for i in range(0, frames.shape[0], 256):
        spec = np.abs(np.fft.rfft(frames[i : i + 256] * window, axis=1)) ** 2
        for name, mask in masks.items():
            power[name] += float(spec[:, mask].sum(dtype=np.float64))
    total = sum(power.values())
    out: dict[str, Any] = {"low_band_max_hz": LOW_BAND_HZ, "high_band_min_hz": HIGH_BAND_HZ}
    for name, value in power.items():
        out[f"{name}_db"] = (
            _num(10 * math.log10(value / total), 2) if total > 0 and value > 0 else None
        )
    if out["low_db"] is not None and out["high_db"] is not None:
        out["tilt_db"] = _num(out["high_db"] - out["low_db"], 2)
    return out


def _preview(buffer: audio_io.AudioBuffer, names: list[str]) -> list[dict[str, Any]]:
    table = [
        libsonare.StreamingPlatform(
            name=n, target_lufs=PLATFORM_TARGETS[n][0], ceiling_dbtp=PLATFORM_TARGETS[n][1]
        )
        for n in names
    ]
    sr = buffer.sample_rate
    if buffer.n_channels == 1:
        preview = libsonare.mastering_streaming_preview(cast(Any, buffer.channels[0]), sr, table)
    else:
        left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
        preview = libsonare.mastering_streaming_preview_stereo(left, right, sr, table)
    return [
        {
            "platform": item.name,
            "target_lufs": PLATFORM_TARGETS[item.name][0],
            "ceiling_dbtp": PLATFORM_TARGETS[item.name][1],
            "normalization_gain_db": _num(item.normalization_gain_db, 2),
            "true_peak_after_gain_dbtp": _num(item.true_peak_dbtp + item.normalization_gain_db, 2),
            "ceiling_risk": bool(item.ceiling_risk),
        }
        for item in preview.platforms
    ]


def _vec(samples: np.ndarray) -> Any:
    return cast(Any, np.ascontiguousarray(samples, dtype=np.float32))


def _program_lufs(buffer: audio_io.AudioBuffer) -> float:
    """Integrated loudness as the playback renderer's meter reads it, fed one second at a time."""
    meter = libsonare.PlaybackLoudnessMeter(
        num_channels=buffer.n_channels, sample_rate=buffer.sample_rate
    )
    try:
        inter = _interleaved(buffer)
        step = buffer.sample_rate * buffer.n_channels
        for start in range(0, inter.size, step):
            meter.push_interleaved(inter[start : start + step])
        return float(meter.integrated_lufs)
    finally:
        meter.close()


def _measure_loudness(buffer: audio_io.AudioBuffer, names: list[str]) -> dict[str, Any]:
    sr = buffer.sample_rate
    n = buffer.n_channels
    inter = _interleaved(buffer)
    lufs = libsonare.lufs_interleaved(inter, n, sr)
    series = libsonare.lufs_series_interleaved(inter, n, sr)
    auds = _channel_audio(buffer)
    mono_audio = audio_io.to_sonare(buffer)
    true_peak = max(a.true_peak_dbtp() for a in auds)
    levels: dict[str, Any] = {
        "integrated_lufs": _num(lufs.integrated_lufs, 2),
        "max_momentary_lufs": _num(lufs.max_momentary_lufs, 2),
        "max_short_term_lufs": _num(lufs.max_short_term_lufs, 2),
        "loudness_range_lu": _num(lufs.loudness_range_lu, 2),
        "true_peak_dbtp": _num(true_peak, 2),
        "sample_peak_db": _num(max(a.peak_db() for a in auds), 2),
        "plr_db": _num(true_peak - lufs.integrated_lufs, 2),
        "crest_factor_db": _num(mono_audio.crest_factor_db(), 2),
        "dynamic_range_db": _num(
            libsonare.metering_dynamic_range(_vec(buffer.mono()), sr).dynamic_range_db, 2
        ),
        "playback_program_lufs": _num(_program_lufs(buffer), 2),
        "clipped_samples": sum(int(a.detect_clipping().clipped_samples) for a in auds),
        "stereo_correlation": None,
        "stereo_width": None,
    }
    if n == 2:
        left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
        levels["stereo_correlation"] = _num(libsonare.metering_stereo_correlation(left, right, sr))
        levels["stereo_width"] = _num(libsonare.metering_stereo_width(left, right, sr))
    return {
        "levels": levels,
        "band_balance": band_balance(buffer.mono(), sr),
        "platforms": _preview(buffer, names),
        "momentary": list(series.momentary_lufs),
        "short_term": list(series.short_term_lufs),
    }


def _loudness_blocking(
    buffer: audio_io.AudioBuffer, args: LoudnessArgs, names: list[str]
) -> dict[str, Any]:
    if buffer.duration < MOMENTARY_WINDOW:
        raise ToolError(
            f"audio_loudness: the audio is {buffer.duration:.2f} s; loudness needs at least "
            f"{MOMENTARY_WINDOW} s. Pass a longer file or range."
        )
    measured = _cached(
        buffer, "audio_loudness", {"platforms": names}, lambda: _measure_loudness(buffer, names)
    )
    full = args.detail == "full"
    levels = dict(measured["levels"])
    concise_keys = (
        "integrated_lufs",
        "max_momentary_lufs",
        "max_short_term_lufs",
        "loudness_range_lu",
        "true_peak_dbtp",
        "sample_peak_db",
        "plr_db",
    )
    if not full:
        levels = {k: levels[k] for k in concise_keys}
    platforms = measured["platforms"]
    if not full:
        platforms = [
            {k: p[k] for k in ("platform", "normalization_gain_db", "ceiling_risk")}
            for p in platforms
        ]
    lv = measured["levels"]
    risky = [p["platform"] for p in measured["platforms"] if p["ceiling_risk"]]
    data: dict[str, Any] = {
        "summary": (
            f"Integrated {lv['integrated_lufs']} LUFS, loudness range {lv['loudness_range_lu']} "
            f"LU, true peak {lv['true_peak_dbtp']} dBTP. "
            + (
                f"True-peak ceiling risk after normalization on: {', '.join(risky)}."
                if risky
                else "No ceiling risk on the previewed platforms."
            )
        ),
        "loudness": levels,
        "band_balance": measured["band_balance"],
        "platforms": platforms,
    }
    offset = _window_offset(buffer)
    if args.resolution != "none":
        for key, series, window in (
            ("momentary_series", measured["momentary"], MOMENTARY_WINDOW),
            ("short_term_series", measured["short_term"], SHORT_TERM_WINDOW),
        ):
            # Series index i covers [0.1 i, 0.1 i + window]; the time is the window centre.
            times = np.arange(len(series)) * METER_HOP + window / 2
            data[key] = _series(
                times, np.array(series), args.resolution, offset, "loudness_lufs", 2
            )
    warnings = []
    if lv["clipped_samples"]:
        warnings.append(f"{lv['clipped_samples']} clipped samples")
    if buffer.duration < SHORT_TERM_WINDOW:
        warnings.append("shorter than 3 s: the short-term series is empty")
    data["warnings"] = warnings
    return data


async def _loudness_handler(args: LoudnessArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await _load(ctx, args.path, args.range, warnings)
    names = list(args.platforms) if args.platforms else list(PLATFORM_TARGETS)
    await ctx.progress(0.2, "measuring")
    data = await jobs.run_blocking(_loudness_blocking, buffer, args, names, ctx=ctx)
    return ToolResult(_summary_first(data, warnings))


def _loudness_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.song_3min), "resolution": "fine", "detail": "full"}


# --- #6 audio_pitch ---------------------------------------------------------------------


class PitchReference(StrictModel):
    key: str | None = Field(
        default=None,
        description="Key whose scale tones are the targets, for example 'C major' or 'A minor'.",
    )
    midi: str | None = Field(
        default=None,
        description="Standard MIDI file whose notes are the targets (the melody being performed).",
    )
    track: int = Field(
        default=0,
        ge=0,
        le=255,
        description="With midi: index among note-carrying tracks (tempo-only tracks do not count).",
    )

    @model_validator(mode="after")
    def _one(self) -> PitchReference:
        if (self.key is None) == (self.midi is None):
            raise ValueError("give exactly one of 'key' or 'midi'")
        return self


class PitchArgs(DetailArgs):
    path: str = Field(description="Audio file with a monophonic voice or instrument.")
    method: Literal["pyin", "yin"] = Field(
        default="pyin",
        description="pyin: probabilistic, robust, slower (length-limited); yin: fast, noisier.",
    )
    f0_min_hz: float = Field(
        default=65.0, ge=20.0, le=4000.0, description="Lowest pitch to track, in Hz."
    )
    f0_max_hz: float = Field(
        default=2093.0, ge=40.0, le=10000.0, description="Highest pitch to track, in Hz."
    )
    reference: PitchReference | None = Field(
        default=None,
        description=(
            "Report each note's deviation in cents against a key's scale ({key}) or against the "
            "notes of a MIDI file ({midi, track}). Omit to compare with equal temperament only."
        ),
    )
    note_pitch_detail: bool = Field(
        default=False,
        description=(
            "Split each note's pitch into its centre, slow drift and vibrato: adds "
            "center_hz, drift_range_cents and vibrato_extent_cents to every note."
        ),
    )
    resolution: Resolution = Field(
        default="none", description=RESOLUTION_HELP + " Series are in Hz."
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First note to return; past the end returns an empty list and its total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT, ge=1, le=1000, description="Maximum notes to return, 1-1000."
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @model_validator(mode="after")
    def _ordered(self) -> PitchArgs:
        if self.f0_max_hz <= self.f0_min_hz:
            raise ValueError(
                f"f0_max_hz ({self.f0_max_hz}) must be greater than f0_min_hz ({self.f0_min_hz})"
            )
        return self


@dataclass
class _Track:
    times: np.ndarray
    f0: np.ndarray
    voiced: np.ndarray
    prob: np.ndarray
    hop: int


def _frame_length(sr: int, f0_min_hz: float) -> int:
    need = 2.5 * sr / f0_min_hz
    return int(min(16384, max(2048, 2 ** math.ceil(math.log2(need)))))


def _track_pitch(buffer: audio_io.AudioBuffer, args: PitchArgs) -> _Track:
    sr = buffer.sample_rate
    hop = max(64, round(sr * 0.01))
    frame = _frame_length(sr, args.f0_min_hz)
    if buffer.frames < frame:
        raise ToolError(
            f"audio_pitch: the audio is {buffer.duration:.3f} s, shorter than one analysis frame "
            f"({frame / sr:.3f} s). Pass a longer file or range."
        )
    fn = libsonare.pitch_pyin if args.method == "pyin" else libsonare.pitch_yin
    res = fn(
        cast(Any, buffer.mono()),
        sr,
        frame_length=frame,
        hop_length=hop,
        f0_min_hz=args.f0_min_hz,
        f0_max_hz=args.f0_max_hz,
    )
    f0 = np.asarray(res.f0, dtype=float)
    voiced = np.asarray(res.voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0)
    return _Track(
        times=np.arange(f0.size) * hop / sr,
        f0=np.where(voiced, f0, np.nan),
        voiced=voiced,
        prob=np.asarray(res.voiced_prob, dtype=float),
        hop=hop,
    )


def _extract_notes(buffer: audio_io.AudioBuffer, track: _Track) -> list[dict[str, Any]]:
    sr = buffer.sample_rate
    raw = libsonare.extract_notes(
        cast(Any, buffer.mono()),
        sr,
        np.nan_to_num(track.f0, nan=0.0),
        sr / track.hop,
        voiced=track.voiced.astype(int),
        voiced_prob=track.prob,
    )
    notes = []
    for n in raw:
        if not n.median_hz or n.median_hz <= 0:
            continue
        start = n.onset_sec if n.onset_sec is not None else n.frame_start * track.hop / sr
        end = n.offset_sec if n.offset_sec is not None else n.frame_end * track.hop / sr
        notes.append(
            {
                "start_sec": start,
                "end_sec": end,
                "f0_hz": float(n.median_hz),
                "midi_float": _hz_to_midi(float(n.median_hz)),
                "stability": float(n.f0_stability),
                "frames": (int(n.frame_start), int(n.frame_end)),
            }
        )
    return notes


def _note_pitch_detail(track: _Track, sr: int, note: dict[str, Any]) -> dict[str, Any]:
    """Centre, drift and vibrato of one note's f0 frames."""
    first, last = note["frames"]
    f0 = np.nan_to_num(track.f0[first:last], nan=0.0)
    parts = libsonare.decompose_note_pitch(
        f0, sr / track.hop, note["f0_hz"], voiced=track.voiced[first:last].astype(int)
    )
    drift = np.asarray(parts.drift_cents, dtype=float)
    vibrato = np.asarray(parts.vibrato_cents, dtype=float)
    return {
        "center_hz": _num(parts.center_hz, 2),
        "drift_range_cents": _num(np.ptp(drift), 1) if drift.size else None,
        "vibrato_extent_cents": _num(np.abs(vibrato).max(), 1) if vibrato.size else None,
    }


def _scale_pitch_classes(tool: str, key: str) -> set[int]:
    lc = catalog.cantus()
    try:
        scale = lc.to_key_scale(key)
    except Exception as exc:
        if not is_library_error(exc):
            raise
        raise ToolError(
            f"{tool}: unknown key '{key}'. Use a tonic and a scale name such as 'C major', "
            "'A minor' or 'F# dorian'; music_catalog kind=scales lists the scale names."
        ) from exc
    root, mask = int(scale["rootPc"]), int(scale["modeMask12"])
    return {(root + i) % 12 for i in range(12) if mask >> i & 1}


def _deviate_to_scale(notes: list[dict[str, Any]], classes: set[int]) -> None:
    for note in notes:
        midi = note["midi_float"]
        best = min(((midi - s + 6.0) % 12.0 - 6.0 for s in classes), key=lambda d: abs(d))
        note["target_midi"] = round(midi - best)
        note["deviation_cents"] = best * 100.0


def _deviate_to_midi(tool: str, notes: list[dict[str, Any]], ref: PitchReference) -> None:
    path = paths.resolve_input(tool, cast(str, ref.midi))
    targets = libsonare.note_targets_from_smf(path.read_bytes(), track_index=ref.track)
    for note in notes:
        best, overlap = None, 0.0
        for target in targets:
            shared = min(note["end_sec"], target.end_sec) - max(note["start_sec"], target.start_sec)
            if shared > overlap:
                best, overlap = target, shared
        if best is not None:
            note["target_midi"] = round(best.target_midi)
            note["deviation_cents"] = (note["midi_float"] - best.target_midi) * 100.0


def _deviation_stats(notes: list[dict[str, Any]]) -> dict[str, Any]:
    dev = np.array([n["deviation_cents"] for n in notes if "deviation_cents" in n])
    if dev.size == 0:
        return {"n_matched": 0, "n_unmatched": len(notes)}
    return {
        "n_matched": int(dev.size),
        "n_unmatched": len(notes) - int(dev.size),
        "mean_cents": _num(dev.mean(), 1),
        "mean_abs_cents": _num(np.abs(dev).mean(), 1),
        "std_cents": _num(dev.std(), 1),
        "max_abs_cents": _num(np.abs(dev).max(), 1),
        "within_10_cents_ratio": _num((np.abs(dev) <= 10).mean(), 3),
        "within_25_cents_ratio": _num((np.abs(dev) <= 25).mean(), 3),
    }


def _pitch_blocking(buffer: audio_io.AudioBuffer, args: PitchArgs) -> dict[str, Any]:
    tool = "audio_pitch"
    sr = buffer.sample_rate
    if args.f0_max_hz >= sr / 2:
        raise ToolError(
            f"{tool}: f0_max_hz {args.f0_max_hz:g} is not below the Nyquist frequency "
            f"{sr / 2:g} Hz of this file. Lower f0_max_hz."
        )
    full = args.detail == "full"
    offset = _window_offset(buffer)
    track = _cached(
        buffer,
        "audio_pitch.track",
        {"method": args.method, "f0_min_hz": args.f0_min_hz, "f0_max_hz": args.f0_max_hz},
        lambda: _track_pitch(buffer, args),
    )
    voiced = track.f0[track.voiced]
    data: dict[str, Any] = {}
    warnings: list[str] = []
    if voiced.size == 0:
        data["summary"] = "No pitched (voiced) frames were found in this audio."
        data["f0"] = {"voiced_ratio": 0.0, "n_frames": int(track.f0.size)}
        data["notes"] = []
        data["warnings"] = [
            "no voiced frames; the audio may be unpitched, polyphonic or outside "
            "f0_min_hz-f0_max_hz"
        ]
        return data
    median = float(np.median(voiced))
    midi = _hz_to_midi(median)
    nearest = round(midi)
    f0_stats = {
        "method": args.method,
        "voiced_ratio": _num(voiced.size / track.f0.size, 3),
        "median_hz": _num(median, 2),
        "mean_hz": _num(voiced.mean(), 2),
        "p10_hz": _num(np.percentile(voiced, 10), 2),
        "p90_hz": _num(np.percentile(voiced, 90), 2),
        "median_note": _note_name(nearest),
        "median_note_offset_cents": _num((midi - nearest) * 100.0, 1),
    }
    tuning_cents = (
        float(
            _cached(
                buffer,
                "tuning",
                {},
                lambda: libsonare.estimate_tuning(cast(Any, buffer.mono()), sr),
            )
        )
        * 100.0
    )
    tuning = {
        "tuning_cents": _num(tuning_cents, 1),
        "reference_hz": _num(libsonare.tuning_to_reference_hz(tuning_cents), 2),
    }

    notes = _extract_notes(buffer, track)
    ref = args.reference
    deviation: dict[str, Any] | None = None
    if ref is not None and notes:
        if ref.key is not None:
            _deviate_to_scale(notes, _scale_pitch_classes(tool, ref.key))
        else:
            _deviate_to_midi(tool, notes, ref)
        deviation = _deviation_stats(notes)
    rows = []
    for n in notes:
        midi_n = round(n["midi_float"])
        row: dict[str, Any] = {
            "start_sec": round(n["start_sec"] + offset, 3),
            "end_sec": round(n["end_sec"] + offset, 3),
            "note": _note_name(midi_n),
            "f0_hz": _num(n["f0_hz"], 2),
            "note_offset_cents": _num((n["midi_float"] - midi_n) * 100.0, 1),
        }
        if args.note_pitch_detail:
            row.update(_note_pitch_detail(track, sr, n))
        if "deviation_cents" in n:
            row["target"] = _note_name(n["target_midi"])
            row["deviation_cents"] = _num(n["deviation_cents"], 1)
        elif ref is not None:
            row["target"] = None
            row["deviation_cents"] = None
        if full:
            row["stability"] = _num(n["stability"], 3)
        rows.append(row)
    deviation_text = ""
    if deviation is not None and deviation.get("mean_abs_cents") is not None:
        deviation_text = (
            f" Mean absolute deviation from the reference: {deviation['mean_abs_cents']} cents."
        )
    data["summary"] = (
        f"Median f0 {f0_stats['median_hz']} Hz ({f0_stats['median_note']} "
        f"{f0_stats['median_note_offset_cents']:+} cents), {f0_stats['voiced_ratio']:.0%} voiced, "
        f"{len(notes)} notes.{deviation_text}"
    )
    data["f0"] = f0_stats
    data["tuning"] = tuning
    if deviation is not None:
        data["deviation"] = deviation
    truncated: list[dict[str, Any]] = []
    data["notes"] = _page(rows, args.offset, args.limit, "notes", truncated)
    if truncated:
        data["truncated"] = truncated
    if args.resolution != "none":
        data["f0_series"] = _series(track.times, track.f0, args.resolution, offset, "f0_hz", 2)
    data["warnings"] = warnings
    return data


async def _pitch_handler(args: PitchArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await _load(ctx, args.path, args.range, warnings, heavy=args.method == "pyin")
    await ctx.progress(0.2, f"tracking pitch ({args.method})")
    data = await jobs.run_blocking(_pitch_blocking, buffer, args, ctx=ctx)
    return ToolResult(_summary_first(data, warnings))


def _pitch_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "reference": {"key": "C major"},
        "note_pitch_detail": True,
        "resolution": "fine",
        "detail": "full",
    }


# --- #7 audio_features ------------------------------------------------------------------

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
FEATURE_NAMES: tuple[str, ...] = tuple(Feature.__args__)  # type: ignore[attr-defined]
DEFAULT_FEATURES: list[Feature] = ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]
TONNETZ_LABELS = ["fifth_x", "fifth_y", "minor_x", "minor_y", "major_x", "major_y"]
TEMPO_BPM_RANGE = (30.0, 300.0)
TEMPOGRAM_WIN = 384
TEMPOGRAMS = ("tempogram", "tempogramRatio")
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
            "dB over time). Defaults to centroid, bandwidth, rolloff, flatness, zcr, rms."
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
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @field_validator("features")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("features must not repeat")
        return value


def _series_key(feature: str) -> str:
    """The snake_case response key of a lowerCamel feature token."""
    return re.sub(r"(?<!^)(?=[A-Z])", "_", feature).lower()


def _matrix(values: Any) -> np.ndarray:
    """``values`` as a float32 ``(rows, frames)`` array; a vector becomes one row."""
    arr = np.asarray(values, dtype=np.float32)
    return arr.reshape(1, -1) if arr.ndim == 1 else arr


def _spectrum_bands(buffer: audio_io.AudioBuffer) -> tuple[np.ndarray, list[str]]:
    """Octave-band levels in dB (rows) of each ``HOP`` frame, from ``metering_spectrum``."""
    sr = buffer.sample_rate
    mono = np.pad(np.ascontiguousarray(buffer.mono(), dtype=np.float32), (0, SPECTRUM_N_FFT))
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
        rows.append(10.0 * np.log10(np.maximum(band, 1e-12)))
    return np.asarray(rows, dtype=np.float32), [f"band_{e:g}_hz" for e in edges]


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
        matrix = np.asarray(libsonare.spectral_contrast(cast(Any, buffer.mono()), sr), np.float32)
        return matrix, [f"band_{i}" for i in range(matrix.shape[0])]
    if name == "mfcc":
        matrix = _matrix(audio.mfcc().coefficients)
        return matrix, [f"mfcc_{i}" for i in range(matrix.shape[0])]
    if name in ("chroma", "tonnetz"):
        chroma = audio.chroma()
        if name == "chroma":
            return _matrix(chroma.features), list(NOTE_NAMES)
        return _matrix(libsonare.tonnetz(chroma.features)), TONNETZ_LABELS
    chromas: dict[str, Callable[..., Any]] = {
        "chromaCqt": libsonare.chroma_cqt,
        "chromaCens": libsonare.chroma_cens,
        "bassChroma": libsonare.bass_chroma,
    }
    if name in chromas:
        return _matrix(chromas[name](mono, sr, hop_length=HOP).features), list(NOTE_NAMES)
    if name == "nnlsChroma":
        return _matrix(libsonare.nnls_chroma(mono, sr, hop_length=HOP)), list(NOTE_NAMES)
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
    if name == "plp":
        return _matrix(libsonare.plp(envelope, sr, HOP)), [name]
    if name == "fourierTempogram":
        matrix = _matrix(libsonare.fourier_tempogram(envelope, sr, HOP, TEMPOGRAM_WIN))
        return matrix, [f"bin_{i}" for i in range(matrix.shape[0])]
    if name == "cyclicTempogram":
        matrix = _matrix(libsonare.cyclic_tempogram(envelope, sr, HOP, TEMPOGRAM_WIN))
        return matrix, [f"bin_{i}" for i in range(matrix.shape[0])]
    mode: dict[str, Any] = {} if tempogram_mode is None else {"mode": tempogram_mode}
    base = libsonare.tempogram(envelope, sr, HOP, TEMPOGRAM_WIN, **mode)
    if name == "tempogramRatio":
        ratios = np.asarray(libsonare.tempogram_ratio(base, sr, HOP), dtype=np.float32)
        return ratios.reshape(-1, 1), [f"factor_{i}" for i in range(ratios.size)]
    matrix = _matrix(base)
    return matrix, [f"lag_{i}" for i in range(matrix.shape[0])]


def _compact(
    name: str, matrix: np.ndarray, labels: list[str], sr: int
) -> tuple[np.ndarray, list[str]]:
    """Statistics/series form: a tempogram is reduced to its strongest tempo per frame."""
    if name not in ("tempogram", "fourierTempogram"):
        return matrix, labels
    rows = np.arange(matrix.shape[0])
    with np.errstate(divide="ignore"):
        if name == "tempogram":
            bpm = 60.0 * sr / (HOP * rows)
        else:
            bpm = 60.0 * rows * sr / (HOP * TEMPOGRAM_WIN)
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
            mean=_num(np.nanmean(values), 4),
            std=_num(np.nanstd(values), 4),
            p10=_num(p10, 4),
            p50=_num(p50, 4),
            p90=_num(p90, 4),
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
                np.save(handle, matrix.astype(np.float32))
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
    tool = "audio_features"
    sr = buffer.sample_rate
    offset = _window_offset(buffer)
    stats: list[dict[str, Any]] = []
    series: dict[str, list[dict[str, Any]]] = {}
    files: list[dict[str, Any]] = []
    exported: list[Path] = []
    try:
        for i, name in enumerate(args.features):
            ctx.progress_from_thread(i / len(args.features), f"computing {name}")
            compute: Callable[[], Any] = lambda n=name: _feature_matrix(  # noqa: E731
                buffer, n, args.tempogram_mode
            )
            if name in TEMPOGRAMS:
                matrix, labels = compute()
            else:
                matrix, labels = _cached(buffer, "audio_features", {"feature": name}, compute)
            times = np.arange(matrix.shape[1]) * HOP / sr
            small, small_labels = _compact(name, matrix, labels, sr)
            stats.extend(_stats_rows(name, small, small_labels))
            if args.aggregate == "series":
                grid = _series_grid(times, args.resolution)
                points = []
                for j in grid:
                    t = round(float(times[j] + offset), 3)
                    if small.shape[0] == 1:
                        points.append({"time_sec": t, "value": _num(small[0, j], 4)})
                    else:
                        points.append({"time_sec": t, "values": [_num(v, 4) for v in small[:, j]]})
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
        "feature_hop_sec": round(HOP / sr, 6),
        "n_frames": int(np.ceil(buffer.frames / HOP)),
        "stats": stats,
    }
    if series:
        data["series"] = series
    if files:
        data["files"] = files
    notes: list[str] = []
    if {"tempogram", "fourierTempogram"} & set(args.features):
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
    buffer = await _load(ctx, args.path, args.range, warnings)
    stem = ctx.stem or "audio"
    data = await jobs.run_blocking(_features_blocking, buffer, args, stem, ctx, ctx=ctx)
    return ToolResult(_summary_first(data, warnings))


def _features_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "features": list(FEATURE_NAMES),
        "aggregate": "series",
        "resolution": "fine",
        "detail": "full",
    }


# --- tool table -------------------------------------------------------------------------

_ANALYZE_TRUNCATABLE = (
    "melody_contour",
    "tempo_curve",
    "beats",
    "onsets",
    "hits",
    "chords",
    "sections",
)


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="audio_info",
            title="Inspect audio files",
            description=(
                "Reports what an audio file is and how loud it is: container and codec, duration, "
                "sample rate, channels, bit depth, text tags, plus peak, RMS, integrated LUFS, "
                "true peak, DC offset, clipped-sample count, silence ratio and stereo correlation. "
                "Use it first on any file, to compare several files, or to check a loudness or "
                "clipping problem quickly. Do not use it for tempo, key or chords (use "
                "audio_analyze) or for loudness over time and streaming-platform previews (use "
                'audio_loudness). Example: {"paths": ["~/Music/mix/*.wav"]} inspects every '
                "wav in a folder."
            ),
            input_model=InfoArgs,
            handler=_info_handler,
            read_only=True,
            truncatable=("audio",),
            budget_probe=_info_probe,
        ),
        ToolDef(
            name="audio_analyze",
            title="Analyze tempo, key and chords",
            description=(
                "Analyses music: tempo (BPM) with alternatives, beats, onsets, meter (time "
                "signature), key with ranked candidates, a chord timeline with bar and beat, "
                "sections, melody, tuning, timbre, dynamics, rhythm and percussive hits, with "
                "roman numerals and harmonic functions on request. Use it to answer 'what "
                "is the BPM / key / chord progression / structure of this song'. Every estimate "
                "carries a confidence and the warnings say where it is shaky, for example a "
                "wrong meter or a half-time tempo; bar and beat are always attached even when "
                "the meter is doubtful. Tempo and key are the derivation project_create and "
                "midi_compose use; the first key candidate is the bass-weighted full-analysis "
                "key and the rest are ranked by chroma alone, so their confidences are not "
                "comparable, and hits are rule-based detections. Do not use it for loudness "
                "(audio_loudness), a single "
                "pitch track (audio_pitch) or raw spectral features (audio_features); symbolic "
                'files go to midi_read and theory_analyze. Example: {"path": "song.wav", '
                '"aspects": ["tempo", "key", "chords"], "chords_seventh": true}.'
            ),
            input_model=AnalyzeArgs,
            handler=_analyze_handler,
            read_only=True,
            truncatable=_ANALYZE_TRUNCATABLE,
            budget_probe=_analyze_probe,
        ),
        ToolDef(
            name="audio_loudness",
            title="Measure loudness (LUFS, true peak)",
            description=(
                "Measures loudness the way delivery standards do: integrated, momentary and "
                "short-term LUFS, loudness range (LRA), true peak, sample peak, crest factor, "
                "stereo correlation and width, a low/mid/high band balance measured at the "
                "file's own sample rate, and eight streaming and broadcast previews (Spotify, "
                "Apple Music, YouTube, Amazon Music, Tidal, Deezer, EBU R128, podcast) with the "
                "gain each would apply and any true-peak ceiling risk. Use it to check a master "
                "against a target, to see loudness over time with 'resolution', or after "
                "audio_master. Do not use it for general file facts (audio_info) or to change "
                'the level (audio_master, audio_edit). Example: {"path": "master.wav", '
                '"platforms": ["spotify", "appleMusic"], "resolution": "coarse"}.'
            ),
            input_model=LoudnessArgs,
            handler=_loudness_handler,
            read_only=True,
            truncatable=("momentary_series", "short_term_series"),
            budget_probe=_loudness_probe,
        ),
        ToolDef(
            name="audio_pitch",
            title="Track pitch (f0) and notes",
            description=(
                "Tracks the fundamental frequency of a monophonic voice or instrument with pYIN "
                "or YIN, segments it into notes, estimates the tuning offset, and reports each "
                "note's deviation in cents from equal temperament, from a key's scale or from "
                "the notes of a MIDI file; note_pitch_detail splits each note into centre, "
                "drift and vibrato. Use it for intonation checks, singing accuracy, "
                "tuning (A=440?) and extracting a melody line. Do not use it for chords or "
                "polyphonic music (audio_analyze, audio_transcribe) or to correct pitch "
                "(audio_vocal). pYIN is limited to 15 minutes of audio; pass 'range' for "
                'longer files. Example: {"path": "vocal.wav", "reference": {"key": '
                '"A minor"}, "resolution": "medium"}.'
            ),
            input_model=PitchArgs,
            handler=_pitch_handler,
            read_only=True,
            truncatable=("f0_series", "notes"),
            budget_probe=_pitch_probe,
        ),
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
