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
import json
import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, cache, catalog, jobs, paths
from ..core.errors import ToolError, is_library_error
from ..core.schema import (
    DETAIL_FIELD,
    Detail,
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
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
RANGE_HELP = (
    "Analyse only this window ({start, end}, seconds or 'm:ss'); times in the result stay on "
    "the file's own timeline. Omit for the whole file."
)
RESOLUTION_HELP = (
    "Time-series density: none returns summary statistics only; coarse 0.5, medium 1 and "
    "fine 4 points per second return [{t, value}] lists."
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
    times: np.ndarray, values: np.ndarray, resolution: str, offset: float, digits: int = 3
) -> list[dict[str, Any]]:
    """``[{t, value}]`` resampled to the resolution; ``offset`` moves t onto the file timeline."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.size == 0:
        return []
    return [
        {"t": round(float(times[i] + offset), 3), "value": _num(values[i], digits)}
        for i in _series_grid(times, resolution)
    ]


def _window_offset(buffer: audio_io.AudioBuffer) -> float:
    return buffer.window[0] if buffer.window else 0.0


def _page(
    items: list[Any], offset: int, limit: int, field: str, truncated: list[dict[str, Any]]
) -> list[Any]:
    """The ``offset``/``limit`` slice of ``items``; records a cursor when more remain."""
    page = items[offset : offset + limit]
    if offset + len(page) < len(items):
        truncated.append(
            {
                "field": field,
                "returned": len(page),
                "total": len(items),
                "next_offset": offset + len(page),
            }
        )
    return page


async def _load(
    ctx: ToolContext,
    path: str,
    window: TimeRange | None,
    *,
    multichannel: bool = False,
    heavy: bool = False,
) -> audio_io.AudioBuffer:
    """Decode (and slice) an input, name the response spill after it, check its limits."""
    buffer = await jobs.run_blocking(audio_io.load_range, ctx.tool, path, window, ctx=ctx)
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


class InfoArgs(StrictModel):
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


def _measure_levels(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    sr = buffer.sample_rate
    auds = _channel_audio(buffer)
    clip_total = 0
    clip_regions = 0
    for a in auds:
        report = a.detect_clipping()
        clip_total += int(report.clipped_samples)
        clip_regions += len(report.regions)
    out: dict[str, Any] = {
        "peak_db": _num(max(a.peak_db() for a in auds), 2),
        "rms_db": _num(_mean_power_db([a.rms_db() for a in auds]), 2),
        "true_peak_db": _num(max(a.true_peak_db() for a in auds), 2),
        "dc_offset": _num(max(abs(a.dc_offset()) for a in auds), 6),
        "clipped_samples": clip_total,
        "clipped_regions": clip_regions,
        "silence_ratio": _num(audio_io.to_sonare(buffer).silence_ratio(), 4),
        "stereo_correlation": None,
    }
    if buffer.duration >= 0.4:
        lufs = libsonare.lufs_interleaved(_interleaved(buffer), buffer.n_channels, sr)
        out["lufs_integrated"] = _num(lufs.integrated_lufs, 2)
    else:
        out["lufs_integrated"] = None
    if buffer.n_channels == 2:
        left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
        out["stereo_correlation"] = _num(libsonare.metering_stereo_correlation(left, right, sr), 3)
    return out


def _file_report(tool: str, path: str, window: TimeRange | None) -> dict[str, Any]:
    buffer = audio_io.load_range(tool, path, window)
    levels = _cached(buffer, "audio_info.levels", {}, lambda: _measure_levels(buffer))
    info = buffer.info
    size = info.path.stat().st_size if info.path else None
    entry: dict[str, Any] = {
        "path": str(info.path),
        "container": info.format,
        "codec": info.subtype or info.format,
        "bit_depth": info.bit_depth,
        "duration": _num(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "channels": buffer.n_channels,
        "size_bytes": size,
        "tags": dict(info.tags),
        **levels,
    }
    if buffer.window:
        entry["range"] = {"start": buffer.window[0], "end": buffer.window[1]}
    if buffer.duration < 0.4:
        entry["warning"] = "shorter than 0.4 s: integrated loudness is not measurable"
    return entry


def _info_summary(entries: list[dict[str, Any]]) -> str:
    ok = [e for e in entries if "error" not in e]
    if len(entries) > 1:
        bad = len(entries) - len(ok)
        return f"Inspected {len(ok)} of {len(entries)} files" + (
            f" ({bad} could not be read)." if bad else "."
        )
    e = ok[0]
    layout = {1: "mono", 2: "stereo"}.get(e["channels"], f"{e['channels']} ch")
    parts = [
        f"{Path(e['path']).name}: {e['codec']} in {e['container']}, {format_time(e['duration'])}",
        f"{e['sample_rate']} Hz {layout}.",
    ]
    if e["lufs_integrated"] is not None:
        parts.append(f"Integrated {e['lufs_integrated']} LUFS,")
    parts.append(f"true peak {e['true_peak_db']} dBTP, sample peak {e['peak_db']} dBFS.")
    if e["clipped_samples"]:
        parts.append(f"{e['clipped_samples']} clipped samples.")
    return " ".join(parts)


async def _info_handler(args: InfoArgs, ctx: ToolContext) -> ToolResult:
    files = _expand_inputs(ctx.tool, args)
    ctx.stem = Path(files[0]).stem
    entries: list[dict[str, Any]] = []
    warnings: list[str] = []
    for i, name in enumerate(files):
        await ctx.progress(i / len(files), f"measuring {Path(name).name}")
        try:
            entries.append(
                await jobs.run_blocking(_file_report, ctx.tool, name, args.range, ctx=ctx)
            )
        except ToolError as exc:
            if len(files) == 1:
                raise
            entries.append({"path": name, "error": str(exc)})
            warnings.append(str(exc))
    if all("error" in e for e in entries):
        raise ToolError(entries[0]["error"])
    for entry in entries:
        if "warning" in entry:
            warnings.append(f"{Path(entry['path']).name}: {entry.pop('warning')}")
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
]
ASPECTS: tuple[str, ...] = tuple(Aspect.__args__)  # type: ignore[attr-defined]
DEFAULT_ASPECTS: list[Aspect] = ["tempo", "meter", "key", "chords", "sections"]
MAX_OFFSET = 2**31 - 1


class AnalyzeArgs(StrictModel):
    path: str = Field(description="Audio file to analyse (wav, mp3, flac, ogg, opus, aiff, m4a).")
    aspects: list[Aspect] = Field(
        default_factory=lambda: list(DEFAULT_ASPECTS),
        min_length=1,
        description=(
            "What to report: tempo, beats, onsets, meter, key, chords, sections, melody, "
            "tuning, timbre, dynamics, rhythm. Default: tempo, meter, key, chords, sections."
        ),
    )
    key_candidates: int = Field(
        default=3, ge=1, le=24, description="How many ranked key candidates to return (1-24)."
    )
    chords_seventh: bool = Field(
        default=False,
        description="Name seventh/extended chords (Cmaj7, G9); false reduces chords to triads.",
    )
    chords_inversions: bool = Field(
        default=False, description="Detect inversions and write slash chords (C/E)."
    )
    tempo_curve: bool = Field(
        default=False,
        description="Also return the local tempo at every beat, for material whose tempo moves.",
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First item to return of the paged lists beats, onsets and chords.",
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=1000,
        description="Maximum items per paged list (beats, onsets, chords), 1-1000.",
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)
    detail: Detail = DETAIL_FIELD

    @field_validator("aspects")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("aspects must not repeat")
        return value


def _run_analysis(buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext) -> Any:
    key = {
        "seventh": args.chords_seventh,
        "inversions": args.chords_inversions,
        "curve": args.tempo_curve,
    }

    def compute() -> Any:
        ctx.progress_from_thread(0.2, "analysing")
        return libsonare.analyze(
            cast(Any, buffer.mono()),
            buffer.sample_rate,
            use_chord_hmm=True,
            use_triads_only=not args.chords_seventh,
            detect_chord_inversions=args.chords_inversions,
            compute_tempo_curve=args.tempo_curve,
            adaptive_tempo=args.tempo_curve,
        )

    return _cached(buffer, "analyze", key, compute)


def _chord_symbol(chord: Any) -> str:
    return chord.canonical_name or f"{chord.root_name}:{chord.quality}"


def _analyze_blocking(
    buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext
) -> dict[str, Any]:
    result = _run_analysis(buffer, args, ctx)
    aspects = set(args.aspects)
    full = args.detail == "full"
    sr = buffer.sample_rate
    offset = _window_offset(buffer)
    grid = BeatGrid(
        result.beat_times,
        result.downbeat_indices,
        result.time_signature.numerator,
        buffer.duration,
    )
    data: dict[str, Any] = {}
    warnings: list[str] = []
    truncated: list[dict[str, Any]] = []

    def at(t: float) -> dict[str, Any]:
        return {"time": round(t + offset, 3), **grid.tag(t)}

    if not grid.valid:
        warnings.append("no beat grid was found, so bar and beat are null")
    if buffer.window:
        warnings.append(
            f"times are on the file's timeline; bar numbers count from {format_time(offset)}"
        )

    if "tempo" in aspects:
        candidates = [
            {"bpm": _num(c.value, 2), "confidence": _num(c.confidence), "relation": c.relation}
            for c in result.bpm_candidates
        ]
        tempo: dict[str, Any] = {
            "bpm": _num(result.bpm, 2),
            "confidence": _num(result.bpm_confidence),
            "alternatives": candidates if full else candidates[:3],
        }
        data["tempo"] = tempo
        if result.bpm_confidence < LOW_CONFIDENCE:
            warnings.append(
                f"tempo confidence is {result.bpm_confidence:.2f}; check half and double time "
                f"({result.bpm / 2:.1f} / {result.bpm * 2:.1f} BPM)"
            )
        if args.tempo_curve:
            curve = [
                {"time": round(t + offset, 3), "bpm": _num(b, 2)}
                for t, b in zip(result.beat_times, result.beat_local_bpm, strict=False)
            ]
            data["tempo_curve"] = _page(curve, args.offset, args.limit, "tempo_curve", truncated)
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
        for i, t in enumerate(result.beat_times):
            row = at(t)
            if full and i < len(result.beat_strengths):
                row["strength"] = _num(result.beat_strengths[i])
            rows.append(row)
        data["beats"] = _page(rows, args.offset, args.limit, "beats", truncated)
    if "onsets" in aspects:
        onsets = _cached(buffer, "onsets", {}, lambda: audio_io.to_sonare(buffer).detect_onsets())
        rows = [at(t) for t in onsets]
        data["onsets"] = _page(rows, args.offset, args.limit, "onsets", truncated)
    if "key" in aspects:
        found = _cached(
            buffer, "key_candidates", {}, lambda: audio_io.to_sonare(buffer).detect_key_candidates()
        )
        data["key"] = {
            "name": result.key.name,
            "confidence": _num(result.key.confidence),
        }
        data["key_candidates"] = [
            {
                "key": c.key.name,
                "confidence": _num(c.key.confidence),
                "correlation": _num(c.correlation),
            }
            for c in found[: args.key_candidates]
        ]
        if result.key.confidence < LOW_CONFIDENCE:
            warnings.append(
                f"key confidence is {result.key.confidence:.2f}; compare key_candidates "
                "(relative major/minor pairs are easily confused)"
            )
    if "chords" in aspects:
        rows = []
        for c in result.chords:
            row = {
                "start": round(c.start + offset, 3),
                "end": round(c.end + offset, 3),
                **grid.tag(c.start),
                "symbol": _chord_symbol(c),
                "confidence": _num(c.confidence),
            }
            if full:
                row.update(root=c.root_name, quality=c.quality, bass=c.bass_name)
                row["roman"] = c.roman_numeral or None
            rows.append(row)
        data["chords"] = _page(rows, args.offset, args.limit, "chords", truncated)
        data["chord_count"] = len(result.chords)
    if "sections" in aspects:
        rows = []
        for s in result.sections:
            row = {
                "type": s.canonical_name or s.type.name.lower(),
                "start": round(s.start + offset, 3),
                "end": round(s.end + offset, 3),
                **grid.tag(s.start),
            }
            if full:
                row.update(energy=_num(s.energy_level), confidence=_num(s.confidence))
            rows.append(row)
        data["sections"] = rows
        data["form"] = result.form
    if "melody" in aspects and result.melody is not None:
        m = result.melody
        data["melody"] = {
            "pitch_range_octaves": _num(m.pitch_range_octaves),
            "pitch_stability": _num(m.pitch_stability),
            "mean_frequency_hz": _num(m.mean_frequency, 2),
            "vibrato_rate_hz": _num(m.vibrato_rate, 2),
        }
        if full and m.pitches:
            times = np.array([p.time for p in m.pitches])
            freqs = np.array([p.frequency if p.confidence > 0 else np.nan for p in m.pitches])
            data["melody_contour"] = _series(times, freqs, "fine", offset, 2)
    if "tuning" in aspects:
        cents = (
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
        data["tuning"] = {
            "cents": _num(cents, 1),
            "reference_hz": _num(440.0 * 2 ** (cents / 1200), 2),
        }
    if "timbre" in aspects and result.timbre is not None:
        data["timbre"] = _pick(
            result.timbre, ("brightness", "warmth", "density", "roughness", "complexity")
        )
    if "dynamics" in aspects and result.dynamics is not None:
        data["dynamics"] = _pick(
            result.dynamics,
            (
                "dynamic_range_db",
                "peak_db",
                "rms_db",
                "crest_factor",
                "loudness_range_db",
                "is_compressed",
            ),
        )
    if "rhythm" in aspects and result.rhythm is not None:
        data["rhythm"] = _pick(
            result.rhythm, ("syncopation", "groove_type", "pattern_regularity", "tempo_stability")
        )

    data["summary"] = _analyze_summary(data)
    if truncated:
        data["truncated"] = truncated
    if warnings:
        data["warnings"] = warnings
    return data


def _analyze_summary(data: dict[str, Any]) -> str:
    parts = []
    if "tempo" in data:
        parts.append(f"tempo {data['tempo']['bpm']} BPM (confidence {data['tempo']['confidence']})")
    if "meter" in data:
        m = data["meter"]
        parts.append(f"meter {m['numerator']}/{m['denominator']} ({m['confidence']})")
    if "key" in data:
        parts.append(f"key {data['key']['name']} ({data['key']['confidence']})")
    if "chord_count" in data:
        parts.append(f"{data['chord_count']} chords")
    if "sections" in data:
        parts.append(f"{len(data['sections'])} sections")
    for name in ("beats", "onsets"):
        if name in data:
            parts.append(f"{len(data[name])} {name} listed")
    text = ", ".join(parts) if parts else "analysis done"
    return f"Analysis: {text}. Estimates carry confidence; see warnings and alternatives."


async def _analyze_handler(args: AnalyzeArgs, ctx: ToolContext) -> ToolResult:
    buffer = await _load(ctx, args.path, args.range)
    await ctx.progress(0.1, "decoded")
    data = await jobs.run_blocking(_analyze_blocking, buffer, args, ctx, ctx=ctx)
    return ToolResult(data)


def _analyze_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "aspects": list(ASPECTS),
        "key_candidates": 24,
        "chords_seventh": True,
        "chords_inversions": True,
        "tempo_curve": True,
        "limit": 1000,
        "detail": "full",
    }


# --- #5 audio_loudness ------------------------------------------------------------------

# Public normalization targets: (integrated LUFS target, true-peak ceiling dBTP).
PLATFORM_TARGETS: dict[str, tuple[float, float]] = {
    "spotify": (-14.0, -1.0),
    "apple_music": (-16.0, -1.0),
    "youtube": (-14.0, -1.0),
    "amazon_music": (-14.0, -2.0),
    "tidal": (-14.0, -1.0),
    "deezer": (-15.0, -1.0),
    "broadcast_r128": (-23.0, -1.0),
    "podcast": (-16.0, -1.0),
}
Platform = Literal[
    "spotify",
    "apple_music",
    "youtube",
    "amazon_music",
    "tidal",
    "deezer",
    "broadcast_r128",
    "podcast",
]
LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
METER_HOP = 0.1
MOMENTARY_WINDOW = 0.4
SHORT_TERM_WINDOW = 3.0


class LoudnessArgs(StrictModel):
    path: str = Field(description="Audio file to measure (mono or stereo).")
    platforms: list[Platform] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Streaming/broadcast targets to preview: spotify, apple_music, youtube, "
            "amazon_music, tidal, deezer, broadcast_r128, podcast. Default: all eight."
        ),
    )
    resolution: Resolution = Field(default="none", description=RESOLUTION_HELP)
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)
    detail: Detail = DETAIL_FIELD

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
    out: dict[str, Any] = {"low_hz_max": LOW_BAND_HZ, "high_hz_min": HIGH_BAND_HZ}
    for name, value in power.items():
        out[f"{name}_db"] = (
            _num(10 * math.log10(value / total), 2) if total > 0 and value > 0 else None
        )
    if out["low_db"] is not None and out["high_db"] is not None:
        out["tilt_db"] = _num(out["high_db"] - out["low_db"], 2)
    return out


def _preview(buffer: audio_io.AudioBuffer, names: list[str]) -> list[dict[str, Any]]:
    table = [
        {"name": n, "targetLufs": PLATFORM_TARGETS[n][0], "ceilingDb": PLATFORM_TARGETS[n][1]}
        for n in names
    ]
    sr = buffer.sample_rate
    if buffer.n_channels == 1:
        raw = libsonare.mastering_streaming_preview(cast(Any, buffer.channels[0]), sr, table)
    else:
        left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
        raw = libsonare.mastering_streaming_preview_stereo(left, right, sr, table)
    rows = []
    for item in json.loads(raw)["platforms"]:
        name = item["name"]
        gain = item["normalizationGainDb"]
        rows.append(
            {
                "platform": name,
                "target_lufs": PLATFORM_TARGETS[name][0],
                "ceiling_db": PLATFORM_TARGETS[name][1],
                "normalization_gain_db": _num(gain, 2),
                "true_peak_after_gain_db": _num(item["truePeakDb"] + gain, 2),
                "ceiling_risk": bool(item["ceilingRisk"]),
            }
        )
    return rows


def _measure_loudness(buffer: audio_io.AudioBuffer, names: list[str]) -> dict[str, Any]:
    sr = buffer.sample_rate
    n = buffer.n_channels
    inter = _interleaved(buffer)
    lufs = libsonare.lufs_interleaved(inter, n, sr)
    momentary, short_term = libsonare.lufs_series_interleaved(inter, n, sr)
    auds = _channel_audio(buffer)
    mono_audio = audio_io.to_sonare(buffer)
    true_peak = max(a.true_peak_db() for a in auds)
    levels: dict[str, Any] = {
        "integrated_lufs": _num(lufs.integrated_lufs, 2),
        "max_momentary_lufs": _num(lufs.max_momentary_lufs, 2),
        "max_short_term_lufs": _num(lufs.max_short_term_lufs, 2),
        "loudness_range_lu": _num(lufs.loudness_range, 2),
        "true_peak_db": _num(true_peak, 2),
        "sample_peak_db": _num(max(a.peak_db() for a in auds), 2),
        "plr_db": _num(true_peak - lufs.integrated_lufs, 2),
        "crest_factor_db": _num(mono_audio.crest_factor_db(), 2),
        "dynamic_range_db": _num(mono_audio.dynamic_range().dynamic_range_db, 2),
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
        "momentary": list(momentary),
        "short_term": list(short_term),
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
        "true_peak_db",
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
    data: dict[str, Any] = {"loudness": levels, "band_balance": measured["band_balance"]}
    data["platforms"] = platforms
    offset = _window_offset(buffer)
    if args.resolution != "none":
        for key, series, window in (
            ("momentary_series", measured["momentary"], MOMENTARY_WINDOW),
            ("short_term_series", measured["short_term"], SHORT_TERM_WINDOW),
        ):
            # Series index i covers [0.1 i, 0.1 i + window]; t is the window centre.
            times = np.arange(len(series)) * METER_HOP + window / 2
            data[key] = _series(times, np.array(series), args.resolution, offset, 2)
    lv = measured["levels"]
    risky = [p["platform"] for p in measured["platforms"] if p["ceiling_risk"]]
    data["summary"] = (
        f"Integrated {lv['integrated_lufs']} LUFS, loudness range {lv['loudness_range_lu']} LU, "
        f"true peak {lv['true_peak_db']} dBTP. "
        + (
            f"True-peak ceiling risk after normalization on: {', '.join(risky)}."
            if risky
            else "No ceiling risk on the previewed platforms."
        )
    )
    warnings = []
    if lv["clipped_samples"]:
        warnings.append(f"{lv['clipped_samples']} clipped samples")
    if buffer.duration < SHORT_TERM_WINDOW:
        warnings.append("shorter than 3 s: the short-term series is empty")
    if warnings:
        data["warnings"] = warnings
    return data


async def _loudness_handler(args: LoudnessArgs, ctx: ToolContext) -> ToolResult:
    buffer = await _load(ctx, args.path, args.range)
    names = list(args.platforms) if args.platforms else list(PLATFORM_TARGETS)
    await ctx.progress(0.2, "measuring")
    data = await jobs.run_blocking(_loudness_blocking, buffer, args, names, ctx=ctx)
    return ToolResult(data)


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


class PitchArgs(StrictModel):
    path: str = Field(description="Audio file with a monophonic voice or instrument.")
    method: Literal["pyin", "yin"] = Field(
        default="pyin",
        description="pyin: probabilistic, robust, slower (length-limited); yin: fast, noisier.",
    )
    fmin: float = Field(default=65.0, ge=20.0, le=4000.0, description="Lowest pitch to track, Hz.")
    fmax: float = Field(default=2093.0, ge=40.0, le=10000.0, description="Highest pitch, Hz.")
    reference: PitchReference | None = Field(
        default=None,
        description=(
            "Report each note's deviation in cents against a key's scale ({key}) or against the "
            "notes of a MIDI file ({midi, track}). Omit to compare with equal temperament only."
        ),
    )
    resolution: Resolution = Field(
        default="none", description=RESOLUTION_HELP + " Series are in Hz."
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)
    detail: Detail = DETAIL_FIELD

    @model_validator(mode="after")
    def _ordered(self) -> PitchArgs:
        if self.fmax <= self.fmin:
            raise ValueError(f"fmax ({self.fmax}) must be greater than fmin ({self.fmin})")
        return self


@dataclass
class _Track:
    times: np.ndarray
    f0: np.ndarray
    voiced: np.ndarray
    prob: np.ndarray
    hop: int


def _frame_length(sr: int, fmin: float) -> int:
    need = 2.5 * sr / fmin
    return int(min(16384, max(2048, 2 ** math.ceil(math.log2(need)))))


def _track_pitch(buffer: audio_io.AudioBuffer, args: PitchArgs) -> _Track:
    sr = buffer.sample_rate
    hop = max(64, round(sr * 0.01))
    frame = _frame_length(sr, args.fmin)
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
        fmin=args.fmin,
        fmax=args.fmax,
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
        start = (n.onset_sample if n.onset_sample is not None else n.frame_start * track.hop) / sr
        end = (n.offset_sample if n.offset_sample is not None else n.frame_end * track.hop) / sr
        notes.append(
            {
                "start": start,
                "end": end,
                "hz": float(n.median_hz),
                "midi_float": _hz_to_midi(float(n.median_hz)),
                "stability": float(n.f0_stability),
            }
        )
    return notes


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
            shared = min(note["end"], target.end_sec) - max(note["start"], target.start_sec)
            if shared > overlap:
                best, overlap = target, shared
        if best is not None:
            note["target_midi"] = round(best.target_midi)
            note["deviation_cents"] = (note["midi_float"] - best.target_midi) * 100.0


def _deviation_stats(notes: list[dict[str, Any]]) -> dict[str, Any]:
    dev = np.array([n["deviation_cents"] for n in notes if "deviation_cents" in n])
    if dev.size == 0:
        return {"matched_notes": 0, "unmatched_notes": len(notes)}
    return {
        "matched_notes": int(dev.size),
        "unmatched_notes": len(notes) - int(dev.size),
        "mean_cents": _num(dev.mean(), 1),
        "mean_abs_cents": _num(np.abs(dev).mean(), 1),
        "std_cents": _num(dev.std(), 1),
        "max_abs_cents": _num(np.abs(dev).max(), 1),
        "within_10_cents": _num((np.abs(dev) <= 10).mean(), 3),
        "within_25_cents": _num((np.abs(dev) <= 25).mean(), 3),
    }


def _pitch_blocking(buffer: audio_io.AudioBuffer, args: PitchArgs) -> dict[str, Any]:
    tool = "audio_pitch"
    sr = buffer.sample_rate
    if args.fmax >= sr / 2:
        raise ToolError(
            f"{tool}: fmax {args.fmax:g} Hz is not below the Nyquist frequency {sr / 2:g} Hz of "
            "this file. Lower fmax."
        )
    full = args.detail == "full"
    offset = _window_offset(buffer)
    track = _cached(
        buffer,
        "audio_pitch.track",
        {"method": args.method, "fmin": args.fmin, "fmax": args.fmax},
        lambda: _track_pitch(buffer, args),
    )
    voiced = track.f0[track.voiced]
    data: dict[str, Any] = {}
    warnings: list[str] = []
    if voiced.size == 0:
        data["f0"] = {"voiced_ratio": 0.0, "frames": int(track.f0.size)}
        data["notes"] = []
        data["summary"] = "No pitched (voiced) frames were found in this audio."
        data["warnings"] = [
            "no voiced frames; the audio may be unpitched, polyphonic or outside fmin-fmax"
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
        "median_cents_from_note": _num((midi - nearest) * 100.0, 1),
    }
    data["f0"] = f0_stats
    tuning = float(
        _cached(
            buffer, "tuning", {}, lambda: libsonare.estimate_tuning(cast(Any, buffer.mono()), sr)
        )
    )
    data["tuning"] = {
        "cents": _num(tuning * 100.0, 1),
        "reference_hz": _num(440.0 * 2 ** (tuning / 12), 2),
    }

    notes = _extract_notes(buffer, track)
    ref = args.reference
    if ref is not None and notes:
        if ref.key is not None:
            _deviate_to_scale(notes, _scale_pitch_classes(tool, ref.key))
        else:
            _deviate_to_midi(tool, notes, ref)
        data["deviation"] = _deviation_stats(notes)
    rows = []
    for n in notes:
        midi_n = round(n["midi_float"])
        row: dict[str, Any] = {
            "start": round(n["start"] + offset, 3),
            "end": round(n["end"] + offset, 3),
            "note": _note_name(midi_n),
            "hz": _num(n["hz"], 2),
            "cents_from_note": _num((n["midi_float"] - midi_n) * 100.0, 1),
        }
        if "deviation_cents" in n:
            row["target"] = _note_name(n["target_midi"])
            row["deviation_cents"] = _num(n["deviation_cents"], 1)
        elif ref is not None:
            row["target"] = None
            row["deviation_cents"] = None
        if full:
            row["stability"] = _num(n["stability"], 3)
        rows.append(row)
    data["notes"] = rows if full else rows[:50]
    if not full and len(rows) > 50:
        data["truncated"] = [
            {"field": "notes", "returned": 50, "total": len(rows), "next_offset": 50}
        ]
        warnings.append("notes are limited to the first 50; use detail 'full' for all")
    if args.resolution != "none":
        data["f0_series"] = _series(track.times, track.f0, args.resolution, offset, 2)
    deviation_text = ""
    if "deviation" in data and data["deviation"].get("mean_abs_cents") is not None:
        mad = data["deviation"]["mean_abs_cents"]
        deviation_text = f" Mean absolute deviation from the reference: {mad} cents."
    data["summary"] = (
        f"Median f0 {f0_stats['median_hz']} Hz ({f0_stats['median_note']} "
        f"{f0_stats['median_cents_from_note']:+} cents), {f0_stats['voiced_ratio']:.0%} voiced, "
        f"{len(notes)} notes.{deviation_text}"
    )
    if warnings:
        data["warnings"] = warnings
    return data


async def _pitch_handler(args: PitchArgs, ctx: ToolContext) -> ToolResult:
    buffer = await _load(ctx, args.path, args.range, heavy=args.method == "pyin")
    await ctx.progress(0.2, f"tracking pitch ({args.method})")
    data = await jobs.run_blocking(_pitch_blocking, buffer, args, ctx=ctx)
    return ToolResult(data)


def _pitch_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "reference": {"key": "C major"},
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
    "onset_strength",
    "tempogram",
]
FEATURE_NAMES: tuple[str, ...] = tuple(Feature.__args__)  # type: ignore[attr-defined]
DEFAULT_FEATURES: list[Feature] = ["centroid", "bandwidth", "rolloff", "flatness", "zcr", "rms"]
TONNETZ_LABELS = ["fifth_x", "fifth_y", "minor_x", "minor_y", "major_x", "major_y"]
TEMPO_BPM_RANGE = (30.0, 300.0)


class FeaturesArgs(StrictModel):
    path: str = Field(description="Audio file to compute features for.")
    features: list[Feature] = Field(
        default_factory=lambda: list(DEFAULT_FEATURES),
        min_length=1,
        description=(
            "Features: centroid, bandwidth, rolloff, flatness, contrast, zcr, rms, mfcc, chroma, "
            "tonnetz, onset_strength, tempogram. Default: centroid, bandwidth, rolloff, "
            "flatness, zcr, rms."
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
    detail: Detail = DETAIL_FIELD

    @field_validator("features")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("features must not repeat")
        return value


def _matrix(values: Any, rows: int | None = None) -> np.ndarray:
    arr = np.asarray(values, dtype=np.float32)
    return arr.reshape(1, -1) if rows is None else arr.reshape(rows, -1)


def _feature_matrix(buffer: audio_io.AudioBuffer, name: str) -> tuple[np.ndarray, list[str]]:
    """Feature as a ``(rows, frames)`` array with row labels, at hop 512 and the file's own rate."""
    sr = buffer.sample_rate
    audio = audio_io.to_sonare(buffer)
    simple: dict[str, Callable[[], Any]] = {
        "centroid": audio.spectral_centroid,
        "bandwidth": audio.spectral_bandwidth,
        "rolloff": audio.spectral_rolloff,
        "flatness": audio.spectral_flatness,
        "zcr": audio.zero_crossing_rate,
        "rms": audio.rms_energy,
        "onset_strength": audio.onset_envelope,
    }
    if name in simple:
        return _matrix(simple[name]()), [name]
    if name == "contrast":
        matrix = np.asarray(libsonare.spectral_contrast(cast(Any, buffer.mono()), sr), np.float32)
        return matrix, [f"band_{i}" for i in range(matrix.shape[0])]
    if name == "mfcc":
        result = audio.mfcc()
        return _matrix(result.coefficients, result.n_mfcc), [
            f"mfcc_{i}" for i in range(result.n_mfcc)
        ]
    if name in ("chroma", "tonnetz"):
        chroma = audio.chroma()
        if name == "chroma":
            return _matrix(chroma.features, chroma.n_chroma), list(NOTE_NAMES)
        tonnetz = libsonare.tonnetz(chroma.features, chroma.n_chroma, chroma.n_frames)
        return _matrix(tonnetz, 6), TONNETZ_LABELS
    frames, flat = libsonare.tempogram(audio.onset_envelope(), sr, HOP)
    matrix = _matrix(flat, len(flat) // frames)
    return matrix, [f"lag_{i}" for i in range(matrix.shape[0])]


def _compact(
    name: str, matrix: np.ndarray, labels: list[str], sr: int
) -> tuple[np.ndarray, list[str]]:
    """Statistics/series form: the tempogram is reduced to its strongest tempo per frame."""
    if name != "tempogram":
        return matrix, labels
    lags = np.arange(matrix.shape[0])
    with np.errstate(divide="ignore"):
        bpm = 60.0 * sr / (HOP * lags)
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
            writer.writerow(["t", *labels])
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
            compute: Callable[[], Any] = lambda n=name: _feature_matrix(buffer, n)  # noqa: E731
            if name == "tempogram":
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
                        points.append({"t": t, "value": _num(small[0, j], 4)})
                    else:
                        points.append({"t": t, "values": [_num(v, 4) for v in small[:, j]]})
                series[name] = points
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
    data: dict[str, Any] = {
        "feature_hop_seconds": round(HOP / sr, 6),
        "frames_per_feature": int(np.ceil(buffer.frames / HOP)),
    }
    data["stats"] = stats
    if series:
        data["series"] = series
    if files:
        data["files"] = files
    kinds = ", ".join(args.features)
    if args.aggregate == "export":
        data["summary"] = (
            f"Wrote {len(files)} feature files ({args.export_format}): rows are dimensions, "
            f"columns are frames of {HOP / sr * 1000:.1f} ms."
        )
    elif args.aggregate == "series":
        data["summary"] = f"Series for {kinds} at {args.resolution} resolution; t is in seconds."
    else:
        data["summary"] = f"Statistics (mean, std, p10, p50, p90) of {kinds} over the audio."
    if "tempogram" in args.features:
        data.setdefault("warnings", []).append(
            "tempogram statistics and series show the strongest tempo (BPM) per frame; export "
            "writes the full lag matrix"
        )
    return data


async def _features_handler(args: FeaturesArgs, ctx: ToolContext) -> ToolResult:
    buffer = await _load(ctx, args.path, args.range)
    stem = ctx.stem or "audio"
    data = await jobs.run_blocking(_features_blocking, buffer, args, stem, ctx, ctx=ctx)
    return ToolResult(data)


def _features_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "features": list(FEATURE_NAMES),
        "aggregate": "series",
        "resolution": "fine",
        "detail": "full",
    }


# --- tool table -------------------------------------------------------------------------

_ANALYZE_TRUNCATABLE = ("melody_contour", "tempo_curve", "beats", "onsets", "chords", "sections")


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
                "sections, melody, tuning, timbre, dynamics and rhythm. Use it to answer 'what "
                "is the BPM / key / chord progression / structure of this song'. Every estimate "
                "carries a confidence and the warnings say where it is shaky, for example a "
                "wrong meter or a half-time tempo; bar and beat are always attached even when "
                "the meter is doubtful. Do not use it for loudness (audio_loudness), a single "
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
                '"platforms": ["spotify", "apple_music"], "resolution": "coarse"}.'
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
                "the notes of a MIDI file. Use it for intonation checks, singing accuracy, "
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
                "rate, RMS, MFCC, chroma, tonnetz, onset strength and tempogram. Returns "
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
            truncatable=(*(f"series.{name}" for name in FEATURE_NAMES), "stats"),
            budget_probe=_features_probe,
        ),
    ]
