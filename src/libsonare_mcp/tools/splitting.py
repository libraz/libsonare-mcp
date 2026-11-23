"""Splitting tool: audio_split (#14).

audio_split cuts one file into several by times, silence, sections, bars or beats and
writes them all-or-nothing.
"""

from __future__ import annotations

import itertools
import re
from dataclasses import dataclass
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, audio_write, cache, jobs, leadsheet
from ..core.audio_io import LOW_CONFIDENCE, AudioBuffer
from ..core.audio_write import MultiAudioWriteArgs
from ..core.beat_grid import BeatGrid, downbeat_indices
from ..core.errors import ToolError
from ..core.response import num
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TIME_EPS, TimeValue

SPLIT = "audio_split"

MAX_PARTS = 999
MAX_TAKES = 16

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "from_bar": "a bar number (0 for an incomplete opening bar), an ordinal rather than a quantity",
    "index": "the 1-based position of an output file, an ordinal rather than a quantity",
}


SplitBy = Literal["times", "silence", "sections", "bars", "beats"]


class SplitArgs(MultiAudioWriteArgs, DetailArgs):
    """Arguments of audio_split."""

    path: str | None = Field(
        default=None,
        description="Input audio file (wav, flac, mp3, ogg, aiff, ...). Give this or 'paths'.",
    )
    paths: list[str] | None = Field(
        default=None,
        min_length=2,
        max_length=MAX_TAKES,
        description="Several takes of one part (same sample rate), cut together at the "
        "stretches where every take is silent, so a cut never lands inside a phrase of any "
        "take. Needs by='silence'; one file per take and stretch is written. Give this or "
        "'path'.",
    )
    by: SplitBy = Field(
        description=(
            "How to find the cut points: 'times' (the given seconds), 'silence' (one file per "
            "non-silent stretch), 'sections' (detected song sections), 'bars' or 'beats' "
            "(every N bars / beats of the detected grid)."
        )
    )
    times_sec: list[TimeValue] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PARTS - 1,
        description="For by='times': increasing cut points inside the audio, in seconds.",
    )
    every_count: int = Field(
        default=4,
        ge=1,
        le=1000,
        description="For by='bars' / 'beats': a file every this many bars / beats (default 4).",
    )
    from_bar: int = Field(
        default=1,
        ge=0,
        description="For by='bars': bar at which counting starts, numbered as audio_analyze "
        "numbers bars: whole bars count from 1 and an incomplete opening bar is 0. Audio before "
        "it becomes its own file, except a bar 0 before from_bar 1, which joins the first file "
        "(default 1).",
    )
    top_db: float = Field(
        default=40.0,
        gt=0,
        le=120,
        description="For by='silence': dB below the peak that counts as silence (default 40).",
    )

    @model_validator(mode="after")
    def _by_arguments(self) -> SplitArgs:
        given = self.model_fields_set
        if (self.path is None) == (self.paths is None):
            raise ValueError("give exactly one of 'path' and 'paths'")
        if self.paths is not None and self.by != "silence":
            raise ValueError("'paths' applies only to by='silence'")
        if self.by == "times":
            if self.times_sec is None:
                raise ValueError("by='times' needs 'times_sec'")
            if any(b <= a for a, b in zip(self.times_sec, self.times_sec[1:], strict=False)):
                raise ValueError("times_sec must be strictly increasing")
            if self.times_sec[0] <= 0:
                raise ValueError(
                    "times_sec must be greater than 0 (a cut at 0 makes an empty file)"
                )
        elif self.times_sec is not None:
            raise ValueError("'times_sec' applies only to by='times'")
        if "every_count" in given and self.by not in ("bars", "beats"):
            raise ValueError("'every_count' applies only to by='bars' or 'beats'")
        if "from_bar" in given and self.by != "bars":
            raise ValueError("'from_bar' applies only to by='bars'")
        if "top_db" in given and self.by != "silence":
            raise ValueError("'top_db' applies only to by='silence'")
        return self


@dataclass
class _Part:
    start: int
    end: int
    label: str


def _analysis(buffer: AudioBuffer, ctx: ToolContext) -> Any:
    def compute() -> Any:
        report = jobs.thread_progress(ctx)
        report(0.1, "analyzing")
        return leadsheet.full_analysis(buffer.mono(), buffer.sample_rate)

    return cache.analysis_cache().get_or_compute(
        buffer.key, "split.analyze", {}, buffer.window, compute
    )


def _label(index: int) -> str:
    """The 1-based, zero-padded file number of part ``index``."""
    return f"{index + 1:03d}"


def _numbered(bounds: list[int], total: int, names: list[str] | None = None) -> list[_Part]:
    edges = [0, *bounds, total]
    parts = []
    for i, (a, b) in enumerate(itertools.pairwise(edges)):
        label = _label(i) + (f"-{names[i]}" if names and names[i] else "")
        parts.append(_Part(a, b, label))
    return parts


def _time_bounds(args: SplitArgs, buffer: AudioBuffer) -> list[int]:
    cuts = cast(list[float], args.times_sec)
    if cuts[-1] >= buffer.duration - TIME_EPS:
        raise ToolError(
            f"{SPLIT}: cut time {cuts[-1]:g} s is not inside the audio (length "
            f"{buffer.duration:.3f} s). Use times_sec below {buffer.duration:.3f}."
        )
    bounds = [round(t * buffer.sample_rate) for t in cuts]
    if bounds[0] <= 0 or any(b <= a for a, b in itertools.pairwise(bounds)):
        raise ToolError(
            f"{SPLIT}: times_sec has cuts that fall on the same sample or on the file start at "
            f"{buffer.sample_rate} Hz. Keep the cuts at least {1 / buffer.sample_rate:.6f} s "
            "apart and after 0."
        )
    return bounds


def _section_bounds(buffer: AudioBuffer) -> tuple[list[int], list[str]]:
    """The cut samples between detected sections and the section names for the files."""
    sr = buffer.sample_rate
    audio_io.check_heavy(SPLIT, buffer)
    found = libsonare.analyze_sections(cast(Any, buffer.mono()), sr).sections
    starts = [float(s.start_sec) for s in found]
    bounds = [round(t * sr) for t in starts[1:] if 0 < t < buffer.duration]
    names = [re.sub(r"[^a-z0-9]+", "-", (s.type or "").lower()) for s in found]
    if not bounds:
        raise ToolError(
            f"{SPLIT}: only one section was found, so there is nothing to split. "
            "Use by='bars' or by='times'."
        )
    return bounds, names[: len(bounds) + 1]


def _grid_bounds(
    args: SplitArgs, buffer: AudioBuffer, ctx: ToolContext, warnings: list[str]
) -> list[int]:
    """The cut samples on every ``every_count``-th detected beat or bar."""
    sr = buffer.sample_rate
    audio_io.check_heavy(SPLIT, buffer)
    result = _analysis(buffer, ctx)
    beats = [float(b.time_sec) for b in result.beats]
    if result.time_signature.confidence < LOW_CONFIDENCE:
        warnings.append(
            f"meter confidence is {result.time_signature.confidence:.2f} "
            f"({result.time_signature.numerator}/{result.time_signature.denominator}); bar "
            "and beat boundaries may be off. Use by='times' for exact cuts"
        )
    if args.by == "beats":
        if len(beats) <= args.every_count:
            raise ToolError(
                f"{SPLIT}: only {len(beats)} beats were found, not enough for a file every "
                f"{args.every_count}. Lower 'every_count'."
            )
        picks = list(range(args.every_count, len(beats), args.every_count))
        picks = _merge_tail_index(picks, len(beats), args.every_count)
        cuts_s = [beats[i] for i in picks]
    else:
        grid = BeatGrid(
            beats, downbeat_indices(result), result.time_signature.numerator, buffer.duration
        )
        bars = grid.bar_starts()
        numbers = [bar for bar, _ in bars]
        if args.from_bar == 0 and numbers and numbers[0] != 0:
            raise ToolError(
                f"{SPLIT}: from_bar 0 names an incomplete opening bar, and this audio has no bar "
                "0: its first bar is whole. Use from_bar 1 or later."
            )
        if not numbers:
            raise ToolError(
                f"{SPLIT}: no beat grid was found, so there are no bars to split by. Use "
                "by='times'."
            )
        if args.from_bar not in numbers:
            raise ToolError(
                f"{SPLIT}: from_bar {args.from_bar} is past the last bar, {numbers[-1]}. Use "
                f"from_bar {numbers[0]}..{numbers[-1]}."
            )
        first = numbers.index(args.from_bar)
        picks = list(range(first, len(bars), args.every_count))
        # Bar 0 starts the file, and a bar 0 before bar 1 joins the first file.
        if args.from_bar <= 1:
            picks = picks[1:]
        picks = _merge_tail_index(picks, len(bars), args.every_count)
        cuts_s = [bars[i][1] for i in picks]
    bounds = [round(t * sr) for t in cuts_s if 0 < round(t * sr) < buffer.frames]
    if not bounds:
        raise ToolError(
            f"{SPLIT}: the grid gives a single file with every_count={args.every_count}. "
            "Lower 'every_count'."
        )
    return bounds


def _split_blocking(
    args: SplitArgs, buffer: AudioBuffer, ctx: ToolContext
) -> tuple[list[_Part], list[str]]:
    warnings: list[str] = []
    names: list[str] | None = None
    if args.by == "times":
        bounds = _time_bounds(args, buffer)
    elif args.by == "silence":
        spans = libsonare.split_silence(cast(Any, buffer.mono()), args.top_db)
        if len(spans) == 0:
            raise ToolError(
                f"{SPLIT}: the whole file is below {args.top_db:g} dB of its peak. Lower top_db "
                "or choose another 'by'."
            )
        return _span_parts(spans), warnings
    elif args.by == "sections":
        bounds, names = _section_bounds(buffer)
    else:
        bounds = _grid_bounds(args, buffer, ctx, warnings)
    parts = _numbered(bounds, buffer.frames, names)
    _check_count(len(parts), "every_count")
    return parts, warnings


def _merge_tail_index(picks: list[int], count: int, every: int) -> list[int]:
    """Drop the last pick when fewer than ``every`` grid points follow it."""
    if len(picks) >= 2 and count - picks[-1] < every:
        return picks[:-1]
    return picks


def _check_count(count: int, knob: str) -> None:
    if count > MAX_PARTS:
        raise ToolError(
            f"{SPLIT}: this would make {count} files (at most {MAX_PARTS}). Adjust '{knob}' "
            "to get fewer."
        )


def _span_parts(spans: Any) -> list[_Part]:
    """The numbered parts of silence-bounded ``(start, end)`` spans, within the part limit."""
    parts = [_Part(int(a), int(b), _label(i)) for i, (a, b) in enumerate(spans)]
    _check_count(len(parts), "top_db")
    return parts


def _part_row(i: int, p: _Part, sr: int) -> dict[str, Any]:
    """The ``index`` and time keys every split table row starts with."""
    return {
        "index": i + 1,
        "start_sec": num(p.start / sr),
        "end_sec": num(p.end / sr),
        "duration_sec": num((p.end - p.start) / sr),
    }


def _common_silence(takes: list[AudioBuffer], top_db: float) -> tuple[list[_Part], dict[str, Any]]:
    found = libsonare.split_silence_common_with_report([cast(Any, t.mono()) for t in takes], top_db)
    if len(found.intervals) == 0:
        raise ToolError(
            f"{SPLIT}: the takes have no sound in common below {top_db:g} dB of their peaks. "
            "Lower top_db or choose another 'by'."
        )
    parts = _span_parts(found.intervals)
    report = {
        "silence_ceiling_db": num(found.report.silence_ceiling_db, 1),
        "max_signal_interval_count": int(found.report.max_signal_intervals),
        "min_signal_interval_count": int(found.report.min_signal_intervals),
    }
    return parts, report


async def _split_takes(args: SplitArgs, ctx: ToolContext) -> ToolResult:
    takes = [
        await jobs.run_blocking(audio_io.load_audio, SPLIT, p, ctx=ctx)
        for p in cast(list[str], args.paths)
    ]
    sr = takes[0].sample_rate
    for index, take in enumerate(takes):
        if take.sample_rate != sr:
            raise ToolError(
                f"{SPLIT}: take {index + 1} is {take.sample_rate} Hz but take 1 is {sr} Hz. "
                "Convert them to one rate with audio_edit resample first."
            )
    stem = audio_io.stem(takes[0], cast(list[str], args.paths)[0])
    ctx.stem = stem
    parts, report = await jobs.run_blocking(_common_silence, takes, args.top_db, ctx=ctx)
    outputs: list[tuple[str, np.ndarray]] = []
    for part in parts:
        for index, take in enumerate(takes):
            if part.start >= take.frames:
                raise ToolError(
                    f"{SPLIT}: take {index + 1} ends at {take.duration:.3f} s, before the "
                    f"stretch starting at {part.start / sr:.3f} s. Use takes of the same length."
                )
            outputs.append(
                (f"{part.label}-take{index + 1}", take.channels[:, part.start : part.end])
            )
    await ctx.progress(0.6, "encode")
    warnings: list[str] = []

    def write() -> list[dict[str, Any]]:
        return audio_write.write_audio_outputs(
            SPLIT, args, outputs, sr, source=takes[0].info, stem=stem, warnings=warnings
        )

    files = await jobs.run_blocking(write, ctx=ctx)
    width = len(takes)
    table = [
        {
            **_part_row(i, p, sr),
            "paths": [f["path"] for f in files[i * width : (i + 1) * width]],
        }
        for i, p in enumerate(parts)
    ]
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {len(files)} files: {len(parts)} stretches of {width} takes "
            "cut at their common silences.",
            "silence": report,
            "parts": table,
            "files": files,
            "warnings": warnings,
        }
    )


async def _split(args: SplitArgs, ctx: ToolContext) -> ToolResult:
    if args.paths is not None:
        return await _split_takes(args, ctx)
    buffer = await jobs.run_blocking(audio_io.load_audio, SPLIT, cast(str, args.path), ctx=ctx)
    stem = audio_io.stem(buffer, cast(str, args.path))
    ctx.stem = stem
    sr = buffer.sample_rate
    parts, warnings = await jobs.run_blocking(_split_blocking, args, buffer, ctx, ctx=ctx)
    await ctx.progress(0.6, "encode")

    def write() -> list[dict[str, Any]]:
        return audio_write.write_audio_outputs(
            SPLIT,
            args,
            [(p.label, buffer.channels[:, p.start : p.end]) for p in parts],
            sr,
            source=buffer.info,
            stem=stem,
            warnings=warnings,
        )

    files = await jobs.run_blocking(write, ctx=ctx)
    table = [
        {
            **_part_row(i, p, sr),
            "path": f["path"],
        }
        for i, (p, f) in enumerate(zip(parts, files, strict=True))
    ]
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {len(files)} files from {stem} split by {args.by}.",
            **({"input": audio_io.input_json(buffer)} if args.detail == "full" else {}),
            "parts": table,
            "files": files,
            "warnings": warnings,
        }
    )


def _split_probe(fx: Fixtures) -> dict[str, Any]:
    times = [round(0.5 + 0.8 * i, 3) for i in range(200)]
    return {"path": str(fx.song_3min), "by": "times", "times_sec": times, "dry_run": True}


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=SPLIT,
            title="Split audio into several files",
            description=(
                "Cuts one audio file into several files at given times, at silences, at "
                "detected song sections, or every N bars or beats of the detected beat grid; "
                "a trailing remainder joins the last file, and all files are written or none "
                "are. Several takes of one part ('paths') are cut together at the stretches "
                "where all of them are silent. Use it to chop a recording into tracks, slice a "
                "song into 4-bar loops, or separate takes. Do not use it to keep one window "
                "(use audio_edit trim), to join files (use project_create with layout "
                "sequence) or to separate instruments (use audio_separate). Example: "
                '{"path": "session.wav", "by": "silence", "top_db": 45}.'
            ),
            input_model=SplitArgs,
            handler=_split,
            read_only=False,
            truncatable=("parts", "files"),
            budget_probe=_split_probe,
        ),
    ]
