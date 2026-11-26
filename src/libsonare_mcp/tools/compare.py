"""File comparison: audio_compare.

The tool is read-only. It measures every file the same way and reports differences against
the first (summary) or runs the five reference pair analyses (reference). The pair analyses
take two mono or two stereo files as they are and mono downmixes otherwise; the offset and
the null residual work on mono downmixes.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, audio_write, jobs, leadsheet, metering
from ..core.errors import ToolError
from ..core.response import ABSENT, Reported, diff, num, stated
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

COMPARE = "audio_compare"


MIN_COMPARE_FILES = 2
MAX_COMPARE_FILES = 8
# Shortest audio for which a tempo and key estimate is attempted.
MIN_MUSIC_SECONDS = 1.0


EQ_CURVE_POINTS = 48


# Anchors and best matches listed in a concise alignment or similarity answer.
CONCISE_ROWS = 24
SIMILARITY_FRAMES = 1500
SIMILARITY_HOP_FLOOR = 512
# Best-match affinity from which a frame counts as matched.
SIMILARITY_MATCH_FLOOR = 0.8


NAMING_ALLOW: dict[str, str] = {
    "confidence": "estimator score in [0, 1]",
    "tempo_confidence": "estimator score in [0, 1]",
    "key_confidence": "estimator score in [0, 1]",
    "stereo_correlation": "correlation coefficient in [-1, 1]",
}


CompareMode = Literal["summary", "reference", "align", "similarity"]


class CompareArgs(DetailArgs):
    paths: list[str] = Field(
        min_length=MIN_COMPARE_FILES,
        max_length=MAX_COMPARE_FILES,
        description=(
            f"{MIN_COMPARE_FILES} to {MAX_COMPARE_FILES} audio files. In every mode the first "
            "file is the reference the others are measured against."
        ),
    )
    mode: CompareMode = Field(
        default="summary",
        description=(
            "'summary': meters, band balance, tempo and key per file plus differences, "
            "time offset and null residual against the first file. 'reference': exactly two "
            "files; runs the five reference pair analyses (loudness match, tonal balance, "
            "log-band balance, match-EQ curve, delay) of the second file against the first. "
            "'align': exactly two files; anchors that place the second (a take) under "
            "the first one's timeline, from their chroma. 'similarity': exactly two files; how "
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
            "With write_ab: share of the reference (the first file) in the blend; 0 is the "
            "second file alone and 1 the reference alone."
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
        default=None,
        description=f"{audio_io.RANGE_HELP_CLIPPED} The same window is cut from every file.",
    )

    @field_validator("paths")
    @classmethod
    def _nonblank(cls, value: list[str]) -> list[str]:
        if any(not p.strip() for p in value):
            raise ValueError("paths must not contain empty entries")
        return value


def _meters(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    sr = buffer.sample_rate
    channels = [libsonare.Audio.from_buffer(audio_io.as_f32(c), sr) for c in buffer.channels]
    lufs = libsonare.lufs_interleaved(audio_io.interleave(buffer.channels), buffer.n_channels, sr)
    out: dict[str, Any] = {
        "integrated_lufs": num(lufs.integrated_lufs, 2),
        "loudness_range_lu": num(lufs.loudness_range_lu, 2),
        "true_peak_dbtp": num(max(a.true_peak_dbtp() for a in channels), 2),
        "sample_peak_db": num(max(a.peak_db() for a in channels), 2),
        "rms_db": num(metering.rms_db(buffer.channels, sr), 2),
        "crest_factor_db": num(metering.crest_db(buffer.channels, sr), 2),
        "clipped_samples": sum(int(a.detect_clipping().clipped_samples) for a in channels),
        "stereo_correlation": ABSENT,
    }
    if buffer.n_channels == 2:
        left, right = (audio_io.as_f32(c) for c in buffer.channels)
        out["stereo_correlation"] = num(libsonare.metering_stereo_correlation(left, right, sr))
    return out


def _music(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    """Tempo and key estimates; left out (key ``None``) when the audio is too short."""
    out: dict[str, Any] = {
        "tempo_bpm": ABSENT,
        "tempo_confidence": ABSENT,
        "key": None,
        "key_confidence": ABSENT,
    }
    if buffer.duration < MIN_MUSIC_SECONDS:
        return out
    mono, sr = buffer.mono(), buffer.sample_rate
    tempo = leadsheet.tempo_candidates(mono, sr)
    if tempo:
        out["tempo_bpm"] = num(tempo[0]["tempo_bpm"], 2)
        out["tempo_confidence"] = num(tempo[0]["confidence"], 2)
    keys = leadsheet.ranked_keys(mono, sr, leadsheet.full_analysis(mono, sr))
    out["key"] = f"{keys[0]['tonic']} {keys[0]['mode']}"
    out["key_confidence"] = num(keys[0]["confidence"], 2)
    return out


def _input_row(buffer: audio_io.AudioBuffer) -> dict[str, Any]:
    meters = audio_io.cached(buffer, "audio_compare.meters", {}, lambda: _meters(buffer))
    music = audio_io.cached(buffer, "audio_compare.music", {}, lambda: _music(buffer))
    balance = audio_io.cached(
        buffer,
        "audio_compare.bands",
        {},
        lambda: metering.band_balance(buffer.mono(), buffer.sample_rate),
    )
    return {
        "path": str(buffer.info.path),
        "duration_sec": num(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "n_channels": buffer.n_channels,
        **meters,
        **music,
        "band_balance": balance,
    }


_CONCISE_DROP = (
    "loudness_range_lu",
    "sample_peak_db",
    "crest_factor_db",
    "clipped_samples",
    "stereo_correlation",
)


def _delay_samples(
    source: np.ndarray, reference: np.ndarray, sr: int, ref_sr: int, max_offset_sec: float
) -> int:
    result = libsonare.mastering_analyze_pair(
        "match.estimateReferenceDelaySamples",
        audio_io.as_f32(source),
        audio_io.as_f32(reference),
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
        audio_io.as_f32(source), audio_io.as_f32(reference), sr, reference_sample_rate=ref_sr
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
    residual_db = metering.rms_db([diff], sr)
    ref_db = metering.rms_db([ref[:n]], sr)
    # Identical files leave a silent residual; a silent reference reads as silent too.
    ratio = residual_db - ref_db if math.isfinite(ref_db) else -math.inf
    return {
        "applied_gain_db": num(match.applied_gain_db, 2),
        "residual_rms_db": num(residual_db, 2),
        "residual_vs_reference_db": num(ratio, 2),
        "compared_sec": num(n / sr, 3),
    }


def _pair_row(
    base: audio_io.AudioBuffer,
    other: audio_io.AudioBuffer,
    base_row: dict[str, Any],
    row: dict[str, Any],
    max_offset_sec: float,
    delay: int | None = None,
) -> dict[str, Any]:
    """The differences of ``other`` against ``base``; ``delay`` skips the offset search."""
    sr, ref_sr = other.sample_rate, base.sample_rate
    source, reference = other.mono(), base.mono()
    if delay is None:
        delay = _delay_samples(source, reference, sr, ref_sr, max_offset_sec)
    return {
        "path": row["path"],
        "vs": base_row["path"],
        "loudness_diff_lu": diff(row["integrated_lufs"], base_row["integrated_lufs"]),
        "true_peak_diff_db": diff(row["true_peak_dbtp"], base_row["true_peak_dbtp"]),
        "band_diff_db": {
            f"{k}_db": diff(row["band_balance"][f"{k}_db"], base_row["band_balance"][f"{k}_db"])
            for k in ("low", "mid", "high", "tilt")
        },
        "tempo_diff_bpm": diff(row["tempo_bpm"], base_row["tempo_bpm"]),
        "key_match": (
            None if row["key"] is None or base_row["key"] is None else row["key"] == base_row["key"]
        ),
        # Positive: this file's content comes later than the same content in the baseline.
        "offset": {"delay_samples": -delay, "offset_sec": num(-delay / sr, 5)},
        "null": _null_residual(source, reference, sr, ref_sr, delay),
    }


def _eq_curve(result: Any) -> list[dict[str, Reported]]:
    """The match-EQ curve resampled to log-spaced points."""
    freqs = np.asarray(result.frequencies, dtype=float)
    gains = np.asarray(result.gain_db, dtype=float)
    if freqs.size == 0:
        return []
    grid = np.geomspace(freqs[0], freqs[-1], EQ_CURVE_POINTS)
    values = np.interp(grid, freqs, gains)
    return [
        {"frequency_hz": round(float(f), 1), "gain_db": num(g, 2)}
        for f, g in zip(grid, values, strict=True)
    ]


def _pair_inputs(base: audio_io.AudioBuffer, other: audio_io.AudioBuffer) -> tuple[Any, Any]:
    """Planar channels when both files are mono or both stereo; mono downmixes otherwise.

    The pair analyses take one or two channels and need the same count on both sides.
    """
    if base.n_channels == other.n_channels <= 2:
        return (
            [audio_io.as_f32(row) for row in base.channels],
            [audio_io.as_f32(row) for row in other.channels],
        )
    return audio_io.as_f32(base.mono()), audio_io.as_f32(other.mono())


def _pair_analyses(
    base: audio_io.AudioBuffer, other: audio_io.AudioBuffer, max_offset_sec: float
) -> dict[str, Any]:
    """All five reference pair analyses of ``base`` (source) against ``other`` (reference)."""
    sr, ref_sr = base.sample_rate, other.sample_rate
    source, reference = _pair_inputs(base, other)

    def run(name: Any, params: dict[str, Any] | None = None) -> Any:
        return libsonare.mastering_analyze_pair(
            name,
            source,
            reference,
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
                "low_hz": num(b.low_hz, 1),
                "high_hz": num(b.high_hz, 1),
                "source_db": num(b.source_db, 2),
                "reference_db": num(b.reference_db, 2),
                "deviation_db": num(b.deviation_db, 2),
            }
            for b in result.bands
        ]

    return {
        "reference_loudness": {
            "source_lufs": num(loudness.source_lufs, 2),
            "reference_lufs": num(loudness.reference_lufs, 2),
            "gain_to_match_db": num(loudness.gain_to_match_db, 2),
        },
        "tonal_balance": band_rows(balance),
        "tonal_balance_log_bands": band_rows(log_bands),
        "match_eq_curve": _eq_curve(eq),
        # Positive: the compared file's content comes later than the reference's.
        "delay": {
            "delay_samples": -int(delay.delay_samples),
            "delay_sec": num(-int(delay.delay_samples) / sr, 5),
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
        buffers.append(
            await jobs.run_blocking(
                audio_io.load_range, ctx.tool, path, args.range, warnings, ctx=ctx
            )
        )
        await ctx.progress(0.1 * (i + 1) / len(args.paths), "decode")
    if buffers[0].info.path is not None:
        ctx.stem = buffers[0].info.path.stem
    if args.mode in ("align", "similarity"):
        return await _compare_chroma(args, ctx, buffers, warnings)
    if any(b.n_channels > 1 for b in buffers):
        warnings.append(
            "Meters use every channel, and the pair analyses do when both files are stereo; "
            "band balance, tempo, key, offset, null residual and any other pair use mono "
            "downmixes."
        )
    if any(b.duration < MIN_MUSIC_SECONDS for b in buffers):
        warnings.append(
            f"Tempo and key are skipped for audio shorter than {MIN_MUSIC_SECONDS:g} s."
        )

    def work() -> dict[str, Any]:
        rows = [_input_row(b) for b in buffers]
        if args.mode == "reference":
            pair = _pair_analyses(buffers[1], buffers[0], args.max_offset_sec)
            row = _pair_row(
                buffers[0],
                buffers[1],
                rows[0],
                rows[1],
                args.max_offset_sec,
                # _pair_row takes the core's delay, the reported one negated.
                delay=-pair["delay"]["delay_samples"],
            )
            return {"rows": rows, "pair": pair, "differences": [row]}
        diffs = [
            _pair_row(buffers[0], b, rows[0], r, args.max_offset_sec)
            for b, r in zip(buffers[1:], rows[1:], strict=True)
        ]
        return {"rows": rows, "differences": diffs}

    out = await jobs.run_blocking(work, ctx=ctx)
    rows = out["rows"]
    if args.detail == "concise":
        rows = [{k: v for k, v in r.items() if k not in _CONCISE_DROP} for r in rows]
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
    window = audio_io.window_json(buffers[0])
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _stereo_pair(buffer: audio_io.AudioBuffer) -> tuple[Any, Any]:
    """Left and right planes; a mono file feeds both, further channels are left out."""
    left = audio_io.as_f32(buffer.channels[0])
    return left, audio_io.as_f32(buffer.channels[1 if buffer.n_channels > 1 else 0])


async def _write_ab(
    args: CompareArgs,
    ctx: ToolContext,
    buffers: list[audio_io.AudioBuffer],
    warnings: list[str],
) -> dict[str, Any]:
    """The second file, level-matched to the reference (the first), blended with it."""
    reference, first = buffers

    def work() -> tuple[np.ndarray, int]:
        sr, ref_sr = first.sample_rate, reference.sample_rate
        src_l, src_r = _stereo_pair(first)
        ref_l, ref_r = _stereo_pair(reference)
        matched = libsonare.mastering_ab_match_loudness_stereo(
            src_l, src_r, ref_l, ref_r, sr, reference_sample_rate=ref_sr
        )
        blend = libsonare.mastering_apply_pair_processor_stereo(
            "match.abCrossfade",
            audio_io.as_f32(matched.left),
            audio_io.as_f32(matched.right),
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
    return audio_write.write_audio_output(
        COMPARE,
        audio_write.AudioWriteArgs(),
        channels,
        sr,
        source=first.info,
        stem=audio_io.stem(first, "audio"),
        tag=audio_write.output_tag(COMPARE, "ab"),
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
        {"reference_sec": num(ref / sr, 3), "take_sec": num(src / sr, 3)}
        for ref, src in result.anchors
    ]
    offsets = [(src - ref) / sr for ref, src in result.anchors]
    fit = result.alignment
    return {
        "anchor_count": len(anchors),
        "median_offset_sec": num(float(np.median(offsets)), 3),
        "mean_residual_frames": num(fit.mean_residual_frames, 2),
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
            "time_sec": num(i * step_x, 3),
            "match_time_sec": num(int(where[i]) * step_y, 3),
            "similarity_ratio": num(best[i], 3),
        }
        for i in range(best.size)
    ]
    return {
        "similarity_ratio": num(best.mean(), 3),
        "matched_ratio": num((best >= SIMILARITY_MATCH_FLOOR).mean(), 3),
        "frame_hop_sec": num(step_x, 4),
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
                "duration_sec": num(b.duration, 3),
                "sample_rate": b.sample_rate,
                "n_channels": b.n_channels,
            }
            for b in buffers
        ],
        key: out,
    }
    window = audio_io.window_json(first)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _compare_summary(args: CompareArgs, out: dict[str, Any], rows: list[dict[str, Any]]) -> str:
    names = [r["path"].rsplit("/", 1)[-1] for r in rows]
    if args.mode == "reference":
        # The all-channel integrated loudness, as inputs reports it.
        pair = out["differences"][0]
        lu = pair["loudness_diff_lu"]
        level = (
            f"{names[1]} is {lu:+.1f} LU relative to the reference {names[0]} "
            f"({rows[1]['integrated_lufs']} vs {rows[0]['integrated_lufs']} LUFS)"
            if isinstance(lu, float)
            else f"{names[1]} against the reference {names[0]}: no loudness difference "
            f"({stated(rows[1]['integrated_lufs'], 'LUFS')} vs "
            f"{stated(rows[0]['integrated_lufs'], 'LUFS')})"
        )
        return f"{level}; its content is {pair['offset']['offset_sec']} s later than the reference."
    loud = [
        f"{n} {d['loudness_diff_lu']:+.1f} LU"
        for n, d in zip(names[1:], out["differences"], strict=True)
        if isinstance(d["loudness_diff_lu"], float)
    ]
    return (
        f"Compared {len(rows) - 1} file(s) against {names[0]}"
        + (f": loudness {', '.join(loud)}." if loud else ".")
        + " Offsets and null residuals are in differences."
    )


def _compare_probe(fx: Fixtures) -> dict[str, Any]:
    files = [fx.sine_440, fx.clicks_120, fx.damaged, fx.lowpassed]
    return {"paths": [str(p) for p in files + files], "mode": "summary", "detail": "full"}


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
                "the second against the first, as when checking a mix against a reference "
                "track or an original against a mastered copy, and can write a level-matched "
                "blend of the two (write_ab) for listening. Mode align gives the anchors that "
                "place a take under a reference, and mode similarity shows how well the second "
                "file matches each stretch of the first; both read chroma, so pitch content "
                "only. Do not use it for one file "
                "(audio_info, audio_loudness) or to change anything (audio_master matches a "
                "reference). Example: "
                '{"paths": ["reference.wav", "mix.wav"], "mode": "reference"}.'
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
    ]
