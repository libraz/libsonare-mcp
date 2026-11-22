"""File facts and loudness of one or more audio files: audio_info and audio_loudness.

Both tools are read-only. Measurements use every channel (BS.1770 channel summing for
loudness, per-channel peaks).
"""

from __future__ import annotations

import glob
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast, get_args

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, jobs, metering, paths
from ..core.errors import ToolError
from ..core.response import (
    RESOLUTION_HELP,
    Resolution,
    num,
    series_points,
    summary_first,
)
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange, format_time

MAX_PATHS = 50


NAMING_ALLOW: dict[str, str] = {
    "stereo_correlation": "correlation coefficient in [-1, 1]",
    "stereo_width": "side-to-mid amplitude ratio",
    "bit_depth": "bits per sample, a count of bits",
    "size_bytes": "file size; the unit list has no byte unit",
}


def _mean_power_db(levels_db: Sequence[float]) -> float:
    """Combine per-channel dB levels into one level by averaging power."""
    return 10.0 * math.log10(sum(10 ** (v / 10.0) for v in levels_db) / len(levels_db))


def _channel_audio(buffer: audio_io.AudioBuffer) -> list[libsonare.Audio]:
    return [
        libsonare.Audio.from_buffer(cast(Any, np.ascontiguousarray(ch)), buffer.sample_rate)
        for ch in buffer.channels
    ]


def _planes(buffer: audio_io.AudioBuffer) -> tuple[Any, Any]:
    """The left and right planes of a stereo buffer, each contiguous."""
    left, right = (cast(Any, np.ascontiguousarray(c)) for c in buffer.channels)
    return left, right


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
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP)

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
        "peak_db": num(max(libsonare.metering_peak_db(p, sr) for p in planes), 2),
        "rms_db": num(_mean_power_db([libsonare.metering_rms_db(p, sr) for p in planes]), 2),
        "true_peak_dbtp": num(max(a.true_peak_dbtp() for a in auds), 2),
        "dc_offset_ratio": num(max(abs(a.dc_offset()) for a in auds), 6),
        "clipped_samples": clip_total,
        "clipped_region_count": clip_regions,
        "silence_ratio": num(audio_io.to_sonare(buffer).silence_ratio(), 4),
        "stereo_correlation": None,
    }
    if buffer.duration >= metering.MOMENTARY_WINDOW_SEC:
        lufs = libsonare.lufs_interleaved(
            audio_io.interleave(buffer.channels), buffer.n_channels, sr
        )
        out["integrated_lufs"] = num(lufs.integrated_lufs, 2)
    else:
        out["integrated_lufs"] = None
    if buffer.n_channels == 2:
        left, right = _planes(buffer)
        out["stereo_correlation"] = num(libsonare.metering_stereo_correlation(left, right, sr), 3)
    return out


def _file_report(
    tool: str, path: str, window: TimeRange | None, full: bool, notes: list[str]
) -> dict[str, Any]:
    buffer = audio_io.load_range(tool, path, window, notes)
    levels = audio_io.cached(buffer, "audio_info.levels", {}, lambda: _measure_levels(buffer))
    info = buffer.info
    size = info.path.stat().st_size if info.path else None
    entry: dict[str, Any] = {
        "path": str(info.path),
        "container": info.format,
        "codec": info.subtype or info.format,
        "bit_depth": info.bit_depth,
        "duration_sec": num(buffer.duration, 3),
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
    if buffer.duration < metering.MOMENTARY_WINDOW_SEC:
        notes.append(
            f"shorter than {metering.MOMENTARY_WINDOW_SEC:g} s: "
            "integrated loudness is not measurable"
        )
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
assert set(get_args(Platform)) == set(PLATFORM_TARGETS)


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
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP)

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
        "low": freqs < metering.LOW_BAND_HZ,
        "mid": (freqs >= metering.LOW_BAND_HZ) & (freqs <= metering.HIGH_BAND_HZ),
        "high": freqs > metering.HIGH_BAND_HZ,
    }
    frames = np.lib.stride_tricks.sliding_window_view(x, n_fft)[:: n_fft // 2]
    power = {k: 0.0 for k in masks}
    for i in range(0, frames.shape[0], 256):
        spec = np.abs(np.fft.rfft(frames[i : i + 256] * window, axis=1)) ** 2
        for name, mask in masks.items():
            power[name] += float(spec[:, mask].sum(dtype=np.float64))
    total = sum(power.values())
    out: dict[str, Any] = {
        "low_band_max_hz": metering.LOW_BAND_HZ,
        "high_band_min_hz": metering.HIGH_BAND_HZ,
    }
    for name, value in power.items():
        out[f"{name}_db"] = (
            num(10 * math.log10(value / total), 2) if total > 0 and value > 0 else None
        )
    if out["low_db"] is not None and out["high_db"] is not None:
        out["tilt_db"] = num(out["high_db"] - out["low_db"], 2)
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
        left, right = _planes(buffer)
        preview = libsonare.mastering_streaming_preview_stereo(left, right, sr, table)
    return [
        {
            "platform": item.name,
            "target_lufs": PLATFORM_TARGETS[item.name][0],
            "ceiling_dbtp": PLATFORM_TARGETS[item.name][1],
            "normalization_gain_db": num(item.normalization_gain_db, 2),
            "true_peak_after_gain_dbtp": num(item.true_peak_dbtp + item.normalization_gain_db, 2),
            "ceiling_risk": bool(item.ceiling_risk),
        }
        for item in preview.platforms
    ]


def _program_lufs(buffer: audio_io.AudioBuffer) -> float:
    """Integrated loudness as the playback renderer's meter reads it, fed one second at a time."""
    meter = libsonare.PlaybackLoudnessMeter(
        num_channels=buffer.n_channels, sample_rate=buffer.sample_rate
    )
    try:
        inter = audio_io.interleave(buffer.channels)
        step = buffer.sample_rate * buffer.n_channels
        for start in range(0, inter.size, step):
            meter.push_interleaved(inter[start : start + step])
        return float(meter.integrated_lufs)
    finally:
        meter.close()


def _measure_loudness(buffer: audio_io.AudioBuffer, names: list[str]) -> dict[str, Any]:
    sr = buffer.sample_rate
    n = buffer.n_channels
    inter = audio_io.interleave(buffer.channels)
    lufs = libsonare.lufs_interleaved(inter, n, sr)
    series = libsonare.lufs_series_interleaved(inter, n, sr)
    auds = _channel_audio(buffer)
    mono_audio = audio_io.to_sonare(buffer)
    true_peak = max(a.true_peak_dbtp() for a in auds)
    mono = buffer.mono()
    levels: dict[str, Any] = {
        "integrated_lufs": num(lufs.integrated_lufs, 2),
        "max_momentary_lufs": num(lufs.max_momentary_lufs, 2),
        "max_short_term_lufs": num(lufs.max_short_term_lufs, 2),
        "loudness_range_lu": num(lufs.loudness_range_lu, 2),
        "true_peak_dbtp": num(true_peak, 2),
        "sample_peak_db": num(max(a.peak_db() for a in auds), 2),
        "plr_db": num(true_peak - lufs.integrated_lufs, 2),
        "crest_factor_db": num(mono_audio.crest_factor_db(), 2),
        "dynamic_range_db": num(
            libsonare.metering_dynamic_range(audio_io.as_f32(mono), sr).dynamic_range_db, 2
        ),
        "playback_program_lufs": num(_program_lufs(buffer), 2),
        "clipped_samples": sum(int(a.detect_clipping().clipped_samples) for a in auds),
        "stereo_correlation": None,
        "stereo_width": None,
    }
    if n == 2:
        left, right = _planes(buffer)
        levels["stereo_correlation"] = num(libsonare.metering_stereo_correlation(left, right, sr))
        levels["stereo_width"] = num(libsonare.metering_stereo_width(left, right, sr))
    return {
        "levels": levels,
        "band_balance": band_balance(mono, sr),
        "platforms": _preview(buffer, names),
        "momentary": list(series.momentary_lufs),
        "short_term": list(series.short_term_lufs),
    }


def _loudness_blocking(
    buffer: audio_io.AudioBuffer, args: LoudnessArgs, names: list[str]
) -> dict[str, Any]:
    if buffer.duration < metering.MOMENTARY_WINDOW_SEC:
        raise ToolError(
            f"audio_loudness: the audio is {buffer.duration:.2f} s; loudness needs at least "
            f"{metering.MOMENTARY_WINDOW_SEC} s. Pass a longer file or range."
        )
    measured = audio_io.cached(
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
    offset = audio_io.window_offset(buffer)
    if args.resolution != "none":
        for key, series, window in (
            ("momentary_series", measured["momentary"], metering.MOMENTARY_WINDOW_SEC),
            ("short_term_series", measured["short_term"], metering.SHORT_TERM_WINDOW_SEC),
        ):
            # Series index i covers [0.1 i, 0.1 i + window]; the time is the window centre.
            times = np.arange(len(series)) * metering.METER_HOP_SEC + window / 2
            data[key] = series_points(
                times, np.array(series), args.resolution, offset, "loudness_lufs", 2
            )
    warnings = []
    if lv["clipped_samples"]:
        warnings.append(f"{lv['clipped_samples']} clipped samples")
    if buffer.duration < metering.SHORT_TERM_WINDOW_SEC:
        warnings.append(
            f"shorter than {metering.SHORT_TERM_WINDOW_SEC:g} s: the short-term series is empty"
        )
    data["warnings"] = warnings
    return data


async def _loudness_handler(args: LoudnessArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = audio_io.accept_loaded(
        ctx,
        await jobs.run_blocking(
            audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
        ),
    )
    names = list(args.platforms) if args.platforms else list(PLATFORM_TARGETS)
    await ctx.progress(0.2, "measuring")
    data = await jobs.run_blocking(_loudness_blocking, buffer, args, names, ctx=ctx)
    return ToolResult(summary_first(data, warnings))


def _loudness_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.song_3min), "resolution": "fine", "detail": "full"}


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
    ]
