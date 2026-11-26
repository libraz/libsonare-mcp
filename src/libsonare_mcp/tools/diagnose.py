"""Defect diagnosis: audio_diagnose.

The tool is read-only. It runs libsonare's repair detectors per channel and reports the worst
channel per issue; its suggested_stages are the library's own recommendation reshaped for
audio_repair. The bandwidth limit is measured on the file's own sample-rate STFT: the highest
frequency whose smoothed average spectrum is within 60 dB of that spectrum's peak.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, jobs, metering
from ..core.response import ABSENT, num
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
    no_repeats,
)
from ..core.timefmt import TimeRange

DIAGNOSE = "audio_diagnose"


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


NOISE_FFT = 1024


REPAIR_STAGES = ("declip", "declick", "decrackle", "dehum", "denoise", "dereverb")


NAMING_ALLOW: dict[str, str] = {
    "tempo_confidence": "estimator score in [0, 1]",
    "stereo_correlation": "correlation coefficient in [-1, 1]",
}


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
        return num(value, digits)
    return value


def bandwidth_limit(mono: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """The highest frequency within 60 dB of the average spectrum's (smoothed) peak."""
    freqs, power = metering.average_spectrum(mono, sample_rate, BANDWIDTH_FFT)
    nyquist = sample_rate / 2.0
    out: dict[str, Any] = {"nyquist_hz": nyquist, "drop_db": BANDWIDTH_DROP_DB}
    # An odd-window median commutes with the dB scale, so the power is smoothed directly.
    pad = BANDWIDTH_SMOOTH_BINS // 2
    smooth = np.median(
        np.lib.stride_tricks.sliding_window_view(
            np.pad(power, pad, mode="edge"), BANDWIDTH_SMOOTH_BINS
        ),
        axis=1,
    )
    usable = freqs >= BANDWIDTH_MIN_HZ
    peak_power = float(smooth[usable].max())
    peak = audio_io.power_db(peak_power)
    if not math.isfinite(peak):
        return {**out, "limit_hz": ABSENT, "limited": False, "peak_db": None}
    floor = peak_power * libsonare.db_to_power([-BANDWIDTH_DROP_DB])[0]
    above = np.nonzero(usable & (smooth >= floor))[0]
    limit = float(freqs[above[-1]])
    return {
        **out,
        "limit_hz": num(limit, 1),
        "limited": limit < BANDWIDTH_LIMITED_SHARE * nyquist,
        "peak_db": num(peak, 1),
    }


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
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP_CLIPPED)

    _unique = field_validator("checks")(no_repeats)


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
    planes = [audio_io.as_f32(c) for c in buffer.channels]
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


def _or_lowest(value: float | None) -> float:
    return value if value is not None and math.isfinite(value) else -math.inf


def _clip_metrics(clip: Any, n: int, regions: Any) -> dict[str, Any]:
    return {
        "clipped_samples": clip.clipped_samples,
        "clipped_run_count": clip.run_count,
        "clipped_region_count": len(regions.regions),
        "clipped_ratio": num(regions.clipping_ratio, 6),
        "flat_top_run_count": clip.flat_run_count,
        "longest_flat_run_samples": clip.longest_flat_run_samples,
        "flat_top_ratio": num(clip.flat_sample_count / n, 6),
        "flat_level_ratio": num(clip.flat_level, 4),
    }


def _click_metrics(click: Any) -> dict[str, Any]:
    return {
        "click_count": click.count,
        "clicks_per_sec": num(click.per_second, 2),
        "longest_run_samples": click.longest_run_samples,
    }


def _crackle_metrics(crackle: Any) -> dict[str, Any]:
    return {
        "crackle_samples": crackle.sample_count,
        "crackles_per_sec": num(crackle.per_second, 2),
    }


def _noise_metrics(noise: Any) -> dict[str, Any]:
    return {"floor_dbfs": num(noise.floor_dbfs, 1)}


def _hum_metrics(hum: Any) -> dict[str, Any]:
    return {
        "fundamental_hz": num(hum.fundamental_hz, 1),
        "prominence_ratio": num(hum.fundamental_prominence, 2),
    }


def _reverb_metrics(reverb: Any) -> dict[str, Any]:
    return {"late_decay_ratio_db": num(reverb.late_decay_ratio_db, 2)}


def _silence_metrics(head: int, tail: int, sr: int) -> dict[str, Any]:
    return {"head_sec": num(head / sr, 3), "tail_sec": num(tail / sr, 3)}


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
    left, right = (audio_io.as_f32(c) for c in buffer.channels)
    corr = libsonare.metering_stereo_correlation(left, right, sr)
    width = libsonare.metering_stereo_width(left, right, sr)
    wide_left = left.astype(np.float64)
    p_left = float(np.mean(wide_left**2))
    p_right = float(np.mean(right.astype(np.float64) ** 2))
    p_mid = float(np.mean(((wide_left + right) / 2.0) ** 2))
    mean_power = (p_left + p_right) / 2.0
    # A silent pair reads as silent; a cancelling fold and pure side are infinite.
    fold = audio_io.power_db(p_mid / mean_power) if mean_power > 0 else -math.inf
    ms = ABSENT if width is None else audio_io.amplitude_db(width)
    return {
        "applicable": True,
        "stereo_correlation": num(corr),
        "side_to_mid_db": num(ms, 2),
        "mono_fold_loss_db": num(fold, 2),
        "flagged": bool(
            (corr is not None and corr < 0) or (mean_power > 0 and fold < MONO_FOLD_LOSS_FLAG_DB)
        ),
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


def _noise_bands(noise: libsonare.NoiseDetection, sr: int) -> list[dict[str, Any]]:
    """The noise floor per band on the detector's grid; bands narrower than a bin are left out."""
    bins = libsonare.mastering_repair_noise_band_bins(sr, NOISE_FFT)
    return [
        {
            "low_hz": num(bins[k] * sr / NOISE_FFT, 1),
            "high_hz": num(min(bins[k + 1] * sr / NOISE_FFT, sr / 2), 1),
            "floor_dbfs": num(level, 1),
        }
        for k, level in zip(noise.band_floor_band, noise.band_floor_dbfs, strict=True)
    ]


def _mono_compat(buffer: audio_io.AudioBuffer, warnings: list[str]) -> dict[str, Any]:
    """The library's mono-fold check, overall and per log-spaced band."""
    if buffer.n_channels != 2:
        warnings.append("monoCompat needs a stereo file and was skipped.")
        return {"applicable": False}
    sr = buffer.sample_rate
    left, right = (audio_io.as_f32(c) for c in buffer.channels)
    whole = libsonare.mastering_analyze_stereo("stereo.monoCompatCheck", left, right, sr)
    bands = libsonare.mastering_analyze_stereo("stereo.monoCompatCheckLogBands", left, right, sr)
    return {
        "applicable": True,
        "likely_mono_compatible": bool(cast(Any, whole).likely_mono_compatible),
        "stereo_correlation": num(cast(Any, whole).correlation),
        "side_to_mid_ratio": num(cast(Any, whole).width),
        "mono_peak_db": num(audio_io.amplitude_db(cast(Any, whole).mono_peak), 2),
        "side_rms_db": num(audio_io.amplitude_db(cast(Any, whole).side_rms), 2),
        "bands": [
            {
                "low_hz": num(b.low_hz, 1),
                "high_hz": num(b.high_hz, 1),
                "stereo_correlation": num(b.correlation),
                "side_rms_db": num(audio_io.amplitude_db(b.side_rms), 2),
            }
            for b in cast(Any, bands).bands
        ],
    }


def _mastering_profile(buffer: audio_io.AudioBuffer, warnings: list[str]) -> dict[str, Any]:
    """The mastering assistant's reading of loudness, spectral balance and dynamics."""
    sr = buffer.sample_rate
    if buffer.n_channels == 2:
        left, right = (audio_io.as_f32(c) for c in buffer.channels)
        profile = libsonare.mastering_audio_profile_stereo(left, right, sr)
    else:
        if buffer.n_channels > 2:
            warnings.append("masteringProfile read the mono downmix of the channels.")
        profile = libsonare.mastering_audio_profile(cast(Any, buffer.mono()), sr)
    loud, spec, dyn = profile.loudness, profile.spectral, profile.dynamics
    return {
        "tempo_bpm": num(profile.bpm, 2),
        "tempo_confidence": num(profile.bpm_confidence, 2),
        "integrated_lufs": num(loud.integrated_lufs, 2),
        "loudness_range_lu": num(loud.loudness_range_lu, 2),
        "true_peak_dbtp": num(loud.true_peak_dbtp, 2),
        "crest_factor_db": num(loud.crest_factor_db, 2),
        "band_rms_db": {
            "sub": num(spec.sub_rms_db, 1),
            "low": num(spec.low_rms_db, 1),
            "low_mid": num(spec.low_mid_rms_db, 1),
            "mid": num(spec.mid_rms_db, 1),
            "high_mid": num(spec.high_mid_rms_db, 1),
            "high": num(spec.high_rms_db, 1),
            "air": num(spec.air_rms_db, 1),
        },
        "centroid_hz": num(spec.centroid_hz, 1),
        "rolloff_hz": num(spec.rolloff_hz, 1),
        "flatness_ratio": num(spec.flatness, 6),
        "short_term_loudness_spread_lu": num(dyn.short_term_lufs_std, 2),
        "attacks_per_sec": num(dyn.attack_per_second, 2),
        "sustain_ratio": num(dyn.sustain_ratio, 3),
    }


_CHECKS: dict[str, Callable[[audio_io.AudioBuffer, list[str]], dict[str, Any]]] = {
    "monoCompat": _mono_compat,
    "masteringProfile": _mastering_profile,
}


def _issue_row(
    issue: str,
    flagged: bool,
    channel: int | None,
    metrics: dict[str, Any],
    fix: str | None,
    note: str | None,
) -> dict[str, Any]:
    return {
        "issue": issue,
        "flagged": flagged,
        "channel": channel,
        "metrics": metrics,
        "fix": fix,
        "note": note,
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
    crest_db: float | None,
) -> list[dict[str, Any]]:
    sr = buffer.sample_rate
    suggested = {s["stage"] for s in stages}
    n = buffer.frames
    rows: list[dict[str, Any]] = []

    def fix_for(stage: str) -> str | None:
        return f"audio_repair stage '{stage}'" if stage in suggested else None

    def stage_issue(
        issue: str,
        stage: str,
        key: str,
        severity: Callable[[Any], float],
        metrics: Callable[[Any], dict[str, Any]],
    ) -> None:
        ch, found = _worst(per_channel, lambda d: severity(d[key]))
        rows.append(
            _issue_row(
                issue,
                stage in suggested,
                ch,
                metrics(found[key]),
                fix_for(stage),
                _reason(analysis, stage) if stage not in suggested else None,
            )
        )

    ch, found = _worst(
        per_channel, lambda d: d["clipping"].clipped_samples + d["clipping"].flat_sample_count
    )
    clip = found["clipping"]
    clip_metrics = {
        **_clip_metrics(clip, n, found["clip_regions"]),
        "crest_factor_db": num(crest_db, 2),
    }
    clipped = clip.clipped_samples > 0 or clip.flat_run_count >= FLAT_RUNS_FLAG
    rows.append(
        _issue_row(
            "clipping",
            clipped,
            ch,
            clip_metrics,
            fix_for("declip"),
            None if "declip" in suggested or not clipped else _reason(analysis, "declip"),
        )
    )
    stage_issue("clicks", "declick", "clicks", lambda c: c.count, _click_metrics)
    stage_issue("crackle", "decrackle", "crackle", lambda c: c.per_second, _crackle_metrics)
    stage_issue("noise", "denoise", "noise", lambda c: c.floor_dbfs, _noise_metrics)
    stage_issue("hum", "dehum", "hum", lambda c: c.fundamental_prominence, _hum_metrics)
    worst_dc = max(range(len(dc)), key=lambda i: abs(dc[i]))
    rows.append(
        _issue_row(
            "dc_offset",
            abs(dc[worst_dc]) > DC_OFFSET_FLAG,
            worst_dc,
            {"dc_offset_ratio": num(dc[worst_dc], 6)},
            "audio_edit op 'dc_remove'" if abs(dc[worst_dc]) > DC_OFFSET_FLAG else None,
            None,
        )
    )
    rows.append(
        _issue_row(
            "phase",
            bool(phase.get("flagged")),
            None,
            {k: v for k, v in phase.items() if k != "flagged"},
            None,
            "Negative correlation or a large mono-fold loss means cancellation in mono."
            if phase.get("flagged")
            else None,
        )
    )
    rows.append(
        _issue_row(
            "bandwidth",
            bool(bandwidth["limited"]),
            None,
            bandwidth,
            None,
            "Content above the limit is missing (low-pass or lossy source)."
            if bandwidth["limited"]
            else None,
        )
    )
    # Unmeasured decay ranks below every finite channel and does not select a channel alone.
    if any(
        d["reverb"].late_decay_ratio_db is not None
        and math.isfinite(d["reverb"].late_decay_ratio_db)
        for d in per_channel
    ):
        ch, found = _worst(per_channel, lambda d: _or_lowest(d["reverb"].late_decay_ratio_db))
    else:
        ch, found = None, per_channel[0]
    rows.append(
        _issue_row(
            "reverb",
            "dereverb" in suggested,
            ch,
            _reverb_metrics(found["reverb"]),
            fix_for("dereverb"),
            "Measurement only: a higher (less negative) ratio means more sustain; "
            "dereverb is never recommended automatically.",
        )
    )
    head, tail = _head_tail(per_channel, n, joint_trim)
    long_silence = max(head, tail) / sr > SILENCE_FLAG_SECONDS
    rows.append(
        _issue_row(
            "silence",
            long_silence,
            None,
            {**_silence_metrics(head, tail, sr), "silent_frame_ratio": num(silent_ratio, 4)},
            "audio_edit op 'trim_silence'" if long_silence else None,
            None,
        )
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
    buffer = await jobs.run_blocking(
        audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
    )
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem

    def work() -> dict[str, Any]:
        per_channel, analysis = audio_io.cached(
            buffer, "audio_diagnose.detect", {}, lambda: _run_detectors(buffer, ctx)
        )
        sr = buffer.sample_rate
        dc = [float(libsonare.metering_dc_offset(audio_io.as_f32(c), sr)) for c in buffer.channels]
        stages = _suggested_stages(analysis, warnings)
        bandwidth = audio_io.cached(
            buffer, "audio_diagnose.bandwidth", {}, lambda: bandwidth_limit(buffer.mono(), sr)
        )
        phase = _phase(buffer)
        joint = None
        if buffer.n_channels == 2:
            left, right = (audio_io.as_f32(c) for c in buffer.channels)
            joint = libsonare.mastering_repair_detect_trim_range_stereo(left, right, sr)
        silent_ratio = libsonare.metering_silence_ratio(cast(Any, buffer.mono()), sr)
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
            metering.crest_db(buffer.channels, sr),
        )
        _, found = _worst(per_channel, lambda d: d["noise"].floor_dbfs)
        out = {
            "rows": rows,
            "stages": stages,
            "bandwidth": bandwidth,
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
        "bandwidth": out["bandwidth"],
        "n_channels": buffer.n_channels,
        "sample_rate": buffer.sample_rate,
    }
    if args.detail == "full":
        data["detectors"] = [
            {"channel": i, **_channel_detectors(found, buffer.frames, buffer.sample_rate)}
            for i, found in enumerate(out["per_channel"])
        ]
        data["integrated_lufs"] = num(out["lufs"], 2)
        data["noise_floor_bands"] = out["noise_bands"]
    for check, key in (("monoCompat", "mono_compat"), ("masteringProfile", "mastering_profile")):
        if check in out:
            data[key] = out[check]
    window = audio_io.window_json(buffer)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _diagnose_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.damaged), "detail": "full"}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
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
    ]
