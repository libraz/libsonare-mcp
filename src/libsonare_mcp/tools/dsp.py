"""Signal processing tools: processor chains, mastering, repair and mixing (#16-#19).

audio_process runs catalog processors in order through ``mastering_process(_stereo)``;
audio_master runs a preset or the mastering assistant's suggested chain through
``master_audio(_stereo)``; audio_repair runs ``mastering_repair_apply`` on any channel
count; audio_mix overlays tracks with ``mix_stereo`` (or a mixing scene preset) or
sequences them with an equal-power crossfade in numpy.

Every tool reports integrated loudness, true peak, loudness range and the low / mid /
high band balance before and after, measured on the processed buffer at its own rate.
A mastering run whose limiter left the output short of the loudness target is re-run
once with the target raised by the shortfall: the library normalizes in one pass and
its true-peak limiter then removes loudness on peaky material.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from libsonare.mixing_assistant import MixTrackInput
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, catalog, jobs
from ..core.audio_io import AudioBuffer, AudioWriteArgs
from ..core.catalog import ChainEntry, ChainStep
from ..core.errors import ToolError, unknown_name_message
from ..core.schema import Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TIME_HELP, TimeRange, TimeValue, format_time

PROCESS = "audio_process"
MASTER = "audio_master"
REPAIR = "audio_repair"
MIX = "audio_mix"

LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
BAND_FRAME = 8192
# Base preset of the mastering assistant's suggestions (its own default).
ASSISTANT_BASE_PRESET = "streaming"
# Shortfall below the loudness target that triggers one re-targeted mastering pass.
RETARGET_MIN_LU = 0.1
MAX_CHAIN_STEPS = 64
MAX_TRACKS = 16

RepairStageName = Literal["declip", "declick", "decrackle", "dehum", "denoise", "dereverb"]
REPAIR_PROCESSORS: dict[str, str] = {
    "declip": "repair.declip",
    "declick": "repair.declick",
    "decrackle": "repair.decrackle",
    "dehum": "repair.dehum",
    "denoise": "repair.denoiseClassical",
    "dereverb": "repair.dereverbClassical",
}
RepairPreset = Literal["vinyl", "tapeHiss", "fieldRecording", "voiceMemo", "shellac78"]

RANGE_FIELD = Field(
    default=None,
    description=(
        "Only process this window {start, end}; the output contains just the window. "
        f"Times are {TIME_HELP}. Default: the whole file."
    ),
)


# --- shared helpers -------------------------------------------------------------------------


def _planes(data: np.ndarray) -> list[np.ndarray]:
    """Writable contiguous float32 rows (libsonare wraps buffers without copying)."""
    return [np.array(row, dtype=np.float32, copy=True) for row in np.atleast_2d(data)]


def _stack(rows: Sequence[Sequence[float] | np.ndarray]) -> np.ndarray:
    return np.stack([np.asarray(row, dtype=np.float32) for row in rows])


def _r(value: float | None, digits: int = 2) -> float | None:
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
        name: (_r(10 * np.log10(value / total)) if total > 0 and value > 0 else None)
        for name, value in bands.items()
    }


def _measure(data: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Integrated LUFS (BS.1770 channel sum), true peak, LRA and band balance."""
    data = np.atleast_2d(np.asarray(data, dtype=np.float32))
    interleaved = np.ascontiguousarray(data.T).reshape(-1)
    loud = libsonare.lufs_interleaved(interleaved, data.shape[0], sample_rate)
    peak = max(libsonare.metering_true_peak_db(row, sample_rate) for row in _planes(data))
    return {
        "integrated_lufs": _r(loud.integrated_lufs),
        "true_peak_dbtp": _r(peak),
        "loudness_range_lu": _r(loud.loudness_range),
        "band_balance_db": _band_balance(audio_io.mono(data), sample_rate),
    }


def _diff(after: Any, before: Any) -> Any:
    if isinstance(after, dict) and isinstance(before, dict):
        return {k: _diff(after[k], before.get(k)) for k in after}
    if isinstance(after, int | float) and isinstance(before, int | float):
        return round(after - before, 2)
    return None


def _report(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    return {"before": before, "after": after, "change": _diff(after, before)}


def _loudness_sentence(report: dict[str, Any]) -> str:
    b, a = report["before"], report["after"]
    return (
        f"Loudness {b['integrated_lufs']} -> {a['integrated_lufs']} LUFS, true peak "
        f"{b['true_peak_dbtp']} -> {a['true_peak_dbtp']} dBTP."
    )


def _load(tool: str, path: str, window: TimeRange | None, *, multichannel: bool = False):
    buffer = audio_io.load_range(tool, path, window)
    audio_io.require_channels(tool, buffer, allow_multichannel=multichannel)
    return buffer


def _stem(buffer: AudioBuffer, fallback: str) -> str:
    return buffer.info.path.stem if buffer.info.path is not None else Path(fallback).stem


def _window_json(buffer: AudioBuffer) -> dict[str, Any] | None:
    if buffer.window is None:
        return None
    start, end = buffer.window
    return {"start": format_time(start), "end": format_time(end)}


def _substitution_warning(count: int, warnings: list[str]) -> None:
    if count > 0:
        warnings.append(f"{count} non-finite samples were replaced with silence by the processor")


def _check_mono_chain(tool: str, entries: Sequence[ChainEntry], channels: int, where: str) -> None:
    if channels != 1:
        return
    for index, entry in enumerate(entries):
        if entry["stereo_only"]:
            raise ToolError(
                f"{tool}: {where}chain[{index}] '{entry['processor']}' needs stereo input and "
                'the audio is mono. Convert it first with audio_edit ops [{"op": "channels", '
                '"to": "stereo"}], or drop that processor.'
            )


def _apply_chain(
    entries: Sequence[ChainEntry],
    data: np.ndarray,
    sample_rate: int,
    ctx: ToolContext | None,
    warnings: list[str],
    report: Callable[[float, str | None], None] | None = None,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Run validated processors in order on mono or stereo ``(ch, n)`` audio."""
    planes = _planes(data)
    steps: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        if ctx is not None and ctx.cancelled():
            break
        if report is not None:
            report(index / len(entries), entry["processor"])
        name, params = cast(Any, entry["processor"]), dict(entry["params"])
        if len(planes) == 2:
            res = libsonare.mastering_process_stereo(
                name, planes[0], planes[1], sample_rate, params
            )
            planes = _planes(_stack([res.left, res.right]))
        else:
            res = libsonare.mastering_process(name, planes[0], sample_rate, params)
            planes = _planes(_stack([res.samples]))
        _substitution_warning(res.non_finite_substitution_count, warnings)
        steps.append(
            {"processor": name, "params": params, "applied_gain_db": _r(res.applied_gain_db)}
        )
    return _stack(planes), steps


def _write(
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


# --- audio_process --------------------------------------------------------------------------


class ProcessArgs(AudioWriteArgs):
    """Arguments of audio_process."""

    path: str = Field(description="Input audio file (wav, flac, mp3, ogg, aiff, ...).")
    chain: list[ChainStep] = Field(
        default_factory=list,
        max_length=MAX_CHAIN_STEPS,
        description=(
            "Processors applied in order, each {processor, params}. Ids and parameters come "
            "from music_catalog kind 'processors' / 'processor'. An empty chain copies the "
            "audio (useful with range to cut, or to re-encode)."
        ),
    )
    range: TimeRange | None = RANGE_FIELD


async def _process(args: ProcessArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(_load, PROCESS, args.path, args.range, ctx=ctx)
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    entries = catalog.validate_chain(PROCESS, args.chain, sample_rate=buffer.sample_rate)
    _check_mono_chain(PROCESS, entries, buffer.n_channels, "")
    tag = audio_io.output_tag(PROCESS, *[e["processor"].split(".")[-1] for e in entries[:3]])
    warnings: list[str] = []
    resolved = [{"processor": e["processor"], "params": e["params"]} for e in entries]
    if args.dry_run:
        plan = audio_io.write_audio_output(
            PROCESS,
            args,
            buffer.channels,
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            tag=tag,
            warnings=warnings,
        )
        return ToolResult(
            {
                "summary": f"Would apply {len(entries)} processor(s) and write {plan['path']}.",
                "chain": resolved,
                "window": _window_json(buffer),
                "output": plan,
                "warnings": warnings,
            }
        )

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 0.8)
        before = _measure(buffer.channels, buffer.sample_rate)
        data, steps = _apply_chain(
            entries, buffer.channels, buffer.sample_rate, ctx, warnings, progress
        )
        report = _report(before, _measure(data, buffer.sample_rate))
        progress(1.0, "encode")
        entry = _write(PROCESS, args, data, buffer.sample_rate, buffer, stem, tag, warnings)
        return {"steps": steps, "report": report, "file": entry}

    out = await jobs.run_blocking(work, ctx=ctx)
    names = ", ".join(s["processor"] for s in out["steps"]) or "no processors (copy)"
    return ToolResult(
        {
            "summary": f"Applied {names}. {_loudness_sentence(out['report'])}",
            "chain": out["steps"],
            "window": _window_json(buffer),
            **out["report"],
            "files": [out["file"]],
            "warnings": warnings,
        }
    )


def _process_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.progression_c),
        "chain": [
            {"processor": "eq.parametric", "params": {}},
            {"processor": "dynamics.compressor", "params": {"ratio": 3, "thresholdDb": -24}},
            {"processor": "effects.reverb.plate", "params": {}},
            {"processor": "maximizer.truePeakLimiter", "params": {"ceilingDb": -1}},
        ],
    }


# --- audio_master ---------------------------------------------------------------------------


@functools.cache
def _chain_stages() -> tuple[tuple[str, str], ...]:
    stages = libsonare.capability_catalog()["chain"]["stages"]
    return tuple((s["prefix"], s["enabledKey"]) for s in stages)


def _enabled_stages(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The chain config's enabled stages with their settings, in chain order."""
    out = []
    for prefix, enabled_key in _chain_stages():
        if not config.get(enabled_key):
            continue
        params = {
            key[len(prefix) + 1 :]: value
            for key, value in config.items()
            if key.startswith(prefix + ".") and key != enabled_key
        }
        out.append({"stage": prefix, "params": params})
    return out


def _check_name(kind: str, value: str | None, names: Sequence[str]) -> str | None:
    if value is not None and value not in names:
        raise ValueError(unknown_name_message(kind, value, names))
    return value


class MasterArgs(AudioWriteArgs):
    """Arguments of audio_master."""

    path: str = Field(description="Input audio file to master (mono or stereo).")
    preset: str | None = Field(
        default=None,
        description=(
            "Mastering preset (music_catalog kind 'mastering_presets'), e.g. 'pop', 'edm', "
            "'podcast', 'classical'; vinyl / tapeHiss / fieldRecording / voiceMemo / shellac78 "
            "are restoration presets. Default: the chain the mastering assistant suggests "
            "for this audio."
        ),
    )
    target_lufs: float | None = Field(
        default=None,
        ge=-60.0,
        le=0.0,
        description=(
            "Integrated loudness target in LUFS, e.g. -14 for streaming. Default: the "
            "reference's loudness, else the platform's, else the preset's."
        ),
    )
    ceiling_db: float | None = Field(
        default=None,
        ge=-20.0,
        le=0.0,
        description="True-peak ceiling in dBTP, e.g. -1. Default: the platform's or preset's.",
    )
    platform: str | None = Field(
        default=None,
        description=(
            "Delivery target whose loudness and ceiling to use (music_catalog kind "
            "'mastering_platforms'): streaming, youtube, broadcast, podcast, audiobook, "
            "cinema, club, cd. Explicit target_lufs / ceiling_db win."
        ),
    )
    reference: str | None = Field(
        default=None,
        description=(
            "A reference track to match: its tonal balance is matched with an EQ curve "
            "before mastering and its integrated loudness becomes the target (unless "
            "target_lufs is given)."
        ),
    )
    range: TimeRange | None = RANGE_FIELD

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str | None) -> str | None:
        return _check_name("mastering preset", value, catalog.mastering_preset_names())

    @field_validator("platform")
    @classmethod
    def _known_platform(cls, value: str | None) -> str | None:
        return _check_name("platform", value, catalog.mastering_platform_names())


def _integrated(data: np.ndarray, sample_rate: int) -> float:
    data = np.atleast_2d(data)
    interleaved = np.ascontiguousarray(np.asarray(data, np.float32).T).reshape(-1)
    return float(
        libsonare.lufs_interleaved(interleaved, data.shape[0], sample_rate).integrated_lufs
    )


def _curve_points(curve: Mapping[str, Any]) -> list[dict[str, float]]:
    """The match EQ curve sampled at octave centres 31.5 Hz..16 kHz."""
    freqs = np.asarray(curve.get("frequencies") or [], dtype=np.float64)
    gains = np.asarray(curve.get("gainDb") or [], dtype=np.float64)
    if freqs.size == 0:
        return []
    centres = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    return [
        {"hz": hz, "gain_db": round(float(np.interp(hz, freqs, gains)), 2)}
        for hz in centres
        if freqs[0] <= hz <= freqs[-1]
    ]


def _master_call(
    planes: list[np.ndarray],
    sample_rate: int,
    preset: str,
    overrides: dict[str, Any],
    ctx: ToolContext,
    progress: Callable[[float, str | None], None],
) -> Any:
    def on_progress(fraction: float, stage: str) -> None:
        progress(fraction, stage)

    name: Any = preset
    if len(planes) == 2:
        return libsonare.master_audio_stereo(
            planes[0], planes[1], sample_rate, name, overrides, on_progress, cancel=ctx.cancelled
        )
    return libsonare.master_audio(
        planes[0], sample_rate, name, overrides, on_progress, cancel=ctx.cancelled
    )


def _result_audio(result: Any) -> np.ndarray:
    if hasattr(result, "left"):
        return _stack([result.left, result.right])
    return _stack([result.samples])


def _assistant_chain(planes: list[np.ndarray], sr: int, params: dict[str, Any]) -> dict[str, Any]:
    if len(planes) == 2:
        return dict(
            libsonare.mastering_assistant_suggest_chain_stereo(planes[0], planes[1], sr, params)
        )
    return dict(libsonare.mastering_assistant_suggest_chain(planes[0], sr, params))


def _assistant_doc(planes: list[np.ndarray], sr: int, params: dict[str, Any]) -> dict[str, Any]:
    if len(planes) == 2:
        text = libsonare.mastering_assistant_suggest_stereo(planes[0], planes[1], sr, params)
    else:
        text = libsonare.mastering_assistant_suggest(planes[0], sr, params)
    return json.loads(text) if text else {}


def _preview(planes: list[np.ndarray], sr: int) -> list[dict[str, Any]]:
    if len(planes) == 2:
        text = libsonare.mastering_streaming_preview_stereo(planes[0], planes[1], sr)
    else:
        text = libsonare.mastering_streaming_preview(planes[0], sr)
    doc = json.loads(text) if text else {}
    return [
        {
            "platform": p.get("name"),
            "integrated_lufs": _r(p.get("integratedLufs")),
            "normalization_gain_db": _r(p.get("normalizationGainDb")),
            "true_peak_dbtp": _r(p.get("truePeakDb")),
            "ceiling_risk": p.get("ceilingRisk"),
        }
        for p in doc.get("platforms", [])
    ]


def _resolve_master(
    args: MasterArgs, planes: list[np.ndarray], sr: int, warnings: list[str]
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Base preset, overrides and the effective chain config of one mastering run."""
    target, ceiling = args.target_lufs, args.ceiling_db
    if args.preset is None:
        params: dict[str, Any] = {}
        if args.platform is not None:
            params["targetPlatform"] = args.platform
        if target is not None:
            params["targetLufs"] = target
        if ceiling is not None:
            params["ceilingDb"] = ceiling
        overrides = _assistant_chain(planes, sr, params)
        base = ASSISTANT_BASE_PRESET
        effective = dict(overrides)
    else:
        base = args.preset
        overrides = {}
        effective = dict(libsonare.mastering_preset_params(base))
        if args.platform is not None and (target is None or ceiling is None):
            suggested = _assistant_chain(planes, sr, {"targetPlatform": args.platform})
            target = suggested.get("loudness.targetLufs") if target is None else target
            ceiling = suggested.get("loudness.ceilingDb") if ceiling is None else ceiling
    if target is not None:
        overrides["loudness.targetLufs"] = float(target)
        if not effective.get("loudness.enabled", False):
            overrides["loudness.enabled"] = True
            warnings.append(f"preset '{base}' has no loudness stage; the target enabled one")
    if ceiling is not None:
        overrides["loudness.ceilingDb"] = float(ceiling)
        overrides["maximizer.truePeakLimiter.ceilingDb"] = float(ceiling)
    effective.update(overrides)
    return base, overrides, effective


async def _master(args: MasterArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(_load, MASTER, args.path, args.range, ctx=ctx)
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    ref = None
    if args.reference is not None:
        ref = await jobs.run_blocking(_load, MASTER, args.reference, None, ctx=ctx)
    sr = buffer.sample_rate
    tag = audio_io.output_tag(MASTER)
    warnings: list[str] = []

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 1.0)
        planes = _planes(buffer.channels)
        out: dict[str, Any] = {}
        args_target = args.target_lufs
        if ref is not None:
            progress(0.02, "reference")
            src_mono = _planes(buffer.mono())[0]
            ref_mono = _planes(ref.mono())[0]
            loud = json.loads(
                libsonare.mastering_pair_analyze(
                    "match.referenceLoudness",
                    src_mono,
                    ref_mono,
                    sr,
                    reference_sample_rate=ref.sample_rate,
                )
            )
            curve = json.loads(
                libsonare.mastering_pair_analyze(
                    "match.matchEqCurve",
                    src_mono,
                    ref_mono,
                    sr,
                    reference_sample_rate=ref.sample_rate,
                )
            )
            ref_lufs = _integrated(ref.channels, ref.sample_rate)
            out["reference"] = {
                "path": str(ref.info.path),
                "integrated_lufs": _r(ref_lufs),
                "mono_gain_to_match_db": _r(loud.get("gainToMatchDb")),
                "match_eq_curve": _curve_points(curve),
            }
            if args_target is None and np.isfinite(ref_lufs):
                args_target = ref_lufs
            if not args.dry_run:
                planes = [
                    _planes(
                        _stack(
                            [
                                libsonare.mastering_pair_process(
                                    "match.applyMatchEq",
                                    p,
                                    ref_mono,
                                    sr,
                                    reference_sample_rate=ref.sample_rate,
                                ).samples
                            ]
                        )
                    )[0]
                    for p in planes
                ]
        resolved = args.model_copy(update={"target_lufs": args_target})
        progress(0.05, "suggest")
        base, overrides, effective = _resolve_master(resolved, planes, sr, warnings)
        out["base_preset"] = base
        out["chain"] = _enabled_stages(effective)
        target = effective.get("loudness.targetLufs") if effective.get("loudness.enabled") else None
        out["target_lufs"] = _r(target)
        out["ceiling_db"] = _r(effective.get("loudness.ceilingDb"))
        if args.dry_run:
            if args.preset is None:
                params = {"targetPlatform": args.platform} if args.platform else {}
                doc = _assistant_doc(planes, sr, params)
                out["reasons"] = list(doc.get("explanation", []))
                out["profile"] = doc.get("profile", {})
            out["streaming_preview"] = _preview(planes, sr)
            out["output"] = audio_io.write_audio_output(
                MASTER,
                args,
                buffer.channels,
                sr,
                source=buffer.info,
                stem=stem,
                tag=tag,
                warnings=warnings,
            )
            return out
        before = _measure(buffer.channels, sr)
        result = _master_call(planes, sr, base, overrides, ctx, jobs.thread_progress(ctx, 0.1, 0.5))
        out["loudness_passes"] = [_r(result.output_lufs)]
        if (
            target is not None
            and result.loudness_target_limited
            and result.output_lufs < target - RETARGET_MIN_LU
        ):
            retry = dict(overrides, **{"loudness.targetLufs": 2 * target - result.output_lufs})
            second = _master_call(planes, sr, base, retry, ctx, jobs.thread_progress(ctx, 0.5, 0.9))
            out["loudness_passes"].append(_r(second.output_lufs))
            if abs(second.output_lufs - target) < abs(result.output_lufs - target):
                result = second
        if target is not None and result.output_lufs < target - 0.5:
            warnings.append(
                f"the output reached {result.output_lufs:.2f} LUFS, short of the {target:g} "
                "LUFS target: the true-peak ceiling limits it. Raise ceiling_db or lower "
                "target_lufs"
            )
        _substitution_warning(result.non_finite_substitution_count, warnings)
        data = _result_audio(result)
        out["stages_run"] = list(result.stages)
        out["applied_gain_db"] = _r(result.applied_gain_db)
        out["loudness_target_limited"] = bool(result.loudness_target_limited)
        progress(0.92, "measure")
        out["report"] = _report(before, _measure(data, sr))
        out["file"] = _write(MASTER, args, data, sr, buffer, stem, tag, warnings)
        return out

    out = await jobs.run_blocking(work, ctx=ctx)
    how = f"preset '{args.preset}'" if args.preset else "the assistant's suggested chain"
    common = {
        "base_preset": out["base_preset"],
        "target_lufs": out["target_lufs"],
        "ceiling_db": out["ceiling_db"],
        "window": _window_json(buffer),
        **({"reference": out["reference"]} if "reference" in out else {}),
    }
    if args.dry_run:
        return ToolResult(
            {
                "summary": (
                    f"Would master with {how} (target {out['target_lufs']} LUFS, ceiling "
                    f"{out['ceiling_db']} dBTP) and write {out['output']['path']}."
                ),
                **common,
                "chain": out["chain"],
                **({"reasons": out["reasons"]} if "reasons" in out else {}),
                **({"profile": out["profile"]} if "profile" in out else {}),
                "streaming_preview": out["streaming_preview"],
                "output": out["output"],
                "warnings": warnings,
            }
        )
    return ToolResult(
        {
            "summary": f"Mastered with {how}. {_loudness_sentence(out['report'])}",
            **common,
            "stages_run": out["stages_run"],
            "chain": out["chain"],
            "applied_gain_db": out["applied_gain_db"],
            "loudness_target_limited": out["loudness_target_limited"],
            "loudness_passes": out["loudness_passes"],
            **out["report"],
            "files": [out["file"]],
            "warnings": warnings,
        }
    )


def _master_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.progression_c),
        "platform": "streaming",
        "reference": str(fx.clicks_120),
        "dry_run": True,
    }


# --- audio_repair ---------------------------------------------------------------------------


class RepairStage(StrictModel):
    """One repair stage."""

    stage: RepairStageName = Field(
        description=(
            "declip, declick, decrackle, dehum, denoise or dereverb. Stages always run in "
            "this order whatever order they are listed in; each at most once."
        )
    )
    params: dict[str, catalog.ParamValue] = Field(
        default_factory=dict,
        description=(
            "Stage settings by name; they are the parameters of processor repair.<stage> "
            "(repair.denoiseClassical, repair.dereverbClassical for denoise / dereverb) in "
            "music_catalog. Omitted ones keep their defaults."
        ),
    )


class RepairArgs(AudioWriteArgs):
    """Arguments of audio_repair."""

    path: str = Field(description="Input audio file; any channel count.")
    stages: list[RepairStage] | None = Field(
        default=None,
        min_length=1,
        description=(
            "Explicit repair stages, e.g. [{stage: 'denoise', params: {reductionDb: 12}}]. "
            "audio_diagnose's suggested_stages can be passed unchanged."
        ),
    )
    preset: RepairPreset | None = Field(
        default=None,
        description=(
            "Restoration preset: vinyl, tapeHiss, fieldRecording, voiceMemo or shellac78 "
            "(a full restoration master; mono or stereo only)."
        ),
    )
    auto: bool = Field(
        default=False,
        description="Measure the defects and apply the stages the analysis recommends.",
    )
    range: TimeRange | None = RANGE_FIELD

    @field_validator("stages")
    @classmethod
    def _unique_stages(cls, value: list[RepairStage] | None) -> list[RepairStage] | None:
        if value is not None:
            names = [s.stage for s in value]
            dupes = sorted({n for n in names if names.count(n) > 1})
            if dupes:
                raise ValueError(f"each stage may appear once; repeated: {', '.join(dupes)}")
        return value

    @model_validator(mode="after")
    def _exactly_one(self) -> RepairArgs:
        chosen = [n for n, v in (("stages", self.stages), ("preset", self.preset)) if v]
        if self.auto:
            chosen.append("auto")
        if len(chosen) != 1:
            got = ", ".join(chosen) or "none"
            raise ValueError(f"pass exactly one of stages, preset or auto: true (received {got})")
        return self


def _validate_stages(stages: Sequence[RepairStage], sample_rate: int) -> list[dict[str, Any]]:
    out = []
    for index, stage in enumerate(stages):
        step = ChainStep(processor=REPAIR_PROCESSORS[stage.stage], params=stage.params)
        try:
            entry = catalog.validate_chain(REPAIR, [step], sample_rate=sample_rate)[0]
        except ToolError as exc:
            raise ToolError(str(exc).replace("chain[0]", f"stages[{index}]", 1)) from exc
        out.append({"stage": stage.stage, **entry["params"]})
    return out


def _scalar_fields(obj: Any) -> dict[str, Any]:
    raw = dataclasses.asdict(cast(Any, obj)) if dataclasses.is_dataclass(obj) else dict(obj)
    flat: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict):
            flat.update({f"{key}.{k}": v for k, v in value.items() if not isinstance(v, list)})
        elif not isinstance(value, list):
            flat[key] = value
    return flat


async def _repair(args: RepairArgs, ctx: ToolContext) -> ToolResult:
    multichannel = args.preset is None
    buffer = await jobs.run_blocking(
        _load, REPAIR, args.path, args.range, multichannel=multichannel, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    sr = buffer.sample_rate
    explicit = _validate_stages(args.stages, sr) if args.stages else None
    tag = audio_io.output_tag(REPAIR)
    warnings: list[str] = []

    def work() -> dict[str, Any]:
        out: dict[str, Any] = {}
        stages = explicit
        if args.auto:
            analysis = libsonare.mastering_repair_analyze(_planes(buffer.channels), sr)
            stages = [dict(s) for s in analysis.get("recommended", [])]
            out["analysis"] = {
                "reasons": list(analysis.get("explanation", [])),
                "integrated_lufs": _r(analysis.get("integratedLufs")),
            }
        if stages is not None:
            out["stages"] = stages
        if args.dry_run:
            out["output"] = audio_io.write_audio_output(
                REPAIR,
                args,
                buffer.channels,
                sr,
                source=buffer.info,
                stem=stem,
                tag=tag,
                warnings=warnings,
            )
            return out
        before = _measure(buffer.channels, sr)
        progress = jobs.thread_progress(ctx, 0.1, 0.85)
        if args.preset is not None:
            result = _master_call(_planes(buffer.channels), sr, args.preset, {}, ctx, progress)
            data = _result_audio(result)
            out["stages_run"] = list(result.stages)
            _substitution_warning(result.non_finite_substitution_count, warnings)
        elif stages:
            applied = libsonare.mastering_repair_apply(
                _planes(buffer.channels),
                sr,
                stages=stages,
                on_progress=lambda f, s: progress(f, s),
                cancel=ctx.cancelled,
            )
            data = _stack(applied.channels)
            out["stage_reports"] = [
                {
                    "stage": r.stage,
                    "scope": r.scope,
                    "reports": [_scalar_fields(rep) for rep in r.reports],
                }
                for r in applied.reports
            ]
        else:
            data = np.asarray(buffer.channels, dtype=np.float32)
            warnings.append("the analysis recommended no repair; the output equals the input")
        out["report"] = _report(before, _measure(data, sr))
        out["file"] = _write(REPAIR, args, data, sr, buffer, stem, tag, warnings)
        return out

    out = await jobs.run_blocking(work, ctx=ctx)
    if args.preset is not None:
        how = f"restoration preset '{args.preset}'"
    else:
        names = [s["stage"] for s in out.get("stages", [])]
        how = "stages " + ", ".join(names) if names else "no stages"
    extra = {k: out[k] for k in ("analysis", "stages", "stages_run", "stage_reports") if k in out}
    if args.dry_run:
        return ToolResult(
            {
                "summary": f"Would repair with {how} and write {out['output']['path']}.",
                "window": _window_json(buffer),
                **extra,
                "output": out["output"],
                "warnings": warnings,
            }
        )
    return ToolResult(
        {
            "summary": f"Repaired with {how}. {_loudness_sentence(out['report'])}",
            "window": _window_json(buffer),
            **extra,
            **out["report"],
            "files": [out["file"]],
            "warnings": warnings,
        }
    )


def _repair_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.damaged), "auto": True}


# --- audio_mix ------------------------------------------------------------------------------


class MixTrack(StrictModel):
    """One track of a mix."""

    path: str = Field(description="Track audio file (mono or stereo).")
    gain_db: float = Field(default=0.0, ge=-96.0, le=24.0, description="Fader gain in dB, -96..24.")
    pan: float = Field(
        default=0.0, ge=-1.0, le=1.0, description="Pan position, -1 (left) .. 0 .. 1 (right)."
    )
    width: float = Field(
        default=1.0, ge=0.0, le=2.0, description="Stereo width, 0 (mono) .. 1 (as is) .. 2."
    )
    offset: TimeValue = Field(
        default=0.0,
        description=f"Silence inserted before the track, {TIME_HELP}; delays its entry.",
    )
    mute: bool = Field(default=False, description="Leave the track out of the mix.")
    chain: list[ChainStep] = Field(
        default_factory=list,
        max_length=MAX_CHAIN_STEPS,
        description="Processors applied to this track before mixing, as in audio_process.",
    )


class MixArgs(AudioWriteArgs):
    """Arguments of audio_mix."""

    tracks: list[MixTrack] = Field(
        min_length=2,
        max_length=MAX_TRACKS,
        description=(
            "2..16 tracks. Tracks at another sample rate are resampled to the first track's "
            "rate; the output is stereo."
        ),
    )
    layout: Literal["overlay", "sequence"] = Field(
        default="overlay",
        description=(
            "'overlay' plays the tracks together (mix, layer); 'sequence' plays them one "
            "after another (concatenate, join, append)."
        ),
    )
    crossfade: float = Field(
        default=0.0,
        ge=0.0,
        le=60.0,
        description=(
            "Equal-power crossfade between consecutive tracks in seconds (sequence only); "
            "it must be shorter than both tracks it joins."
        ),
    )
    scene_preset: str | None = Field(
        default=None,
        description=(
            "Mixing scene preset (music_catalog kind 'mixing_scenes'): vocalReverbSend, "
            "drumBusSubgroup or commentaryDucking. Tracks fill the scene's input strips in "
            "order (e.g. vocal; kick, snare, overheads; host, guest, music-bed) and extra "
            "tracks go straight to the master. Overlay only."
        ),
    )

    @field_validator("scene_preset")
    @classmethod
    def _known_scene(cls, value: str | None) -> str | None:
        return _check_name("mixing scene", value, catalog.mixing_scene_names())

    @model_validator(mode="after")
    def _layout_options(self) -> MixArgs:
        if self.layout == "overlay" and self.crossfade > 0:
            raise ValueError("crossfade applies to layout 'sequence' only; drop it or switch")
        if self.layout == "sequence" and self.scene_preset is not None:
            raise ValueError("scene_preset applies to layout 'overlay' only")
        if all(t.mute for t in self.tracks):
            raise ValueError("every track is muted; unmute at least one")
        return self


def _to_stereo(data: np.ndarray) -> np.ndarray:
    data = np.atleast_2d(np.asarray(data, dtype=np.float32))
    return np.vstack([data, data]) if data.shape[0] == 1 else data


def _pad(data: np.ndarray, before: int, total: int) -> np.ndarray:
    out = np.zeros((data.shape[0], total), dtype=np.float32)
    out[:, before : before + data.shape[1]] = data
    return out


def _scene_inputs(scene: Mapping[str, Any]) -> tuple[list[str], list[str]]:
    """(input strip ids in order, all strip ids in order) of a scene; returns are fed by buses."""
    buses = {b["id"] for b in scene.get("buses", [])}
    returns = {c["destination"] for c in scene.get("connections", []) if c["source"] in buses}
    ids = [s["id"] for s in scene.get("strips", [])]
    return [i for i in ids if i not in returns], ids


def _mix_scene(
    name: str, tracks: Sequence[MixTrack], audio: Sequence[np.ndarray], sr: int, warnings: list[str]
) -> np.ndarray:
    scene = json.loads(libsonare.mixing_scene_preset_json(name))
    inputs, _ = _scene_inputs(scene)
    master = next(b["id"] for b in scene["buses"] if b.get("role") == "master")
    strips = {s["id"]: s for s in scene["strips"]}
    assigned: dict[str, int] = {}
    for index, track in enumerate(tracks):
        if index < len(inputs):
            sid = inputs[index]
            strip = strips[sid]
            strip["faderDb"] = float(strip.get("faderDb", 0.0)) + track.gain_db
        else:
            sid = f"track{index + 1}"
            strip = {"id": sid, "faderDb": track.gain_db}
            scene["strips"].append(strip)
            scene["connections"].append({"source": sid, "destination": master})
        if "pan" in track.model_fields_set or index >= len(inputs):
            strip["pan"] = track.pan
        if "width" in track.model_fields_set or index >= len(inputs):
            strip["width"] = track.width
        strip["muted"] = track.mute
        assigned[sid] = index
    if len(tracks) < len(inputs):
        idle = ", ".join(inputs[len(tracks) :])
        warnings.append(f"scene strips without a track stay silent: {idle}")
    order = [s["id"] for s in scene["strips"]]
    frames = audio[0].shape[1]
    silence = np.zeros(frames, dtype=np.float32)
    block = 65536
    mixer = libsonare.Mixer.from_scene_json(json.dumps(scene), sr, block)
    try:
        warnings.extend(mixer.scene_warnings())
        left: list[np.ndarray] = []
        right: list[np.ndarray] = []
        for start in range(0, frames, block):
            end = min(frames, start + block)
            ls_, rs_ = [], []
            for sid in order:
                idx = assigned.get(sid)
                src = audio[idx] if idx is not None else None
                ls_.append(src[0, start:end] if src is not None else silence[start:end])
                rs_.append(src[1, start:end] if src is not None else silence[start:end])
            res = mixer.process_stereo(
                cast(Any, _planes(np.stack(ls_))), cast(Any, _planes(np.stack(rs_)))
            )
            left.append(np.asarray(res.left, np.float32))
            right.append(np.asarray(res.right, np.float32))
        tail = mixer.tail_samples()
        while tail > 0:
            count = min(tail, block)
            res = mixer.drain_tail_stereo(count)
            left.append(np.asarray(res.left, np.float32))
            right.append(np.asarray(res.right, np.float32))
            tail -= count
        latency = mixer.latency_samples()
    finally:
        mixer.close()
    data = np.stack([np.concatenate(left), np.concatenate(right)])
    return data[:, latency:] if latency > 0 else data


def _sequence(parts: Sequence[np.ndarray], fade: int) -> np.ndarray:
    """Concatenate ``(2, n)`` parts, overlapping neighbours by ``fade`` frames (equal power)."""
    if fade <= 0:
        return np.concatenate(list(parts), axis=1)
    t = np.linspace(0.0, 1.0, fade, dtype=np.float64)
    fade_out = np.cos(t * np.pi / 2).astype(np.float32)
    fade_in = np.sin(t * np.pi / 2).astype(np.float32)
    out = parts[0]
    for part in parts[1:]:
        joint = out[:, -fade:] * fade_out + part[:, :fade] * fade_in
        out = np.concatenate([out[:, :-fade], joint, part[:, fade:]], axis=1)
    return out


def _suggestion_json(doc: Mapping[str, Any]) -> dict[str, Any]:
    """The mixing assistant's explanation, per-strip settings and track analysis."""
    strips = [
        {
            "id": s.get("id"),
            "input_trim_db": _r(s.get("inputTrimDb")),
            "fader_db": _r(s.get("faderDb")),
            "pan": _r(s.get("pan")),
            "width": _r(s.get("width")),
            "sends": [
                {"bus": x.get("destinationBusId"), "send_db": _r(x.get("sendDb"))}
                for x in s.get("sends", [])
            ],
            "inserts": [x.get("processor") for x in s.get("inserts", [])],
        }
        for s in doc.get("scene", {}).get("strips", [])
    ]
    analysed = [
        {
            "id": t.get("stripId"),
            "name": t.get("name"),
            "source_class": t.get("source"),
            "class_confidence": _r(t.get("sourceConfidence")),
            "integrated_lufs": _r(t.get("integratedLufs")),
            "true_peak_dbtp": _r(t.get("truePeakDb")),
            "usable": t.get("usable"),
            "exclusion_reason": t.get("exclusionReason") or None,
        }
        for t in doc.get("tracks", [])
    ]
    return {
        "suggestion": list(doc.get("explanation", [])),
        "suggested_strips": strips,
        "analysed_tracks": analysed,
    }


async def _mix(args: MixArgs, ctx: ToolContext) -> ToolResult:
    def load_all() -> list[AudioBuffer]:
        return [_load(MIX, t.path, None) for t in args.tracks]

    buffers = await jobs.run_blocking(load_all, ctx=ctx)
    first = buffers[0]
    sr = first.sample_rate
    stem = _stem(first, args.tracks[0].path)
    ctx.stem = stem
    chains = []
    for index, track in enumerate(args.tracks):
        entries = catalog.validate_chain(f"{MIX}: tracks[{index}]", track.chain, sample_rate=sr)
        chains.append(entries)
    tag = audio_io.output_tag(MIX)
    warnings: list[str] = []
    resampled = [i for i, b in enumerate(buffers) if b.sample_rate != sr]
    if resampled:
        listed = ", ".join(f"tracks[{i}] ({buffers[i].sample_rate} Hz)" for i in resampled)
        warnings.append(f"resampled to the first track's {sr} Hz: {listed}")
    fade = round(args.crossfade * sr)
    offsets = [round(t.offset * sr) for t in args.tracks]

    def lengths() -> list[int]:
        return [offsets[i] + round(b.frames * sr / b.sample_rate) for i, b in enumerate(buffers)]

    if args.layout == "sequence" and fade > 0:
        played = [n for i, n in enumerate(lengths()) if not args.tracks[i].mute]
        if any(n <= fade for n in played):
            shortest = min(played) / sr
            raise ToolError(
                f"{MIX}: crossfade {args.crossfade:g} s is not shorter than every track "
                f"(shortest {shortest:.3f} s including its offset). Pass a shorter crossfade."
            )

    def track_audio(index: int) -> np.ndarray:
        buf = buffers[index]
        data = audio_io.resample_channels(buf.channels, buf.sample_rate, sr)
        data = _to_stereo(data)
        if chains[index]:
            data, _ = _apply_chain(chains[index], data, sr, ctx, warnings)
        return data

    if args.dry_run:

        def suggest() -> dict[str, Any]:
            inputs = [
                MixTrackInput(
                    f"track{i + 1}",
                    _planes(b.channels)[0],
                    _planes(b.channels)[1] if b.n_channels == 2 else None,
                    name=_stem(b, args.tracks[i].path),
                    sample_rate=b.sample_rate,
                )
                for i, b in enumerate(buffers)
            ]
            return libsonare.suggest_mix_scene(inputs, sample_rate=sr)

        doc = await jobs.run_blocking(suggest, ctx=ctx)
        total = (
            max(lengths())
            if args.layout == "overlay"
            else sum(n for i, n in enumerate(lengths()) if not args.tracks[i].mute)
            - fade * max(0, sum(not t.mute for t in args.tracks) - 1)
        )
        plan = audio_io.plan_audio_output(
            MIX,
            args,
            sample_rate=sr,
            channels=2,
            frames=max(total, 1),
            source=first.info,
            stem=stem,
            tag=tag,
        )
        warnings.extend(plan.pop("warnings"))
        return ToolResult(
            {
                "summary": (
                    f"Would {args.layout} {len(args.tracks)} tracks into {plan['path']}. "
                    "The mixing assistant's suggested scene is attached; apply its gains "
                    "and pans through the track fields."
                ),
                "layout": args.layout,
                **_suggestion_json(doc),
                "output": plan,
                "warnings": warnings,
            }
        )

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 1.0)
        audio = []
        for i in range(len(buffers)):
            progress(0.6 * i / len(buffers), f"track {i + 1}")
            audio.append(track_audio(i))
        if args.layout == "overlay":
            total = max(offsets[i] + a.shape[1] for i, a in enumerate(audio))
            padded = [_pad(a, offsets[i], total) for i, a in enumerate(audio)]
            progress(0.7, "mix")
            if args.scene_preset is not None:
                data = _mix_scene(args.scene_preset, args.tracks, padded, sr, warnings)
            else:
                res = libsonare.mix_stereo(
                    [(p[0], p[1]) for p in (_planes(x) for x in padded)],
                    sr,
                    fader_db=[t.gain_db for t in args.tracks],
                    pan=[t.pan for t in args.tracks],
                    width=[t.width for t in args.tracks],
                    muted=[t.mute for t in args.tracks],
                )
                data = _stack([res.left, res.right])
        else:
            parts = []
            for i, a in enumerate(audio):
                if args.tracks[i].mute:
                    continue
                t = args.tracks[i]
                planes = _planes(_pad(a, offsets[i], offsets[i] + a.shape[1]))
                res = libsonare.mix_stereo(
                    [(planes[0], planes[1])],
                    sr,
                    fader_db=[t.gain_db],
                    pan=[t.pan],
                    width=[t.width],
                )
                parts.append(_stack([res.left, res.right]))
            progress(0.7, "sequence")
            data = _sequence(parts, fade)
        progress(0.85, "measure")
        measured = _measure(data, sr)
        entry = _write(MIX, args, data, sr, first, stem, tag, warnings)
        return {"measure": measured, "file": entry, "frames": data.shape[1]}

    out = await jobs.run_blocking(work, ctx=ctx)
    m = out["measure"]
    used = [
        {
            "path": str(b.info.path),
            "gain_db": t.gain_db,
            "pan": t.pan,
            "width": t.width,
            "offset": t.offset,
            "mute": t.mute,
            "duration": round(b.duration, 3),
            "chain": [e["processor"] for e in chains[i]],
        }
        for i, (t, b) in enumerate(zip(args.tracks, buffers, strict=True))
    ]
    verb = "Mixed" if args.layout == "overlay" else "Joined"
    return ToolResult(
        {
            "summary": (
                f"{verb} {sum(not t.mute for t in args.tracks)} tracks into "
                f"{out['frames'] / sr:.2f} s of stereo audio: {m['integrated_lufs']} LUFS, "
                f"true peak {m['true_peak_dbtp']} dBTP."
            ),
            "layout": args.layout,
            **({"scene_preset": args.scene_preset} if args.scene_preset else {}),
            "tracks": used,
            "after": m,
            "files": [out["file"]],
            "warnings": warnings,
        }
    )


def _mix_probe(fx: Fixtures) -> dict[str, Any]:
    pool = [fx.sine_440, fx.clicks_120, fx.damaged, fx.lowpassed, fx.progression_c]
    return {
        "tracks": [{"path": str(pool[i % len(pool)])} for i in range(MAX_TRACKS)],
        "dry_run": True,
    }


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=PROCESS,
            title="Apply audio effects (processor chain)",
            description=(
                "Applies a chain of audio processors in order: EQ, compressor, limiter, "
                "gate, de-esser, reverb, delay, chorus, flanger, saturation, stereo width, "
                "room morph and the rest of the 95 catalog processors, and reports loudness "
                "(LUFS), true peak and low/mid/high band balance before and after. Use it for "
                "a specific effect or a hand-built chain; look up processor ids and "
                "parameters with music_catalog first. Do not use it to master to a loudness "
                "target (use audio_master), to remove noise, clicks or hum (use audio_repair), "
                "to match a reference track (audio_master with reference), or for gain, fades, "
                'trim and format conversion (use audio_edit). Example: {"path": '
                '"vocal.wav", "chain": [{"processor": "eq.parametric", "params": '
                '{}}, {"processor": "effects.reverb.plate", "params": {}}]}.'
            ),
            input_model=ProcessArgs,
            handler=_process,
            read_only=False,
            truncatable=("chain",),
            budget_probe=_process_probe,
        ),
        ToolDef(
            name=MASTER,
            title="Master audio to a loudness target",
            description=(
                "Masters a track: EQ, compression, saturation, stereo imaging, true-peak "
                "limiting and loudness normalization to a LUFS target and dBTP ceiling, with "
                "a preset (pop, edm, podcast, classical, ...), a delivery platform "
                "(streaming, youtube, broadcast, club, cd), a reference track to match, or "
                "the chain the mastering assistant suggests for the audio. Use it for 'make "
                "it -14 LUFS', 'master this for Spotify' or 'make it sound like this "
                "reference'; dry_run: true returns the suggested chain, the reasons and a "
                "streaming-platform normalization preview without writing. Do not use it to "
                "only measure loudness (use audio_loudness), for single effects (use "
                "audio_process) or for noise and click removal (use audio_repair). Example: "
                '{"path": "song.wav", "target_lufs": -14, "ceiling_db": -1}.'
            ),
            input_model=MasterArgs,
            handler=_master,
            read_only=False,
            truncatable=("reasons", "chain", "stages_run"),
            budget_probe=_master_probe,
        ),
        ToolDef(
            name=REPAIR,
            title="Repair audio (denoise, declick, dehum)",
            description=(
                "Repairs recordings: declip, declick, decrackle, dehum (50/60 Hz mains hum), "
                "denoise (hiss, background noise) and dereverb, as explicit stages, as a "
                "restoration preset (vinyl, tapeHiss, fieldRecording, voiceMemo, shellac78), "
                "or automatically from a defect analysis (auto: true). Use it after "
                "audio_diagnose, whose suggested_stages it takes unchanged; it is the one "
                "tool that accepts any channel count. Do not use it for creative effects "
                "(use audio_process), loudness mastering (use audio_master) or to only detect "
                'problems (use audio_diagnose). Example: {"path": "interview.wav", '
                '"stages": [{"stage": "denoise", "params": {"reductionDb": 12}}, '
                '{"stage": "dehum"}]}.'
            ),
            input_model=RepairArgs,
            handler=_repair,
            read_only=False,
            truncatable=("stage_reports", "stages"),
            budget_probe=_repair_probe,
        ),
        ToolDef(
            name=MIX,
            title="Mix or concatenate audio tracks",
            description=(
                "Mixes 2 to 16 audio files: overlay (mix, layer, combine stems) with "
                "per-track gain, pan, stereo width, offset, mute and an effect chain, "
                "optionally through a mixing scene preset with buses and sends; or sequence "
                "(concatenate, join, append) with an equal-power crossfade. Tracks at other "
                "sample rates are resampled to the first track's rate and the output is "
                "stereo; dry_run: true returns the mixing assistant's suggested gains, pans "
                "and sends with its reasoning. Do not use it to process one file (use "
                "audio_process or audio_edit) or to compare files (use audio_compare). "
                'Example: {"tracks": [{"path": "intro.wav"}, {"path": "song.wav"}], '
                '"layout": "sequence", "crossfade": 2}.'
            ),
            input_model=MixArgs,
            handler=_mix,
            read_only=False,
            truncatable=("suggestion", "suggested_strips", "analysed_tracks", "tracks"),
            budget_probe=_mix_probe,
        ),
    ]
