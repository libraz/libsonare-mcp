"""Mastering tool: audio_master.

audio_master runs a preset or the mastering assistant's suggested chain through
``master_audio(_stereo)`` and reports integrated loudness, true peak, loudness range and band
balance before and after.

A mastering run whose limiter left the output short of the loudness target is re-run
once with the target raised by the shortfall: the library normalizes in one pass and
its true-peak limiter then removes loudness on peaky material.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Iterator, Mapping, Sequence
from copy import deepcopy
from typing import Any

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, audio_write, catalog, jobs, metering, processing
from ..core.audio_write import AudioWriteArgs
from ..core.errors import ToolError, unknown_name_message
from ..core.response import num
from ..core.schema import DetailArgs, Fixtures, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange

MASTER = "audio_master"

# Base preset of the mastering assistant's suggestions (its own default).
ASSISTANT_BASE_PRESET = "streaming"
# Shortfall below the loudness target that triggers one re-targeted mastering pass.
RETARGET_MIN_LU = 0.1
# Shortfall below the loudness target that earns a warning on the result.
TARGET_SHORTFALL_WARN_LU = 0.5

# Octave centre frequencies the match EQ curve is reported at.
OCTAVE_CENTRES_HZ = (31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000)

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "value": "a processor parameter's value, in the unit its catalog entry names",
}

# --- audio_master ---------------------------------------------------------------------------


@functools.cache
def _chain_stages() -> tuple[tuple[str, str], ...]:
    stages = libsonare.capability_catalog().chain.stages
    return tuple((stage.prefix, stage.enabled_key) for stage in stages)


def _flat_settings(name: str, value: Any) -> Iterator[tuple[str, Any]]:
    if isinstance(value, Mapping):
        for child, setting in value.items():
            yield from _flat_settings(f"{name}.{child}", setting)
    elif isinstance(value, list):
        for index, setting in enumerate(value):
            yield from _flat_settings(f"{name}.{index}", setting)
    else:
        yield name, value


def _enabled_stages(config: Mapping[str, Any]) -> list[dict[str, Any]]:
    """The chain config's enabled stages with their settings, in chain order."""
    out = []
    for prefix, enabled_key in _chain_stages():
        stage = config.get(prefix)
        if isinstance(stage, Mapping):
            if stage.get("enabled"):
                out.append(
                    {
                        "stage": prefix,
                        "params": {
                            name: setting
                            for key, value in stage.items()
                            if key != "enabled"
                            for name, setting in _flat_settings(key, value)
                        },
                    }
                )
            continue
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


class MasterArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_master."""

    path: str = Field(description="Input audio file to master (mono or stereo).")
    preset: str | None = Field(
        default=None,
        description=(
            "Mastering preset (music_catalog kind 'masteringPresets', kind 'mastering'), e.g. "
            "'pop', 'edm', 'podcast', 'classical'. Restoration presets (vinyl, tapeHiss, ...) "
            "run in audio_repair. Default: the chain the mastering assistant suggests for "
            "this audio."
        ),
    )
    target_lufs: float | None = Field(
        default=None,
        ge=-70.0,
        le=0.0,
        description=(
            "Integrated loudness target in LUFS, e.g. -14 for streaming. Default: the "
            "reference's loudness, else the platform's, else the preset's."
        ),
    )
    ceiling_dbtp: float | None = Field(
        default=None,
        ge=-20.0,
        le=0.0,
        description="True-peak ceiling in dBTP, e.g. -1. Default: the platform's or preset's.",
    )
    platform: str | None = Field(
        default=None,
        description=(
            "Delivery target whose loudness and ceiling to use (music_catalog kind "
            "'masteringPlatforms'): streaming, youtube, broadcast, podcast, audiobook, "
            "cinema, club, cd. Explicit target_lufs / ceiling_dbtp win. These are delivery "
            "classes, not services: to master for one service, pass the target_lufs and "
            "ceiling_dbtp audio_loudness previews for it (spotify, appleMusic, ...)."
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
    overrides: dict[str, Any] | None = Field(
        default=None,
        description=(
            "Chain settings to apply on top of the preset or the assistant's chain, as a "
            "chain document: {version?: 2, params: {'<stage>.<param>': value}}, e.g. "
            "{params: {'loudness.targetLufs': -12, 'maximizer.truePeakLimiter.enabled': true}}. "
            "Only the keys listed are changed; the document is validated as a whole. "
            "target_lufs and ceiling_dbtp still win."
        ),
    )
    range: TimeRange | None = processing.RANGE_FIELD

    @field_validator("preset")
    @classmethod
    def _known_preset(cls, value: str | None) -> str | None:
        if value in catalog.restoration_preset_names():
            raise ValueError(
                f"'{value}' is a restoration preset; run it with audio_repair's 'preset'"
            )
        return _check_name("mastering preset", value, catalog.mastering_preset_names())

    @field_validator("platform")
    @classmethod
    def _known_platform(cls, value: str | None) -> str | None:
        return _check_name("platform", value, catalog.mastering_platform_names())


def _integrated(data: np.ndarray, sample_rate: int) -> float:
    data = np.atleast_2d(data)
    return float(metering.lufs(np.asarray(data, np.float32), sample_rate).integrated_lufs)


def _curve_points(curve: Any) -> list[dict[str, Any]]:
    """The match EQ curve sampled at octave centres 31.5 Hz..16 kHz."""
    freqs = np.asarray(curve.frequencies, dtype=np.float64)
    gains = np.asarray(curve.gain_db, dtype=np.float64)
    if freqs.size == 0:
        return []
    return [
        {"frequency_hz": hz, "gain_db": num(np.interp(hz, freqs, gains), 2)}
        for hz in OCTAVE_CENTRES_HZ
        if freqs[0] <= hz <= freqs[-1]
    ]


def _assistant(planes: list[np.ndarray], sr: int, params: dict[str, Any]) -> Any:
    """The mastering assistant's suggestion: chain config, explanation and profile."""
    if len(planes) == 2:
        return libsonare.mastering_assistant_suggest_stereo(planes[0], planes[1], sr, params)
    return libsonare.mastering_assistant_suggest(planes[0], sr, params)


def _profile_json(profile: Any) -> dict[str, Any]:
    return {
        "duration_sec": num(profile.duration_sec, 2),
        "tempo_bpm": num(profile.bpm, 2),
        "bpm_confidence": num(profile.bpm_confidence, 2),
        "integrated_lufs": num(profile.integrated_lufs, 2),
        "loudness_range_lu": num(profile.loudness_range_lu, 2),
        "true_peak_dbtp": num(profile.true_peak_dbtp, 2),
        "crest_factor_db": num(profile.crest_factor_db, 2),
        "spectral_centroid_hz": num(profile.spectral_centroid_hz, 2),
    }


def _preview(planes: list[np.ndarray], sr: int) -> list[dict[str, Any]]:
    if len(planes) == 2:
        result = libsonare.mastering_streaming_preview_stereo(planes[0], planes[1], sr)
    else:
        result = libsonare.mastering_streaming_preview(planes[0], sr)
    return [
        {
            "platform": p.name,
            "integrated_lufs": num(p.integrated_lufs, 2),
            "normalization_gain_db": num(p.normalization_gain_db, 2),
            "true_peak_dbtp": num(p.true_peak_dbtp, 2),
            "ceiling_risk": p.ceiling_risk,
        }
        for p in result.platforms
    ]


_MULTIBAND_STAGE = "dynamics.multibandComp"
_SCALAR_CUTOFF = re.compile(rf"{re.escape(_MULTIBAND_STAGE)}\.cutoff(0|[1-9][0-9]*)Hz")
_CUTOFF_LIST_ITEM = re.compile(
    rf"{re.escape(_MULTIBAND_STAGE)}\.crossover\.cutoffsHz\.(0|[1-9][0-9]*)"
)


def _multiband_path(key: str) -> tuple[str, ...]:
    """The path of a flat multiband setting in the native structured stage."""
    match = _SCALAR_CUTOFF.fullmatch(key)
    if match is not None:
        return ("crossover", "cutoffsHz", match[1])
    return tuple(key.removeprefix(f"{_MULTIBAND_STAGE}.").split("."))


def _nested_setting(parent: Any, part: str) -> Any:
    return parent[int(part)] if isinstance(parent, list) else parent[part]


def _document_overrides(
    document: Mapping[str, Any],
) -> tuple[dict[str, Any], Mapping[str, Any]]:
    """The settings a chain document names, validated and normalized by the library."""
    full = libsonare.mastering_chain_config_from_json(json.dumps(dict(document)))
    overrides = {}
    params = document.get("params", {})
    for key in params:
        if not key.startswith(f"{_MULTIBAND_STAGE}."):
            overrides[key] = full[key]
        elif _MULTIBAND_STAGE not in params:
            value = full[_MULTIBAND_STAGE]
            for part in _multiband_path(key):
                value = _nested_setting(value, part)
            overrides[key] = value
        # A requested structured stage already contains its normalized settings.
    return overrides, full


def _merge_multiband_overrides(
    config: Mapping[str, Any],
    named: Mapping[str, Any],
    *,
    cutoff_list: list[Any] | None = None,
    default_bands: list[Any] | None = None,
) -> dict[str, Any]:
    """Apply flat multiband settings to a base config's structured stage."""
    result = dict(named)
    updates = [key for key in named if key.startswith(f"{_MULTIBAND_STAGE}.")]
    stage = config.get(_MULTIBAND_STAGE)
    if not updates or not isinstance(stage, Mapping):
        return result

    stage = deepcopy(dict(stage))
    list_cutoff_keys = [key for key in updates if _CUTOFF_LIST_ITEM.fullmatch(key)]
    if list_cutoff_keys:
        # The native API treats these indexed keys as a replacement list, then resizes the
        # bands. Keep existing band settings by index and seed any added bands from the
        # normalized default config returned by libsonare.
        if cutoff_list is None or not isinstance(stage.get("bands"), list):
            return result
        crossover = stage.get("crossover")
        if not isinstance(crossover, Mapping):
            return result
        crossover = deepcopy(dict(crossover))
        crossover["cutoffsHz"] = deepcopy(cutoff_list)
        stage["crossover"] = crossover

        band_count = len(cutoff_list) + 1
        bands = list(stage["bands"][:band_count])
        while len(bands) < band_count:
            index = len(bands)
            if not default_bands or index >= len(default_bands):
                return result
            bands.append(deepcopy(default_bands[index]))
        stage["bands"] = bands

    for key in updates:
        if _CUTOFF_LIST_ITEM.fullmatch(key):
            continue
        *parts, setting = _multiband_path(key)
        parent: Any = stage
        try:
            for part in parts:
                parent = _nested_setting(parent, part)
        except (KeyError, IndexError, ValueError):
            # A partial config can let the native chain supply default settings.
            return result
        if isinstance(parent, list):
            index = int(setting)
            if index >= len(parent):
                valid_indices = f"0..{len(parent) - 1}" if parent else "none"
                raise ToolError(
                    f"{MASTER}: {key} is past the end of the base preset's list "
                    f"(valid indices: {valid_indices}). Choose an existing index or omit it."
                )
            parent[index] = named[key]
        else:
            parent[setting] = named[key]

    enabled = f"{_MULTIBAND_STAGE}.enabled"
    stage["enabled"] = named.get(enabled, True)
    for key in updates:
        del result[key]
    result[_MULTIBAND_STAGE] = stage
    return result


def _resolve_master(
    args: MasterArgs, planes: list[np.ndarray], sr: int, warnings: list[str]
) -> tuple[str, dict[str, Any], dict[str, Any], Any]:
    """Base preset, overrides, effective chain config and assistant suggestion of one run.

    The suggestion is ``None`` when a preset is named.
    """
    target, ceiling = args.target_lufs, args.ceiling_dbtp
    suggestion = None
    full_named: Mapping[str, Any] = {}
    if args.overrides is not None:
        named, full_named = _document_overrides(args.overrides)
    else:
        named = {}
    cutoff_list = None
    if any(_CUTOFF_LIST_ITEM.fullmatch(key) for key in named):
        cutoff_list = full_named[_MULTIBAND_STAGE]["crossover"]["cutoffsHz"]
    default_bands = full_named.get(_MULTIBAND_STAGE, {}).get("bands")
    if args.preset is None:
        params: dict[str, Any] = {}
        if args.platform is not None:
            params["targetPlatform"] = args.platform
        if target is not None:
            params["targetLufs"] = target
        if ceiling is not None:
            params["ceilingDbtp"] = ceiling
        suggestion = _assistant(planes, sr, params)
        overrides = dict(suggestion.chain_config)
        base = ASSISTANT_BASE_PRESET
        overrides.update(
            _merge_multiband_overrides(
                overrides,
                named,
                cutoff_list=cutoff_list,
                default_bands=default_bands,
            )
        )
        effective = dict(overrides)
    else:
        base = args.preset
        overrides = {}
        effective = dict(libsonare.mastering_preset_params(base))
        if args.platform is not None and (target is None or ceiling is None):
            suggested = _assistant(planes, sr, {"targetPlatform": args.platform}).chain_config
            if target is None and "loudness.targetLufs" not in named:
                target = suggested.get("loudness.targetLufs")
            if ceiling is None and "loudness.ceilingDbtp" not in named:
                ceiling = suggested.get("loudness.ceilingDbtp")
    if args.preset is not None:
        if cutoff_list is None:
            overrides.update(named)
            effective.update(_merge_multiband_overrides(effective, named))
        else:
            merged = _merge_multiband_overrides(
                effective,
                named,
                cutoff_list=cutoff_list,
                default_bands=default_bands,
            )
            overrides.update(merged)
            effective.update(merged)
    if target is not None:
        overrides["loudness.targetLufs"] = float(target)
        if not effective.get("loudness.enabled", False):
            overrides["loudness.enabled"] = True
            warnings.append(f"preset '{base}' has no loudness stage; the target enabled one")
    if ceiling is not None:
        overrides["loudness.ceilingDbtp"] = float(ceiling)
        overrides["maximizer.truePeakLimiter.ceilingDbtp"] = float(ceiling)
    effective.update(overrides)
    return base, overrides, effective, suggestion


async def _master(args: MasterArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        processing.load, MASTER, args.path, args.range, warnings, ctx=ctx
    )
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    ref = None
    if args.reference is not None:
        ref = await jobs.run_blocking(processing.load, MASTER, args.reference, None, None, ctx=ctx)
    sr = buffer.sample_rate
    tag = audio_write.output_tag(MASTER)

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx)
        planes = processing.planes(buffer.channels)
        out: dict[str, Any] = {}
        args_target = args.target_lufs
        if ref is not None:
            progress(0.02, "reference")
            src_mono = processing.planes(buffer.mono())[0]
            ref_mono = processing.planes(ref.mono())[0]
            loud = libsonare.mastering_analyze_pair(
                "match.referenceLoudness",
                src_mono,
                ref_mono,
                sr,
                reference_sample_rate=ref.sample_rate,
            )
            curve = libsonare.mastering_analyze_pair(
                "match.matchEqCurve",
                src_mono,
                ref_mono,
                sr,
                reference_sample_rate=ref.sample_rate,
            )
            ref_lufs = _integrated(ref.channels, ref.sample_rate)
            out["reference"] = {
                "path": str(ref.info.path),
                "integrated_lufs": num(ref_lufs, 2),
                "mono_gain_to_match_db": num(loud.gain_to_match_db, 2),
                "match_eq_curve": _curve_points(curve),
            }
            if args_target is None and np.isfinite(ref_lufs):
                args_target = ref_lufs
            if not args.dry_run:
                planes = [
                    processing.writable(
                        libsonare.mastering_apply_pair_processor(
                            "match.applyMatchEq",
                            p,
                            ref_mono,
                            sr,
                            reference_sample_rate=ref.sample_rate,
                        ).samples
                    )
                    for p in planes
                ]
        resolved = args.model_copy(update={"target_lufs": args_target})
        progress(0.05, "suggest")
        base, overrides, effective, suggestion = _resolve_master(resolved, planes, sr, warnings)
        out["base_preset"] = base
        out["chain"] = _enabled_stages(effective)
        target = effective.get("loudness.targetLufs") if effective.get("loudness.enabled") else None
        out["target_lufs"] = num(target, 2)
        out["ceiling_dbtp"] = num(effective.get("loudness.ceilingDbtp"), 2)
        if args.dry_run:
            if suggestion is not None:
                out["reasons"] = list(suggestion.explanation)
                out["profile"] = _profile_json(suggestion.profile)
            out["streaming_preview"] = _preview(planes, sr)
            out["output"] = audio_write.write_audio_output(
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
        before = processing.measure(buffer.channels, sr)
        result = processing.master_call(
            planes, sr, base, overrides, ctx, jobs.thread_progress(ctx, 0.1, 0.5)
        )
        out["loudness_passes"] = [num(result.output_lufs, 2)]
        reads_loudness = bool(np.isfinite(result.output_lufs))
        if (
            target is not None
            and reads_loudness
            and result.loudness_target_limited
            and result.output_lufs < target - RETARGET_MIN_LU
        ):
            retry = dict(overrides, **{"loudness.targetLufs": 2 * target - result.output_lufs})
            second = processing.master_call(
                planes, sr, base, retry, ctx, jobs.thread_progress(ctx, 0.5, 0.9)
            )
            out["loudness_passes"].append(num(second.output_lufs, 2))
            if abs(second.output_lufs - target) < abs(result.output_lufs - target):
                result = second
        if target is not None and not reads_loudness:
            warnings.append(
                f"the output is silent or below the loudness gate, so the {target:g} LUFS target "
                "could not apply. Check that the input has signal, or drop target_lufs"
            )
        elif target is not None and result.output_lufs < target - TARGET_SHORTFALL_WARN_LU:
            warnings.append(
                f"the output reached {result.output_lufs:.2f} LUFS, short of the {target:g} "
                "LUFS target: the true-peak ceiling limits it. Raise ceiling_dbtp or lower "
                "target_lufs"
            )
        processing.substitution_warning(result.non_finite_substitution_count, warnings)
        data = processing.result_audio(result)
        out["stages_run"] = list(result.stages)
        out["applied_gain_db"] = num(result.applied_gain_db, 2)
        out["loudness_target_limited"] = bool(result.loudness_target_limited)
        progress(0.92, "measure")
        out["report"] = processing.report(before, processing.measure(data, sr))
        out["file"] = processing.write(MASTER, args, data, sr, buffer, stem, tag, warnings)
        return out

    out = await jobs.run_blocking(work, ctx=ctx)
    how = f"preset '{args.preset}'" if args.preset else "the assistant's suggested chain"
    full = args.detail == "full"
    chain = [
        {"stage": c["stage"], **({"params": processing.named(c["params"])} if full else {})}
        for c in out["chain"]
    ]
    reference = None
    if "reference" in out:
        reference = {k: v for k, v in out["reference"].items() if full or k != "match_eq_curve"}
    common = {
        "base_preset": out["base_preset"],
        **({"overridden": sorted(args.overrides.get("params", {}))} if args.overrides else {}),
        "target_lufs": out["target_lufs"],
        "ceiling_dbtp": out["ceiling_dbtp"],
        "window": audio_io.window_json(buffer),
        **({"reference": reference} if reference is not None else {}),
    }
    if args.dry_run:
        return ToolResult(
            {
                "summary": (
                    f"Would master with {how} (target {out['target_lufs']} LUFS, ceiling "
                    f"{out['ceiling_dbtp']} dBTP) and write {out['output']['path']}."
                ),
                **common,
                "chain": chain,
                **({"reasons": out["reasons"]} if "reasons" in out else {}),
                **({"profile": out["profile"]} if full and "profile" in out else {}),
                "streaming_preview": out["streaming_preview"],
                "output": out["output"],
                "warnings": warnings,
            }
        )
    return ToolResult(
        {
            "summary": f"Mastered with {how}. {processing.loudness_sentence(out['report'])}",
            **common,
            "stages_run": out["stages_run"],
            "chain": chain,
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


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=MASTER,
            title="Master audio to a loudness target",
            description=(
                "Masters a track: EQ, compression, saturation, stereo imaging, true-peak "
                "limiting and loudness normalization to a LUFS target and dBTP ceiling, with "
                "a preset (pop, edm, podcast, classical, ...), a delivery platform "
                "(streaming, youtube, broadcast, club, cd), a reference track to match, or "
                "the chain the mastering assistant suggests for the audio, with optional chain "
                "settings ('overrides') on top. Use it for 'make "
                "it -14 LUFS', 'master this for Spotify' or 'make it sound like this "
                "reference'; dry_run: true returns the suggested chain, the reasons and a "
                "streaming-platform normalization preview without writing. Do not use it to "
                "only measure loudness (use audio_loudness), for single effects (use "
                "audio_process) or for noise and click removal (use audio_repair). Example: "
                '{"path": "song.wav", "target_lufs": -14, "ceiling_dbtp": -1}.'
            ),
            input_model=MasterArgs,
            handler=_master,
            read_only=False,
            truncatable=("reasons", "chain", "stages_run"),
            budget_probe=_master_probe,
        ),
    ]
