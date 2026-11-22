"""Signal processing tools: processor chains, mastering and repair.

audio_process runs catalog processors in order through ``mastering_apply_processor(_stereo)``;
audio_master runs a preset or the mastering assistant's suggested chain through
``master_audio(_stereo)``; audio_repair runs ``mastering_repair_apply`` on any channel
count. Mixing and joining several files belong to the project tools.

Every tool reports integrated loudness, true peak, loudness range and the low / mid /
high band balance before and after, measured on the processed buffer at its own rate.
A mastering run whose limiter left the output short of the loudness target is re-run
once with the target raised by the shortfall: the library normalizes in one pass and
its true-peak limiter then removes loudness on peaky material.

Processor and chain parameters keep the catalog's own names (``thresholdDb``); responses
list them as ``{name, value}`` pairs so that no data name is a response key.

A chain with ``automation`` runs block by block through the realtime engine's offline
bounce (file in, file out; no engine outlives the call), because only that route can move
a processor parameter over time. ``playback_render`` finishes with the playback renderer
(speaker layouts or binaural headphones) over the processed audio.
"""

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import acoustics, audio_io, catalog, jobs, paths
from ..core.audio_io import AudioBuffer, AudioWriteArgs
from ..core.catalog import ChainEntry, ChainStep
from ..core.errors import ToolError, unknown_name_message
from ..core.schema import DetailArgs, Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange, TimeValue

PROCESS = "audio_process"
MASTER = "audio_master"
REPAIR = "audio_repair"

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "value": "a processor parameter's value, in the unit its catalog entry names",
}

LOW_BAND_HZ = 250.0
HIGH_BAND_HZ = 4000.0
BAND_FRAME = 8192
# Base preset of the mastering assistant's suggestions (its own default).
ASSISTANT_BASE_PRESET = "streaming"
# Shortfall below the loudness target that triggers one re-targeted mastering pass.
RETARGET_MIN_LU = 0.1
MAX_CHAIN_STEPS = 64
MAX_AUTOMATION_LANES = 64
MAX_AUTOMATION_POINTS = 1024
# The engine's tempo while automating: point times in seconds map to quarter notes at it.
AUTOMATION_TEMPO_BPM = 120.0
ENGINE_BLOCK = 512
ENGINE_TRACK = 1
# Third-octave centres from 20 Hz to 20 kHz, the frequencies of an EQ response report.
EQ_REPORT_HZ = tuple(round(1000.0 * 2 ** (n / 3), 1) for n in range(-17, 14))
EQ_PROCESSOR = "eq.parametric"
# Band settings eq.parametric carries that a standalone equalizer band takes by the same name.
EQ_BAND_KEY = re.compile(r"band(\d+)\.(\w+)")

RepairStageName = Literal["declip", "declick", "decrackle", "dehum", "denoise", "dereverb"]
REPAIR_STAGE_TYPES: dict[str, Any] = {
    "declip": libsonare.DeclipStage,
    "declick": libsonare.DeclickStage,
    "decrackle": libsonare.DecrackleStage,
    "dehum": libsonare.DehumStage,
    "denoise": libsonare.DenoiseStage,
    "dereverb": libsonare.DereverbStage,
}
REPAIR_PROCESSORS: dict[str, str] = {
    "declip": "repair.declip",
    "declick": "repair.declick",
    "decrackle": "repair.decrackle",
    "dehum": "repair.dehum",
    "denoise": "repair.denoiseClassical",
    "dereverb": "repair.dereverbClassical",
}
RepairPreset = Literal["vinyl", "tapeHiss", "fieldRecording", "voiceMemo", "shellac78"]
AutomationCurve = Literal["linear", "exponential", "hold", "sCurve"]
ProcessReport = Literal["eqResponse"]

RANGE_FIELD = Field(
    default=None,
    description=(
        "Only process this window {start_sec, end_sec}; the output contains just the window. "
        "An end_sec past the end is clipped (reported in warnings). Default: the whole file."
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
        f"{name}_db": (_r(10 * np.log10(value / total)) if total > 0 and value > 0 else None)
        for name, value in bands.items()
    }


def _measure(data: np.ndarray, sample_rate: int) -> dict[str, Any]:
    """Integrated LUFS (BS.1770 channel sum), true peak, LRA and band balance."""
    data = np.atleast_2d(np.asarray(data, dtype=np.float32))
    interleaved = np.ascontiguousarray(data.T).reshape(-1)
    loud = libsonare.lufs_interleaved(interleaved, data.shape[0], sample_rate)
    peak = max(libsonare.metering_true_peak_dbtp(row, sample_rate) for row in _planes(data))
    return {
        "integrated_lufs": _r(loud.integrated_lufs),
        "true_peak_dbtp": _r(peak),
        "loudness_range_lu": _r(loud.loudness_range_lu),
        "band_balance": _band_balance(audio_io.mono(data), sample_rate),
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


def _load(
    tool: str,
    path: str,
    window: TimeRange | None,
    warnings: list[str] | None = None,
    *,
    multichannel: bool = False,
) -> AudioBuffer:
    buffer = audio_io.load_range(tool, path, window, warnings)
    audio_io.require_channels(tool, buffer, allow_multichannel=multichannel)
    return buffer


def _stem(buffer: AudioBuffer, fallback: str) -> str:
    return buffer.info.path.stem if buffer.info.path is not None else Path(fallback).stem


def _window_json(buffer: AudioBuffer) -> dict[str, Any] | None:
    if buffer.window is None:
        return None
    start, end = buffer.window
    return {"start_sec": start, "end_sec": end}


def _named(params: Mapping[str, Any]) -> list[dict[str, Any]]:
    """Scalar processor parameters as ``{name, value}`` pairs (catalog names are data)."""
    return [
        {"name": name, "value": value}
        for name, value in params.items()
        if isinstance(value, bool | int | float | str)
    ]


def _record(obj: Any) -> dict[str, Any]:
    """Scalar and nested-record fields of a library result record; sequences are left out."""
    out: dict[str, Any] = {}
    for item in dataclasses.fields(obj):
        value = getattr(obj, item.name)
        if dataclasses.is_dataclass(value) and not isinstance(value, type):
            out[item.name] = _record(value)
        elif not isinstance(value, list | tuple | np.ndarray):
            out[item.name] = value
    return out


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
            res = libsonare.mastering_apply_processor_stereo(
                name, planes[0], planes[1], sample_rate, params
            )
            planes = _planes(_stack([res.left, res.right]))
        else:
            res = libsonare.mastering_apply_processor(name, planes[0], sample_rate, params)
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


class AutomationPoint(StrictModel):
    """One breakpoint of an automation lane."""

    time_sec: TimeValue = Field(
        description="Position in seconds from the start of the processed audio."
    )
    value: float = Field(description="Parameter value at that time, in the parameter's own unit.")
    curve_to_next: AutomationCurve = Field(
        default="linear",
        description="Shape of the segment up to the next point: linear (default), "
        "exponential, hold or sCurve.",
    )


class AutomationLane(StrictModel):
    """A parameter of one chain step moved over time."""

    processor_index: int = Field(
        ge=0, description="Which chain step: its 0-based position in 'chain'."
    )
    param: str = Field(
        description="Name of an automatable parameter of that processor (music_catalog kind "
        "'processor' lists them; those with an automation id), e.g. 'thresholdDb'."
    )
    points: list[AutomationPoint] = Field(
        min_length=1,
        max_length=MAX_AUTOMATION_POINTS,
        description="Breakpoints with strictly increasing time_sec; the value holds before "
        "the first and after the last.",
    )

    @field_validator("points")
    @classmethod
    def _increasing(cls, value: list[AutomationPoint]) -> list[AutomationPoint]:
        times = [point.time_sec for point in value]
        if any(b <= a for a, b in itertools.pairwise(times)):
            raise ValueError("points need strictly increasing time_sec")
        return value


class PlaybackRender(StrictModel):
    """Render the processed audio for a playback target."""

    config: dict[str, Any] = Field(
        description="Playback renderer document, e.g. {'target': {'kind': 'headphones'}} for "
        "binaural stereo or {'target': {'kind': 'speakers', 'layout': '5.1'}}; keys such as "
        "'room', 'loudness', 'nightMode' and 'outputLimiter' refine it. An omitted key takes "
        "the default."
    )


class ProcessArgs(AudioWriteArgs, DetailArgs):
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
    automation: list[AutomationLane] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_AUTOMATION_LANES,
        description=(
            "Parameters of chain steps that move over time, e.g. a filter sweep or a fade of "
            "an effect's amount: [{processor_index, param, points: [{time_sec, value}]}]. "
            "Mono or stereo input only; processors without a realtime form cannot be automated."
        ),
    )
    report: ProcessReport | None = Field(
        default=None,
        description=(
            "With dry_run: instead of only planning, add the named measurement of the chain "
            "to the answer. 'eqResponse': the combined magnitude curve, in dB at third-octave "
            "frequencies, of the chain's eq.parametric steps."
        ),
    )
    playback_render: PlaybackRender | None = Field(
        default=None,
        description=(
            "After the chain, render for a playback target (binaural headphones, speaker "
            "layouts) with the playback renderer; the output may have another channel count "
            "than the input. Accepts 5.1 / 7.1 input only when the chain is empty."
        ),
    )
    hrtf_path: str | None = Field(
        default=None,
        description=(
            "A SHRF v1 HRTF set for a headphones playback_render. Default: the built-in set."
        ),
    )
    range: TimeRange | None = RANGE_FIELD

    @model_validator(mode="after")
    def _combinations(self) -> ProcessArgs:
        if self.report is not None and not self.dry_run:
            raise ValueError("'report' needs dry_run: true; it measures the chain without writing")
        if self.hrtf_path is not None and self.playback_render is None:
            raise ValueError("'hrtf_path' applies only with 'playback_render'")
        if self.automation is not None:
            keys = [(lane.processor_index, lane.param) for lane in self.automation]
            if len(set(keys)) != len(keys):
                raise ValueError("each processor_index and param pair may appear once")
            if any(lane.processor_index >= len(self.chain) for lane in self.automation):
                raise ValueError(
                    f"automation processor_index must be below the chain length ({len(self.chain)})"
                )
        return self


@functools.cache
def _automatable(processor: str) -> dict[str, Any]:
    """Catalog parameters of a processor that carry an automation id, by name."""
    for entry in libsonare.capability_catalog().processors:
        if entry.id == processor:
            return {p.name: p for p in entry.params if p.id is not None}
    return {}


def _check_automation(lanes: Sequence[AutomationLane], entries: Sequence[ChainEntry]) -> None:
    for lane in lanes:
        processor = entries[lane.processor_index]["processor"]
        params = _automatable(processor)
        where = f"{PROCESS}: automation processor_index {lane.processor_index} ({processor})"
        info = params.get(lane.param)
        if info is None:
            have = ", ".join(sorted(params)[:12]) or "none"
            raise ToolError(
                f"{where} has no automatable parameter '{lane.param}'. Automatable: {have}."
            )
        for point in lane.points:
            low = -math.inf if info.min is None else info.min
            high = math.inf if info.max is None else info.max
            if not low <= point.value <= high:
                raise ToolError(
                    f"{where} {lane.param} value {point.value:g} is outside {low:g}..{high:g}. "
                    "Use a value inside the range."
                )


def _apply_automated(
    entries: Sequence[ChainEntry],
    data: np.ndarray,
    sample_rate: int,
    lanes: Sequence[AutomationLane],
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    """Render the chain as strip inserts of one track with lanes, through the engine's bounce."""
    frames, count = int(data.shape[1]), int(data.shape[0])
    inserts = [
        {"slot": "pre", "processor": e["processor"], "params": dict(e["params"])} for e in entries
    ]
    with libsonare.RealtimeEngine(
        sample_rate=sample_rate, max_block_size=ENGINE_BLOCK, max_channels=2
    ) as engine:
        engine.set_tempo(AUTOMATION_TEMPO_BPM)
        engine.set_clips(
            [
                libsonare.EngineClip(
                    id=1,
                    track_id=ENGINE_TRACK,
                    channels=_planes(data),
                    start_ppq=0.0,
                    length_samples=frames,
                )
            ]
        )
        engine.set_track_lanes([{"track_id": ENGINE_TRACK}])
        engine.set_strip(ENGINE_TRACK, {"id": f"track-{ENGINE_TRACK}", "inserts": inserts})
        for lane in lanes:
            param_id = engine.resolve_strip_insert_automation_id(
                ENGINE_TRACK, lane.processor_index, lane.param
            )
            engine.set_automation_lane(
                param_id,
                [
                    libsonare.AutomationPoint(
                        ppq=point.time_sec * AUTOMATION_TEMPO_BPM / 60.0,
                        value=point.value,
                        curve_to_next=point.curve_to_next,
                    )
                    for point in lane.points
                ],
            )
        engine.seek_sample(0)
        bounced = engine.bounce_offline(
            libsonare.EngineBounceOptions(total_frames=frames, num_channels=count)
        )
    out = np.asarray(bounced.interleaved, dtype=np.float32).reshape(-1, count).T
    steps = [
        {"processor": e["processor"], "params": dict(e["params"]), "applied_gain_db": None}
        for e in entries
    ]
    return np.ascontiguousarray(out), steps


def _eq_bands(params: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """eq.parametric parameters regrouped as standalone equalizer bands by index."""
    names = _enum_names(EQ_PROCESSOR)
    bands: dict[int, dict[str, Any]] = {}
    for key, value in params.items():
        match = EQ_BAND_KEY.fullmatch(key)
        if match is None:
            continue
        label = names.get(key, {}).get(value, value) if isinstance(value, int) else value
        bands.setdefault(int(match.group(1)), {})[match.group(2)] = label
    return {
        index: {"type": "peak", "enabled": True, **band} for index, band in sorted(bands.items())
    }


def _eq_response(entries: Sequence[ChainEntry], sample_rate: int) -> dict[str, Any]:
    """Combined magnitude of the chain's eq.parametric steps, in dB at third-octave centres."""
    frequencies = [hz for hz in EQ_REPORT_HZ if hz < sample_rate / 2]
    total = np.zeros(len(frequencies), dtype=np.float64)
    steps = []
    for index, entry in enumerate(entries):
        if entry["processor"] != EQ_PROCESSOR:
            continue
        bands = _eq_bands(entry["params"])
        equalizer = libsonare.StreamingEqualizer(sample_rate=sample_rate)
        for band_index, band in bands.items():
            equalizer.set_band(band_index, band)
        total += np.asarray(equalizer.magnitude_response(frequencies), dtype=np.float64)
        steps.append({"chain_index": index, "band_count": len(bands)})
    if not steps:
        raise ToolError(
            f"{PROCESS}: report 'eqResponse' needs an {EQ_PROCESSOR} step in the chain, and "
            "the chain has none. Add one, e.g. "
            '{"processor": "eq.parametric", "params": {"band0.gainDb": 6}}.'
        )
    return {
        "steps": steps,
        "points": [
            {"frequency_hz": hz, "gain_db": _r(float(db))}
            for hz, db in zip(frequencies, total, strict=True)
        ],
    }


def _render_playback(
    data: np.ndarray, sample_rate: int, request: PlaybackRender, hrtf_bytes: bytes | None
) -> np.ndarray:
    interleaved = np.ascontiguousarray(data.T, dtype=np.float32).reshape(-1)
    if hrtf_bytes is None:
        rendered = libsonare.render_playback(
            interleaved, num_channels=data.shape[0], sample_rate=sample_rate, config=request.config
        )
    else:
        with libsonare.HrtfSet.from_bytes(hrtf_bytes) as hrtf:
            rendered = libsonare.render_playback(
                interleaved,
                num_channels=data.shape[0],
                sample_rate=sample_rate,
                config=request.config,
                hrtf=hrtf,
            )
    return np.ascontiguousarray(np.asarray(rendered, dtype=np.float32).T)


def _step_json(step: Mapping[str, Any], detail: str) -> dict[str, Any]:
    """A chain step for a response: its parameters only at detail 'full'."""
    out = {k: v for k, v in step.items() if k != "params"}
    if detail == "full":
        out["params"] = _named(step.get("params", {}))
    return out


async def _process(args: ProcessArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    render = args.playback_render is not None
    buffer = await jobs.run_blocking(
        _load, PROCESS, args.path, args.range, warnings, multichannel=render, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    entries = catalog.validate_chain(PROCESS, args.chain, sample_rate=buffer.sample_rate)
    _check_mono_chain(PROCESS, entries, buffer.n_channels, "")
    if entries and buffer.n_channels > 2:
        raise ToolError(
            f"{PROCESS}: the file has {buffer.n_channels} channels; a chain handles mono or "
            "stereo. Use an empty chain with playback_render, or fold it to stereo first with "
            'audio_edit ops [{"op": "channels", "to": "stereo"}].'
        )
    if args.automation is not None:
        _check_automation(args.automation, entries)
    hrtf_bytes = (
        paths.resolve_input(PROCESS, args.hrtf_path).read_bytes()
        if args.hrtf_path is not None
        else None
    )
    tag = audio_io.output_tag(PROCESS, *[e["processor"].split(".")[-1] for e in entries[:3]])
    resolved = [
        _step_json({"processor": e["processor"], "params": e["params"]}, args.detail)
        for e in entries
    ]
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
        measured = (
            {"eq_response": _eq_response(entries, buffer.sample_rate)}
            if args.report == "eqResponse"
            else {}
        )
        return ToolResult(
            {
                "summary": f"Would apply {len(entries)} processor(s) and write {plan['path']}.",
                "chain": resolved,
                "window": _window_json(buffer),
                **measured,
                "output": plan,
                "warnings": warnings,
            }
        )

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 0.8)
        before = _measure(buffer.channels, buffer.sample_rate)
        data, steps = buffer.channels, []
        if entries and args.automation is not None:
            progress(0.1, "engine")
            data, steps = _apply_automated(entries, data, buffer.sample_rate, args.automation)
        elif entries:
            data, steps = _apply_chain(entries, data, buffer.sample_rate, ctx, warnings, progress)
        if args.playback_render is not None:
            progress(0.85, "playback render")
            data = _render_playback(data, buffer.sample_rate, args.playback_render, hrtf_bytes)
        report = _report(before, _measure(data, buffer.sample_rate))
        progress(1.0, "encode")
        entry = _write(PROCESS, args, data, buffer.sample_rate, buffer, stem, tag, warnings)
        return {"steps": steps, "report": report, "file": entry}

    out = await jobs.run_blocking(work, ctx=ctx)
    names = ", ".join(s["processor"] for s in out["steps"]) or "no processors (copy)"
    extra = {}
    if args.automation is not None:
        extra["automation"] = [
            {
                "processor_index": lane.processor_index,
                "param": lane.param,
                "point_count": len(lane.points),
            }
            for lane in args.automation
        ]
    if args.playback_render is not None:
        names += "; rendered for playback"
    return ToolResult(
        {
            "summary": f"Applied {names}. {_loudness_sentence(out['report'])}",
            "chain": [_step_json(step, args.detail) for step in out["steps"]],
            **extra,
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
            {"processor": "maximizer.truePeakLimiter", "params": {"ceilingDbtp": -1}},
        ],
    }


# --- audio_master ---------------------------------------------------------------------------


@functools.cache
def _chain_stages() -> tuple[tuple[str, str], ...]:
    stages = libsonare.capability_catalog().chain.stages
    return tuple((stage.prefix, stage.enabled_key) for stage in stages)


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


class MasterArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_master."""

    path: str = Field(description="Input audio file to master (mono or stereo).")
    preset: str | None = Field(
        default=None,
        description=(
            "Mastering preset (music_catalog kind 'masteringPresets'), e.g. 'pop', 'edm', "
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
            "cinema, club, cd. Explicit target_lufs / ceiling_dbtp win."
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


def _curve_points(curve: Any) -> list[dict[str, float]]:
    """The match EQ curve sampled at octave centres 31.5 Hz..16 kHz."""
    freqs = np.asarray(curve.frequencies, dtype=np.float64)
    gains = np.asarray(curve.gain_db, dtype=np.float64)
    if freqs.size == 0:
        return []
    centres = [31.5, 63, 125, 250, 500, 1000, 2000, 4000, 8000, 16000]
    return [
        {"frequency_hz": hz, "gain_db": round(float(np.interp(hz, freqs, gains)), 2)}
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
            planes[0],
            planes[1],
            sample_rate,
            preset=name,
            overrides=overrides,
            on_progress=on_progress,
            cancel=ctx.cancelled,
        )
    return libsonare.master_audio(
        planes[0],
        sample_rate,
        preset=name,
        overrides=overrides,
        on_progress=on_progress,
        cancel=ctx.cancelled,
    )


def _result_audio(result: Any) -> np.ndarray:
    if hasattr(result, "left"):
        return _stack([result.left, result.right])
    return _stack([result.samples])


def _assistant(planes: list[np.ndarray], sr: int, params: dict[str, Any]) -> Any:
    """The mastering assistant's suggestion: chain config, explanation and profile."""
    if len(planes) == 2:
        return libsonare.mastering_assistant_suggest_stereo(planes[0], planes[1], sr, params)
    return libsonare.mastering_assistant_suggest(planes[0], sr, params)


def _profile_json(profile: Any) -> dict[str, Any]:
    return {
        "duration_sec": _r(profile.duration_sec),
        "tempo_bpm": _r(profile.bpm),
        "bpm_confidence": _r(profile.bpm_confidence),
        "integrated_lufs": _r(profile.integrated_lufs),
        "loudness_range_lu": _r(profile.loudness_range_lu),
        "true_peak_dbtp": _r(profile.true_peak_dbtp),
        "crest_factor_db": _r(profile.crest_factor_db),
        "spectral_centroid_hz": _r(profile.spectral_centroid_hz),
    }


def _preview(planes: list[np.ndarray], sr: int) -> list[dict[str, Any]]:
    if len(planes) == 2:
        result = libsonare.mastering_streaming_preview_stereo(planes[0], planes[1], sr)
    else:
        result = libsonare.mastering_streaming_preview(planes[0], sr)
    return [
        {
            "platform": p.name,
            "integrated_lufs": _r(p.integrated_lufs),
            "normalization_gain_db": _r(p.normalization_gain_db),
            "true_peak_dbtp": _r(p.true_peak_dbtp),
            "ceiling_risk": p.ceiling_risk,
        }
        for p in result.platforms
    ]


def _document_overrides(document: Mapping[str, Any]) -> dict[str, Any]:
    """The settings a chain document names, validated and normalized by the library."""
    full = libsonare.mastering_chain_config_from_json(json.dumps(dict(document)))
    return {key: full[key] for key in document.get("params", {})}


def _resolve_master(
    args: MasterArgs, planes: list[np.ndarray], sr: int, warnings: list[str]
) -> tuple[str, dict[str, Any], dict[str, Any]]:
    """Base preset, overrides and the effective chain config of one mastering run."""
    target, ceiling = args.target_lufs, args.ceiling_dbtp
    named = _document_overrides(args.overrides) if args.overrides is not None else {}
    if args.preset is None:
        params: dict[str, Any] = {}
        if args.platform is not None:
            params["targetPlatform"] = args.platform
        if target is not None:
            params["targetLufs"] = target
        if ceiling is not None:
            params["ceilingDbtp"] = ceiling
        overrides = dict(_assistant(planes, sr, params).chain_config)
        base = ASSISTANT_BASE_PRESET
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
    overrides.update(named)
    effective.update(named)
    if target is not None:
        overrides["loudness.targetLufs"] = float(target)
        if not effective.get("loudness.enabled", False):
            overrides["loudness.enabled"] = True
            warnings.append(f"preset '{base}' has no loudness stage; the target enabled one")
    if ceiling is not None:
        overrides["loudness.ceilingDbtp"] = float(ceiling)
        overrides["maximizer.truePeakLimiter.ceilingDbtp"] = float(ceiling)
    effective.update(overrides)
    return base, overrides, effective


async def _master(args: MasterArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(_load, MASTER, args.path, args.range, warnings, ctx=ctx)
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    ref = None
    if args.reference is not None:
        ref = await jobs.run_blocking(_load, MASTER, args.reference, None, None, ctx=ctx)
    sr = buffer.sample_rate
    tag = audio_io.output_tag(MASTER)

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 1.0)
        planes = _planes(buffer.channels)
        out: dict[str, Any] = {}
        args_target = args.target_lufs
        if ref is not None:
            progress(0.02, "reference")
            src_mono = _planes(buffer.mono())[0]
            ref_mono = _planes(ref.mono())[0]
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
                "integrated_lufs": _r(ref_lufs),
                "mono_gain_to_match_db": _r(loud.gain_to_match_db),
                "match_eq_curve": _curve_points(curve),
            }
            if args_target is None and np.isfinite(ref_lufs):
                args_target = ref_lufs
            if not args.dry_run:
                planes = [
                    _planes(
                        _stack(
                            [
                                libsonare.mastering_apply_pair_processor(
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
        out["ceiling_dbtp"] = _r(effective.get("loudness.ceilingDbtp"))
        if args.dry_run:
            if args.preset is None:
                params = {"targetPlatform": args.platform} if args.platform else {}
                suggestion = _assistant(planes, sr, params)
                out["reasons"] = list(suggestion.explanation)
                out["profile"] = _profile_json(suggestion.profile)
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
                "LUFS target: the true-peak ceiling limits it. Raise ceiling_dbtp or lower "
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
    full = args.detail == "full"
    chain = [
        {"stage": c["stage"], **({"params": _named(c["params"])} if full else {})}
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
        "window": _window_json(buffer),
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
            "summary": f"Mastered with {how}. {_loudness_sentence(out['report'])}",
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


class RepairArgs(AudioWriteArgs, DetailArgs):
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
    dereverb_from_room: bool = Field(
        default=False,
        description=(
            "Measure the room of the recording and set the dereverb stage's reverberation "
            "time and late delay from it instead of the defaults; the stage's other settings "
            "are kept. Needs a dereverb stage in 'stages' or an 'auto' run that recommends one."
        ),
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
        if self.dereverb_from_room:
            if self.preset is not None:
                raise ValueError("'dereverb_from_room' applies to 'stages' or 'auto', not 'preset'")
            for stage in self.stages or []:
                clash = sorted({"t60Sec", "lateDelayMs"} & set(stage.params))
                if stage.stage == "dereverb" and clash:
                    raise ValueError(
                        f"'dereverb_from_room' sets {', '.join(clash)} from the room; drop "
                        "them from the dereverb stage"
                    )
        return self


def _snake(name: str) -> str:
    return re.sub(r"(?<!^)(?=[A-Z])", "_", name).lower()


def _camel(name: str) -> str:
    head, *tail = name.split("_")
    return head + "".join(part.capitalize() for part in tail)


@functools.cache
def _enum_names(processor: str) -> dict[str, dict[int, str]]:
    """Choice names by number for each enum parameter of a catalog processor."""
    for entry in libsonare.capability_catalog().processors:
        if entry.id == processor:
            return {
                p.name: {c.value: c.name for c in p.choices or ()}
                for p in entry.params
                if p.type == "enum"
            }
    return {}


def _validate_stages(stages: Sequence[RepairStage], sample_rate: int) -> list[Any]:
    """Library stage records for the requested stages, checked against the catalog."""
    out = []
    for index, stage in enumerate(stages):
        processor = REPAIR_PROCESSORS[stage.stage]
        step = ChainStep(processor=processor, params=stage.params)
        try:
            entry = catalog.validate_chain(REPAIR, [step], sample_rate=sample_rate)[0]
        except ToolError as exc:
            raise ToolError(str(exc).replace("chain[0]", f"stages[{index}]", 1)) from exc
        names = _enum_names(processor)
        values = {
            _snake(key): names[key][value] if key in names else value
            for key, value in entry["params"].items()
        }
        out.append(REPAIR_STAGE_TYPES[stage.stage](**values))
    return out


def _room_dereverb(
    stages: Sequence[Any], buffer: AudioBuffer, warnings: list[str]
) -> tuple[list[Any], dict[str, Any] | None]:
    """The stages with each dereverb stage pointed at the measured room."""
    if not any(stage.stage == "dereverb" for stage in stages):
        warnings.append("dereverb_from_room had no effect: the run has no dereverb stage")
        return list(stages), None
    estimate = libsonare.estimate_room(cast(Any, buffer.mono()), buffer.sample_rate)
    unmeasured = acoustics.room_warning(estimate)
    if unmeasured is not None:
        warnings.append(unmeasured)
    out: list[Any] = []
    room: dict[str, Any] | None = None
    for stage in stages:
        if stage.stage == "dereverb":
            kept = {
                item.name: getattr(stage, item.name)
                for item in dataclasses.fields(stage)
                if item.name != "stage" and getattr(stage, item.name) is not None
            }
            config = libsonare.mastering_repair_dereverb_config_for_room(
                estimate, **cast(Any, kept)
            )
            stage = libsonare.DereverbStage(**config)
            room = {
                "t60_sec": _r(config["t60_sec"], 3),
                "late_delay_ms": _r(config["late_delay_ms"], 1),
                "confidence": _r(estimate.confidence),
            }
        out.append(stage)
    return out, room


def _stage_json(stage: Any, detail: str) -> dict[str, Any]:
    """A stage record for a response: its settings only at detail 'full'."""
    out: dict[str, Any] = {"stage": stage.stage}
    if detail == "full":
        settings = {
            _camel(item.name): getattr(stage, item.name)
            for item in dataclasses.fields(stage)
            if item.name != "stage" and getattr(stage, item.name) is not None
        }
        out["params"] = _named(settings)
    return out


async def _repair(args: RepairArgs, ctx: ToolContext) -> ToolResult:
    multichannel = args.preset is None
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        _load, REPAIR, args.path, args.range, warnings, multichannel=multichannel, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    sr = buffer.sample_rate
    explicit = _validate_stages(args.stages, sr) if args.stages else None
    tag = audio_io.output_tag(REPAIR)

    def work() -> dict[str, Any]:
        out: dict[str, Any] = {}
        stages = explicit
        if args.auto:
            analysis = libsonare.mastering_repair_analyze(_planes(buffer.channels), sr)
            stages = list(analysis.recommended)
            out["analysis"] = {
                "reasons": list(analysis.explanation),
                "integrated_lufs": _r(analysis.integrated_lufs),
            }
        if stages is not None and args.dereverb_from_room:
            stages, room = _room_dereverb(stages, buffer, warnings)
            if room is not None:
                out["room"] = room
        if stages is not None:
            out["stages"] = [_stage_json(stage, args.detail) for stage in stages]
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
                    **(
                        {"reports": [_record(rep) for rep in r.reports]}
                        if args.detail == "full"
                        else {}
                    ),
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
    extra = {
        k: out[k] for k in ("analysis", "room", "stages", "stages_run", "stage_reports") if k in out
    }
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
                "(LUFS), true peak and low/mid/high band balance before and after. Parameters "
                "can move over time with 'automation', the audio can be rendered for "
                "headphones or speakers with 'playback_render', and dry_run with report "
                "'eqResponse' returns the EQ curve of the chain. Use it for "
                "a specific effect or a hand-built chain; look up processor ids and "
                "parameters with music_catalog first. Do not use it to master to a loudness "
                "target (use audio_master), to remove noise, clicks or hum (use audio_repair), "
                "to match a reference track (audio_master with reference), to mix or join several "
                "files (use project_create and project_render), or for gain, fades, "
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
        ToolDef(
            name=REPAIR,
            title="Repair audio (denoise, declick, dehum)",
            description=(
                "Repairs recordings: declip, declick, decrackle, dehum (50/60 Hz mains hum), "
                "denoise (hiss, background noise) and dereverb, as explicit stages, as a "
                "restoration preset (vinyl, tapeHiss, fieldRecording, voiceMemo, shellac78), "
                "or automatically from a defect analysis (auto: true); dereverb can be tuned to "
                "the measured room (dereverb_from_room). Use it after "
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
    ]
