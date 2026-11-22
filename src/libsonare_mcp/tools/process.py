"""Signal processing tool: audio_process.

audio_process runs catalog processors in order through ``mastering_apply_processor(_stereo)``
and reports integrated loudness, true peak, loudness range and band balance before and after.

Processor and chain parameters keep the catalog's own names (``thresholdDb``); responses
list them as ``{name, value}`` pairs so that no data name is a response key.

A chain with ``automation`` runs block by block through the realtime engine's offline
bounce (file in, file out; no engine outlives the call), because only that route can move
a processor parameter over time. ``playback_render`` finishes with the playback renderer
(speaker layouts or binaural headphones) over the processed audio.
"""

from __future__ import annotations

import functools
import itertools
import math
import re
from collections.abc import Callable, Mapping, Sequence
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, catalog, jobs, paths, processing
from ..core.audio_io import AudioWriteArgs
from ..core.catalog import MAX_CHAIN_STEPS, ChainEntry, ChainStep
from ..core.errors import ToolError
from ..core.response import ABSENT, num
from ..core.schema import DetailArgs, Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange, TimeValue

PROCESS = "audio_process"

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
AutomationCurve = Literal["linear", "exponential", "hold", "sCurve"]
ProcessReport = Literal["eqResponse"]

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "value": "a processor parameter's value, in the unit its catalog entry names",
}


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
    planes = processing.planes(data)
    steps: list[dict[str, Any]] = []
    for index, entry in enumerate(entries):
        jobs.stop_if_canceled(ctx)
        if report is not None:
            report(index / len(entries), entry["processor"])
        name, params = cast(Any, entry["processor"]), dict(entry["params"])
        if len(planes) == 2:
            res = libsonare.mastering_apply_processor_stereo(
                name, planes[0], planes[1], sample_rate, params
            )
            planes = [processing.writable(res.left), processing.writable(res.right)]
        else:
            res = libsonare.mastering_apply_processor(name, planes[0], sample_rate, params)
            planes = [processing.writable(res.samples)]
        processing.substitution_warning(res.non_finite_substitution_count, warnings)
        steps.append(
            {
                "processor": name,
                "params": params,
                "applied_gain_db": num(res.applied_gain_db, 2),
            }
        )
    return processing.stack(planes), steps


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
            "from music_catalog kind 'processors' / 'processor'. The chain runs each "
            "processor's offline form, or its realtime form when 'automation' is given, and "
            "takes that form's parameters. An empty chain copies the audio (useful with "
            "range to cut, or to re-encode)."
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
    range: TimeRange | None = processing.RANGE_FIELD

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
                    channels=processing.planes(data),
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
        {"processor": e["processor"], "params": dict(e["params"]), "applied_gain_db": ABSENT}
        for e in entries
    ]
    return np.ascontiguousarray(out), steps


def _eq_bands(params: Mapping[str, Any]) -> dict[int, dict[str, Any]]:
    """eq.parametric parameters regrouped as standalone equalizer bands by index."""
    names = processing.enum_names(EQ_PROCESSOR)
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
            {"frequency_hz": hz, "gain_db": num(float(db), 2)}
            for hz, db in zip(frequencies, total, strict=True)
        ],
    }


def _render_channels(request: PlaybackRender, sample_rate: int) -> int:
    """Channel count the playback render produces, read from the renderer before it runs."""
    with libsonare.PlaybackRenderer(request.config, sample_rate=sample_rate) as renderer:
        return renderer.num_output_channels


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
        out["params"] = processing.named(step.get("params", {}))
    return out


async def _process(args: ProcessArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    render = args.playback_render is not None
    buffer = await jobs.run_blocking(
        processing.load, PROCESS, args.path, args.range, warnings, multichannel=render, ctx=ctx
    )
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    form: catalog.ProcessorForm = "offline" if args.automation is None else "realtime"
    entries = catalog.validate_chain(PROCESS, args.chain, form=form, sample_rate=buffer.sample_rate)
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
    out_channels = buffer.n_channels
    if args.playback_render is not None:
        out_channels = _render_channels(args.playback_render, buffer.sample_rate)
        audio_io.check_output_size(
            PROCESS,
            "the playback render",
            buffer.frames,
            out_channels,
            "Render to a target with fewer channels or a shorter range",
        )
    tag = audio_io.output_tag(PROCESS, *[e["processor"].split(".")[-1] for e in entries[:3]])
    resolved = [
        _step_json({"processor": e["processor"], "params": e["params"]}, args.detail)
        for e in entries
    ]
    if args.dry_run:
        plan = audio_io.plan_audio_output(
            PROCESS,
            args,
            sample_rate=buffer.sample_rate,
            channels=out_channels,
            frames=buffer.frames,
            source=buffer.info,
            stem=stem,
            tag=tag,
        )
        warnings += plan.pop("warnings")
        measured = (
            {"eq_response": _eq_response(entries, buffer.sample_rate)}
            if args.report == "eqResponse"
            else {}
        )
        return ToolResult(
            {
                "summary": f"Would apply {len(entries)} processor(s) and write {plan['path']}.",
                "chain": resolved,
                "form": form,
                "window": audio_io.window_json(buffer),
                **measured,
                "output": plan,
                "warnings": warnings,
            }
        )

    def work() -> dict[str, Any]:
        progress = jobs.thread_progress(ctx, 0.0, 0.8)
        before = processing.measure(buffer.channels, buffer.sample_rate)
        data, steps = buffer.channels, []
        if entries and args.automation is not None:
            progress(0.1, "engine")
            data, steps = _apply_automated(entries, data, buffer.sample_rate, args.automation)
        elif entries:
            data, steps = _apply_chain(entries, data, buffer.sample_rate, ctx, warnings, progress)
        if args.playback_render is not None:
            progress(0.85, "playback render")
            data = _render_playback(data, buffer.sample_rate, args.playback_render, hrtf_bytes)
        report = processing.report(before, processing.measure(data, buffer.sample_rate))
        progress(1.0, "encode")
        entry = processing.write(
            PROCESS, args, data, buffer.sample_rate, buffer, stem, tag, warnings
        )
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
            "summary": f"Applied {names}. {processing.loudness_sentence(out['report'])}",
            "chain": [_step_json(step, args.detail) for step in out["steps"]],
            "form": form,
            **extra,
            "window": audio_io.window_json(buffer),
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
    ]
