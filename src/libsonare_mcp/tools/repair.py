"""Repair tool: audio_repair.

audio_repair runs ``mastering_repair_apply`` on any channel count and reports integrated
loudness, true peak, loudness range and band balance before and after.

Repair parameters keep the catalog's own names; responses list them as ``{name, value}``
pairs so that no data name is a response key.
"""

from __future__ import annotations

import dataclasses
import math
import re
from collections.abc import Sequence
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import acoustics, audio_io, audio_write, catalog, jobs, processing
from ..core.audio_io import AudioBuffer
from ..core.audio_write import AudioWriteArgs
from ..core.catalog import ChainStep
from ..core.errors import ToolError
from ..core.response import num
from ..core.schema import DetailArgs, Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange

REPAIR = "audio_repair"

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
# The report field that measures what a stage changed; zero on every channel means nothing.
REPAIR_STAGE_WORK: dict[str, str] = {
    "declip": "repaired_samples",
    "declick": "repaired_samples",
    "decrackle": "replaced_samples",
    "dehum": "notched_harmonics",
    "denoise": "mean_reduction_db",
    "dereverb": "mean_reduction_db",
}
RepairPreset = Literal["vinyl", "tapeHiss", "fieldRecording", "voiceMemo", "shellac78"]

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "value": "a processor parameter's value, in the unit its catalog entry names",
}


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
            "Measure the room of the recording and use its measured reverberation time and "
            "late delay for the dereverb stage; values with no measurement keep the defaults. "
            "The stage's other settings are kept. Needs a dereverb stage in 'stages' or an "
            "'auto' run that recommends one."
        ),
    )
    range: TimeRange | None = processing.RANGE_FIELD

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


def _validate_stages(stages: Sequence[RepairStage], sample_rate: int) -> list[Any]:
    """Library stage records for the requested stages, checked against the catalog."""
    out = []
    for index, stage in enumerate(stages):
        processor = REPAIR_PROCESSORS[stage.stage]
        step = ChainStep(processor=processor, params=stage.params)
        try:
            entry = catalog.validate_chain(REPAIR, [step], form="offline", sample_rate=sample_rate)[
                0
            ]
        except ToolError as exc:
            raise ToolError(str(exc).replace("chain[0]", f"stages[{index}]", 1)) from exc
        names = processing.enum_names(processor)
        values = {
            _snake(key): names[key][value] if key in names else value
            for key, value in entry["params"].items()
        }
        out.append(REPAIR_STAGE_TYPES[stage.stage](**values))
    return out


def _stage_settings(stage: Any) -> dict[str, Any]:
    """A repair stage record's settings that are set, by field name."""
    return {
        item.name: getattr(stage, item.name)
        for item in dataclasses.fields(stage)
        if item.name != "stage" and getattr(stage, item.name) is not None
    }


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
            kept = _stage_settings(stage)
            config = libsonare.mastering_repair_dereverb_config_for_room(
                estimate, **cast(Any, kept)
            )
            stage = libsonare.DereverbStage(**config)
            room = {"confidence": num(estimate.confidence, 2)}
            if (np.isfinite(estimate.rt60_bands) & (estimate.rt60_bands > 0)).any():
                room["t60_sec"] = num(config["t60_sec"], 3)
            if (
                estimate.volume is not None
                and math.isfinite(estimate.volume)
                and estimate.volume > 0
            ):
                room["late_delay_ms"] = num(config["late_delay_ms"], 1)
        out.append(stage)
    return out, room


def _idle_stage_warnings(reports: Sequence[Any], warnings: list[str]) -> None:
    """Name every stage that changed nothing, and why declip passed over flat runs."""
    for entry in reports:
        if any(getattr(rep, REPAIR_STAGE_WORK[entry.stage]) for rep in entry.reports):
            continue
        text = f"stage '{entry.stage}' left the audio unchanged"
        flat = [
            rep.detected
            for rep in entry.reports
            if entry.stage == "declip" and rep.detected.flat_run_count and rep.detected.flat_level
        ]
        if flat:
            level_db = audio_io.amplitude_db(max(d.flat_level for d in flat))
            below = math.floor(level_db * 10 - 0.5) / 10
            text += (
                f"; it found {sum(d.flat_run_count for d in flat)} flat runs at "
                f"{level_db:.1f} dBFS, below its clip threshold. Pass params "
                f"{{clipThresholdDb: {below}}} to treat them as clipping"
            )
        else:
            text += ": it found nothing to repair"
        warnings.append(text + ".")


def _stage_json(stage: Any, detail: str) -> dict[str, Any]:
    """A stage record for a response: its settings only at detail 'full'."""
    out: dict[str, Any] = {"stage": stage.stage}
    if detail == "full":
        settings = {_camel(name): value for name, value in _stage_settings(stage).items()}
        out["params"] = processing.named(settings)
    return out


async def _repair(args: RepairArgs, ctx: ToolContext) -> ToolResult:
    multichannel = args.preset is None
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        processing.load, REPAIR, args.path, args.range, warnings, multichannel=multichannel, ctx=ctx
    )
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    sr = buffer.sample_rate
    explicit = _validate_stages(args.stages, sr) if args.stages else None
    tag = audio_write.output_tag(REPAIR)

    def work() -> dict[str, Any]:
        out: dict[str, Any] = {}
        stages = explicit
        if args.auto:
            analysis = libsonare.mastering_repair_analyze(processing.planes(buffer.channels), sr)
            stages = list(analysis.recommended)
            out["analysis"] = {
                "reasons": list(analysis.explanation),
                "integrated_lufs": num(analysis.integrated_lufs, 2),
            }
        if stages is not None and args.dereverb_from_room:
            stages, room = _room_dereverb(stages, buffer, warnings)
            if room is not None:
                out["room"] = room
        if stages is not None:
            out["stages"] = [_stage_json(stage, args.detail) for stage in stages]
        if args.dry_run:
            out["output"] = audio_write.write_audio_output(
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
        before = processing.measure(buffer.channels, sr)
        progress = jobs.thread_progress(ctx, 0.1, 0.85)
        if args.preset is not None:
            result = processing.master_call(
                processing.planes(buffer.channels), sr, args.preset, {}, ctx, progress
            )
            data = processing.result_audio(result)
            out["stages_run"] = list(result.stages)
            processing.substitution_warning(result.non_finite_substitution_count, warnings)
        elif stages:
            applied = libsonare.mastering_repair_apply(
                processing.planes(buffer.channels),
                sr,
                stages=stages,
                on_progress=progress,
                cancel=ctx.cancelled,
            )
            data = processing.stack(applied.channels)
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
            _idle_stage_warnings(applied.reports, warnings)
        else:
            data = np.asarray(buffer.channels, dtype=np.float32)
            warnings.append("the analysis recommended no repair; the output equals the input")
        out["report"] = processing.report(before, processing.measure(data, sr))
        out["file"] = processing.write(REPAIR, args, data, sr, buffer, stem, tag, warnings)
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
                "window": audio_io.window_json(buffer),
                **extra,
                "output": out["output"],
                "warnings": warnings,
            }
        )
    return ToolResult(
        {
            "summary": f"Repaired with {how}. {processing.loudness_sentence(out['report'])}",
            "window": audio_io.window_json(buffer),
            **extra,
            **out["report"],
            "files": [out["file"]],
            "warnings": warnings,
        }
    )


def _repair_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.damaged), "auto": True}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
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
