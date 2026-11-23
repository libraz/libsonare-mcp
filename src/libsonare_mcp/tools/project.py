"""project_create, project_read and project_render over .sonare.json files.

The file is the core's Project JSON, read and written only through ``core.project``.
"""

from __future__ import annotations

import os
from collections.abc import Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, audio_write, catalog, jobs, leadsheet, paths, project, response
from ..core.audio_io import DEFAULT_SAMPLE_RATE
from ..core.audio_write import AudioWriteArgs
from ..core.errors import ToolError, library_message, not_supported
from ..core.project import (
    DEFAULT_TEMPO_BPM,
    MAX_TEMPO_BPM,
    check_output_name,
    concise_summary,
    project_entry,
    project_file,
    project_stem,
)
from ..core.project_instruments import (
    Instrument,
    Sf2Instrument,
    SynthInstrument,
    TrackId,
    TrackName,
    instrument_config,
)
from ..core.schema import (
    MAX_LIMIT,
    MAX_OFFSET,
    MAX_OPS,
    DetailArgs,
    Fixtures,
    PpqRange,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

CREATE = "project_create"
READ = "project_read"
RENDER = "project_render"

MAX_INPUTS = 16
DEFAULT_LIMIT = 100
AUTO_TAG = "project"
PROJECT_EXT = project.PROJECT_SUFFIX.lstrip(".")

NAMING_ALLOW: dict[str, str] = {
    "destination": "a MIDI destination id, an identifier rather than a quantity",
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "confidence": "a 0-1 rating the core gives a derived value, not a physical quantity",
    "tempo": "the 0-1 confidence of the derived tempo inside derived_from.confidence",
    "key": "the 0-1 confidence of the derived key inside derived_from.confidence",
    "chords": "the mean 0-1 confidence of the derived chords inside derived_from.confidence",
    "count_in_bars": "a count whose unit is the bar of the project's meter, named in the key",
    "analyze_input": "a 0-based index into 'inputs', an ordinal rather than a quantity",
    "tempo_candidate": "a 0-based tempo candidate index (primary, half, double)",
}

Component = Literal["tempo", "meter", "key", "chords", "sections"]
ListName = Literal[
    "tracks", "clips", "sources", "chords", "keys", "sections", "markers", "tempo", "automation"
]

# project_read lists that come from a reader this libsonare may lack.
_LIST_READERS = {
    "keys": "key_annotations",
    "chords": "chord_annotations",
    "sections": "section_annotations",
    "automation": "automation_lanes",
}


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


# --- project_read ---------------------------------------------------------------------------


class ReadArgs(DetailArgs):
    """Arguments of project_read."""

    path: str = Field(description="The project file (.sonare.json).")
    paged_list: ListName | None = Field(
        default=None,
        alias="list",
        description=(
            "Return only this list, paged by offset and limit: tracks, clips, sources, chords, "
            "keys, sections, markers, tempo or automation. Default: the overview."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First item of 'list' to return; past the end returns [] and the total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=MAX_LIMIT,
        description=f"Most items per list, 1-{MAX_LIMIT} (default {DEFAULT_LIMIT}).",
    )

    @model_validator(mode="after")
    def _offset_needs_list(self) -> ReadArgs:
        if self.offset > 0 and self.paged_list is None:
            raise ValueError("offset pages one list; pass 'list' with it")
        return self


_OVERVIEW_LISTS = ("tracks", "clips", "sources", "markers", "tempo", "time_signatures")
_READ_LISTS = (*_OVERVIEW_LISTS, "keys", "chords", "sections", "automation")


def _read_blocking(args: ReadArgs) -> dict[str, Any]:
    loaded = project.load(READ, args.path)
    assert loaded.path is not None
    summary = project.summary(loaded.project)
    warnings = [*loaded.warnings, *summary.pop("warnings")]
    truncated: list[dict[str, Any]] = []
    name = loaded.path.name
    if args.paged_list is not None:
        key = args.paged_list
        if key not in summary:
            raise not_supported(READ, f"list '{key}'", f"Project.{_LIST_READERS[key]}")
        items = list(summary[key])
        return {
            "summary": f"{name}: {len(items)} {key}.",
            "list": key,
            key: response.page(items, args.offset, args.limit, key, truncated),
            "total": len(items),
            "truncated": truncated,
            "warnings": warnings,
        }
    out: dict[str, Any] = {k: v for k, v in summary.items() if k not in _READ_LISTS}
    if args.detail == "concise":
        out.pop("scene", None)
    for key in _READ_LISTS:
        if key in summary and (args.detail == "full" or key in _OVERVIEW_LISTS):
            out[key] = response.page(list(summary[key]), 0, args.limit, key, truncated)
    counts = {f"n_{k}": len(summary[k]) for k in ("tracks", "clips", "sources") if k in summary}
    text = (
        f"{name}: {counts['n_tracks']} track(s), {counts['n_clips']} clip(s), "
        f"{counts['n_sources']} source(s)."
    )
    return {"summary": text, **counts, **out, "truncated": truncated, "warnings": warnings}


async def _read(args: ReadArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = project_stem(Path(args.path))
    paged = (args.paged_list,) if args.paged_list is not None else ()
    return ToolResult(await jobs.run_blocking(_read_blocking, args, ctx=ctx), paged=paged)


def _read_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.project_song), "detail": "full"}


# --- project_create -------------------------------------------------------------------------


class CreateInput(StrictModel):
    """One input of project_create."""

    path: str = Field(description="An audio file or a .mid/.midi file.")
    name: TrackName | None = Field(
        default=None,
        description="Track name for an audio input. Default: the file stem. A .mid input "
        "keeps the names of its own tracks.",
    )


class CreateArgs(DetailArgs):
    """Arguments of project_create."""

    inputs: list[CreateInput] = Field(
        min_length=1, max_length=MAX_INPUTS, description=f"1-{MAX_INPUTS} audio or .mid files."
    )
    layout: Literal["overlay", "sequence"] = Field(
        default="overlay",
        description="'overlay' starts every input at the project start; 'sequence' plays "
        "them one after another, each on its own track.",
    )
    crossfade_sec: float | None = Field(
        default=None,
        gt=0,
        description="layout 'sequence' only: overlap of neighboring inputs in seconds, "
        "shorter than the shorter of the two.",
    )
    analyze: list[Component] = Field(
        default_factory=list,
        description="What to derive from an audio input: tempo, meter, key, chords, sections.",
    )
    analyze_input: int | None = Field(
        default=None,
        ge=0,
        description="0-based index of the audio input to analyze. Default: the first audio input.",
    )
    tempo_candidate: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="With 'tempo' in analyze: 0 primary, 1 half, 2 double tempo (default 0).",
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=MAX_TEMPO_BPM,
        description="A constant tempo for the project; excludes 'tempo' in analyze.",
    )
    sample_rate: int | None = Field(
        default=None,
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description=f"Project sample rate in Hz. Default: the first audio input's, else "
        f"{DEFAULT_SAMPLE_RATE}.",
    )
    output: str | None = Field(
        default=None,
        description=f"Project file to write, ending in {project.PROJECT_SUFFIX}. Default: "
        f"'<first input stem>.{AUTO_TAG}{project.PROJECT_SUFFIX}' in the output directory.",
    )
    overwrite: bool = Field(default=False, description="Replace an existing 'output' file.")
    dry_run: bool = Field(default=False, description="Build the project and report; write nothing.")

    @model_validator(mode="after")
    def _check(self) -> CreateArgs:
        if len(set(self.analyze)) != len(self.analyze):
            raise ValueError("analyze must not repeat a component")
        if self.crossfade_sec is not None and self.layout != "sequence":
            raise ValueError("crossfade_sec applies to layout 'sequence' only")
        if self.analyze_input is not None and not self.analyze:
            raise ValueError("analyze_input applies only together with analyze")
        if self.tempo_candidate is not None and "tempo" not in self.analyze:
            raise ValueError("tempo_candidate applies only with 'tempo' in analyze")
        if self.tempo_bpm is not None and "tempo" in self.analyze:
            raise ValueError("tempo_bpm and 'tempo' in analyze exclude each other; pass one")
        return self


@dataclass
class _Input:
    index: int
    kind: project.RefKind
    path: Path
    name: str | None
    buffer: audio_io.AudioBuffer | None = None


def _classify(args: CreateArgs) -> list[_Input]:
    out: list[_Input] = []
    for index, item in enumerate(args.inputs):
        kind, path = project.reference_kind(CREATE, item.path)
        if kind == "project":
            raise ToolError(
                f"{CREATE}: inputs[{index}] {path.name} is a project file. Pass audio or .mid "
                "files; edit an existing project with project_edit."
            )
        buffer = audio_io.load_audio(CREATE, str(path)) if kind == "audio" else None
        out.append(_Input(index, kind, path, item.name, buffer))
    return out


def _analyzed(args: CreateArgs, inputs: list[_Input]) -> _Input | None:
    if not args.analyze:
        return None
    if args.analyze_input is None:
        found = next((i for i in inputs if i.kind == "audio"), None)
        if found is None:
            raise ToolError(
                f"{CREATE}: analyze needs an audio input and every input is a .mid file. Add "
                "an audio input, or drop analyze."
            )
        return found
    if args.analyze_input >= len(inputs) or inputs[args.analyze_input].kind != "audio":
        raise ToolError(
            f"{CREATE}: analyze_input {args.analyze_input} does not name an audio input. Pass "
            "the index of an audio entry of 'inputs'."
        )
    return inputs[args.analyze_input]


def _require_conversions(inputs: list[_Input], args: CreateArgs) -> None:
    """Refuse before any analysis when placing the inputs needs a missing entry."""
    if args.layout == "sequence" and len(inputs) > 1:
        project_entry(CREATE, "midi_events", "layout 'sequence'", libsonare.Project())


def _smf_seconds(path: Path) -> float:
    """The length of a .mid file in seconds on its own tempo map (last event)."""
    scratch = libsonare.Project()
    scratch.import_smf(path.read_bytes())
    read_events = project_entry(CREATE, "midi_events", "layout 'sequence'", scratch)
    end = max(
        (
            c.start_ppq + e.ppq - c.source_offset_ppq
            for c in scratch.clips()
            for e in read_events(c.id)
        ),
        default=0.0,
    )
    return project.ppq_to_seconds_fn(scratch)(end)


def _starts_sec(args: CreateArgs, inputs: list[_Input]) -> list[float]:
    if args.layout == "overlay" or len(inputs) == 1:
        return [0.0] * len(inputs)
    lengths = [i.buffer.duration if i.buffer is not None else _smf_seconds(i.path) for i in inputs]
    fade = args.crossfade_sec or 0.0
    for a, b, la, lb in zip(inputs, inputs[1:], lengths, lengths[1:], strict=False):
        if fade >= min(la, lb):
            raise ToolError(
                f"{CREATE}: crossfade_sec {fade:g} is not shorter than inputs[{a.index}] and "
                f"inputs[{b.index}] (the shorter is {min(la, lb):.3f} s). Pass a smaller one."
            )
    starts = [0.0]
    for length in lengths[:-1]:
        starts.append(starts[-1] + length - fade)
    return starts


def _shifted(segments: Sequence[dict[str, Any]], offset_ppq: float) -> list[dict[str, Any]]:
    """A tempo map moved later by ``offset_ppq``; its first tempo also covers the gap."""
    if offset_ppq == 0 or not segments:
        return [dict(s) for s in segments]
    rest = [{**s, "start_ppq": float(s["start_ppq"]) + offset_ppq} for s in segments[1:]]
    return [dict(segments[0]), *rest]


def _derived(
    arg: str, kind: str, path: Path, confidence: dict[str, float], overridden: list[str]
) -> dict[str, Any]:
    return {
        "argument": arg,
        "kind": kind,
        "path": str(path),
        "confidence": {k: _r(v) for k, v in confidence.items()},
        "overridden": overridden,
    }


def _annotate_from(
    p: libsonare.Project, sheet: leadsheet.Leadsheet, wanted: list[Component], offset_ppq: float
) -> None:
    def spans(rows: Sequence[dict[str, Any]]) -> list[dict[str, Any]]:
        return [
            {**r, "start_ppq": r["start_ppq"] + offset_ppq, "end_ppq": r["end_ppq"] + offset_ppq}
            for r in rows
        ]

    if "key" in wanted:
        p.annotate_keys(
            [
                {
                    "start_ppq": r["start_ppq"],
                    "end_ppq": r["end_ppq"],
                    "tonic_pc": r["tonic_pc"],
                    "mode": r["mode"],
                }
                for r in spans(sheet.key_segments)
            ]
        )
    if "chords" in wanted:
        rows = []
        for r in spans(sheet.chord_segments):
            chord = libsonare.Chord(
                root=libsonare.PitchClass(int(r["root_pc"])),
                quality=r["quality"],
                start_sec=r["start_sec"],
                end_sec=r["end_sec"],
                confidence=r["confidence"],
            )
            rows.append(
                {
                    "start_ppq": r["start_ppq"],
                    "end_ppq": r["end_ppq"],
                    **libsonare.chord_symbol_from_analysis(chord),
                }
            )
        p.annotate_chords(rows)
    if "sections" in wanted:
        annotate = project_entry(CREATE, "annotate_sections", "section annotations from analyze", p)
        annotate(
            [
                {"start_ppq": r["start_ppq"], "end_ppq": r["end_ppq"], "label": r["label"]}
                for r in spans(sheet.section_segments)
            ]
        )


def _create_blocking(args: CreateArgs) -> dict[str, Any]:
    inputs = _classify(args)
    check_output_name(CREATE, args.output)
    analyzed = _analyzed(args, inputs)
    _require_conversions(inputs, args)
    first_audio = next((i for i in inputs if i.buffer is not None), None)
    rate = args.sample_rate or (
        first_audio.buffer.sample_rate
        if first_audio is not None and first_audio.buffer
        else DEFAULT_SAMPLE_RATE
    )
    loaded = project.new_project(rate)
    p = loaded.project
    warnings: list[str] = []
    derived: list[dict[str, Any]] = []
    starts = _starts_sec(args, inputs)
    sheet: leadsheet.Leadsheet | None = None
    offset_ppq = 0.0
    if analyzed is not None:
        sheet = leadsheet.derive_leadsheet(
            CREATE, str(analyzed.path), args.analyze, tempo_candidate=args.tempo_candidate or 0
        )
        warnings += sheet.warnings
        derived.append(
            _derived(
                f"inputs[{analyzed.index}]", "audio", analyzed.path, dict(sheet.confidence), []
            )
        )
    if args.tempo_bpm is not None:
        p.set_tempo_segments([{"start_ppq": 0.0, "bpm": args.tempo_bpm}])
    elif sheet is not None and sheet.tempo_segments:
        assert analyzed is not None
        start_sec = starts[analyzed.index]
        first_bpm = float(sheet.tempo_segments[0]["tempo_bpm"])
        offset_ppq = project.seconds_to_ppq_fn([{"start_ppq": 0.0, "tempo_bpm": first_bpm}])(
            start_sec
        )
        segments = _shifted(sheet.tempo_segments, offset_ppq)
        project.set_tempo_segments_keep_audio(CREATE, p, segments)
    smf = next((i for i in inputs if i.kind == "midi"), None)
    if not p.tempo_segments() and smf is not None:
        smf_sheet = leadsheet.derive_leadsheet(CREATE, str(smf.path), ("tempo", "meter"))
        project.set_tempo_segments_keep_audio(CREATE, p, smf_sheet.tempo_segments)
        if smf_sheet.time_signatures and "meter" not in args.analyze:
            p.set_time_signatures(list(smf_sheet.time_signatures))
        derived.append(_derived(f"inputs[{smf.index}]", "midi", smf.path, {}, []))
    if not p.tempo_segments():
        p.set_tempo_segments([{"start_ppq": 0.0, "bpm": DEFAULT_TEMPO_BPM}])
        warnings.append(
            f"no tempo was given or derived; the project is at {DEFAULT_TEMPO_BPM:g} BPM"
        )
    if sheet is not None and "meter" in args.analyze and sheet.time_signatures:
        p.set_time_signatures(list(sheet.time_signatures))
    sequence = args.layout == "sequence" and len(inputs) > 1
    to_ppq = project.seconds_to_ppq_fn(p)
    fade_ppq: list[tuple[int, float, float]] = []
    for item, start_sec in zip(inputs, starts, strict=True):
        start_ppq = to_ppq(start_sec) if sequence else 0.0
        if item.kind == "audio":
            track = p.add_track("audio", name=item.name or item.path.stem)
            clip = project.add_audio_clip(CREATE, p, track, str(item.path), start_ppq)
            if sequence and args.crossfade_sec:
                fade = to_ppq(start_sec + args.crossfade_sec) - start_ppq
                fade_ppq.append((clip, fade if item.index > 0 else 0.0, fade))
        elif sequence:
            track = project.add_midi_track(p, item.name or item.path.stem)
            project.add_midi_clip_from_smf(CREATE, p, track, str(item.path), start_ppq)
        else:
            project.import_smf_tracks(CREATE, p, str(item.path))
    for clip, fade_in, fade_out in fade_ppq:
        last = clip == fade_ppq[-1][0] and inputs[-1].kind == "audio"
        p.set_clip_fade(
            clip,
            fade_in,
            0.0 if last else fade_out,
            fade_in_curve="equalPower",
            fade_out_curve="equalPower",
        )
    if sheet is not None:
        _annotate_from(p, sheet, args.analyze, offset_ppq)
    summary = project.summary(p)
    warnings += summary.pop("warnings")
    files: list[dict[str, Any]] = []
    stem = project_stem(inputs[0].path)
    if args.dry_run:
        text = f"Would create a project from {len(inputs)} input(s); nothing was written."
    else:
        output = args.output or str(paths.suggest_name(CREATE, stem, AUTO_TAG, PROJECT_EXT))
        written = project.save(CREATE, loaded, output=output, overwrite=args.overwrite)
        files.append(project_file(written))
        text = f"Created {written.name} from {len(inputs)} input(s) ({args.layout})."
    data: dict[str, Any] = {
        "summary": text,
        "project": summary if args.detail == "full" else concise_summary(summary),
        "derived_from": derived,
        "files": files,
        "warnings": warnings,
    }
    if sheet is not None and sheet.tempo_candidates:
        data["tempo_candidates"] = [dict(c) for c in sheet.tempo_candidates]
    return data


async def _create(args: CreateArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = Path(args.inputs[0].path).stem
    return ToolResult(await jobs.run_blocking(_create_blocking, args, ctx=ctx))


def _create_probe(fx: Fixtures) -> dict[str, Any]:
    return {"inputs": [{"path": str(fx.smf_two_tracks)}], "dry_run": True}


# --- project_render -------------------------------------------------------------------------


class RenderInstrument(StrictModel):
    """The instrument one MIDI track plays for this render."""

    track: TrackId | TrackName = Field(
        description="The MIDI track: its id (integer >= 1) or its unique name."
    )
    instrument: Instrument = Field(description="What the track plays in this render.")


class RenderArgs(AudioWriteArgs, DetailArgs):
    """Arguments of project_render."""

    source: str = Field(
        description="A project file (.sonare.json) or a .mid file (rendered through the "
        "General MIDI bank)."
    )
    instruments: list[RenderInstrument] = Field(
        default_factory=list,
        max_length=MAX_OPS,
        description="Instruments for this render only, one entry per MIDI track; the file is "
        "not changed. Other MIDI tracks play the General MIDI bank. A SoundFont applies to "
        "every track that plays one, so all sf2 entries must name the same file.",
    )
    metronome: bool = Field(default=False, description="Mix a metronome click into the render.")
    count_in_bars: int | None = Field(
        default=None, ge=1, le=16, description="Bars of click before the project starts, 1-16."
    )
    range: PpqRange | None = Field(
        default=None,
        description="Keep only this window ({start_ppq, end_ppq}, quarter notes). Default: the "
        "whole timeline.",
    )

    @field_validator("instruments")
    @classmethod
    def _one_each(cls, value: list[RenderInstrument]) -> list[RenderInstrument]:
        tracks = [v.track for v in value]
        if len(set(tracks)) != len(tracks):
            raise ValueError("each track may appear once in instruments")
        return value


def _render_source(args: RenderArgs, *, full: bool) -> project.LoadedProject:
    kind, path = project.reference_kind(RENDER, args.source)
    if kind == "audio":
        raise ToolError(
            f"{RENDER}: {path.name} is already audio. Pass a project file or a .mid file."
        )
    if kind == "project":
        return project.load(RENDER, path, full=full)
    loaded = project.new_project(args.sample_rate or DEFAULT_SAMPLE_RATE)
    project.import_smf_tracks(RENDER, loaded.project, str(path))
    return loaded


def _render_options(args: RenderArgs) -> dict[str, Any]:
    """Further ``Project.bounce`` keywords; refuses the ones this libsonare lacks."""
    options: dict[str, Any] = {}
    if args.metronome:
        project.require_bounce_keyword(RENDER, "metronome", "metronome")
        options["metronome"] = True
    if args.count_in_bars is not None:
        project.require_bounce_keyword(RENDER, "count_in_bars", "count_in_bars")
        options["count_in_bars"] = args.count_in_bars
    for entry in args.instruments:
        spec = entry.instrument
        if isinstance(spec, SynthInstrument) and spec.controller_profile is not None:
            catalog.require_name(
                RENDER,
                "controller profile",
                spec.controller_profile,
                libsonare.controller_profile_names(),
            )
            project.require_bounce_keyword(RENDER, "controller_profile", "controller_profiles")
        if isinstance(spec, SynthInstrument) and spec.articulation is not None:
            project.require_bounce_keyword(RENDER, "articulation", "articulations")
    return options


def _render_track(p: libsonare.Project, ref: int | str) -> libsonare.ProjectTrack:
    tracks = p.tracks()
    found = [t for t in tracks if (t.id if isinstance(ref, int) else t.name) == ref]
    if len(found) != 1:
        what = "track" if not found else f"{len(found)} tracks"
        raise ToolError(
            f"{RENDER}: instruments: {what} '{ref}' "
            + ("does not exist" if not found else "share that name; pass the id")
            + ". Use an id or unique name from project_read list 'tracks'."
        )
    if found[0].kind != "midi":
        raise ToolError(f"{RENDER}: instruments: track '{ref}' is not a MIDI track.")
    return found[0]


def _bind_instruments(
    args: RenderArgs,
    p: libsonare.Project,
    stack: ExitStack,
    options: dict[str, Any],
    warnings: list[str],
) -> dict[int, Any]:
    """Destination -> config for ``args.instruments``; loads the SoundFont and programs.

    Controller profiles and articulations go into ``options`` by destination.
    """
    bound: dict[int, Any] = {}
    fonts = {
        paths.resolve_input(RENDER, e.instrument.sound_font_path)
        for e in args.instruments
        if isinstance(e.instrument, Sf2Instrument)
    }
    if len(fonts) > 1:
        raise ToolError(
            f"{RENDER}: instruments name {len(fonts)} SoundFont files; one render loads one. "
            "Use one .sf2 file for every sf2 entry."
        )
    if fonts:
        p.load_sound_font(next(iter(fonts)).read_bytes())
        warnings.append("the SoundFont also voices every MIDI track without an instrument")
    for entry in args.instruments:
        track = _render_track(p, entry.track)
        spec = entry.instrument
        if isinstance(spec, Sf2Instrument) and spec.program is not None:
            for clip in p.clips():
                if clip.track_id == track.id and clip.source_kind == "midi":
                    p.set_program(
                        clip.id, spec.program, bank_msb=spec.bank_msb, bank_lsb=spec.bank_lsb
                    )
        destination = track.midi_destination_id
        bound[destination] = instrument_config(RENDER, spec, stack)
        if isinstance(spec, SynthInstrument) and spec.controller_profile is not None:
            options.setdefault("controller_profiles", []).append(
                (destination, spec.controller_profile)
            )
        if isinstance(spec, SynthInstrument) and spec.articulation is not None:
            options.setdefault("articulations", []).append((destination, spec.articulation))
    return bound


def _check_not_a_source(args: RenderArgs, p: libsonare.Project) -> None:
    if args.output is None:
        return
    target = os.path.realpath(paths.expand(RENDER, args.output))
    for source in p.sources():
        if source.kind == "audio" and source.name_or_uri:
            uri = os.path.realpath(paths.expand(RENDER, source.name_or_uri))
            if uri == target:
                raise ToolError(
                    f"{RENDER}: output {args.output} is source {source.id} of the project. "
                    "Write the render to another file."
                )


def _render_blocking(args: RenderArgs, ctx: ToolContext) -> dict[str, Any]:
    report = jobs.thread_progress(ctx)
    options = _render_options(args)
    loaded = _render_source(args, full=not args.dry_run)
    p = loaded.project
    _check_not_a_source(args, p)
    origin = Path(args.source)
    stem = project_stem(origin)
    tag = audio_write.output_tag(RENDER)
    rate = round(p.sample_rate)
    warnings = list(loaded.warnings)
    tracks = p.tracks()
    if tracks and all(t.mute for t in tracks):
        warnings.append("every track is muted, so the render is silent")
    if args.dry_run:
        if not p.clips():
            project.bounce(RENDER, loaded)
        frames = project.render_frames(p, None, args.count_in_bars)
        audio_io.check_output_size(
            RENDER, "the render", frames, project.RENDER_CHANNELS, project.RENDER_FIX
        )
        entry = audio_write.plan_audio_output(
            RENDER,
            args,
            sample_rate=rate,
            channels=project.RENDER_CHANNELS,
            frames=frames,
            source=None,
            stem=stem,
            tag=tag,
        )
        warnings += entry.pop("warnings")
        return {
            "summary": f"Would render {origin.name} to {entry['path']}.",
            "files": [entry],
            "warnings": warnings,
        }
    report(0.1, "render")
    with ExitStack() as stack:
        instruments = _bind_instruments(args, p, stack, options, warnings)
        try:
            audio = project.bounce(RENDER, loaded, instruments=instruments, options=options)
        except libsonare.SonareError as exc:
            raise ToolError(
                library_message(
                    RENDER,
                    exc,
                    args.model_dump(exclude_none=True),
                    fix="Check the instruments and their patch fields.",
                )
            ) from exc
    if args.range is not None:
        sec = project.ppq_to_seconds_fn(p)
        first, last = (round(sec(x) * rate) for x in (args.range.start_ppq, args.range.end_ppq))
        if first >= audio.shape[0]:
            raise ToolError(
                f"{RENDER}: range starts at {sec(args.range.start_ppq):.3f} s, after the end of "
                f"the render ({audio.shape[0] / rate:.3f} s). Pass an earlier start_ppq."
            )
        audio = audio[first:last]
    channels = np.ascontiguousarray(audio.T, dtype=np.float32)
    report(0.8, "encode")
    entry = audio_write.write_audio_output(
        RENDER, args, channels, rate, source=None, stem=stem, tag=tag, warnings=warnings
    )
    peak = float(np.max(np.abs(channels), initial=0.0))
    return {
        "summary": f"Rendered {origin.name} to {entry['path']}.",
        "duration_sec": _r(channels.shape[1] / rate),
        "peak_dbfs": _r(20 * np.log10(peak), 2) if peak > 0 else None,
        "files": [entry],
        "warnings": warnings,
    }


async def _render(args: RenderArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = project_stem(Path(args.source))
    return ToolResult(await jobs.run_blocking(_render_blocking, args, ctx, ctx=ctx))


def _render_probe(fx: Fixtures) -> dict[str, Any]:
    return {"source": str(fx.project_song), "dry_run": True}


# --- registry -------------------------------------------------------------------------------


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=CREATE,
            title="Create a project from audio and MIDI files",
            description=(
                "Creates a project file (.sonare.json): the workspace that carries one song "
                "between tools. Each audio input becomes an audio track, each .mid input its "
                "tracks; 'overlay' starts all inputs together, 'sequence' plays them in turn "
                "with an optional crossfade. 'analyze' derives tempo, meter, key, chords and "
                "sections from an audio input into the project's tempo map and annotations, and "
                "the response lists the tempo candidates. Without 'analyze' the tempo map and "
                "meter come from the first .mid input; every .mid input adds its tracks under "
                "the project's maps. Use it as the first step of arranging, "
                "mixing or rendering a song. Do not use it to edit an existing project "
                "(project_edit). Example: "
                '{"inputs": [{"path": "song.wav"}], "analyze": ["tempo", "key", "chords"]}.'
            ),
            input_model=CreateArgs,
            handler=_create,
            read_only=False,
            truncatable=("project.clips", "project.tracks"),
            budget_probe=_create_probe,
        ),
        ToolDef(
            name=READ,
            title="Read a project",
            description=(
                "Reads a project file: tracks (gain, pan, mute, solo, instrument), clips "
                "(positions in PPQ with their seconds), sources (path, resolved, hash match, "
                "orphan), tempo map, time signatures, markers and annotations. 'list' returns "
                "one list paged by offset and limit. Use it to find track, clip and source ids "
                "before project_edit, or to see where a section lies in seconds. Do not use it "
                "to read notes (midi_read). Example: "
                '{"path": "song.sonare.json", "list": "clips", "limit": 50}.'
            ),
            input_model=ReadArgs,
            handler=_read,
            read_only=True,
            truncatable=tuple(_READ_LISTS),
            budget_probe=_read_probe,
        ),
        ToolDef(
            name=RENDER,
            title="Render a project or MIDI file to audio",
            description=(
                "Renders a project file, or a .mid file through the General MIDI bank, to a "
                "stereo audio file. 'instruments' plays chosen MIDI tracks through a synth "
                "preset or patch, the built-in oscillator synth, a SoundFont program or a "
                "sampler built from audio files, for this render only; other MIDI tracks play "
                "the General MIDI bank. A render that plays the General MIDI bank or a SoundFont "
                f"ends a fixed {project.SF2_TAIL_SEC:g} s after the last clip, so a longer release "
                "is cut. 'range' keeps one window in quarter notes. Use it to "
                "hear a project, or before audio_master and the audio_ measuring tools. It "
                "does not master (audio_master). Example: "
                '{"source": "song.sonare.json", "instruments": [{"track": "bass", '
                '"instrument": {"kind": "synth", "preset": "subBass"}}], "format": "wav"}.'
            ),
            input_model=RenderArgs,
            handler=_render,
            read_only=False,
            truncatable=(),
            budget_probe=_render_probe,
        ),
    ]
