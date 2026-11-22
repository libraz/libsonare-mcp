"""Transcription tool: audio_transcribe.

audio_transcribe writes a .mid whose tempo map is the given tempo, a project's (``context``)
or one derived from the audio. Pitch tools work on the mono downmix. Heavy calls run in worker
threads and report progress per stage.
"""

from __future__ import annotations

import functools
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, jobs, leadsheet, paths, project
from ..core.audio_io import (
    AudioBuffer,
)
from ..core.errors import ToolError
from ..core.pitch import note_name
from ..core.response import round_or_none
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

TRANSCRIBE = "audio_transcribe"

MAX_TEMPO_BPM = 1000.0
MAX_QUANTIZE_PPQ = 4.0
TRANSCRIPTION_TRACK = "transcription"

NAMING_ALLOW: dict[str, str] = {}


# --- audio_transcribe -----------------------------------------------------------------------


class TranscribeArgs(DetailArgs):
    """Arguments of audio_transcribe."""

    path: str = Field(description="Input audio file path.")
    polyphonic: bool = Field(
        default=False,
        description=(
            "Track several simultaneous notes (slower; for chords and piano). The default "
            "follows a single melodic line."
        ),
    )
    context: str | None = Field(
        default=None,
        description=(
            "A project file (.sonare.json) whose tempo map and time signatures the .mid is "
            "written with, so it lines up with the project. Excludes tempo_bpm."
        ),
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=MAX_TEMPO_BPM,
        description=(
            "A constant tempo for the .mid (quarter notes per minute). Default: the "
            "context's tempo map, else one derived from the audio."
        ),
    )
    quantize_ppq: float | None = Field(
        default=None,
        gt=0,
        le=MAX_QUANTIZE_PPQ,
        description="Snap notes to this grid in quarter notes (0.25 = sixteenths). Default: off.",
    )
    range: TimeRange | None = Field(
        default=None,
        description=(
            "Only transcribe this window ({start_sec, end_sec}, in seconds); notes keep the "
            "file's own times. Omit for the whole file."
        ),
    )
    output: str | None = Field(
        default=None,
        description="The .mid file to write. Default: '<input stem>.transcribe.mid'.",
    )
    overwrite: bool = Field(default=False, description="Replace an existing 'output' file.")
    dry_run: bool = Field(default=False, description="Report the output path; write nothing.")

    @model_validator(mode="after")
    def _check(self) -> TranscribeArgs:
        if self.context is not None and self.tempo_bpm is not None:
            raise ValueError("context and tempo_bpm exclude each other; pass one")
        if self.output is not None and not self.output.lower().endswith(".mid"):
            raise ValueError("output must end in .mid")
        return self


def _tempo_map(args: TranscribeArgs) -> tuple[list[dict[str, Any]], list[dict[str, Any]], str]:
    """Tempo segments, time signatures and where they came from."""
    if args.context is not None:
        kind, path = project.reference_kind(TRANSCRIBE, args.context)
        if kind != "project":
            raise ToolError(
                f"{TRANSCRIBE}: context {path.name} is not a project file. Pass a .sonare.json "
                "(project_create makes one), or pass tempo_bpm."
            )
        sheet = leadsheet.derive_leadsheet(TRANSCRIBE, str(path), ("tempo", "meter"))
        return (
            [dict(s) for s in sheet.tempo_segments],
            [dict(s) for s in sheet.time_signatures],
            ("context"),
        )
    if args.tempo_bpm is not None:
        return [{"start_ppq": 0.0, "tempo_bpm": args.tempo_bpm}], [], "given"
    sheet = leadsheet.derive_leadsheet(TRANSCRIBE, args.path, ("tempo",))
    return [dict(s) for s in sheet.tempo_segments], [], "derived"


def _write_smf(data: bytes, tmp: Path) -> None:
    tmp.write_bytes(data)


def _transcribe_blocking(
    args: TranscribeArgs, buffer: AudioBuffer, ctx: ToolContext
) -> tuple[bytes, list[dict[str, Any]], str, list[str]]:
    report = jobs.thread_progress(ctx)
    segments, meters, origin = _tempo_map(args)
    sr = buffer.sample_rate
    scratch = libsonare.Project()
    scratch.set_sample_rate(sr)
    warnings = project.set_tempo_segments_keep_audio(TRANSCRIBE, scratch, segments)
    if meters:
        scratch.set_time_signatures(meters)
    track = project.add_midi_track(scratch, TRANSCRIPTION_TRACK)
    start = audio_io.window_offset(buffer)
    # Leading silence keeps the notes on the file's timeline.
    samples = np.concatenate([np.zeros(round(start * sr), dtype=np.float32), buffer.mono()])
    fastest = max(max(s["tempo_bpm"], s.get("end_tempo_bpm", 0.0)) for s in segments)
    # An upper bound on the length in PPQ; the exported file ends at its last event.
    length_ppq = len(samples) / sr * fastest / 60.0 + 1.0
    clip = scratch.add_clip(track, 0.0, length_ppq, is_midi=True)
    report(0.3, "transcribe")
    if args.tempo_bpm is not None:
        # A constant tempo needs no tempo map; the transcriber places notes on it directly.
        result = libsonare.transcribe(
            samples, sr, tempo_bpm=args.tempo_bpm, polyphonic=args.polyphonic
        )
        scratch.set_midi_events(clip, result.events)
        note_count = result.note_count
    else:
        note_count = scratch.transcribe_to_clip(clip, samples, sr, polyphonic=args.polyphonic)
    if args.quantize_ppq is not None:
        scratch.bake_midi_fx(clip, {"quantizePpq": args.quantize_ppq, "quantizeStrength": 1.0})
    data = scratch.export_smf()
    # A clip without notes exports no MIDI-bearing track for the reader to open.
    targets = libsonare.note_targets_from_smf(data) if note_count else []
    rows = [
        {
            "pitch": round(t.target_midi),
            "name": note_name(round(t.target_midi)),
            "start_sec": round_or_none(t.start_sec, 3),
            "end_sec": round_or_none(t.end_sec, 3),
        }
        for t in targets
    ]
    return data, rows, origin, warnings


async def _transcribe(args: TranscribeArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, TRANSCRIBE, args.path, args.range, warnings, ctx=ctx
    )
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(TRANSCRIBE, buffer)
    audio_io.check_heavy(TRANSCRIBE, buffer)
    audio_io.mono_warning(TRANSCRIBE, buffer, warnings)
    target = paths.resolve_output(
        TRANSCRIBE,
        args.output,
        stem=stem,
        tag=audio_io.output_tag(TRANSCRIBE),
        ext="mid",
        overwrite=args.overwrite,
        reserve=not args.dry_run,
    )
    entry = {"path": str(target.path), "kind": "midi", "format": "mid"}
    if args.dry_run:
        return ToolResult(
            {
                "summary": f"Would transcribe {stem} and write {target.path}.",
                "input": audio_io.input_json(buffer),
                "files": [{**entry, "exists": target.path.exists()}],
                "warnings": warnings,
            }
        )
    await ctx.progress(0.05, "transcribe")
    try:
        data, rows, origin, notes = await jobs.run_blocking(
            _transcribe_blocking, args, buffer, ctx, ctx=ctx
        )
        await ctx.progress(0.9, "write")
        paths.atomic_write(TRANSCRIBE, target, functools.partial(_write_smf, data))
    except BaseException:
        target.release()
        raise
    warnings += notes
    out: dict[str, Any] = {
        "input": audio_io.input_json(buffer),
        "note_count": len(rows),
        "tempo_source": origin,
        "polyphonic": args.polyphonic,
        "notes": rows,
    }
    audio_io.limit_rows(out, args)
    if rows:
        low, high = min(r["pitch"] for r in rows), max(r["pitch"] for r in rows)
        out["summary"] = (
            f"Transcribed {len(rows)} notes from {stem}, {note_name(low)} to "
            f"{note_name(high)}; wrote {target.path}."
        )
    else:
        out["summary"] = f"No notes were found in {stem}; wrote an empty .mid to {target.path}."
        warnings.append(
            "no notes were detected; try polyphonic: true, or check that the audio is pitched"
        )
    if origin == "derived":
        warnings.append(
            "the tempo was derived from the audio and may be off by a factor of 2; pass "
            "tempo_bpm or a context project to fix the grid"
        )
    return ToolResult({**out, "files": [entry], "warnings": warnings})


def _transcribe_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.progression_c), "polyphonic": True, "tempo_bpm": 120.0}


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=TRANSCRIBE,
            title="Transcribe audio to MIDI",
            description=(
                "Converts pitched audio (a melody, a bass line, a piano part) into notes and "
                "writes a Standard MIDI File; the response gives the note count and the first "
                "rows of the note table with their times in seconds. With 'context' (a project "
                "file) the .mid carries that project's tempo map and time signatures, so it "
                "drops onto the project's grid with project_edit 'addMidiClip'; otherwise the "
                "tempo is tempo_bpm or derived from the audio. quantize_ppq snaps the notes. "
                "Use it for 'turn this recording into MIDI' or 'what notes are played here'. "
                "Do not use it for drums or full mixes (the result is unreliable), to read an "
                "existing MIDI file (midi_read) or to measure pitch frame by frame "
                '(audio_pitch). Example: {"path": "melody.wav", "context": '
                '"song.sonare.json", "quantize_ppq": 0.25}.'
            ),
            input_model=TranscribeArgs,
            handler=_transcribe,
            read_only=False,
            truncatable=("notes",),
            budget_probe=_transcribe_probe,
        ),
    ]
