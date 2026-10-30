"""Generation tool: midi_compose.

Thin surface over libcantus generators. Every part is seeded (same arguments and seed give
byte-identical files), written in quarter-note beats, and returned as a score with its key
and chord labels; the .mid and a ``.score.json`` beside it are written together. Keys and
timelines reach libcantus as resolved data / real ChordTimeline objects, never callbacks.
``backing`` chains progression, voicing, bass and drums with styles derived from the
progression style.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Literal

from pydantic import Field, model_validator

from ..core import jobs
from ..core.catalog import DRUM_STYLES, cantus, list_entries, require_name
from ..core.errors import ToolError
from ..core.schema import (
    DETAIL_FIELD,
    Detail,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.score import (
    DEFAULT_VELOCITY,
    SOURCE_HELP,
    ChordLabel,
    Score,
    SymbolicWriteArgs,
    TempoPoint,
    TimeSignature,
    Track,
    chords_to_segments,
    load_source,
    notes_from_events,
    spans_to_segments,
    write_score_outputs,
)

SourceArg = str | dict[str, Any] | list[dict[str, Any]]

MAX_SEED = 0xFFFFFFFF
MAX_BARS = 128
TS_PATTERN = r"^([1-9]|[1-5][0-9]|6[0-4])/(1|2|4|8|16|32|64)$"
PARTS = (
    "progression",
    "bass",
    "drums",
    "counter_melody",
    "melody",
    "motif",
    "rhythm",
    "harmonize",
    "voicing",
    "backing",
)
VOICING_STYLES = ("smooth", "close", "drop2", "drop3", "shell", "rootless")
COUNTER_STYLES = ("strict", "pop")
CONTOURS = ("arch", "ascending", "descending", "wave")
REHARMONIZE = ("diatonic", "secondaryDominant", "borrowed")
# Backing: progression style -> (drum style, bass style).
BACKING_STYLES = {
    "minimal": ("standard", "root"),
    "dance": ("house", "rootFifth"),
    "idol": ("synthpop", "pop"),
    "rock": ("standard", "rootFifth"),
}
DEFAULT_PROGRESSION_STYLE = "minimal"
DEFAULT_DRUM_STYLE = "standard"
DEFAULT_BASS_STYLE = "root"
DRUM_SECTION = "verse"
CHORD_VELOCITY = 80
CHORD_OCTAVE = 4
BASS_PROGRAM = 33
LEAD_PROGRAM = 0
COUNTER_PROGRAM = 40
DRUM_CHANNEL = 10

_PART_TABLE = (
    "Inputs per part: progression {key, style, bars}; bass {chords, style}; drums {style, "
    "bars}; counter_melody {melody, chords?}; melody {melody? as the reference}; motif {key, "
    "bars, style = contour}; rhythm {ts, bars}; harmonize {melody}; voicing {chords, style}; "
    "backing {key, style, bars}."
)
_STYLE_TABLE = (
    "Style per part: progression and backing take a progression style (minimal, dance, "
    "idol, rock); bass takes root, rootFifth, pop, walking or arpeggio; drums takes standard, "
    "funk, shuffle, bossa, trap, halftime, breakbeat, house or synthpop; voicing takes smooth, "
    "close, drop2, drop3, shell or rootless; motif takes arch, ascending, descending or wave; "
    "counter_melody takes strict or pop; harmonize takes diatonic, secondaryDominant or "
    "borrowed (reharmonization). melody and rhythm take none. Defaults: progression "
    "minimal, bass root, drums standard, voicing close, backing minimal."
)


class MidiComposeInput(SymbolicWriteArgs):
    """Arguments of midi_compose."""

    part: Literal[*PARTS] = Field(  # type: ignore[valid-type]
        description="What to generate: " + ", ".join(PARTS) + ". " + _PART_TABLE
    )
    key: str = Field(
        default="C major",
        min_length=1,
        description="Key such as 'C major', 'A minor', 'D dorian'. For counter_melody and "
        "harmonize it defaults to the key of the given melody source (harmonize infers it "
        "when neither is given).",
    )
    bars: int = Field(
        default=4,
        ge=1,
        le=MAX_BARS,
        description="Length in bars (1-128). Ignored by bass and voicing (the chords set "
        "the length), counter_melody and harmonize (the melody does).",
    )
    ts: str = Field(
        default="4/4",
        pattern=TS_PATTERN,
        description="Time signature such as '4/4' or '3/4'. drums accepts only 4/4.",
    )
    bpm: float = Field(
        default=120.0,
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Tempo in quarter notes per minute, written into the score (default 120).",
    )
    style: str | None = Field(default=None, description=_STYLE_TABLE)
    seed: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Random seed 0-4294967295; the same arguments and seed give identical "
        "files (default 0).",
    )
    chords: list[ChordLabel] | str | dict[str, Any] | None = Field(
        default=None,
        description="Chords for bass and voicing (required there) and optionally "
        "counter_melody: a list of {symbol, startBeat, endBeat}, or a score (.json path or "
        "inline score) whose chords are used.",
    )
    melody: SourceArg | None = Field(
        default=None,
        description="Melody for counter_melody and harmonize (required there) and "
        "optionally melody (as the reference to derive from). " + SOURCE_HELP + " The "
        "first non-drum track with notes is used.",
    )
    detail: Detail = DETAIL_FIELD

    @model_validator(mode="after")
    def _inputs(self) -> MidiComposeInput:
        part = self.part
        if part in ("bass", "voicing") and self.chords is None:
            raise ToolError(
                f"midi_compose: part '{part}' needs 'chords' (a list of {{symbol, startBeat, "
                "endBeat}} or a score with chords). Pass them, or use part 'backing' to "
                "generate everything."
            )
        if part in ("counter_melody", "harmonize") and self.melody is None:
            raise ToolError(
                f"midi_compose: part '{part}' needs 'melody' (a MIDI file, score JSON or note "
                "array). Pass it, or use part 'melody' or 'motif' to generate one."
            )
        if self.chords is not None and part not in ("bass", "voicing", "counter_melody"):
            raise ToolError(
                f"midi_compose: 'chords' is not used by part '{part}'. Drop it; it applies to "
                "bass, voicing and counter_melody."
            )
        if self.melody is not None and part not in ("counter_melody", "harmonize", "melody"):
            raise ToolError(
                f"midi_compose: 'melody' is not used by part '{part}'. Drop it; it applies to "
                "counter_melody, harmonize and melody."
            )
        if self.style is not None and part in ("melody", "rhythm"):
            raise ToolError(f"midi_compose: part '{part}' has no styles. Drop 'style'.")
        return self


# --- helpers --------------------------------------------------------------------------------


def _lib_error(exc: Exception) -> ToolError:
    return ToolError(
        f"midi_compose: libcantus rejected the request ({exc}). Check the key, time "
        "signature, style and inputs."
    )


def _meter(text: str) -> dict[str, int]:
    num, den = text.split("/")
    return {"numerator": int(num), "denominator": int(den)}


def _bar_beats(ts: dict[str, int]) -> float:
    return ts["numerator"] * 4.0 / ts["denominator"]


def _resolve_key(text: str) -> dict[str, Any]:
    lib = cantus()
    try:
        return lib.resolve_key(text)
    except lib.CantusError as exc:
        raise ToolError(
            f"midi_compose: key '{text}' is not a key name ({exc}). Write it like 'C major', "
            "'A minor', 'D dorian' or 'F# harmonicMinor'."
        ) from exc


def _key_name(resolved: dict[str, Any]) -> str:
    """A key name such as 'C major' from resolved key data."""
    lib = cantus()
    variant = resolved["variant"]
    modes = {
        "major": "major",
        "natural": "minor",
        "harmonic": "harmonic minor",
        "melodic": "melodic minor",
    }
    mode = modes.get(variant)
    if mode is None:
        mask = resolved["scale"]["modeMask12"]
        mode = next(
            (n for n in lib.NAMED_SCALES if lib.scale_by_name(n, 0)["modeMask12"] == mask),
            "modal",
        )
    return f"{lib.format_note(resolved['tonic'])} {mode}"


def _symbol(chord: dict[str, Any]) -> str:
    return str(cantus().format_chord_symbol(chord))


def _gen_ctx(args: MidiComposeInput) -> dict[str, Any]:
    return {"seed": args.seed, "bpm": args.bpm}


def _label_rows(segments: list[dict[str, Any]]) -> list[ChordLabel]:
    return [
        ChordLabel(symbol=_symbol(s["chord"]), start_beat=s["startBeat"], end_beat=s["endBeat"])
        for s in segments
        if s["endBeat"] > s["startBeat"]
    ]


def _chord_track(
    segments: list[dict[str, Any]], style: str, key: dict[str, Any]
) -> list[dict[str, Any]]:
    """Block-chord note events for the segments in the given voicing style."""
    lib = cantus()
    chords = [s["chord"] for s in segments]
    try:
        if style == "smooth":
            voiced = lib.voice_progression(chords, key=key)
        else:
            voiced = [lib.voice_chord_styled(c, style=style, octave=CHORD_OCTAVE) for c in chords]
    except lib.CantusError as exc:
        raise _lib_error(exc) from exc
    return [
        {
            "pitch": pitch,
            "startBeat": seg["startBeat"],
            "durationBeat": seg["endBeat"] - seg["startBeat"],
            "velocity": CHORD_VELOCITY,
        }
        for seg, pitches in zip(segments, voiced, strict=True)
        if seg["endBeat"] > seg["startBeat"]
        for pitch in pitches
    ]


def _track(name: str, channel: int, program: int, events: list[dict[str, Any]]) -> Track:
    return Track(name=name, channel=channel, program=program, notes=notes_from_events(events))


def _lead_events(tool: str, source: SourceArg | Score, what: str) -> tuple[list[dict], Score]:
    """Notes of the first non-drum track with notes, as libcantus NoteEvents."""
    score = load_source(tool, source)
    for track in score.tracks:
        if not track.is_drum and track.notes:
            rows = sorted(track.notes, key=lambda n: (n.start_beat, n.pitch))
            return (
                [
                    {"pitch": n.pitch, "startBeat": n.start_beat, "durationBeat": n.duration_beat}
                    for n in rows
                ],
                score,
            )
    raise ToolError(
        f"{tool}: the {what} source has no notes outside drum tracks. Pass a score with a "
        "pitched track."
    )


def _given_segments(tool: str, chords: Any) -> tuple[list[dict[str, Any]], str]:
    """Chord segments from chord labels or a score's chords, plus a stem."""
    if isinstance(chords, list):
        return chords_to_segments(tool, sorted(chords, key=lambda c: c.start_beat)), "compose"
    score = load_source(tool, chords)
    if not score.chords:
        raise ToolError(
            f"{tool}: the 'chords' source has no chord labels. Pass a list of {{symbol, "
            "startBeat, endBeat}} or a score that carries chords."
        )
    stem = Path(chords).stem if isinstance(chords, str) else "compose"
    labels = sorted(score.chords, key=lambda c: c.start_beat)
    return chords_to_segments(tool, labels), stem


def _style_for(args: MidiComposeInput, kind: str, valid: Any, default: str) -> str:
    if args.style is None:
        return default
    return require_name("midi_compose", kind, args.style, list(valid))


def _progression_styles() -> list[str]:
    return [e["name"] for e in list_entries("progression_styles")]


# --- generation -----------------------------------------------------------------------------


class _Piece:
    """The score being assembled plus what the summary reports."""

    def __init__(self, args: MidiComposeInput, key_text: str, ts: dict[str, int]) -> None:
        self.args = args
        self.key = key_text
        self.ts = ts
        self.tracks: list[Track] = []
        self.chords: list[ChordLabel] = []
        self.warnings: list[str] = []
        self.stem = "compose"

    def score(self) -> Score:
        return Score(
            tempo=[TempoPoint(start_beat=0.0, bpm=self.args.bpm)],
            time_signatures=[TimeSignature.model_validate({"start_beat": 0.0, **self.ts})],
            key=self.key,
            tracks=self.tracks,
            chords=self.chords or None,
        )


def _progression_segments(
    args: MidiComposeInput, key: dict[str, Any], ts: dict[str, int], style: str
) -> list[dict[str, Any]]:
    lib = cantus()
    try:
        spans = lib.generate_progression(
            {"key": key, "style": style, "bars": args.bars, "ts": ts, "ctx": _gen_ctx(args)}
        )
    except lib.CantusError as exc:
        raise _lib_error(exc) from exc
    return spans_to_segments(spans, args.bars * _bar_beats(ts))


def _bass_events(
    args: MidiComposeInput,
    segments: list[dict[str, Any]],
    key: dict[str, Any],
    ts: dict[str, int],
    style: str,
) -> list[dict[str, Any]]:
    lib = cantus()
    try:
        return list(
            lib.generate_bass_line(
                {
                    "segments": segments,
                    "key": key,
                    "ts": ts,
                    "style": style,
                    "ctx": _gen_ctx(args),
                }
            )
        )
    except lib.CantusError as exc:
        raise _lib_error(exc) from exc


def _drum_events(args: MidiComposeInput, ts: dict[str, int], style: str) -> list[dict[str, Any]]:
    lib = cantus()
    if ts != {"numerator": 4, "denominator": 4}:
        raise ToolError(
            f"midi_compose: drums are written for 4/4 only (received {args.ts}). Use ts "
            "'4/4' or part 'rhythm' for other meters."
        )
    try:
        return list(
            lib.generate_drums(
                {
                    "bars": args.bars,
                    "style": style,
                    "section": DRUM_SECTION,
                    "ts": ts,
                    "ctx": _gen_ctx(args),
                }
            )
        )
    except lib.CantusError as exc:
        raise _lib_error(exc) from exc


def _timeline_for(segments: list[dict[str, Any]], total: float) -> Any:
    """A real ChordTimeline from chord segments (ChordSpans carry no end beat)."""
    lib = cantus()
    spans = []
    for seg in segments:
        chord = seg["chord"]
        span: dict[str, Any] = {
            "startBeat": seg["startBeat"],
            "rootPc": chord["rootPc"],
            "quality": chord["quality"],
        }
        if chord.get("bassPc") is not None:
            span["bassPc"] = chord["bassPc"]
        spans.append(span)
    return lib.chord_timeline_from_chords(spans, total)


def _compose_sync(args: MidiComposeInput, ctx: ToolContext) -> tuple[Score, _Piece, str]:
    tool = ctx.tool
    lib = cantus()
    report = jobs.thread_progress(ctx)
    part = args.part
    ts = _meter(args.ts)
    key_explicit = "key" in args.model_fields_set
    piece = _Piece(args, args.key, ts)
    report(0.1, "preparing")

    if part == "bass" or part == "voicing":
        segments, piece.stem = _given_segments(tool, args.chords)
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        piece.chords = _label_rows(segments)
        if part == "bass":
            style = _style_for(args, "bass style", lib.BASS_STYLES, DEFAULT_BASS_STYLE)
            events = _bass_events(args, segments, key, ts, style)
            piece.tracks.append(_track("bass", 2, BASS_PROGRAM, events))
        else:
            style = _style_for(args, "voicing style", VOICING_STYLES, "close")
            piece.tracks.append(
                _track("chords", 1, LEAD_PROGRAM, _chord_track(segments, style, key))
            )

    elif part in ("progression", "backing"):
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        prog_style = _style_for(
            args, "progression style", _progression_styles(), DEFAULT_PROGRESSION_STYLE
        )
        segments = _progression_segments(args, key, ts, prog_style)
        piece.chords = _label_rows(segments)
        voicing = "smooth" if part == "progression" else "close"
        piece.tracks.append(_track("chords", 1, LEAD_PROGRAM, _chord_track(segments, voicing, key)))
        if part == "backing":
            report(0.5, "bass and drums")
            drum_style, bass_style = BACKING_STYLES.get(
                prog_style, (DEFAULT_DRUM_STYLE, DEFAULT_BASS_STYLE)
            )
            piece.tracks.append(
                _track("bass", 2, BASS_PROGRAM, _bass_events(args, segments, key, ts, bass_style))
            )
            piece.tracks.append(
                _track("drums", DRUM_CHANNEL, 0, _drum_events(args, ts, drum_style))
            )
            piece.warnings.append(
                f"backing styles from '{prog_style}': drums {drum_style}, bass {bass_style}."
            )

    elif part == "drums":
        style = _style_for(args, "drum style", DRUM_STYLES, DEFAULT_DRUM_STYLE)
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        piece.tracks.append(_track("drums", DRUM_CHANNEL, 0, _drum_events(args, ts, style)))

    elif part == "motif":
        style = _style_for(args, "motif contour", CONTOURS, "arch")
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        try:
            cell = lib.generate_motif(
                {
                    "key": key,
                    "bars": args.bars,
                    "ts": ts,
                    "contour": style,
                    "ctx": _gen_ctx(args),
                }
            )
            events = lib.motif_to_note_events(cell)
        except lib.CantusError as exc:
            raise _lib_error(exc) from exc
        piece.tracks.append(_track("motif", 1, LEAD_PROGRAM, list(events)))

    elif part == "rhythm":
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        pc = int(key["scale"]["rootPc"])
        pitch = 60 + pc if pc < 6 else 48 + pc
        try:
            rhythm = lib.generate_rhythm(ts, bars=args.bars, ctx=_gen_ctx(args))
            events = lib.rhythm_to_note_events(rhythm, pitch)
        except lib.CantusError as exc:
            raise _lib_error(exc) from exc
        piece.tracks.append(_track("rhythm", 1, LEAD_PROGRAM, list(events)))

    elif part == "melody":
        key = _resolve_key(args.key)
        piece.key = _key_name(key)
        try:
            if args.melody is not None:
                reference_notes, _ = _lead_events(tool, args.melody, "melody")
                piece.stem = Path(args.melody).stem if isinstance(args.melody, str) else "compose"
            else:
                cell = lib.generate_motif(
                    {"key": key, "bars": args.bars, "ts": ts, "ctx": _gen_ctx(args)}
                )
                reference_notes = list(lib.motif_to_note_events(cell))
            reference = lib.analyze_reference(reference_notes, key=key, ts=ts)
            report(0.4, "composition plan")
            plan = lib.derive_composition_plan(reference, key=key, ctx={"seed": args.seed})
            events = lib.generate_melody(plan)
            piece.chords = _label_rows(
                [
                    {"startBeat": s["startBeat"], "endBeat": s["endBeat"], "chord": s["chord"]}
                    for s in lib.plan_timeline(plan).segments
                ]
            )
        except lib.CantusError as exc:
            raise _lib_error(exc) from exc
        piece.tracks.append(_track("melody", 1, LEAD_PROGRAM, list(events)))

    else:  # counter_melody, harmonize
        assert args.melody is not None
        lead, source = _lead_events(tool, args.melody, "melody")
        if isinstance(args.melody, str):
            piece.stem = Path(args.melody).stem
        total = max(n["startBeat"] + n["durationBeat"] for n in lead)
        if key_explicit:
            key_text: str | None = args.key
        else:
            key_text = source.key
        if part == "counter_melody":
            key = _resolve_key(key_text or args.key)
            piece.key = _key_name(key)
            if args.chords is not None:
                segments, _ = _given_segments(tool, args.chords)
            elif source.chords:
                segments = chords_to_segments(
                    tool, sorted(source.chords, key=lambda c: c.start_beat)
                )
            else:
                try:
                    found = lib.chord_timeline_from_notes(lead, key=key, ts=ts)
                except lib.CantusError as exc:
                    raise _lib_error(exc) from exc
                segments = list(found["timeline"].segments)
                piece.warnings.append("no chords given; they were read from the melody.")
            style = _style_for(args, "counter_melody style", COUNTER_STYLES, "")
            report(0.4, "counter melody")
            opts: dict[str, Any] = {
                "melody": lead,
                "timeline": _timeline_for(segments, max(total, segments[-1]["endBeat"])),
                "key": key,
                "ts": ts,
                "ctx": _gen_ctx(args),
            }
            if style:
                opts["profile"] = style
            try:
                events = lib.generate_counter_melody(opts)
            except lib.CantusError as exc:
                raise _lib_error(exc) from exc
            piece.chords = _label_rows(segments)
            piece.tracks.append(_track("melody", 1, LEAD_PROGRAM, _full(lead)))
            piece.tracks.append(_track("counter_melody", 2, COUNTER_PROGRAM, list(events)))
        else:
            reharmonize = _style_for(args, "reharmonization", REHARMONIZE, "")
            opts = {
                "melody": lead,
                "key": _resolve_key(key_text) if key_text else "infer",
                "ts": ts,
                "ctx": {"seed": args.seed},
            }
            if reharmonize:
                opts["reharmonize"] = reharmonize
            try:
                result = lib.harmonize_melody(opts)
            except lib.CantusError as exc:
                raise _lib_error(exc) from exc
            key = result["key"]
            piece.key = _key_name(key)
            shift = int(result["transposeSemitones"])
            if shift:
                piece.warnings.append(
                    f"the melody was transposed by {shift:+d} semitones to fit the key."
                )
            segments = spans_to_segments(result["chords"], total)
            piece.chords = _label_rows(segments)
            moved = [{**n, "pitch": min(127, max(0, n["pitch"] + shift))} for n in lead]
            piece.tracks.append(_track("melody", 1, LEAD_PROGRAM, _full(moved)))
            piece.tracks.append(
                _track("chords", 2, LEAD_PROGRAM, _chord_track(segments, "close", key))
            )

    report(0.9, "writing")
    return piece.score(), piece, piece.stem


def _full(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**e, "velocity": DEFAULT_VELOCITY} for e in events]


def _describe(score: Score) -> str:
    return ", ".join(f"{t.name} {len(t.notes)} notes" for t in score.tracks)


async def _compose(args: MidiComposeInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = "compose"
    score, piece, stem = await jobs.run_blocking(_compose_sync, args, ctx, ctx=ctx)
    ctx.stem = stem
    files = await jobs.run_blocking(
        write_score_outputs,
        ctx.tool,
        score,
        args,
        stem=stem,
        tag=args.part.replace("_", "-"),
        both=True,
        ctx=ctx,
    )
    symbols = [c.symbol for c in score.chords or []]
    verb = "Would write" if args.dry_run else "Wrote"
    shown = " ".join(symbols[:16]) + (" ..." if len(symbols) > 16 else "")
    summary = (
        f"{verb} {args.part} in {score.key}, {args.bpm:g} BPM, seed {args.seed}: "
        f"{_describe(score)} ({files[0]['path']})."
    )
    if symbols:
        summary += f" Chords: {shown}."
    data: dict[str, Any] = {
        "summary": summary,
        "part": args.part,
        "key": score.key,
        "seed": args.seed,
        "tracks": [
            {
                "name": t.name,
                "channel": t.channel,
                "program": t.program,
                "is_drum": t.is_drum,
                "notes": len(t.notes),
            }
            for t in score.tracks
        ],
        "chords": [
            {"symbol": c.symbol, "start_beat": c.start_beat, "end_beat": c.end_beat}
            for c in score.chords or []
        ],
        "files": files,
        "end_beat": score.end_beat,
    }
    if piece.warnings:
        data["warnings"] = piece.warnings
    return ToolResult(data)


def _compose_probe(fx: Fixtures) -> dict[str, Any]:
    return {"part": "backing", "bars": MAX_BARS, "style": "idol", "detail": "full", "dry_run": True}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="midi_compose",
            title="Generate chords, bass, drums or melody",
            description=(
                "Generates music from a key, length and seed: a chord progression, voicings, a "
                "bass line, drums, a melody, a motif, a rhythm, a counter-melody to a given "
                "melody, chords for a given melody (harmonize), or a ready backing (chords, bass "
                "and drums in one file). Writes a .mid plus a .score.json beside it; the same "
                "arguments and seed always give identical files. Use it for 'make a chord "
                "progression', 'add a bass line', 'drum pattern' or a quick accompaniment; "
                + _PART_TABLE
                + " Not for changing existing notes (use midi_edit), for analysing chords (use "
                "theory_analyze) or for audio (render with midi_render). Example: "
                '{"part": "backing", "key": "C major", "bars": 8, "style": "idol", "seed": 7}.'
            ),
            input_model=MidiComposeInput,
            handler=_compose,
            read_only=False,
            truncatable=("chords",),
            budget_probe=_compose_probe,
        )
    ]
