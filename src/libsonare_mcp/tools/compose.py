"""Generation tool: midi_compose.

Thin surface over libcantus generators. Every part is seeded (same arguments and seed give
byte-identical files) and written as a Standard MIDI File. Positions are quarter notes (PPQ).
A ``context`` (audio file, .mid file or project file) supplies tempo, meter, key, chords and
length through ``derive_leadsheet``; explicit arguments win and are named in
``derived_from.overridden``. The file carries the context's tempo map unchanged. Keys and
timelines reach libcantus as resolved data / real ChordTimeline objects, never callbacks.
``backing`` chains progression, voicing, bass and drums with styles derived from the
progression style.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal

import libcantus
import libsonare
from pydantic import Field, model_validator

from ..core import audio_io, jobs, paths
from ..core.catalog import DRUM_STYLES, cantus, list_entries, require_name
from ..core.errors import ToolError, not_supported
from ..core.leadsheet import Component, Leadsheet, derive_leadsheet
from ..core.project import PROJECT_SUFFIX, load, notes, reference_kind
from ..core.schema import DetailArgs, Fixtures, OneOf, StrictModel, ToolContext, ToolDef, ToolResult

TOOL = "midi_compose"
MAX_SEED = 0xFFFFFFFF
MAX_BARS = 128
MAX_NOTES = 100000
TICKS_PER_QUARTER = 480
PARTS = (
    "progression",
    "bass",
    "drums",
    "counterMelody",
    "melody",
    "motif",
    "rhythm",
    "harmonize",
    "voicing",
    "backing",
)
COUNTER_STYLES = ("strict", "pop")
VOICING_STYLES = ("smooth", "close", "drop2", "drop3", "shell", "rootless")
CONTOURS = ("arch", "ascending", "descending", "wave")
REHARMONIZE = ("diatonic", "secondaryDominant", "borrowed")
# Backing: progression style -> (drum style, bass style).
BACKING_STYLES = {
    "minimal": ("standard", "root"),
    "dance": ("house", "rootFifth"),
    "idol": ("synthpop", "pop"),
    "rock": ("standard", "rootFifth"),
}
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
DEFAULT_KEY = "C major"
DEFAULT_TEMPO_BPM = 120.0
DEFAULT_METER = {"numerator": 4, "denominator": 4}
DEFAULT_PROGRESSION_STYLE = "minimal"
DEFAULT_DRUM_STYLE = "standard"
DEFAULT_BASS_STYLE = "root"
DRUM_SECTION = "verse"
DEFAULT_VELOCITY = 96
CHORD_VELOCITY = 80
CHORD_OCTAVE = 4
LEAD_PROGRAM = 0
BASS_PROGRAM = 33
COUNTER_PROGRAM = 40
DRUM_CHANNEL = 9
# Project chord annotation quality tokens libcantus builds without further information.
ANNOTATION_QUALITIES = {
    "major": "maj",
    "minor": "min",
    "diminished": "dim",
    "augmented": "aug",
    "dominant": "dom7",
    "halfDiminished": "m7b5",
}
OVERRIDABLE = ("tempo_bpm", "key", "chords", "bars", "time_signature")

NAMING_ALLOW: dict[str, str] = {
    "bars": "a count of bars, the unit musicians count length in",
    "n_bars": "a count of bars",
    "tempo": "estimator confidence in [0, 1]",
    "key": "estimator confidence in [0, 1]",
    "chords": "estimator confidence in [0, 1]",
}

_PART_TABLE = (
    "Inputs per part: progression {key, style, bars}; bass {chords, style}; drums {style, "
    "bars}; counterMelody {melody, chords?}; melody {melody? as the reference}; motif {key, "
    "bars, style = contour}; rhythm {time_signature, bars}; harmonize {melody}; voicing "
    "{chords, style}; backing {key, style, bars}."
)
_STYLE_TABLE = (
    "Style per part: progression and backing take a progression style (minimal, dance, "
    "idol, rock); bass takes root, rootFifth, pop, walking or arpeggio; drums takes standard, "
    "funk, shuffle, bossa, trap, halftime, breakbeat, house or synthpop; voicing takes smooth, "
    "close, drop2, drop3, shell or rootless; motif takes arch, ascending, descending or wave; "
    "counterMelody takes strict or pop; harmonize takes diatonic, secondaryDominant or "
    "borrowed (reharmonization). melody and rhythm take none. Defaults: progression "
    "minimal, bass root, drums standard, voicing close, backing minimal."
)


class ChordArg(StrictModel):
    """One chord of a progression."""

    symbol: str = Field(
        min_length=1, description="Chord symbol such as 'C', 'Am7', 'F#m7b5' or 'G7/B'."
    )
    start_ppq: float = Field(ge=0, description="Start of the chord in quarter notes.")
    end_ppq: float = Field(gt=0, description="End of the chord in quarter notes; after start_ppq.")

    @model_validator(mode="after")
    def _ordered(self) -> ChordArg:
        if self.end_ppq <= self.start_ppq:
            raise ValueError(
                f"end_ppq ({self.end_ppq}) must be greater than start_ppq ({self.start_ppq})"
            )
        return self


class TimeSignatureArg(StrictModel):
    """A time signature."""

    numerator: int = Field(ge=1, le=32, description="Beats per bar (1-32).")
    denominator: Annotated[int, OneOf(1, 2, 4, 8, 16, 32)] = Field(
        description="Beat unit: 1, 2, 4, 8, 16 or 32."
    )


class MelodyNote(StrictModel):
    """One note of an inline melody."""

    pitch: int = Field(ge=0, le=127, description="MIDI pitch 0-127.")
    start_ppq: float = Field(ge=0, description="Start in quarter notes.")
    length_ppq: float = Field(gt=0, description="Length in quarter notes.")
    velocity: int = Field(default=DEFAULT_VELOCITY, ge=1, le=127, description="Velocity 1-127.")


class MelodyTrack(StrictModel):
    """An inline track used as a melody source."""

    name: str | None = Field(default=None, description="Track name.")
    is_drum: bool = Field(default=False, description="Drum tracks are ignored as melodies.")
    notes: list[MelodyNote] = Field(max_length=MAX_NOTES, description="The track's notes.")


class MidiComposeInput(DetailArgs):
    """Arguments of midi_compose."""

    part: Literal[*PARTS] = Field(  # type: ignore[valid-type]
        description="What to generate: " + ", ".join(PARTS) + ". " + _PART_TABLE
    )
    context: str | None = Field(
        default=None,
        description="An audio file, a .mid file or a project file (.sonare.json) to take the "
        "tempo map, time signature, key, chords and length (bars) from. The written file "
        "carries the context's tempo map. Explicit key, chords, tempo_bpm, time_signature and "
        "bars win and are listed in derived_from.overridden. A .mid context carries no key or "
        "chords; chords from audio or a project need a libsonare that converts seconds to "
        "PPQ and reads annotations.",
    )
    key: str | None = Field(
        default=None,
        min_length=1,
        description="Key such as 'C major', 'A minor', 'D dorian'. Default: the context's key, "
        "else 'C major' (harmonize infers it from the melody instead).",
    )
    bars: int | None = Field(
        default=None,
        ge=1,
        le=MAX_BARS,
        description="Length in bars (1-128). Default: the context's length, else 4. Ignored by "
        "bass and voicing (the chords set the length), counterMelody and harmonize (the "
        "melody does).",
    )
    time_signature: TimeSignatureArg | None = Field(
        default=None,
        description="Time signature. Default: the context's first one, else 4/4. drums accepts "
        "only 4/4.",
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=1000,
        description="Constant tempo in quarter notes per minute, written into the file. "
        "Default: the context's tempo map, else 120.",
    )
    style: str | None = Field(default=None, description=_STYLE_TABLE)
    seed: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Random seed 0-4294967295; the same arguments and seed give identical "
        "files (default 0).",
    )
    chords: list[ChordArg] | None = Field(
        default=None,
        min_length=1,
        description="Chords for bass and voicing (needed there unless the context gives them) "
        "and optionally counterMelody.",
    )
    melody: str | list[MelodyTrack] | None = Field(
        default=None,
        description="Melody for counterMelody and harmonize (required there) and optionally "
        "melody (as the reference to derive from): inline tracks, or the path of a .mid or "
        "project file. The first non-drum track with notes is used.",
    )
    output: str | None = Field(
        default=None,
        description="Output .mid path. Omit to auto-name a file in the output directory.",
    )
    overwrite: bool = Field(
        default=False, description="Replace an existing file at 'output' (default false)."
    )
    dry_run: bool = Field(
        default=False,
        description="Generate and report, with the planned path, without writing.",
    )

    @model_validator(mode="after")
    def _inputs(self) -> MidiComposeInput:
        part = self.part
        if part in ("counterMelody", "harmonize") and self.melody is None:
            raise ValueError(
                f"part '{part}' needs 'melody' (inline tracks, or a .mid or project path). Pass "
                "it, or use part 'melody' or 'motif' to generate one"
            )
        if self.chords is not None and part not in ("bass", "voicing", "counterMelody"):
            raise ValueError(
                f"'chords' is not used by part '{part}'; it applies to bass, voicing and "
                "counterMelody"
            )
        if self.melody is not None and part not in ("counterMelody", "harmonize", "melody"):
            raise ValueError(
                f"'melody' is not used by part '{part}'; it applies to counterMelody, "
                "harmonize and melody"
            )
        if self.style is not None and part in ("melody", "rhythm"):
            raise ValueError(f"part '{part}' has no styles; drop 'style'")
        if self.output is not None and Path(self.output).suffix.lower() not in (".mid", ".midi"):
            raise ValueError(f"output '{self.output}' must end in .mid; change the extension")
        return self


# --- helpers --------------------------------------------------------------------------------


def _key_text(row: dict[str, Any]) -> str | None:
    """A key name from a lead-sheet key row (a tonic name for audio, a pitch class for projects)."""
    tonic = row.get("tonic")
    if tonic is None and row.get("tonic_pc") is not None:
        tonic = NOTE_NAMES[int(row["tonic_pc"])]
    mode = row.get("mode")
    return None if tonic is None or mode in (None, "unknown") else f"{tonic} {mode}"


def _bar_ppq(meter: dict[str, int]) -> float:
    return meter["numerator"] * 4.0 / meter["denominator"]


def _resolve_key(text: str) -> dict[str, Any]:
    lib = cantus()
    try:
        return lib.resolve_key(text)
    except libcantus.CantusError as exc:
        raise ToolError(
            f"{TOOL}: key '{text}' is not a key name ({exc}). Write it like 'C major', "
            "'A minor', 'D dorian' or 'F# harmonicMinor'."
        ) from exc


def _key_name(resolved: dict[str, Any]) -> str:
    """A key name such as 'C major' from resolved key data."""
    lib = cantus()
    modes = {
        "major": "major",
        "natural": "minor",
        "harmonic": "harmonic minor",
        "melodic": "melodic minor",
    }
    mode = modes.get(resolved["variant"])
    if mode is None:
        mask = resolved["scale"]["modeMask12"]
        mode = next(
            (n for n in lib.NAMED_SCALES if lib.scale_by_name(n, 0)["modeMask12"] == mask),
            "modal",
        )
    return f"{lib.format_note(resolved['tonic'])} {mode}"


def _symbol(chord: dict[str, Any]) -> str:
    return str(cantus().format_chord_symbol(chord))


def _gen_ctx(args: MidiComposeInput, bpm: float) -> dict[str, Any]:
    return {"seed": args.seed, "bpm": bpm}


def _style_for(args: MidiComposeInput, kind: str, valid: Any, default: str) -> str:
    if args.style is None:
        return default
    return require_name(TOOL, kind, args.style, list(valid))


def _progression_styles() -> list[str]:
    return [e["name"] for e in list_entries("progressionStyles")]


def _chord_rows(segments: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "symbol": _symbol(s["chord"]),
            "start_ppq": s["startBeat"],
            "end_ppq": s["endBeat"],
        }
        for s in segments
        if s["endBeat"] > s["startBeat"]
    ]


def _segments_from_rows(rows: list[dict[str, Any]], where: str) -> list[dict[str, Any]]:
    """libcantus ``{startBeat, endBeat, chord}`` segments from chord rows.

    A row is ``{symbol, start_ppq, end_ppq}``, or a project annotation record with
    ``root_pc`` and a plain ``quality`` (no extensions), which libcantus builds directly.
    """
    out: list[dict[str, Any]] = []
    for row in sorted(rows, key=lambda r: r["start_ppq"]):
        try:
            if "symbol" in row:
                chord = libcantus.parse_chord_symbol(row["symbol"])
            else:
                chord = _annotation_chord(row, where)
        except libcantus.CantusError as exc:
            raise ToolError(
                f"{TOOL}: chord {row.get('symbol', row)} from {where} at start_ppq "
                f"{row['start_ppq']} is not recognised ({exc}). Use symbols such as 'C', "
                "'Am7', 'F#m7b5' or 'G7/B'."
            ) from exc
        out.append({"startBeat": row["start_ppq"], "endBeat": row["end_ppq"], "chord": chord})
    return out


def _annotation_chord(row: dict[str, Any], where: str) -> dict[str, Any]:
    root, quality = row.get("root_pc"), row.get("quality")
    if root is None or quality not in ANNOTATION_QUALITIES or row.get("extensions"):
        raise ToolError(
            f"{TOOL}: the chord annotation of {where} at start_ppq {row['start_ppq']} (root "
            f"{root}, quality {quality}, extensions {row.get('extensions') or 'none'}) is not a "
            "plain major, minor, diminished, augmented, dominant or half-diminished chord, so "
            "no chord can be built from it. Pass 'chords' explicitly."
        )
    make: list[Any] = [root, ANNOTATION_QUALITIES[quality]]
    if row.get("slash_bass_pc") is not None:
        make.append(row["slash_bass_pc"])
    return libcantus.make_chord(*make)


def _spans_to_segments(spans: list[dict[str, Any]], total: float) -> list[dict[str, Any]]:
    """libcantus ChordSpans to segments; each span ends where the next starts."""
    ordered = sorted(spans, key=lambda s: s["startBeat"])
    out: list[dict[str, Any]] = []
    for i, span in enumerate(ordered):
        end = ordered[i + 1]["startBeat"] if i + 1 < len(ordered) else total
        make = [span["rootPc"], span["quality"]]
        if span.get("bassPc") is not None:
            make.append(span["bassPc"])
        out.append(
            {"startBeat": span["startBeat"], "endBeat": end, "chord": libcantus.make_chord(*make)}
        )
    return out


def _chord_events(
    segments: list[dict[str, Any]], style: str, key: dict[str, Any]
) -> list[dict[str, Any]]:
    """Block-chord note events for the segments in the given voicing style."""
    lib = cantus()
    chords = [s["chord"] for s in segments]
    if style == "smooth":
        voiced = lib.voice_progression(chords, key=key)
    else:
        voiced = [lib.voice_chord_styled(c, style=style, octave=CHORD_OCTAVE) for c in chords]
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


@dataclass
class _Part:
    name: str
    channel: int
    program: int
    events: list[dict[str, Any]]

    @property
    def is_drum(self) -> bool:
        return self.channel == DRUM_CHANNEL


def _tick(ppq: float) -> int:
    return round(ppq * TICKS_PER_QUARTER)


def _smf(parts: list[_Part], tempo: list[dict[str, float]], meter: dict[str, int]) -> bytes:
    """A Standard MIDI File of ``parts`` with the given tempo map and time signature."""
    project = libsonare.Project()
    project.set_tempo_segments(
        [
            {
                "start_ppq": s["start_ppq"],
                "bpm": s["tempo_bpm"],
                "end_bpm": s.get("end_tempo_bpm", 0.0),
            }
            for s in tempo
        ]
    )
    project.set_time_signatures([{"start_ppq": 0.0, **meter}])
    for part in parts:
        marked: list[tuple[int, int, libsonare.ProjectMidiEvent]] = [
            (0, 0, libsonare.Project.midi_program(0.0, 0, part.channel, part.program))
        ]
        last = 0
        for e in part.events:
            on = _tick(e["startBeat"])
            off = max(on + 1, _tick(e["startBeat"] + e["durationBeat"]))
            last = max(last, off)
            velocity = int(e.get("velocity") or DEFAULT_VELOCITY)
            note_on = libsonare.Project.midi_note_on(
                on / TICKS_PER_QUARTER, 0, part.channel, int(e["pitch"]), velocity
            )
            note_off = libsonare.Project.midi_note_off(
                off / TICKS_PER_QUARTER, 0, part.channel, int(e["pitch"])
            )
            marked.append((on, 2, note_on))
            marked.append((off, 1, note_off))
        marked.sort(key=lambda m: (m[0], m[1]))
        made = project.add_midi_clip(0.0, (last + 1) / TICKS_PER_QUARTER)
        project.rename_track(made.track_id, part.name)
        project.set_midi_events(made.clip_id, [m[2] for m in marked])
    return project.export_smf()


# --- sources --------------------------------------------------------------------------------


def _melody_events(source: str | list[MelodyTrack]) -> list[dict[str, Any]]:
    """Notes of the first non-drum track with notes, as libcantus NoteEvents."""
    if isinstance(source, str):
        kind, path = reference_kind(TOOL, source)
        if kind == "audio":
            raise ToolError(
                f"{TOOL}: melody {path.name} is an audio file. Pass inline tracks, a .mid file "
                "or a project file; audio_transcribe turns audio into a .mid."
            )
        if kind == "midi":
            scratch = libsonare.Project()
            scratch.import_smf(path.read_bytes())
        else:
            scratch = load(TOOL, path).project
        for track in scratch.tracks():
            if track.kind != "midi":
                continue
            rows = [n for n in notes(TOOL, scratch, track.id) if n["channel"] != DRUM_CHANNEL]
            if rows:
                return [_event(n) for n in sorted(rows, key=lambda n: (n["start_ppq"], n["pitch"]))]
    else:
        for track in source:
            if not track.is_drum and track.notes:
                rows = sorted(track.notes, key=lambda n: (n.start_ppq, n.pitch))
                return [
                    {"pitch": n.pitch, "startBeat": n.start_ppq, "durationBeat": n.length_ppq}
                    for n in rows
                ]
    raise ToolError(
        f"{TOOL}: the melody source has no notes outside drum tracks. Pass a pitched track."
    )


def _event(row: dict[str, Any]) -> dict[str, Any]:
    return {
        "pitch": row["pitch"],
        "startBeat": row["start_ppq"],
        "durationBeat": row["length_ppq"],
    }


@dataclass
class _Context:
    """What the context supplied, and what that left out."""

    sheet: Leadsheet
    length_ppq: float | None
    warnings: list[str] = field(default_factory=list)


def _context_length(path: Path, kind: str, sheet: Leadsheet) -> float | None:
    """The context's length in PPQ: the last clip end, or the audio length on a one-tempo map."""
    if kind == "audio":
        scratch = libsonare.Project()
        to_ppq = getattr(scratch, "seconds_to_ppq", None)
        if to_ppq is None or not sheet.tempo_segments:
            return None
        scratch.set_tempo_segments(
            [
                {
                    "start_ppq": s["start_ppq"],
                    "bpm": s["tempo_bpm"],
                    "end_bpm": s.get("end_tempo_bpm", 0.0),
                }
                for s in sheet.tempo_segments
            ]
        )
        return float(to_ppq(audio_io.load_audio(TOOL, str(path)).duration))
    if kind == "midi":
        scratch = libsonare.Project()
        scratch.import_smf(path.read_bytes())
    else:
        scratch = load(TOOL, path).project
    return max((c.start_ppq + c.length_ppq for c in scratch.clips()), default=None)


def _derive(args: MidiComposeInput) -> _Context | None:
    if args.context is None:
        return None
    kind, path = reference_kind(TOOL, args.context)
    wanted: list[Component] = ["tempo", "meter"]
    if args.key is None:
        wanted.append("key")
    if args.chords is None and args.part in ("bass", "voicing", "counterMelody"):
        wanted.append("chords")
    sheet = derive_leadsheet(TOOL, args.context, wanted)
    return _Context(sheet, _context_length(path, kind, sheet), list(sheet.warnings))


def _chords_from_context(context: _Context) -> list[dict[str, Any]]:
    sheet = context.sheet
    where = f"the {sheet.kind} context {sheet.path.name}"
    if sheet.kind == "midi":
        raise ToolError(
            f"{TOOL}: {where} carries no chords. Pass 'chords', or use an audio or project context."
        )
    if (
        sheet.kind == "audio"
        and sheet.chord_segments
        and "start_ppq" not in sheet.chord_segments[0]
    ):
        raise not_supported(TOOL, "chords from an audio context", "Project.seconds_to_ppq")
    if sheet.kind == "project" and not hasattr(libsonare.Project, "chord_annotations"):
        raise not_supported(TOOL, "chords from a project context", "Project.chord_annotations")
    rows = [dict(c) for c in sheet.chord_segments]
    if not rows:
        raise ToolError(
            f"{TOOL}: derivation of chords from {where} found none. Pass 'chords' explicitly."
        )
    return rows


# --- generation -----------------------------------------------------------------------------


@dataclass
class _Piece:
    """The file being assembled plus what the summary reports."""

    key: str
    tempo: list[dict[str, float]]
    meter: dict[str, int]
    n_bars: int
    parts: list[_Part] = field(default_factory=list)
    chords: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    stem: str = "compose"
    overridden: list[str] = field(default_factory=list)
    key_known: bool = False
    confidence: dict[str, float] = field(default_factory=dict)

    @property
    def bpm(self) -> float:
        return self.tempo[0]["tempo_bpm"]

    @property
    def length_ppq(self) -> float:
        ends = [e["startBeat"] + e["durationBeat"] for p in self.parts for e in p.events]
        return max(ends, default=0.0)


def _setup(args: MidiComposeInput, context: _Context | None) -> _Piece:
    """Resolve tempo map, meter, key and bars from the context and explicit arguments."""
    warnings: list[str] = []
    sheet = context.sheet if context else None
    overridden = [name for name in OVERRIDABLE if context and getattr(args, name) is not None]

    if args.tempo_bpm is not None:
        tempo = [{"start_ppq": 0.0, "tempo_bpm": args.tempo_bpm}]
    elif sheet and sheet.tempo_segments:
        tempo = [dict(s) for s in sheet.tempo_segments]
    else:
        tempo = [{"start_ppq": 0.0, "tempo_bpm": DEFAULT_TEMPO_BPM}]
        if sheet:
            warnings.append(f"the context has no tempo map; wrote {DEFAULT_TEMPO_BPM:g} BPM")

    if args.time_signature is not None:
        meter = args.time_signature.model_dump()
    elif sheet and sheet.time_signatures:
        meter = {
            "numerator": int(sheet.time_signatures[0]["numerator"]),
            "denominator": int(sheet.time_signatures[0]["denominator"]),
        }
        if len(sheet.time_signatures) > 1:
            warnings.append(
                "the context changes meter; the file uses its first time signature throughout"
            )
    else:
        meter = dict(DEFAULT_METER)

    key = args.key
    if key is None and sheet and sheet.key_segments:
        key = _key_text(sheet.key_segments[0])
    key_known = key is not None
    if key is None:
        key = DEFAULT_KEY
        if sheet and args.part != "harmonize":
            warnings.append(f"the context gave no key; used {DEFAULT_KEY}")

    bars = args.bars
    if bars is None and context and context.length_ppq:
        bars = max(1, math.ceil(context.length_ppq / _bar_ppq(meter) - 1e-9))
        if bars > MAX_BARS:
            warnings.append(f"the context is {bars} bars long; generated {MAX_BARS}")
            bars = MAX_BARS
    elif bars is None and context:
        warnings.append("the context's length is not available; used 4 bars")
    bars = bars or 4

    confidence = dict(sheet.confidence) if sheet else {}
    piece = _Piece(key, tempo, meter, bars, warnings=warnings, key_known=key_known)
    piece.overridden = overridden
    piece.confidence = {k: confidence[k] for k in ("tempo", "key", "chords") if k in confidence}
    return piece


def _drum_events(args: MidiComposeInput, piece: _Piece, style: str) -> list[dict[str, Any]]:
    if piece.meter != DEFAULT_METER:
        raise ToolError(
            f"{TOOL}: drums are written for 4/4 only (the time signature is "
            f"{piece.meter['numerator']}/{piece.meter['denominator']}). Pass time_signature "
            "4/4 or use part 'rhythm' for other meters."
        )
    return list(
        cantus().generate_drums(
            {
                "bars": piece.n_bars,
                "style": style,
                "section": DRUM_SECTION,
                "ts": piece.meter,
                "ctx": _gen_ctx(args, piece.bpm),
            }
        )
    )


def _bass_events(
    args: MidiComposeInput,
    piece: _Piece,
    segments: list[dict[str, Any]],
    key: dict[str, Any],
    style: str,
) -> list[dict[str, Any]]:
    return list(
        cantus().generate_bass_line(
            {
                "segments": segments,
                "key": key,
                "ts": piece.meter,
                "style": style,
                "ctx": _gen_ctx(args, piece.bpm),
            }
        )
    )


def _timeline_for(segments: list[dict[str, Any]], total: float) -> Any:
    """A real ChordTimeline from chord segments (ChordSpans carry no end beat)."""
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
    return cantus().chord_timeline_from_chords(spans, total)


def _given_chords(args: MidiComposeInput, context: _Context | None) -> list[dict[str, Any]]:
    """Chord segments from the explicit argument, else from the context."""
    if args.chords is not None:
        rows = [c.model_dump() for c in args.chords]
        return _segments_from_rows(rows, "the 'chords' argument")
    if context is None:
        raise ToolError(
            f"{TOOL}: part '{args.part}' needs chords. Pass 'chords' (a list of {{symbol, "
            "start_ppq, end_ppq}}), a 'context' that carries them, or use part 'backing' to "
            "generate everything."
        )
    rows = _chords_from_context(context)
    return _segments_from_rows(rows, f"the context {context.sheet.path.name}")


def _compose_sync(args: MidiComposeInput, ctx: ToolContext) -> _Piece:
    lib = cantus()
    report = jobs.thread_progress(ctx)
    part = args.part
    report(0.05, "reading the context")
    context = _derive(args)
    piece = _setup(args, context)
    if context:
        name = context.sheet.path.name
        piece.stem = (
            name.removesuffix(PROJECT_SUFFIX) if name.endswith(PROJECT_SUFFIX) else Path(name).stem
        )
    ts, bpm = piece.meter, piece.bpm
    gen = _gen_ctx(args, bpm)
    report(0.1, "preparing")

    if part in ("bass", "voicing"):
        segments = _given_chords(args, context)
        key = _resolve_key(piece.key)
        piece.key = _key_name(key)
        piece.chords = _chord_rows(segments)
        if part == "bass":
            style = _style_for(args, "bass style", lib.BASS_STYLES, DEFAULT_BASS_STYLE)
            events = _bass_events(args, piece, segments, key, style)
            piece.parts.append(_Part("bass", 1, BASS_PROGRAM, events))
        else:
            style = _style_for(args, "voicing style", VOICING_STYLES, "close")
            piece.parts.append(
                _Part("chords", 0, LEAD_PROGRAM, _chord_events(segments, style, key))
            )
        piece.n_bars = max(1, math.ceil(piece.length_ppq / _bar_ppq(ts) - 1e-9))

    elif part in ("progression", "backing"):
        key = _resolve_key(piece.key)
        piece.key = _key_name(key)
        prog_style = _style_for(
            args, "progression style", _progression_styles(), DEFAULT_PROGRESSION_STYLE
        )
        spans = lib.generate_progression(
            {"key": key, "style": prog_style, "bars": piece.n_bars, "ts": ts, "ctx": gen}
        )
        segments = _spans_to_segments(spans, piece.n_bars * _bar_ppq(ts))
        piece.chords = _chord_rows(segments)
        voicing = "smooth" if part == "progression" else "close"
        piece.parts.append(_Part("chords", 0, LEAD_PROGRAM, _chord_events(segments, voicing, key)))
        if part == "backing":
            report(0.5, "bass and drums")
            drum_style, bass_style = BACKING_STYLES.get(
                prog_style, (DEFAULT_DRUM_STYLE, DEFAULT_BASS_STYLE)
            )
            piece.parts.append(
                _Part("bass", 1, BASS_PROGRAM, _bass_events(args, piece, segments, key, bass_style))
            )
            piece.parts.append(
                _Part("drums", DRUM_CHANNEL, 0, _drum_events(args, piece, drum_style))
            )
            piece.warnings.append(
                f"backing styles from '{prog_style}': drums {drum_style}, bass {bass_style}."
            )

    elif part == "drums":
        style = _style_for(args, "drum style", DRUM_STYLES, DEFAULT_DRUM_STYLE)
        piece.key = _key_name(_resolve_key(piece.key))
        piece.parts.append(_Part("drums", DRUM_CHANNEL, 0, _drum_events(args, piece, style)))

    elif part == "motif":
        style = _style_for(args, "motif contour", CONTOURS, "arch")
        key = _resolve_key(piece.key)
        piece.key = _key_name(key)
        cell = lib.generate_motif(
            {"key": key, "bars": piece.n_bars, "ts": ts, "contour": style, "ctx": gen}
        )
        piece.parts.append(_Part("motif", 0, LEAD_PROGRAM, list(lib.motif_to_note_events(cell))))

    elif part == "rhythm":
        key = _resolve_key(piece.key)
        piece.key = _key_name(key)
        pc = int(key["scale"]["rootPc"])
        pitch = 60 + pc if pc < 6 else 48 + pc
        rhythm = lib.generate_rhythm(ts, bars=piece.n_bars, ctx=gen)
        piece.parts.append(
            _Part("rhythm", 0, LEAD_PROGRAM, list(lib.rhythm_to_note_events(rhythm, pitch)))
        )

    elif part == "melody":
        key = _resolve_key(piece.key)
        piece.key = _key_name(key)
        if args.melody is not None:
            reference_notes = _melody_events(args.melody)
            if isinstance(args.melody, str):
                piece.stem = Path(args.melody).stem
        else:
            cell = lib.generate_motif({"key": key, "bars": piece.n_bars, "ts": ts, "ctx": gen})
            reference_notes = list(lib.motif_to_note_events(cell))
        reference = lib.analyze_reference(reference_notes, key=key, ts=ts)
        report(0.4, "composition plan")
        plan = lib.derive_composition_plan(reference, key=key, ctx={"seed": args.seed})
        events = lib.generate_melody(plan)
        piece.chords = _chord_rows(
            [
                {"startBeat": s["startBeat"], "endBeat": s["endBeat"], "chord": s["chord"]}
                for s in lib.plan_timeline(plan).segments
            ]
        )
        piece.parts.append(_Part("melody", 0, LEAD_PROGRAM, list(events)))

    else:  # counterMelody, harmonize
        assert args.melody is not None
        lead = _melody_events(args.melody)
        if isinstance(args.melody, str):
            piece.stem = Path(args.melody).stem
        total = max(n["startBeat"] + n["durationBeat"] for n in lead)
        piece.n_bars = max(1, math.ceil(total / _bar_ppq(ts) - 1e-9))
        if part == "counterMelody":
            key = _resolve_key(piece.key)
            piece.key = _key_name(key)
            if args.chords is not None or (context and context.sheet.chord_segments):
                segments = _given_chords(args, context)
            else:
                found = lib.chord_timeline_from_notes(lead, key=key, ts=ts)
                segments = list(found["timeline"].segments)
                piece.warnings.append("no chords given; they were read from the melody.")
            style = _style_for(args, "counterMelody style", COUNTER_STYLES, "")
            report(0.4, "counter melody")
            opts: dict[str, Any] = {
                "melody": lead,
                "timeline": _timeline_for(segments, max(total, segments[-1]["endBeat"])),
                "key": key,
                "ts": ts,
                "ctx": gen,
            }
            if style:
                opts["profile"] = style
            events = lib.generate_counter_melody(opts)
            piece.chords = _chord_rows(segments)
            piece.parts.append(_Part("melody", 0, LEAD_PROGRAM, _full(lead)))
            piece.parts.append(_Part("counterMelody", 1, COUNTER_PROGRAM, list(events)))
        else:
            reharmonize = _style_for(args, "reharmonization", REHARMONIZE, "")
            opts = {
                "melody": lead,
                "key": _resolve_key(piece.key) if piece.key_known else "infer",
                "ts": ts,
                "ctx": {"seed": args.seed},
            }
            if reharmonize:
                opts["reharmonize"] = reharmonize
            result = lib.harmonize_melody(opts)
            key = result["key"]
            piece.key = _key_name(key)
            shift = int(result["transposeSemitones"])
            if shift:
                piece.warnings.append(
                    f"the melody was transposed by {shift:+d} semitones to fit the key."
                )
            segments = _spans_to_segments(result["chords"], total)
            piece.chords = _chord_rows(segments)
            moved = [{**n, "pitch": min(127, max(0, n["pitch"] + shift))} for n in lead]
            piece.parts.append(_Part("melody", 0, LEAD_PROGRAM, _full(moved)))
            piece.parts.append(
                _Part("chords", 1, LEAD_PROGRAM, _chord_events(segments, "close", key))
            )

    report(0.9, "writing")
    return piece


def _full(events: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [{**e, "velocity": DEFAULT_VELOCITY} for e in events]


def _derived_from(args: MidiComposeInput, piece: _Piece) -> list[dict[str, Any]]:
    assert args.context is not None
    kind, path = reference_kind(TOOL, args.context)
    return [
        {
            "argument": "context",
            "kind": kind,
            "path": str(path),
            "confidence": piece.confidence,
            "overridden": piece.overridden,
        }
    ]


async def _compose(args: MidiComposeInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = "compose"
    piece = await jobs.run_blocking(_compose_sync, args, ctx, ctx=ctx)
    ctx.stem = piece.stem
    target = paths.resolve_output(
        ctx.tool,
        args.output,
        stem=piece.stem,
        tag=args.part,
        ext="mid",
        overwrite=args.overwrite,
        reserve=not args.dry_run,
    )
    if not args.dry_run:
        data_bytes = await jobs.run_blocking(_smf, piece.parts, piece.tempo, piece.meter, ctx=ctx)

        def write(tmp: Path) -> None:
            tmp.write_bytes(data_bytes)

        paths.atomic_write(ctx.tool, target, write)
    files = [{"path": str(target.path), "kind": "midi", "format": "mid"}]
    tracks = [
        {
            "name": p.name,
            "channel": p.channel,
            "program": p.program,
            "is_drum": p.is_drum,
            "n_notes": len(p.events),
        }
        for p in piece.parts
    ]
    symbols = [c["symbol"] for c in piece.chords]
    verb = "Would write" if args.dry_run else "Wrote"
    shown = " ".join(symbols[:16]) + (" ..." if len(symbols) > 16 else "")
    summary = (
        f"{verb} {args.part} in {piece.key}, {piece.bpm:g} BPM, "
        f"{piece.meter['numerator']}/{piece.meter['denominator']}, seed {args.seed}: "
        + ", ".join(f"{t['name']} {t['n_notes']} notes" for t in tracks)
        + f" ({target.path})."
    )
    if symbols:
        summary += f" Chords: {shown}."
    data: dict[str, Any] = {
        "summary": summary,
        "part": args.part,
        "key": piece.key,
        "seed": args.seed,
        "n_bars": piece.n_bars,
        "tracks": tracks,
        "files": files,
    }
    if args.context is not None:
        data["derived_from"] = _derived_from(args, piece)
    if args.detail == "full":
        data["tempo_segments"] = piece.tempo
        data["time_signature"] = piece.meter
        data["length_ppq"] = piece.length_ppq
        data["chords"] = piece.chords
    if piece.warnings:
        data["warnings"] = piece.warnings
    return ToolResult(data)


def _compose_probe(fx: Fixtures) -> dict[str, Any]:
    return {"part": "backing", "bars": MAX_BARS, "style": "idol", "dry_run": True}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=TOOL,
            title="Generate chords, bass, drums or melody",
            description=(
                "Generates music from a key, length and seed: a chord progression, voicings, a "
                "bass line, drums, a melody, a motif, a rhythm, a counter-melody to a given "
                "melody, chords for a given melody (harmonize), or a ready backing (chords, bass "
                "and drums in one file). Writes a .mid; the same arguments and seed always give "
                "identical files. Pass 'context' (a song's audio, .mid or project file) to take "
                "tempo, meter, key, chords and length from it, so the part fits the song and the "
                "file's tempo map equals the song's. Use it for 'make a chord progression', 'add "
                "a bass line', 'drum pattern' or a quick accompaniment; "
                + _PART_TABLE
                + " Not for changing existing notes (use midi_edit), for analysing chords (use "
                "theory_analyze) or for audio (put the .mid on a project track with "
                "project_edit addMidiClip, then project_render). Example: "
                '{"part": "bass", "context": "song.sonare.json", "seed": 7}.'
            ),
            input_model=MidiComposeInput,
            handler=_compose,
            read_only=False,
            truncatable=("chords",),
            budget_probe=_compose_probe,
        )
    ]
