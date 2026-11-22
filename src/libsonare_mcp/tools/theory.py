"""Theory tools over libcantus: theory_analyze, theory_check and theory_lookup.

``theory_analyze`` reads a music reference (audio, .mid or project file), inline notes or chord
labels. References go through ``core.leadsheet.derive_leadsheet``; audio yields chord-level
aspects only (its key and chord estimates), the other references yield their notes.
``theory_check`` runs one rule check on notes, voicings or a line. Both return typed readings
in this server's naming, each with the library's rationale; an empty reading is reported as
undetermined.

``theory_lookup`` calls one function of ``core.cantus_ops.exposed_ops`` with named arguments
and returns the library's result verbatim under ``result``. An omitted optional positional
argument is libcantus ``UNSET``; an explicit null is passed as null.

Positions are quarter-note PPQ, which is also libcantus's beat unit. libcantus failures reach
the server unchanged and are reported by error code.
"""

from __future__ import annotations

import inspect
import itertools
from collections.abc import Callable, Iterable, Mapping, Sequence
from pathlib import Path
from typing import Annotated, Any, Literal

import libcantus
import libsonare
from pydantic import Field, model_validator

from ..core import cantus_ops, catalog, jobs, leadsheet, project
from ..core.errors import ToolError, not_supported, suggest
from ..core.schema import (
    DetailArgs,
    Fixtures,
    OneOf,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

ANALYZE = "theory_analyze"
CHECK = "theory_check"
LOOKUP = "theory_lookup"

MAX_OFFSET = 2**31 - 1
MAX_LIMIT = 1000
MAX_NOTES = 100_000
MAX_CHORDS = 4096
DRUM_CHANNEL = 9
DEFAULT_TEMPO_BPM = 120.0

Aspect = Literal[
    "key", "modulations", "chords", "roman", "cadences", "phrases", "reduction", "rhythm", "motifs"
]
ASPECTS: tuple[Aspect, ...] = (
    "key",
    "modulations",
    "chords",
    "roman",
    "cadences",
    "phrases",
    "reduction",
    "rhythm",
    "motifs",
)
DEFAULT_ASPECTS: tuple[Aspect, ...] = ("key", "chords", "roman", "cadences")
NOTE_ONLY_ASPECTS: tuple[Aspect, ...] = ("modulations", "rhythm", "motifs")
TIMELINE_ASPECTS: tuple[Aspect, ...] = ("chords", "roman", "cadences", "phrases", "reduction")
KEYED_ASPECTS: tuple[Aspect, ...] = ("key", "roman", "cadences", "phrases", "reduction")

NAMING_ALLOW: dict[str, str] = {
    "confidence": "estimator score in [0, 1]",
    "fit": "share of the input pitch classes inside the scale, in [0, 1]",
    "strength": "cadence strength score from libcantus",
    "syncopation": "score in [0, 1]",
    "onsets_per_bar": "mean onset count per bar",
    "difficulty": "libcantus playability difficulty score",
    "cost": "libcantus voice-leading cost, summed semitone motion with penalties",
    "layer": "libcantus playability check layer number",
    "fret": "fret number on the string",
    "species": "counterpoint species number 1-5",
    "tempo": "confidence of the derived tempo in [0, 1]",
    "key": "confidence of the derived key in [0, 1]",
    "chords": "mean confidence of the derived chords in [0, 1]",
}

# Tonic spellings used when a detected key is turned back into a key name.
_MAJOR_TONICS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MINOR_TONICS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_VARIANT_MODES = {
    "major": "major",
    "natural": "minor",
    "harmonic": "harmonic minor",
    "melodic": "melodic minor",
}

NoteRef = str | Annotated[int, Field(ge=0, le=127)]


def _fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'' if n == 1 else 's'}"


# --- inline notes and chord labels ------------------------------------------------------


class InlineNote(StrictModel):
    """One note of an inline track."""

    pitch: int = Field(ge=0, le=127, description="MIDI note number 0-127.")
    start_ppq: float = Field(ge=0, description="Onset in quarter notes from the start.")
    length_ppq: float = Field(gt=0, description="Length in quarter notes.")
    velocity: int = Field(ge=1, le=127, description="MIDI velocity 1-127.")


class InlineTrack(StrictModel):
    """An inline track, the same shape the midi_ tools take."""

    name: str | None = Field(default=None, min_length=1, description="Track name.")
    program: int | None = Field(default=None, ge=0, le=127, description="GM program 0-127.")
    channel: int | None = Field(
        default=None, ge=0, le=15, description="MIDI channel 0-15 (9 when is_drum)."
    )
    is_drum: bool = Field(default=False, description="Whether the track is a drum track.")
    notes: list[InlineNote] = Field(max_length=MAX_NOTES, description="The track's notes.")

    @model_validator(mode="after")
    def _drum_channel(self) -> InlineTrack:
        if self.is_drum and self.channel not in (None, DRUM_CHANNEL):
            raise ValueError(f"a drum track uses channel {DRUM_CHANNEL}")
        return self


SourceArg = str | list[InlineTrack]


def _check_note_total(source: SourceArg | None) -> None:
    if isinstance(source, list):
        total = sum(len(t.notes) for t in source)
        if total > MAX_NOTES:
            raise ValueError(f"at most {MAX_NOTES} inline notes per call (received {total})")


class ChordLabel(StrictModel):
    """A chord symbol over a span."""

    symbol: str = Field(min_length=1, description="Chord symbol such as 'C', 'Am7' or 'G7/B'.")
    start_ppq: float = Field(ge=0, description="Start in quarter notes.")
    end_ppq: float = Field(gt=0, description="End in quarter notes; after start_ppq.")

    @model_validator(mode="after")
    def _ordered(self) -> ChordLabel:
        if self.end_ppq <= self.start_ppq:
            raise ValueError("end_ppq must be after start_ppq")
        return self


class TimeSignature(StrictModel):
    """A time signature."""

    numerator: int = Field(ge=1, le=32, description="Beats per bar, 1-32.")
    denominator: Annotated[int, OneOf(1, 2, 4, 8, 16, 32)] = Field(
        description="Beat unit: 1, 2, 4, 8, 16 or 32."
    )


def _ts_text(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


# --- notes from references --------------------------------------------------------------


def _cantus_note(pitch: int, start_ppq: float, length_ppq: float, velocity: int) -> dict[str, Any]:
    return {
        "pitch": pitch,
        "startBeat": start_ppq,
        "durationBeat": length_ppq,
        "velocity": velocity,
    }


def _sorted(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda r: (r["startBeat"], r["pitch"]))


def _inline_notes(tracks: Sequence[InlineTrack], drums: bool) -> list[dict[str, Any]]:
    return _sorted(
        [
            _cantus_note(n.pitch, n.start_ppq, n.length_ppq, n.velocity)
            for t in tracks
            if t.is_drum == drums
            for n in t.notes
        ]
    )


def _project_notes(
    tool: str, source: libsonare.Project, track_ids: Sequence[int], drums: bool
) -> list[dict[str, Any]]:
    """Notes of the listed tracks; drum notes are those on the GM drum channel."""
    return _sorted(
        [
            _cantus_note(n["pitch"], n["start_ppq"], n["length_ppq"], n["velocity"])
            for track_id in track_ids
            for n in project.notes(tool, source, track_id)
            if (n["channel"] == DRUM_CHANNEL) == drums
        ]
    )


def _reference_notes(tool: str, kind: project.RefKind, path: Path, drums: bool) -> list[Any]:
    """The notes of a .mid or project file (audio has none to read)."""
    if kind == "midi":
        scratch = libsonare.Project()
        ids = project.import_smf_tracks(tool, scratch, str(path))
        return _project_notes(tool, scratch, ids, drums)
    loaded = project.load(tool, path)
    ids = [t.id for t in loaded.project.tracks() if t.kind == "midi"]
    return _project_notes(tool, loaded.project, ids, drums)


def _audio_has_no_notes(tool: str, what: str) -> ToolError:
    return ToolError(
        f"{tool}: {what} needs notes, and an audio file has none to read. Transcribe it with "
        "audio_transcribe and pass the .mid file, or pass a .mid, a project or inline notes."
    )


# --- keys and chords --------------------------------------------------------------------


def _scale_labels() -> dict[int, str]:
    """Mode mask to a readable scale name (first NAMED_SCALES entry per mask wins)."""
    labels: dict[int, str] = {}
    for name in libcantus.NAMED_SCALES:
        labels.setdefault(libcantus.scale_by_name(name, 0)["modeMask12"], name)
    return labels


def _key_label(resolved: Mapping[str, Any]) -> str:
    """A key name such as 'C major', 'A minor' or 'D dorian' from resolved key data."""
    mode = _VARIANT_MODES.get(resolved["variant"]) or _scale_labels().get(
        resolved["scale"]["modeMask12"], "modal"
    )
    return f"{libcantus.format_note(resolved['tonic'])} {mode}"


def _key_name(root_pc: int, mode: str) -> str:
    """A resolvable key name for a tonic pitch class and a mode or scale name."""
    if mode == "major":
        return f"{_MAJOR_TONICS[root_pc]} major"
    if mode in ("minor", "naturalMinor"):
        return f"{_MINOR_TONICS[root_pc]} minor"
    return f"{_MAJOR_TONICS[root_pc]} {mode}"


def _note(tool: str, ref: str | int, what: str) -> dict[str, Any]:
    """A libcantus note with octave from a note name or a MIDI number."""
    if isinstance(ref, int):
        return libcantus.midi_to_note(ref)
    note = libcantus.parse_note(ref)
    if "octave" not in note:
        raise ToolError(
            f"{tool}: {what} '{ref}' has no octave. Write it like '{ref}4' or give a MIDI number."
        )
    return note


def _midi(tool: str, ref: str | int, what: str) -> int:
    return ref if isinstance(ref, int) else int(libcantus.note_to_midi(_note(tool, ref, what)))


def _symbol(chord: Mapping[str, Any]) -> str:
    return str(libcantus.format_chord_symbol(chord))


def _span(symbol: str, start_ppq: float) -> dict[str, Any]:
    chord = libcantus.parse_chord_symbol(symbol)
    span = {"startBeat": start_ppq, "rootPc": chord["rootPc"], "quality": chord["quality"]}
    if chord.get("bassPc") is not None:
        span["bassPc"] = chord["bassPc"]
    return span


def _span_pitch_classes(spans: Sequence[Mapping[str, Any]]) -> list[int]:
    pcs: list[int] = []
    for s in spans:
        bass = [s["bassPc"]] if "bassPc" in s else []
        pcs.extend(
            libcantus.chord_pitch_classes(libcantus.make_chord(s["rootPc"], s["quality"], *bass))
        )
    return pcs


# --- theory_analyze ---------------------------------------------------------------------


class AnalyzeArgs(DetailArgs):
    """Arguments of theory_analyze."""

    source: SourceArg | None = Field(
        default=None,
        description="An audio file, a .mid file, a project file (.sonare.json) or inline "
        "tracks [{name?, program?, channel?, is_drum?, notes: [{pitch, start_ppq, length_ppq, "
        "velocity}]}]. Drum notes are ignored. Audio gives chord-level aspects only. Give "
        "either source or chords.",
    )
    chords: list[ChordLabel] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CHORDS,
        description="Chord labels [{symbol, start_ppq, end_ppq}] instead of a source, analysed "
        "as a progression; each chord lasts until the next one starts. Give either source or "
        "chords.",
    )
    aspects: list[Aspect] | None = Field(
        default=None,
        min_length=1,
        description="What to analyse: key, modulations, chords, roman, cadences, phrases, "
        "reduction, rhythm, motifs (omitted: key, chords, roman, cadences). modulations, rhythm "
        "and motifs need notes.",
    )
    key: str | None = Field(
        default=None,
        description="Key to analyse in, e.g. 'C major', 'A minor', 'D dorian'. Omit to detect it.",
    )
    time_signature: TimeSignature | None = Field(
        default=None,
        description="Time signature {numerator, denominator}. Omit to read it from the source "
        "(the first one of a .mid or project; libcantus assumes 4/4 for inline input).",
    )
    alternatives: bool = Field(
        default=False, description="Also return runner-up key readings and chord readings."
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="Index of the first row of the long lists (chords, roman, reduction).",
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum rows per long list (chords, roman, reduction); 1-1000.",
    )

    @model_validator(mode="after")
    def _one_input(self) -> AnalyzeArgs:
        if (self.source is None) == (self.chords is None):
            raise ValueError("give exactly one of source and chords")
        _check_note_total(self.source)
        if self.chords is not None:
            needs_notes = [a for a in self.aspects or DEFAULT_ASPECTS if a in NOTE_ONLY_ASPECTS]
            if needs_notes:
                raise ValueError(
                    f"aspects {', '.join(needs_notes)} need notes and cannot be read from chord "
                    "labels; pass source instead or drop them"
                )
        return self


class _Material:
    """What theory_analyze reads: notes or chord spans, the key and meter it found."""

    def __init__(self) -> None:
        self.notes: list[dict[str, Any]] = []
        self.spans: list[dict[str, Any]] = []
        self.total_ppq = 0.0
        self.ts: str | None = None
        self.audio_keys: list[dict[str, Any]] = []
        self.derived_from: list[dict[str, Any]] = []
        self.warnings: list[str] = []


def _spans_from_labels(labels: Sequence[ChordLabel], m: _Material) -> None:
    ordered = sorted(labels, key=lambda c: c.start_ppq)
    for a, b in itertools.pairwise(ordered):
        if a.end_ppq != b.start_ppq:
            kind = "overlaps" if a.end_ppq > b.start_ppq else "leaves a gap before"
            m.warnings.append(
                f"chord '{a.symbol}' ({_fmt(a.start_ppq)}-{_fmt(a.end_ppq)}) {kind} "
                f"'{b.symbol}'; each chord is taken to last until the next one starts"
            )
    m.spans = [_span(c.symbol, c.start_ppq) for c in ordered]
    m.total_ppq = ordered[-1].end_ppq


def _from_audio(
    tool: str, path: str, args: AnalyzeArgs, aspects: list[Aspect], m: _Material
) -> None:
    needs_notes = [a for a in aspects if a in NOTE_ONLY_ASPECTS]
    if needs_notes:
        raise _audio_has_no_notes(tool, f"aspects {', '.join(needs_notes)}")
    timeline = any(a in TIMELINE_ASPECTS for a in aspects)
    components: list[leadsheet.Component] = []
    if args.key is None and any(a in KEYED_ASPECTS for a in aspects):
        components.append("key")
    if timeline:
        components.extend(("tempo", "chords"))
        if args.time_signature is None:
            components.append("meter")
    sheet = leadsheet.derive_leadsheet(tool, path, components)
    m.warnings += list(sheet.warnings)
    m.derived_from.append(_derived(sheet, ["key"] if args.key is not None else []))
    m.audio_keys = list(sheet.key_candidates)
    if sheet.time_signatures:
        first = sheet.time_signatures[0]
        m.ts = _ts_text(int(first["numerator"]), int(first["denominator"]))
    if not timeline or not sheet.chord_segments:
        return
    if "start_ppq" not in sheet.chord_segments[0]:
        raise not_supported(tool, "reading chords from audio", "Project.seconds_to_ppq")
    m.spans = [_span(c["symbol"], float(c["start_ppq"])) for c in sheet.chord_segments]
    m.total_ppq = float(sheet.chord_segments[-1]["end_ppq"])


def _from_reference(
    tool: str, kind: project.RefKind, path: Path, args: AnalyzeArgs, m: _Material
) -> None:
    m.notes = _reference_notes(tool, kind, path, drums=False)
    components: list[leadsheet.Component] = ["meter"] if args.time_signature is None else []
    sheet = leadsheet.derive_leadsheet(tool, str(path), components)
    m.warnings += list(sheet.warnings)
    m.derived_from.append(_derived(sheet, ["meter"] if args.time_signature is not None else []))
    if sheet.time_signatures:
        first = sheet.time_signatures[0]
        m.ts = _ts_text(int(first["numerator"]), int(first["denominator"]))
        if len(sheet.time_signatures) > 1:
            m.warnings.append(
                f"the source changes meter {len(sheet.time_signatures) - 1} time(s); it is "
                f"analysed in its first meter {m.ts}. Pass time_signature to choose another"
            )


def _derived(sheet: leadsheet.Leadsheet, overridden: list[str]) -> dict[str, Any]:
    return {
        "argument": "source",
        "kind": sheet.kind,
        "path": str(sheet.path),
        "confidence": dict(sheet.confidence),
        "overridden": overridden,
    }


def _material(tool: str, args: AnalyzeArgs, aspects: list[Aspect]) -> _Material:
    m = _Material()
    if args.chords is not None:
        _spans_from_labels(args.chords, m)
    elif isinstance(args.source, list):
        m.notes = _inline_notes(args.source, drums=False)
    else:
        assert args.source is not None
        kind, path = project.reference_kind(tool, args.source)
        if kind == "audio":
            _from_audio(tool, args.source, args, aspects, m)
        else:
            _from_reference(tool, kind, path, args, m)
    if args.time_signature is not None:
        m.ts = _ts_text(args.time_signature.numerator, args.time_signature.denominator)
    if m.notes:
        m.total_ppq = max(n["startBeat"] + n["durationBeat"] for n in m.notes)
    return m


def _key_reading(
    args: AnalyzeArgs, m: _Material, undetermined: list[str], warnings: list[str]
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """The key to analyse in and its reading: the argument, the audio estimate or detection."""
    if args.key is not None:
        resolved = libcantus.resolve_key(args.key)
        return resolved, {
            "name": _key_label(resolved),
            "source": "argument",
            "rationale": "Key given in the request.",
        }
    if m.audio_keys:
        top = m.audio_keys[0]
        resolved = libcantus.resolve_key(_key_name(int(top["tonic_pc"]), str(top["mode"])))
        reading: dict[str, Any] = {
            "name": _key_label(resolved),
            "confidence": round(float(top["confidence"]), 3),
            "source": "audio",
            "rationale": "Key estimated by libsonare from the audio.",
        }
        if args.alternatives:
            reading["alternatives"] = [
                {
                    "name": _key_name(int(c["tonic_pc"]), str(c["mode"])),
                    "confidence": round(float(c["confidence"]), 3),
                }
                for c in m.audio_keys[1:]
            ]
        return resolved, reading
    if m.notes:
        candidates = libcantus.detect_key_from_notes(m.notes, explain=True)
    elif m.spans:
        warnings.append("the key was estimated from the chord tones only")
        candidates = libcantus.detect_key(_span_pitch_classes(m.spans), explain=True)
    else:
        candidates = []
    if not candidates:
        undetermined.append("key")
        warnings.append("key: undetermined (no pitches to read a key from)")
        return None, None
    top = candidates[0]
    resolved = libcantus.resolve_key(_key_name(top["key"]["rootPc"], top["scaleName"]))
    reading = {
        "name": _key_label(resolved),
        "confidence": round(float(top["score"]), 3),
        "fit": round(float(top["fit"]), 3),
        "source": "detected",
        "rationale": top.get("rationale"),
    }
    if args.alternatives:
        reading["alternatives"] = [
            {
                "name": _key_label(
                    libcantus.resolve_key(_key_name(c["key"]["rootPc"], c["scaleName"]))
                ),
                "confidence": round(float(c["score"]), 3),
                "rationale": c.get("rationale"),
            }
            for c in candidates[1:4]
        ]
    return resolved, reading


def _chord_row(
    seg: Mapping[str, Any], full: bool, confidence: float | None = None
) -> dict[str, Any]:
    chord = seg["chord"]
    row: dict[str, Any] = {
        "start_ppq": seg["startBeat"],
        "end_ppq": seg["endBeat"],
        "symbol": _symbol(chord),
    }
    if full:
        row["root_pc"] = chord["rootPc"]
        row["quality"] = chord["quality"]
    if confidence is not None:
        row["confidence"] = round(float(confidence), 3)
    return row


def _roman_rows(
    segments: Sequence[Mapping[str, Any]],
    resolved: Mapping[str, Any],
    full: bool,
    alternatives: bool,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for seg in segments:
        row = _chord_row(seg, False)
        reading = libcantus.analyze_chord(seg["chord"], resolved, alternatives=alternatives)
        if reading is None:
            rows.append({**row, "roman": None})
            continue
        row.update(
            roman=reading["roman"], function=reading["function"], borrowed=reading["borrowed"]
        )
        if reading.get("source"):
            row["borrowed_from"] = reading["source"]
        if full or alternatives:
            row["rationale"] = reading["rationale"]
        if alternatives and reading.get("alternatives"):
            row["alternatives"] = reading["alternatives"]
        rows.append(row)
    return rows


def _cadence_rows(found: Sequence[Mapping[str, Any]], full: bool) -> list[dict[str, Any]]:
    rows = []
    for c in found:
        cadence = c["cadence"]
        row = {
            "position_ppq": c["atBeat"],
            "type": cadence["type"],
            "from": _symbol(c["from"]),
            "to": _symbol(c["to"]),
            "evaded": cadence.get("evaded"),
            "rationale": cadence["rationale"],
        }
        if full:
            row["strength"] = cadence.get("strength")
            row["root_position"] = cadence.get("rootPosition")
        rows.append(row)
    return rows


def _phrase_rows(found: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    return [
        {
            "start_ppq": p["startBeat"],
            "end_ppq": p["endBeat"],
            "cadence": ((p.get("cadence") or {}).get("cadence") or {}).get("type"),
            "signals": p.get("signals"),
            "confidence": round(float(p["confidence"]), 3),
            "rationale": p["rationale"],
        }
        for p in found
    ]


def _rhythm(found: Mapping[str, Any], full: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bar_count": round(float(found["bars"]), 3),
        "onset_count": found["onsets"],
        "onsets_per_bar": round(float(found["onsetDensity"]), 3),
        "rest_ratio": round(float(found["restRatio"]), 3),
        "syncopation": round(float(found["syncopation"]), 3),
        "off_grid_ratio": round(float(found["offGridRatio"]), 3),
        "rationale": found["rationale"],
    }
    if full:
        out["onsets_by_bar"] = found["barOnsets"]
        out["onsets_by_metric_level"] = found["onsetLevels"]
    return out


def _motif_rows(found: Sequence[Mapping[str, Any]], full: bool) -> list[dict[str, Any]]:
    rows = []
    for motif in found:
        occurrences = motif["occurrences"]
        row: dict[str, Any] = {
            "intervals_semitones": motif["intervals"],
            "rhythm_ratios": motif["rhythm"],
            "occurrence_count": len(occurrences),
            "starts_ppq": [o["startBeat"] for o in occurrences],
            "rationale": motif["rationale"],
        }
        if full:
            row["occurrences"] = [
                {
                    "start_ppq": o["startBeat"],
                    "end_ppq": o["endBeat"],
                    "transpose_semitones": o["transpose"],
                    "time_ratio": o["timeRatio"],
                }
                for o in occurrences
            ]
        rows.append(row)
    return rows


def _analyze_sync(args: AnalyzeArgs, ctx: ToolContext) -> dict[str, Any]:
    tool = ctx.tool
    report = jobs.thread_progress(ctx)
    full = args.detail == "full"
    aspects: list[Aspect] = [a for a in ASPECTS if a in (args.aspects or DEFAULT_ASPECTS)]
    m = _material(tool, args, aspects)
    warnings, undetermined = m.warnings, []
    data: dict[str, Any] = {"aspects": aspects, "derived_from": m.derived_from}
    if not m.notes and not m.spans and not m.audio_keys and args.key is None:
        return {
            **data,
            "summary": "The source has no notes or chords, so there is nothing to analyse.",
            "undetermined": aspects,
            "warnings": warnings,
        }
    resolved, key_reading = _key_reading(args, m, undetermined, warnings)
    parts: list[str] = []
    if "key" in aspects and key_reading is not None:
        data["key"] = key_reading
        conf = key_reading.get("confidence")
        parts.append(f"Key {key_reading['name']}" + (f" (confidence {_fmt(conf)})" if conf else ""))

    report(0.3, "chords")
    timeline: Any = None
    segments: list[dict[str, Any]] = []
    confidences: list[float | None] = []
    if any(a in TIMELINE_ASPECTS for a in aspects):
        options = {k: v for k, v in {"ts": m.ts, "key": resolved}.items() if v}
        if m.notes:
            found = libcantus.chord_timeline_from_notes(m.notes, **options)
            timeline = found["timeline"]
            confidences = list(found.get("segmentConfidence") or [])
        elif m.spans:
            timeline = libcantus.chord_timeline_from_chords(m.spans, m.total_ppq)
        segments = list(timeline.segments) if timeline is not None else []
        if not segments:
            for name in TIMELINE_ASPECTS:
                if name in aspects:
                    undetermined.append(name)
                    warnings.append(f"{name}: undetermined (no chord could be read)")
    confidences += [None] * (len(segments) - len(confidences))
    page = slice(args.offset, args.offset + args.limit)
    total = len(segments)

    if "chords" in aspects and segments:
        data["chord_count"] = total
        data["chords"] = [
            _chord_row(s, full, c) for s, c in list(zip(segments, confidences, strict=True))[page]
        ]
        parts.append(_plural(total, "chord segment"))
    if "modulations" in aspects:
        report(0.4, "modulations")
        found = libcantus.key_timeline_from_notes(m.notes, **({"ts": m.ts} if m.ts else {}))
        if found:
            data["modulations"] = [
                {
                    "start_ppq": k["startBeat"],
                    "end_ppq": k["endBeat"],
                    "key": _key_label(k["key"]),
                    "confidence": round(float(k["confidence"]), 3),
                }
                for k in found
            ]
            parts.append(
                "no modulation" if len(found) == 1 else _plural(len(found) - 1, "key change")
            )
        else:
            undetermined.append("modulations")
            warnings.append("modulations: undetermined (too little material)")
    keyed = [a for a in ("roman", "cadences", "reduction") if a in aspects and segments]
    if resolved is None:
        for name in keyed:
            undetermined.append(name)
            warnings.append(f"{name}: undetermined (no key)")
        keyed = []
    if "roman" in keyed:
        report(0.5, "roman numerals")
        rows = _roman_rows(segments[page], resolved or {}, full, args.alternatives)
        data["roman"] = rows
        if any(r["roman"] is None for r in rows):
            warnings.append("roman: some chords have no numeral in this key")
    if "cadences" in keyed:
        report(0.6, "cadences")
        found = libcantus.detect_cadences(timeline, resolved)
        data["cadences"] = _cadence_rows(found, full)
        kinds = sorted({c["cadence"]["type"] for c in found})
        parts.append(_plural(len(found), "cadence") + (f" ({', '.join(kinds)})" if kinds else ""))
    if "phrases" in aspects and segments:
        report(0.7, "phrases")
        options = {k: v for k, v in {"ts": m.ts, "key": resolved}.items() if v}
        found = libcantus.phrases_from_timeline(timeline, m.notes, **options)
        data["phrases"] = _phrase_rows(found)
        parts.append(_plural(len(found), "phrase"))
    if "reduction" in keyed:
        report(0.8, "reduction")
        found = libcantus.reduce_progression(timeline, resolved)
        data["reduction_count"] = len(found)
        data["reduction"] = [
            {
                "start_ppq": r["startBeat"],
                "end_ppq": r["endBeat"],
                "symbol": _symbol(r["chord"]),
                "level": r["level"],
                "rationale": r["rationale"],
            }
            for r in found[page]
        ]
    if "rhythm" in aspects:
        report(0.9, "rhythm")
        found = libcantus.analyze_rhythm(m.notes, **({"ts": m.ts} if m.ts else {}))
        data["rhythm"] = _rhythm(found, full)
        parts.append(f"rhythm: {found['rationale']}")
    if "motifs" in aspects:
        found = libcantus.extract_motifs(m.notes)
        data["motifs"] = _motif_rows(found, full)
        parts.append(_plural(len(found), "recurring motif") if found else "no recurring motif")

    if undetermined:
        parts.append("undetermined: " + ", ".join(dict.fromkeys(undetermined)))
        data["undetermined"] = list(dict.fromkeys(undetermined))
    summary = "; ".join(parts) + "." if parts else "Nothing to report."
    if args.offset or total > args.offset + args.limit:
        shown = min(args.limit, max(total - args.offset, 0))
        summary += f" Listing {shown} of {total} chord segments from index {args.offset}."
        if args.offset + args.limit < total:
            data["next_offset"] = args.offset + args.limit
    data["offset"] = args.offset
    data["warnings"] = warnings
    return {"summary": summary, **data}


async def _analyze(args: AnalyzeArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = Path(args.source).stem if isinstance(args.source, str) else "theory"
    return ToolResult(await jobs.run_blocking(_analyze_sync, args, ctx, ctx=ctx))


def _inline_progression(bars: int) -> list[dict[str, Any]]:
    triads = ((48, 60, 64, 67), (43, 59, 62, 67), (45, 60, 64, 69), (41, 60, 65, 69))
    notes = [
        {"pitch": p, "start_ppq": bar * 4.0, "length_ppq": 4.0, "velocity": 90}
        for bar in range(bars)
        for p in triads[bar % 4]
    ]
    return [{"name": "piano", "notes": notes}]


def _analyze_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "source": _inline_progression(96),
        "aspects": list(ASPECTS),
        "alternatives": True,
        "limit": MAX_LIMIT,
        "detail": "full",
    }


# --- theory_check -----------------------------------------------------------------------


class PartWritingCheck(StrictModel):
    """Four-part writing rules over a chord progression."""

    kind: Literal["partWriting"] = Field(description="Check name: 'partWriting'.")
    voicings: list[Annotated[list[NoteRef], Field(min_length=1, max_length=16)]] = Field(
        min_length=1,
        max_length=512,
        description="One list of voices per chord, lowest first; notes are names with octave "
        "('C3') or MIDI numbers.",
    )
    chords: list[str] = Field(
        min_length=1, max_length=512, description="One chord symbol per voicing, e.g. ['C', 'Dm']."
    )
    key: str = Field(min_length=1, description="Key, e.g. 'C major'.")


class SpeciesCheck(StrictModel):
    """Species counterpoint against a cantus firmus."""

    kind: Literal["species"] = Field(description="Check name: 'species'.")
    cantus_firmus: list[NoteRef] = Field(
        min_length=2, max_length=128, description="The fixed melody (names with octave or MIDI)."
    )
    counterpoint: list[NoteRef] = Field(
        min_length=2, max_length=512, description="The line written against it."
    )
    species: Annotated[int, OneOf(1, 2, 3, 4, 5)] = Field(
        description="Species 1-5 (note ratio 1:1, 2:1, 4:1, syncopated, free)."
    )
    key: str = Field(min_length=1, description="Mode of the exercise, e.g. 'D dorian'.")
    counterpoint_above: bool = Field(
        default=True, description="Whether the counterpoint sits above the cantus firmus."
    )


class PlayabilityCheck(StrictModel):
    """Whether a part can be played on an instrument."""

    kind: Literal["playability"] = Field(description="Check name: 'playability'.")
    source: SourceArg = Field(
        description="A .mid file, a project file (.sonare.json) or inline tracks [{name?, "
        "program?, channel?, is_drum?, notes: [{pitch, start_ppq, length_ppq, velocity}]}]. "
        "The drums instrument reads the drum notes, the others the non-drum notes."
    )
    instrument: str = Field(
        description="Instrument: " + ", ".join(catalog.PLAYABILITY_PROFILES) + "."
    )
    tempo_bpm: float = Field(
        default=DEFAULT_TEMPO_BPM, gt=0, le=1000, description="Tempo for the timing checks."
    )

    @model_validator(mode="after")
    def _note_total(self) -> PlayabilityCheck:
        _check_note_total(self.source)
        return self


class VoiceLeadingCheck(StrictModel):
    """The voice-leading cost between two voicings."""

    kind: Literal["voiceLeading"] = Field(description="Check name: 'voiceLeading'.")
    from_voicing: list[NoteRef] = Field(
        min_length=1, max_length=16, description="Source voicing, one entry per voice."
    )
    to_voicing: list[NoteRef] = Field(
        min_length=1, max_length=16, description="Target voicing with the same number of voices."
    )


CheckSpec = Annotated[
    PartWritingCheck | SpeciesCheck | PlayabilityCheck | VoiceLeadingCheck,
    Field(discriminator="kind"),
]


class CheckArgs(DetailArgs):
    """Arguments of theory_check."""

    check: CheckSpec = Field(
        description="The check, an object with a 'kind' plus its fields: partWriting {voicings, "
        "chords, key}; species {cantus_firmus, counterpoint, species, key, "
        "counterpoint_above?}; playability {source, instrument, tempo_bpm?}; voiceLeading "
        "{from_voicing, to_voicing}."
    )


def _violation(v: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "kind": v["kind"],
        "voices": v.get("voices", []),
        "from_index": v.get("fromIndex"),
        "to_index": v.get("toIndex"),
        "rationale": v["rationale"],
    }


def _violation_summary(what: str, rows: Sequence[Mapping[str, Any]], note: str = "") -> str:
    if not rows:
        return f"No {what} violations found{note}."
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    listed = ", ".join(f"{k} x{n}" if n > 1 else k for k, n in kinds.items())
    return f"{_plural(len(rows), what + ' violation')}: {listed}{note}."


def _check_part_writing(tool: str, c: PartWritingCheck, full: bool) -> dict[str, Any]:
    if len(c.voicings) != len(c.chords):
        raise ToolError(
            f"{tool}: partWriting needs one chord per voicing (received {len(c.voicings)} "
            f"voicings and {len(c.chords)} chords). Pass lists of the same length."
        )
    voicings = [[_note(tool, n, f"voicing {i} note") for n in v] for i, v in enumerate(c.voicings)]
    chords = [libcantus.parse_chord_symbol(s) for s in c.chords]
    found = [_violation(v) for v in libcantus.check_part_writing(voicings, chords, c.key)]
    return {
        "summary": _violation_summary("part-writing", found),
        "voicing_count": len(voicings),
        "violations": found,
    }


def _check_species(tool: str, c: SpeciesCheck, full: bool) -> dict[str, Any]:
    cf = [_note(tool, n, "cantus firmus note") for n in c.cantus_firmus]
    cp = [_note(tool, n, "counterpoint note") for n in c.counterpoint]
    mode = _key_label(libcantus.resolve_key(c.key))
    found = libcantus.check_species(
        cf, cp, c.species, c.key, counterpoint_above=c.counterpoint_above
    )
    rows = [_violation(v) for v in found]
    return {
        "summary": _violation_summary(f"species-{c.species} counterpoint", rows, f" (mode {mode})"),
        "species": c.species,
        "violations": rows,
    }


def _check_playability(tool: str, c: PlayabilityCheck, full: bool) -> dict[str, Any]:
    profile = catalog.instrument_profile(tool, c.instrument)
    drums = c.instrument == "drums"
    if isinstance(c.source, list):
        notes = _inline_notes(c.source, drums)
    else:
        kind, path = project.reference_kind(tool, c.source)
        if kind == "audio":
            raise _audio_has_no_notes(tool, "playability")
        notes = _reference_notes(tool, kind, path, drums)
    if not notes:
        raise ToolError(
            f"{tool}: the source has no {'drum' if drums else 'non-drum'} notes to check for "
            f"{c.instrument}. Pass a source with such notes or pick another instrument."
        )
    found = libcantus.playability(notes, profile, c.tempo_bpm)
    rows = [
        {
            "kind": issue["type"],
            "note_indices": issue.get("notes") or [],
            "start_ppq": issue.get("startBeat"),
            "impossible": issue.get("impossible"),
            "layer": issue.get("layer"),
            "rationale": issue["message"],
        }
        for issue in found["issues"]
    ]
    impossible = sum(1 for r in rows if r["impossible"])
    data: dict[str, Any] = {
        "summary": f"{_plural(len(notes), 'note')} on {profile['name']} at {_fmt(c.tempo_bpm)} "
        f"BPM: difficulty {_fmt(float(found['difficulty']))}, {_plural(len(rows), 'issue')} "
        f"({impossible} impossible).",
        "difficulty": round(float(found["difficulty"]), 4),
        "note_count": len(notes),
        "violations": rows,
    }
    if full:
        data["placements"] = [
            {"note_index": p["note"], **_fingering(p.get("fingering"))} for p in found["placements"]
        ]
    return data


def _fingering(fingering: Mapping[str, Any] | None) -> dict[str, Any]:
    if not fingering:
        return {}
    out: dict[str, Any] = {}
    if "string" in fingering:
        out["string_index"] = fingering["string"]
    if "fret" in fingering:
        out["fret"] = fingering["fret"]
    return out


def _check_voice_leading(tool: str, c: VoiceLeadingCheck, full: bool) -> dict[str, Any]:
    if len(c.from_voicing) != len(c.to_voicing):
        raise ToolError(
            f"{tool}: voiceLeading compares voicings with the same number of voices (received "
            f"{len(c.from_voicing)} and {len(c.to_voicing)}). Pass lists of equal length."
        )
    src = [_midi(tool, n, "from_voicing note") for n in c.from_voicing]
    dst = [_midi(tool, n, "to_voicing note") for n in c.to_voicing]
    cost = float(libcantus.voice_leading_cost(src, dst))
    moves = [
        {
            "voice_index": i,
            "from": libcantus.format_note(libcantus.midi_to_note(s)),
            "to": libcantus.format_note(libcantus.midi_to_note(t)),
            "motion_semitones": t - s,
        }
        for i, (s, t) in enumerate(zip(src, dst, strict=True))
    ]
    motion = sum(abs(m["motion_semitones"]) for m in moves)
    return {
        "summary": f"Voice-leading cost {_fmt(cost)} (lower is smoother; total motion "
        f"{motion} semitones).",
        "cost": cost,
        "moves": moves,
        "violations": [],
    }


_CHECKS: dict[str, Callable[[str, Any, bool], dict[str, Any]]] = {
    "partWriting": _check_part_writing,
    "species": _check_species,
    "playability": _check_playability,
    "voiceLeading": _check_voice_leading,
}


async def _check(args: CheckArgs, ctx: ToolContext) -> ToolResult:
    source = getattr(args.check, "source", None)
    ctx.stem = Path(source).stem if isinstance(source, str) else "theory"
    run = _CHECKS[args.check.kind]
    data = await jobs.run_blocking(run, ctx.tool, args.check, args.detail == "full", ctx=ctx)
    return ToolResult({**data, "check": args.check.kind})


def _check_probe(fx: Fixtures) -> dict[str, Any]:
    first, second = ["C3", "G3", "E4"], ["D3", "A3", "F4"]
    return {
        "check": {
            "kind": "partWriting",
            "voicings": [first if i % 2 == 0 else second for i in range(400)],
            "chords": ["C" if i % 2 == 0 else "Dm" for i in range(400)],
            "key": "C major",
        },
        "detail": "full",
    }


# --- theory_lookup ----------------------------------------------------------------------


class LookupArgs(DetailArgs):
    """Arguments of theory_lookup."""

    op: str = Field(
        min_length=1,
        max_length=100,
        description="libcantus function name, e.g. 'parse_chord_symbol' or "
        "'transpose_chord_symbol'; list them with music_catalog kind 'theoryOps'.",
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments by parameter name, as music_catalog kind 'theoryOps' lists "
        "them. An omitted optional parameter takes the library's own default; null is passed "
        "as null. A variadic parameter takes a JSON array.",
    )


def _signature_text(op: str, signature: inspect.Signature) -> str:
    names = []
    for p in signature.parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            names.append(f"{p.name}[]")
        else:
            names.append(p.name + ("" if p.default is p.empty else "?"))
    return f"{op}({', '.join(names)})"


def _did_you_mean(name: str, candidates: Iterable[str]) -> str:
    close = suggest(name, candidates)
    return f" (did you mean {', '.join(repr(c) for c in close)}?)" if close else ""


def _bad_args(tool: str, op: str, signature: inspect.Signature, what: str) -> ToolError:
    return ToolError(
        f"{tool}: {what}. Pass the arguments of {_signature_text(op, signature)} by name "
        "('?' marks an optional one)."
    )


def bind_arguments(
    tool: str, op: str, signature: inspect.Signature, given: Mapping[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Positional and keyword arguments of ``op`` from arguments given by name.

    An omitted optional positional parameter followed by a given one is sent as
    ``libcantus.UNSET``; trailing omitted ones are left out, and null stays null.
    """
    params = signature.parameters
    unknown = [k for k in given if k not in params]
    if unknown:
        hints = [f"{k!r}" + _did_you_mean(k, params) for k in unknown]
        raise _bad_args(tool, op, signature, f"{op} has no parameter {', '.join(hints)}")
    positional: list[Any] = []
    keywords: dict[str, Any] = {}
    gap = 0
    missing: list[str] = []
    for p in params.values():
        if p.kind is p.VAR_POSITIONAL:
            if p.name in given:
                values = given[p.name]
                if not isinstance(values, list):
                    raise _bad_args(tool, op, signature, f"{p.name} must be a JSON array")
                positional += [libcantus.UNSET] * gap + values
                gap = 0
        elif p.kind is p.KEYWORD_ONLY:
            if p.name in given:
                keywords[p.name] = given[p.name]
            elif p.default is p.empty:
                missing.append(p.name)
        elif p.name in given:
            positional += [libcantus.UNSET] * gap + [given[p.name]]
            gap = 0
        elif p.default is p.empty:
            missing.append(p.name)
        else:
            gap += 1
    if missing:
        raise _bad_args(tool, op, signature, f"{op} needs {', '.join(missing)}")
    try:
        signature.bind(*positional, **keywords)
    except TypeError as exc:
        raise _bad_args(tool, op, signature, f"the arguments do not fit {op}: {exc}") from exc
    return positional, keywords


def _resolve_op(tool: str, op: str) -> tuple[Callable[..., Any], inspect.Signature]:
    if op in cantus_ops.EXCLUDED:
        raise ToolError(
            f"{tool}: op '{op}' cannot be called through theory_lookup: "
            f"{cantus_ops.EXCLUDED[op]}. Use theory_analyze or theory_check for the analyses "
            "that need it."
        )
    exposed = cantus_ops.exposed_ops()
    catalog.require_name(tool, "op", op, list(exposed))
    return cantus_ops.public_functions()[op], exposed[op]


def _result_summary(op: str, result: Any) -> str:
    if result is None:
        return f"{op} returned null (undetermined)."
    if isinstance(result, list):
        return f"{op} returned a list of {len(result)} item(s)."
    if isinstance(result, dict):
        return f"{op} returned an object with {len(result)} field(s)."
    return f"{op} returned {result!r}."[:200]


async def _lookup(args: LookupArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = "theory"
    fn, signature = _resolve_op(ctx.tool, args.op)
    positional, keywords = bind_arguments(ctx.tool, args.op, signature, args.args)
    result = await jobs.run_blocking(lambda: fn(*positional, **keywords), ctx=ctx)
    data: dict[str, Any] = {
        "summary": _result_summary(args.op, result),
        "op": args.op,
        "result": result,
    }
    if args.detail == "full":
        data["signature"] = cantus_ops.describe(args.op)["parameters"]
    return ToolResult(data)


def _lookup_probe(fx: Fixtures) -> dict[str, Any]:
    return {"op": "progressions", "args": {}}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=ANALYZE,
            title="Analyse the harmony of music",
            description=(
                "Analyses a .mid file, a project file, an audio file, inline notes or chord "
                "labels: the key (with runner-up readings), key changes, the chord per segment, "
                "Roman numerals, cadences, phrases, a reduced progression, the rhythm and "
                "recurring motifs, each with the library's rationale; a reading that cannot be "
                "made is reported as undetermined. Audio gives the chord-level aspects only "
                "(from its key and chord estimates); for its notes, transcribe it with "
                "audio_transcribe first. Positions are quarter notes (_ppq). Not for one chord, "
                "scale or interval fact (use theory_lookup) or for rule checks (use "
                "theory_check). Example: "
                '{"chords": [{"symbol": "C", "start_ppq": 0, "end_ppq": 4}, {"symbol": "G7", '
                '"start_ppq": 4, "end_ppq": 8}, {"symbol": "C", "start_ppq": 8, "end_ppq": 12}], '
                '"aspects": ["key", "roman", "cadences"]}.'
            ),
            input_model=AnalyzeArgs,
            handler=_analyze,
            read_only=True,
            truncatable=(
                "chords",
                "roman",
                "reduction",
                "phrases",
                "cadences",
                "motifs",
                "modulations",
            ),
            budget_probe=_analyze_probe,
        ),
        ToolDef(
            name=CHECK,
            title="Check part writing, counterpoint and playability",
            description=(
                "Checks music against rules: four-part writing (parallel fifths and octaves, "
                "spacing, voice crossing), species counterpoint (species 1-5 against a cantus "
                "firmus), whether a bass, guitar or drum part is playable (range, stretch, limb "
                "conflicts, difficulty), and the voice-leading cost between two voicings. "
                "Violations come back as kind, voices, from_index, to_index and a rationale. "
                "Not for naming the harmony (use theory_analyze) or for looking up facts (use "
                "theory_lookup). Example: "
                '{"check": {"kind": "partWriting", "voicings": [["C3","G3","E4"],'
                '["D3","A3","F4"]], "chords": ["C","Dm"], "key": "C major"}}.'
            ),
            input_model=CheckArgs,
            handler=_check,
            read_only=True,
            truncatable=("violations", "placements", "moves"),
            budget_probe=_check_probe,
        ),
        ToolDef(
            name=LOOKUP,
            title="Call a libcantus theory function",
            description=(
                "Calls one libcantus music-theory function by its Python name with arguments "
                "by parameter name and returns the library's result unchanged under 'result' "
                "(libcantus's own camelCase keys). Covers chord and key parsing and spelling, "
                "scales, intervals, Roman numerals, chord scales, substitutions, key "
                "relations, transposition, note, MIDI and frequency conversion, instrument "
                "ranges, tempo and duration math, and generators that take plain data. List "
                "the functions and their parameters with music_catalog kind 'theoryOps'. "
                "Functions that need handles, callbacks or model instances are refused; use "
                "theory_analyze, theory_check or midi_compose for those. Example: "
                '{"op": "transpose_chord_symbol", "args": {"text": "Am7", "semitones": 2}}.'
            ),
            input_model=LookupArgs,
            handler=_lookup,
            read_only=True,
            truncatable=("result",),
            budget_probe=_lookup_probe,
        ),
    ]
