"""The theory_analyze tool over libcantus.

``theory_analyze`` reads a music reference (audio, .mid or project file), inline notes or chord
labels. References go through ``core.leadsheet.derive_leadsheet``; audio yields chord-level
aspects only (its key and chord estimates), the other references yield their notes. It returns
typed readings in this server's naming, each with the library's rationale; an empty reading is
reported as undetermined.

Positions are quarter-note PPQ, which is also libcantus's beat unit. libcantus failures reach
the server unchanged and are reported by error code.
"""

from __future__ import annotations

import itertools
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import libcantus
from pydantic import Field, field_validator, model_validator

from ..core import cantus_ops, jobs, leadsheet, project, theory_notes
from ..core.piece import derived_record, fmt
from ..core.response import num
from ..core.schema import (
    MAX_LIMIT,
    MAX_OFFSET,
    DetailArgs,
    Fixtures,
    StrictModel,
    TimeSignature,
    ToolContext,
    ToolDef,
    ToolResult,
    no_repeats,
)
from ..core.theory_notes import SourceArg

ANALYZE = "theory_analyze"

MAX_CHORDS = 4096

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
    "tempo": "confidence of the derived tempo in [0, 1]",
    "key": "confidence of the derived key in [0, 1]",
    "chords": "mean confidence of the derived chords in [0, 1]",
}


# Tonic spellings used when a detected key is turned back into a key name.
_MAJOR_TONICS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MINOR_TONICS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")


# --- inline notes and chord labels ------------------------------------------------------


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


def _ts_text(numerator: int, denominator: int) -> str:
    return f"{numerator}/{denominator}"


# --- keys and chords --------------------------------------------------------------------


def _key_name(root_pc: int, mode: str) -> str:
    """A resolvable key name for a tonic pitch class and a mode or scale name."""
    if mode == "major":
        return f"{_MAJOR_TONICS[root_pc]} major"
    if mode in ("minor", "naturalMinor"):
        return f"{_MINOR_TONICS[root_pc]} minor"
    return f"{_MAJOR_TONICS[root_pc]} {mode}"


def _span(symbol: str, start_ppq: float) -> dict[str, Any]:
    return cantus_ops.chord_span(libcantus.parse_chord_symbol(symbol), start_ppq)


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
        description="Chord labels [{symbol, start_ppq, end_ppq}] instead of a source, analyzed "
        "as a progression; each chord lasts until the next one starts. Give either source or "
        "chords.",
    )
    aspects: list[Aspect] | None = Field(
        default=None,
        min_length=1,
        description="What to analyze: key, modulations, chords, roman, cadences, phrases, "
        "reduction, rhythm, motifs (omitted: key, chords, roman, cadences). modulations, rhythm "
        "and motifs need notes.",
    )
    key: str | None = Field(
        default=None,
        description="Key to analyze in, e.g. 'C major', 'A minor', 'D dorian'. Omit to detect it.",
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

    _unique = field_validator("aspects")(no_repeats)

    @model_validator(mode="after")
    def _one_input(self) -> AnalyzeArgs:
        if (self.source is None) == (self.chords is None):
            raise ValueError("give exactly one of source and chords")
        theory_notes.check_note_total(self.source)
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


def _take_first_ts(m: _Material, sheet: leadsheet.Leadsheet) -> None:
    """Adopt the first time signature of ``sheet``, if it has any."""
    if sheet.time_signatures:
        first = sheet.time_signatures[0]
        m.ts = _ts_text(int(first["numerator"]), int(first["denominator"]))


def _ts_opts(m: _Material, key: Any = None) -> dict[str, Any]:
    """The ``ts`` and ``key`` keyword arguments libcantus takes, omitting unset ones."""
    return {k: v for k, v in {"ts": m.ts, "key": key}.items() if v}


def _spans_from_labels(labels: Sequence[ChordLabel], m: _Material) -> None:
    ordered = sorted(labels, key=lambda c: c.start_ppq)
    for a, b in itertools.pairwise(ordered):
        if a.end_ppq != b.start_ppq:
            kind = "overlaps" if a.end_ppq > b.start_ppq else "leaves a gap before"
            m.warnings.append(
                f"chord '{a.symbol}' ({fmt(a.start_ppq)}-{fmt(a.end_ppq)}) {kind} "
                f"'{b.symbol}'; each chord is taken to last until the next one starts"
            )
    m.spans = [_span(c.symbol, c.start_ppq) for c in ordered]
    m.total_ppq = ordered[-1].end_ppq


def _from_audio(
    tool: str, path: str, args: AnalyzeArgs, aspects: list[Aspect], m: _Material
) -> None:
    needs_notes = [a for a in aspects if a in NOTE_ONLY_ASPECTS]
    if needs_notes:
        raise theory_notes.audio_has_no_notes(tool, f"aspects {', '.join(needs_notes)}")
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
    m.derived_from.append(
        derived_record(
            "source",
            sheet.kind,
            sheet.path,
            sheet.confidence,
            ["key"] if args.key is not None else [],
        )
    )
    m.audio_keys = list(sheet.key_candidates)
    _take_first_ts(m, sheet)
    if not timeline or not sheet.chord_segments:
        return
    m.spans = [_span(c["symbol"], float(c["start_ppq"])) for c in sheet.chord_segments]
    m.total_ppq = float(sheet.chord_segments[-1]["end_ppq"])


def _from_reference(
    tool: str, kind: project.RefKind, path: Path, args: AnalyzeArgs, m: _Material
) -> None:
    m.notes = theory_notes.reference_notes(tool, kind, path, drums=False)
    components: list[leadsheet.Component] = ["meter"] if args.time_signature is None else []
    sheet = leadsheet.derive_leadsheet(tool, str(path), components)
    m.warnings += list(sheet.warnings)
    m.derived_from.append(
        derived_record(
            "source",
            sheet.kind,
            sheet.path,
            sheet.confidence,
            ["meter"] if args.time_signature is not None else [],
        )
    )
    _take_first_ts(m, sheet)
    if len(sheet.time_signatures) > 1:
        m.warnings.append(
            f"the source changes meter {len(sheet.time_signatures) - 1} time(s); it is "
            f"analyzed in its first meter {m.ts}. Pass time_signature to choose another"
        )


def _material(tool: str, args: AnalyzeArgs, aspects: list[Aspect]) -> _Material:
    m = _Material()
    if args.chords is not None:
        _spans_from_labels(args.chords, m)
    elif isinstance(args.source, list):
        m.notes = theory_notes.inline_notes(args.source, drums=False)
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
            "name": cantus_ops.key_label(resolved),
            "source": "argument",
            "rationale": "Key given in the request.",
        }
    if m.audio_keys:
        top = m.audio_keys[0]
        resolved = libcantus.resolve_key(_key_name(int(top["tonic_pc"]), str(top["mode"])))
        reading: dict[str, Any] = {
            "name": cantus_ops.key_label(resolved),
            "confidence": num(top["confidence"], 3),
            "source": "audio",
            "rationale": "Key estimated by libsonare from the audio.",
        }
        if args.alternatives:
            reading["alternatives"] = [
                {
                    "name": _key_name(int(c["tonic_pc"]), str(c["mode"])),
                    "confidence": num(c["confidence"], 3),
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
        "name": cantus_ops.key_label(resolved),
        "confidence": num(top["score"], 3),
        "fit": num(top["fit"], 3),
        "source": "detected",
        "rationale": top.get("rationale"),
    }
    if args.alternatives:
        reading["alternatives"] = [
            {
                "name": cantus_ops.key_label(
                    libcantus.resolve_key(_key_name(c["key"]["rootPc"], c["scaleName"]))
                ),
                "confidence": num(c["score"], 3),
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
        "symbol": cantus_ops.chord_symbol(chord),
    }
    if full:
        row["root_pc"] = chord["rootPc"]
        row["quality"] = chord["quality"]
    if confidence is not None:
        row["confidence"] = num(confidence, 3)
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
            "from": cantus_ops.chord_symbol(c["from"]),
            "to": cantus_ops.chord_symbol(c["to"]),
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
            "confidence": num(p["confidence"], 3),
            "rationale": p["rationale"],
        }
        for p in found
    ]


def _rhythm(found: Mapping[str, Any], full: bool) -> dict[str, Any]:
    out: dict[str, Any] = {
        "bar_count": num(found["bars"], 3),
        "onset_count": found["onsets"],
        "onsets_per_bar": num(found["onsetDensity"], 3),
        "rest_ratio": num(found["restRatio"], 3),
        "syncopation": num(found["syncopation"], 3),
        "off_grid_ratio": num(found["offGridRatio"], 3),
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
            "summary": "The source has no notes or chords, so there is nothing to analyze.",
            "undetermined": aspects,
            "warnings": warnings,
        }
    resolved, key_reading = _key_reading(args, m, undetermined, warnings)
    parts: list[str] = []
    if "key" in aspects and key_reading is not None:
        data["key"] = key_reading
        conf = key_reading.get("confidence")
        shown = f" (confidence {fmt(conf)})" if conf is not None else ""
        parts.append(f"Key {key_reading['name']}{shown}")

    report(0.3, "chords")
    timeline: Any = None
    segments: list[dict[str, Any]] = []
    confidences: list[float | None] = []
    if any(a in TIMELINE_ASPECTS for a in aspects):
        options = _ts_opts(m, resolved)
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
            _chord_row(s, full, c) for s, c in zip(segments[page], confidences[page], strict=True)
        ]
        parts.append(theory_notes.plural(total, "chord segment"))
    if "modulations" in aspects:
        report(0.4, "modulations")
        found = libcantus.key_timeline_from_notes(m.notes, **_ts_opts(m))
        if found:
            data["modulations"] = [
                {
                    "start_ppq": k["startBeat"],
                    "end_ppq": k["endBeat"],
                    "key": cantus_ops.key_label(k["key"]),
                    "confidence": num(k["confidence"], 3),
                }
                for k in found
            ]
            parts.append(
                "no modulation"
                if len(found) == 1
                else theory_notes.plural(len(found) - 1, "key change")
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
        parts.append(
            theory_notes.plural(len(found), "cadence") + (f" ({', '.join(kinds)})" if kinds else "")
        )
    if "phrases" in aspects and segments:
        report(0.7, "phrases")
        options = _ts_opts(m, resolved)
        found = libcantus.phrases_from_timeline(timeline, m.notes, **options)
        data["phrases"] = _phrase_rows(found)
        parts.append(theory_notes.plural(len(found), "phrase"))
    if "reduction" in keyed:
        report(0.8, "reduction")
        found = libcantus.reduce_progression(timeline, resolved)
        data["reduction_count"] = len(found)
        data["reduction"] = [
            {
                "start_ppq": r["startBeat"],
                "end_ppq": r["endBeat"],
                "symbol": cantus_ops.chord_symbol(r["chord"]),
                "level": r["level"],
                "rationale": r["rationale"],
            }
            for r in found[page]
        ]
    if "rhythm" in aspects:
        report(0.9, "rhythm")
        found = libcantus.analyze_rhythm(m.notes, **_ts_opts(m))
        data["rhythm"] = _rhythm(found, full)
        parts.append(f"rhythm: {found['rationale']}")
    if "motifs" in aspects:
        found = libcantus.extract_motifs(m.notes)
        data["motifs"] = _motif_rows(found, full)
        parts.append(
            theory_notes.plural(len(found), "recurring motif") if found else "no recurring motif"
        )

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
    ctx.stem = theory_notes.stem(args.source)
    data = await jobs.run_blocking(_analyze_sync, args, ctx, ctx=ctx)
    return ToolResult(data, paged=("chords", "roman", "reduction"))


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


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=ANALYZE,
            title="Analyze the harmony of music",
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
    ]
