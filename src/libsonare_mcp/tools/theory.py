"""Theory tools: theory_analyze, theory_lookup, theory_check and theory_call.

Thin surface over libcantus. Notes come from ``core.score`` sources (drums are dropped when
flattening) or from chord labels; libcantus gets real ChordTimeline objects, never
callbacks. Keys are resolved once with ``resolve_key`` and passed as resolved data. Every
reading carries the library's rationale, and an empty result is reported as undetermined.
``theory_lookup`` and ``theory_check`` take ``args`` that are validated per query / check
against a pydantic model, with close-name suggestions for unknown keys. Times are
quarter-note beats.
"""

from __future__ import annotations

import itertools
import json
import sys
from collections.abc import Callable
from pathlib import Path
from typing import Annotated, Any, Literal

from pydantic import ConfigDict, Field, PrivateAttr, ValidationError, model_validator

from ..core import jobs
from ..core.catalog import PLAYABILITY_PROFILES, cantus, instrument_profile, theory_op
from ..core.errors import ToolError, unknown_name_message
from ..core.schema import (
    DETAIL_FIELD,
    Detail,
    Fixtures,
    OneOf,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.score import (
    SOURCE_HELP,
    ChordLabel,
    Score,
    chords_to_segments,
    load_source,
    parse_grid,
    select_tracks,
    timeline_to_json,
)

SourceArg = str | dict[str, Any] | list[dict[str, Any]]
TrackRef = str | int
NoteRef = str | Annotated[int, Field(ge=0, le=127)]

MAX_OFFSET = 2**31 - 1
MAX_LIMIT = 1000
CALL_TIMEOUT_SECONDS = 30.0
TS_PATTERN = r"^[1-9][0-9]?/(1|2|4|8|16|32|64)$"
GRID_PATTERN = r"^1/(1|2|4|8|16|32|64)[t.]?$"
ASPECTS = (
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
DEFAULT_ASPECTS = ("key", "chords", "roman", "cadences")
NOTE_ONLY_ASPECTS = ("modulations", "rhythm", "motifs")
NOTE_SYSTEMS = ("english", "german", "japanese", "italian", "fixedDo")
# Tonic spellings used when a detected key is turned back into a key name.
_MAJOR_TONICS = ("C", "Db", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")
_MINOR_TONICS = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "G#", "A", "Bb", "B")
_CONSONANCE = ("perfect consonance", "imperfect consonance", "dissonance")

_TRACKS_HELP = (
    "Track names or 0-based indices to include (default: every non-drum track); an unknown "
    "name is an error with suggestions."
)


def _article(noun: str) -> str:
    return ("an " if noun[0] in "aeiou" else "a ") + noun


def _fmt(x: float) -> str:
    return f"{x:.3f}".rstrip("0").rstrip(".")


def _stem(source: Any) -> str:
    return Path(source).stem if isinstance(source, str) and source else "theory"


# --- libcantus helpers --------------------------------------------------------------------


def _scale_labels() -> dict[int, str]:
    """Mode mask to a readable scale name (first NAMED_SCALES entry per mask wins)."""
    lib = cantus()
    labels: dict[int, str] = {}
    for name in lib.NAMED_SCALES:
        mask = lib.scale_by_name(name, 0)["modeMask12"]
        labels.setdefault(mask, name)
    labels[1453] = "minor"
    labels[2741] = "major"
    return labels


def _key_label(resolved: dict[str, Any]) -> str:
    """A key name such as 'C major', 'A minor' or 'D dorian' from resolved key data."""
    lib = cantus()
    variant = resolved["variant"]
    if variant == "major":
        mode = "major"
    elif variant == "natural":
        mode = "minor"
    elif variant == "harmonic":
        mode = "harmonic minor"
    elif variant == "melodic":
        mode = "melodic minor"
    else:
        mode = _scale_labels().get(resolved["scale"]["modeMask12"], "modal")
    return f"{lib.format_note(resolved['tonic'])} {mode}"


def _resolve_key(tool: str, text: str, what: str = "key") -> dict[str, Any]:
    lib = cantus()
    try:
        return lib.resolve_key(text)
    except lib.CantusError as exc:
        raise ToolError(
            f"{tool}: {what} '{text}' is not a key name ({exc}). Write it like 'C major', "
            "'A minor', 'D dorian' or 'F# harmonicMinor'."
        ) from exc


def _note(tool: str, ref: str | int, what: str = "note") -> dict[str, Any]:
    """A libcantus Note (with octave) from a note name or a MIDI number."""
    lib = cantus()
    if isinstance(ref, int):
        return lib.midi_to_note(ref)
    try:
        note = lib.parse_note(ref)
    except lib.CantusError as exc:
        raise ToolError(
            f"{tool}: {what} '{ref}' is not a note name ({exc}). Write names like 'C4', 'Bb3', "
            "'F#5' (also 'Do4' or 'ハ4') or give a MIDI number."
        ) from exc
    if "octave" not in note:
        raise ToolError(
            f"{tool}: {what} '{ref}' has no octave. Write it like '{ref}4' or give a MIDI number."
        )
    return note


def _pitch_class(tool: str, ref: str | int) -> int:
    """A pitch class from a note name (octave optional) or the pitch class of a MIDI number."""
    lib = cantus()
    if isinstance(ref, int):
        return ref % 12
    try:
        return int(lib.note_to_pitch_class(lib.parse_note(ref)))
    except lib.CantusError as exc:
        raise ToolError(
            f"{tool}: note '{ref}' is not a note name ({exc}). Write names like 'C', 'Bb', 'F#4'."
        ) from exc


def _midi(tool: str, ref: str | int, what: str = "note") -> int:
    if isinstance(ref, int):
        return ref
    return int(cantus().note_to_midi(_note(tool, ref, what)))


def _chord(tool: str, symbol: str) -> dict[str, Any]:
    lib = cantus()
    try:
        return lib.parse_chord_symbol(symbol)
    except lib.CantusError as exc:
        raise ToolError(
            f"{tool}: chord symbol '{symbol}' is not recognised ({exc}). Use symbols such as "
            "'C', 'Am7', 'F#m7b5' or 'G7/B'."
        ) from exc


def _symbol(chord: dict[str, Any]) -> str:
    return str(cantus().format_chord_symbol(chord))


def _flat_notes(
    tool: str, score: Score, selectors: list[TrackRef] | None, drums: bool
) -> list[dict[str, Any]]:
    """Notes of the selected tracks (drum or non-drum), sorted by onset then pitch."""
    picked = select_tracks(tool, score, selectors)
    rows = [
        {
            "pitch": n.pitch,
            "startBeat": n.start_beat,
            "durationBeat": n.duration_beat,
            "velocity": n.velocity,
        }
        for i in picked
        if score.tracks[i].is_drum == drums
        for n in score.tracks[i].notes
    ]
    rows.sort(key=lambda r: (r["startBeat"], r["pitch"]))
    return rows


# --- args models validated per query / check -----------------------------------------------


class _Args(StrictModel):
    """Base of the per-query argument models; ``from``/``to`` style aliases also work by name."""

    model_config = ConfigDict(validate_by_name=True, validate_by_alias=True)


def _parse_args(tool: str, kind: str, models: dict[str, type[_Args]], raw: dict[str, Any]) -> Any:
    """Validate ``raw`` against the model of ``kind``; unknown keys get close-name suggestions."""
    model = models[kind]
    try:
        return model.model_validate(raw)
    except ValidationError as err:
        known = [f.alias or n for n, f in model.model_fields.items()]
        parts: list[str] = []
        for item in err.errors(include_url=False)[:8]:
            loc = ".".join(str(p) for p in item.get("loc", ())) or "(args)"
            if item["type"] == "extra_forbidden":
                parts.append(
                    f"args.{loc}: " + unknown_name_message("argument", str(item["loc"][-1]), known)
                )
            elif item["type"] == "missing":
                parts.append(f"args.{loc}: required for '{kind}'")
            else:
                parts.append(f"args.{loc}: {item.get('msg', 'invalid value')}")
        raise ToolError(
            f"{tool}: invalid args for '{kind}': {'; '.join(parts)}. "
            f"Valid arguments: {', '.join(known)}."
        ) from err


def _exactly_one(tool: str, kind: str, given: dict[str, Any]) -> str:
    present = [k for k, v in given.items() if v is not None]
    if len(present) != 1:
        raise ToolError(
            f"{tool}: '{kind}' needs exactly one of {', '.join(given)} "
            f"(received: {', '.join(present) or 'none'}). Pass just one."
        )
    return present[0]


# --- theory_analyze -------------------------------------------------------------------------


class TheoryAnalyzeInput(StrictModel):
    """Arguments of theory_analyze."""

    source: SourceArg | None = Field(
        default=None,
        description=SOURCE_HELP + " Drum tracks are ignored. Give either source or chords.",
    )
    chords: list[ChordLabel] | None = Field(
        default=None,
        min_length=1,
        description="Chord labels {symbol, startBeat, endBeat} instead of a source; sorted by "
        "start, analysed as a progression. Give either source or chords.",
    )
    aspects: list[Literal[*ASPECTS]] | None = Field(  # type: ignore[valid-type]
        default=None,
        min_length=1,
        description="What to analyse: key, modulations, chords, roman, cadences, phrases, "
        "reduction, rhythm, motifs (default: key, chords, roman, cadences). modulations, "
        "rhythm and motifs need notes (source).",
    )
    key: str | None = Field(
        default=None,
        description="Key to analyse in, e.g. 'C major', 'A minor', 'D dorian' (default: the "
        "score's key, else detected).",
    )
    tracks: list[TrackRef] | None = Field(default=None, min_length=1, description=_TRACKS_HELP)
    ts: str | None = Field(
        default=None,
        pattern=TS_PATTERN,
        description="Time signature such as '3/4' or '6/8' (default: the score's first meter, "
        "4/4 for chord labels).",
    )
    alternatives: bool = Field(
        default=False,
        description="Also return the runner-up key readings and per-chord alternatives.",
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="Index of the first row to return in the long lists (chords, roman, "
        "reduction).",
    )
    limit: int = Field(
        default=200,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum rows per long list (chords, roman, reduction); 1-1000, default 200.",
    )
    detail: Detail = DETAIL_FIELD

    @model_validator(mode="after")
    def _one_input(self) -> TheoryAnalyzeInput:
        if (self.source is None) == (self.chords is None):
            raise ToolError(
                "theory_analyze: give exactly one of 'source' (MIDI, score JSON or notes) or "
                "'chords' (a list of chord labels). Pass just one."
            )
        if self.chords is not None:
            wanted = self.aspects or DEFAULT_ASPECTS
            needs_notes = [a for a in wanted if a in NOTE_ONLY_ASPECTS]
            if needs_notes:
                raise ToolError(
                    f"theory_analyze: aspect(s) {', '.join(needs_notes)} read notes and cannot "
                    "be computed from chord labels. Pass 'source' instead, or drop them."
                )
            if self.tracks is not None:
                raise ToolError(
                    "theory_analyze: 'tracks' selects tracks of a source and cannot be used "
                    "with 'chords'. Drop it."
                )
        return self


def _undetermined(name: str, why: str, undetermined: list[str], warnings: list[str]) -> None:
    undetermined.append(name)
    warnings.append(f"{name}: undetermined ({why}).")


def _detect_key_reading(
    notes: list[dict[str, Any]], chord_pcs: list[int], alternatives: bool
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    """Detect the key from notes (or chord tones); returns (resolved key, reading)."""
    lib = cantus()
    if notes:
        cands = lib.detect_key_from_notes(notes, explain=True)
    else:
        cands = lib.detect_key(chord_pcs, explain=True) if chord_pcs else []
    if not cands:
        return None, None

    def name_of(cand: dict[str, Any]) -> str:
        root = cand["key"]["rootPc"]
        scale = cand["scaleName"]
        if scale == "major":
            return f"{_MAJOR_TONICS[root]} major"
        if scale == "naturalMinor":
            return f"{_MINOR_TONICS[root]} minor"
        return f"{_MAJOR_TONICS[root]} {scale}"

    top = cands[0]
    resolved = lib.resolve_key(name_of(top))
    reading: dict[str, Any] = {
        "name": _key_label(resolved),
        "confidence": round(float(top["score"]), 3),
        "fit": round(float(top["fit"]), 3),
        "source": "detected",
        "rationale": top.get("rationale"),
    }
    if alternatives:
        reading["alternatives"] = [
            {
                "name": _key_label(lib.resolve_key(name_of(c))),
                "confidence": round(float(c["score"]), 3),
                "rationale": c.get("rationale"),
            }
            for c in cands[1:4]
        ]
    return resolved, reading


def _chord_row(seg: dict[str, Any], conf: float | None, full: bool) -> dict[str, Any]:
    row = {"start_beat": seg["startBeat"], "end_beat": seg["endBeat"], "symbol": seg["symbol"]}
    if full:
        row["root_pc"] = seg["rootPc"]
        row["quality"] = seg["quality"]
    if conf is not None:
        row["confidence"] = round(float(conf), 3)
    return row


def _analyze_sync(args: TheoryAnalyzeInput, ctx: ToolContext) -> dict[str, Any]:
    tool = ctx.tool
    lib = cantus()
    report = jobs.thread_progress(ctx)
    full = args.detail == "full"
    aspects = [a for a in ASPECTS if a in (args.aspects or DEFAULT_ASPECTS)]
    warnings: list[str] = []
    undetermined: list[str] = []
    notes: list[dict[str, Any]] = []
    spans: list[dict[str, Any]] = []
    total_beats = 0.0
    score_key: str | None = None
    ts = args.ts

    if isinstance(args.source, list) and not args.source:
        pass  # an empty note array is reported as "no notes" below
    elif args.source is not None:
        score = load_source(tool, args.source)
        notes = _flat_notes(tool, score, args.tracks, drums=False)
        total_beats = max((n["startBeat"] + n["durationBeat"] for n in notes), default=0.0)
        score_key = score.key
        if ts is None:
            first = score.time_signatures[0]
            ts = f"{first.numerator}/{first.denominator}"
    else:
        assert args.chords is not None
        labels = sorted(args.chords, key=lambda c: c.start_beat)
        for a, b in itertools.pairwise(labels):
            if a.end_beat != b.start_beat:
                kind = "overlaps" if a.end_beat > b.start_beat else "leaves a gap before"
                warnings.append(
                    f"chord '{a.symbol}' ({_fmt(a.start_beat)}-{_fmt(a.end_beat)}) {kind} "
                    f"'{b.symbol}'; each chord is taken to last until the next one starts."
                )
        for seg in chords_to_segments(tool, labels):
            chord = seg["chord"]
            span = {"startBeat": seg["startBeat"], "rootPc": chord["rootPc"]}
            span["quality"] = chord["quality"]
            if chord.get("bassPc") is not None:
                span["bassPc"] = chord["bassPc"]
            spans.append(span)
        total_beats = labels[-1].end_beat

    if not notes and not spans:
        return {
            "summary": "The source has no notes, so there is nothing to analyse (aspects "
            f"{', '.join(aspects)} are undetermined).",
            "aspects": aspects,
            "undetermined": aspects,
        }

    # key: argument, then the score's own, then detection
    resolved: dict[str, Any] | None = None
    key_reading: dict[str, Any] | None = None
    if args.key is not None:
        resolved = _resolve_key(tool, args.key)
        key_reading = {"name": _key_label(resolved), "source": "argument"}
        key_reading["rationale"] = "Key given in the request."
    elif score_key:
        try:
            stored: dict[str, Any] = lib.resolve_key(score_key)
            resolved = stored
            key_reading = {"name": _key_label(stored), "source": "score"}
            key_reading["rationale"] = "Key stored in the score."
        except lib.CantusError:
            warnings.append(f"the score's key '{score_key}' is not readable and was ignored.")
    keyed_aspects = ("key", "roman", "cadences", "reduction", "phrases", "chords")
    if resolved is None and any(a in aspects for a in keyed_aspects):
        chord_pcs: list[int] = []
        if not notes:
            for s in spans:
                chord = lib.make_chord(
                    s["rootPc"], s["quality"], *([s["bassPc"]] if "bassPc" in s else [])
                )
                chord_pcs.extend(lib.chord_pitch_classes(chord))
            warnings.append("the key was estimated from the chord tones only.")
        resolved, key_reading = _detect_key_reading(notes, chord_pcs, args.alternatives)
        if resolved is None:
            _undetermined("key", "no pitches to read a key from", undetermined, warnings)

    data: dict[str, Any] = {"aspects": aspects}
    summary_parts: list[str] = []
    if "key" in aspects:
        data["key"] = key_reading
        if key_reading:
            conf = key_reading.get("confidence")
            summary_parts.append(
                f"Key {key_reading['name']}" + (f" (confidence {_fmt(conf)})" if conf else "")
            )

    # chord timeline, shared by chords / roman / cadences / reduction / phrases
    tl: Any = None
    raw_chords: list[dict[str, Any]] = []
    segs: list[dict[str, Any]] = []
    confidences: list[float | None] = []
    needs_timeline = any(
        a in aspects for a in ("chords", "roman", "cadences", "reduction", "phrases")
    )
    report(0.2, "chords")
    if needs_timeline:
        if notes:
            opts: dict[str, Any] = {"ts": ts, "key": resolved}
            res = lib.chord_timeline_from_notes(notes, **{k: v for k, v in opts.items() if v})
            tl = res["timeline"]
            segs = timeline_to_json(res)
            confidences = list(res.get("segmentConfidence") or [None] * len(segs))
        else:
            tl = lib.chord_timeline_from_chords(spans, total_beats)
            segs = timeline_to_json(tl)
            confidences = [None] * len(segs)
        raw_chords = [s["chord"] for s in tl.segments]
        if not segs:
            for name in ("chords", "roman", "cadences", "reduction", "phrases"):
                if name in aspects:
                    _undetermined(name, "no chord could be read", undetermined, warnings)
            needs_timeline = False

    total_rows = len(segs)
    page = slice(args.offset, args.offset + args.limit)
    if "chords" in aspects and needs_timeline:
        data["chords_total"] = total_rows
        data["chords"] = [
            _chord_row(s, c, full) for s, c in list(zip(segs, confidences, strict=True))[page]
        ]
        data["chords_rationale"] = (
            "Chords are fitted to the notes per harmonic-rhythm segment; confidence is the "
            "library's per-segment score."
            if notes
            else "Chords as given."
        )
        summary_parts.append(f"{total_rows} chord segment{'s' if total_rows != 1 else ''}")

    if "modulations" in aspects:
        report(0.4, "modulations")
        kt = lib.key_timeline_from_notes(notes, **({"ts": ts} if ts else {}))
        if kt:
            data["modulations"] = [
                {
                    "start_beat": k["startBeat"],
                    "end_beat": k["endBeat"],
                    "key": _key_label(k["key"]),
                    "confidence": round(float(k["confidence"]), 3),
                }
                for k in kt
            ]
            summary_parts.append(
                "no modulation"
                if len(kt) == 1
                else f"{len(kt) - 1} key change{'s' if len(kt) > 2 else ''}"
            )
        else:
            _undetermined("modulations", "too little material", undetermined, warnings)

    if "roman" in aspects and needs_timeline:
        report(0.5, "roman numerals")
        if resolved is None:
            _undetermined("roman", "no key", undetermined, warnings)
        else:
            rows: list[dict[str, Any]] = []
            for seg, chord in zip(segs[page], raw_chords[page], strict=True):
                reading = lib.analyze_chord(chord, resolved)
                if reading is None:
                    rows.append({**_chord_row(seg, None, False), "roman": None})
                    continue
                row = _chord_row(seg, None, False)
                row.update(
                    roman=reading["roman"],
                    function=reading["function"],
                    borrowed=reading["borrowed"],
                )
                if full or args.alternatives:
                    row["rationale"] = reading["rationale"]
                if args.alternatives and reading.get("alternatives"):
                    row["alternatives"] = reading["alternatives"]
                rows.append(row)
            data["roman"] = rows
            data["roman_rationale"] = (
                f"Numerals are read against {_key_label(resolved)}; 'function' is the "
                "tonic / subdominant / dominant role of the degree."
            )
            if any(r.get("roman") is None for r in rows):
                _undetermined("roman (some chords)", "no numeral", undetermined, warnings)

    if "cadences" in aspects and needs_timeline:
        report(0.6, "cadences")
        if resolved is None:
            _undetermined("cadences", "no key", undetermined, warnings)
        else:
            found = lib.detect_cadences(tl, resolved)
            data["cadences"] = [
                {
                    "at_beat": c["atBeat"],
                    "type": c["cadence"]["type"],
                    "from": _symbol(c["from"]),
                    "to": _symbol(c["to"]),
                    "strength": c["cadence"].get("strength"),
                    "evaded": c["cadence"].get("evaded"),
                    "rationale": c["cadence"]["rationale"],
                }
                for c in found
            ]
            kinds = sorted({c["cadence"]["type"] for c in found})
            summary_parts.append(
                f"{len(found)} cadence{'s' if len(found) != 1 else ''}"
                + (f" ({', '.join(kinds)})" if kinds else "")
            )

    if "phrases" in aspects and needs_timeline:
        report(0.7, "phrases")
        extra = {k: v for k, v in {"ts": ts, "key": resolved}.items() if v}
        found = lib.phrases_from_timeline(tl, notes, **extra)
        data["phrases"] = [
            {
                "start_beat": p["startBeat"],
                "end_beat": p["endBeat"],
                "cadence": (p.get("cadence") or {}).get("cadence", {}).get("type"),
                "signals": p.get("signals"),
                "confidence": round(float(p["confidence"]), 3),
                "rationale": p["rationale"],
            }
            for p in found
        ]
        summary_parts.append(f"{len(found)} phrase{'s' if len(found) != 1 else ''}")

    if "reduction" in aspects and needs_timeline:
        report(0.8, "reduction")
        if resolved is None:
            _undetermined("reduction", "no key", undetermined, warnings)
        else:
            red = lib.reduce_progression(tl, resolved)
            data["reduction_total"] = len(red)
            data["reduction"] = [
                {
                    "start_beat": r["startBeat"],
                    "end_beat": r["endBeat"],
                    "symbol": _symbol(r["chord"]),
                    "level": r["level"],
                    "rationale": r["rationale"],
                }
                for r in red[page]
            ]

    if "rhythm" in aspects:
        report(0.9, "rhythm")
        rh = lib.analyze_rhythm(notes, **({"ts": ts} if ts else {}))
        rhythm: dict[str, Any] = {
            "bars": round(float(rh["bars"]), 3),
            "onsets": rh["onsets"],
            "onset_density_per_bar": round(float(rh["onsetDensity"]), 3),
            "rest_ratio": round(float(rh["restRatio"]), 3),
            "syncopation": round(float(rh["syncopation"]), 3),
            "off_grid_ratio": round(float(rh["offGridRatio"]), 3),
            "rationale": rh["rationale"],
        }
        if full:
            rhythm["bar_onsets"] = rh["barOnsets"]
            rhythm["onset_levels"] = rh["onsetLevels"]
        data["rhythm"] = rhythm
        summary_parts.append(f"rhythm: {rh['rationale']}")

    if "motifs" in aspects:
        found = lib.extract_motifs(notes)
        data["motifs"] = [
            {
                "intervals": m["intervals"],
                "rhythm": m["rhythm"],
                "occurrence_count": len(m["occurrences"]),
                "start_beats": [o["startBeat"] for o in m["occurrences"]],
                **(
                    {
                        "occurrences": [
                            {
                                "start_beat": o["startBeat"],
                                "end_beat": o["endBeat"],
                                "transpose": o["transpose"],
                                "time_ratio": o["timeRatio"],
                            }
                            for o in m["occurrences"]
                        ]
                    }
                    if full
                    else {}
                ),
                "rationale": m["rationale"],
            }
            for m in found
        ]
        summary_parts.append(
            f"{len(found)} recurring motif{'s' if len(found) != 1 else ''}"
            if found
            else "no recurring motif"
        )

    if undetermined:
        summary_parts.append("undetermined: " + ", ".join(undetermined))
    summary = "; ".join(summary_parts) + "." if summary_parts else "Nothing to report."
    if args.offset or total_rows > args.offset + args.limit:
        shown = min(args.limit, max(total_rows - args.offset, 0))
        summary += f" Listing {shown} of {total_rows} segments from index {args.offset}."
        if args.offset + args.limit < total_rows:
            data["next_offset"] = args.offset + args.limit
    data["offset"] = args.offset
    data["summary"] = summary
    if undetermined:
        data["undetermined"] = undetermined
    if warnings:
        data["warnings"] = warnings
    return data


async def _analyze(args: TheoryAnalyzeInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(args.source)
    data = await jobs.run_blocking(_analyze_sync, args, ctx, ctx=ctx)
    return ToolResult(data)


def _inline_progression(bars: int) -> list[dict[str, Any]]:
    triads = ((48, 60, 64, 67), (43, 59, 62, 67), (45, 60, 64, 69), (41, 60, 65, 69))
    rows: list[dict[str, Any]] = []
    for bar in range(bars):
        for pitch in triads[bar % 4]:
            rows.append(
                {"pitch": pitch, "startBeat": bar * 4.0, "durationBeat": 4.0, "velocity": 90}
            )
    return rows


def _analyze_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "source": _inline_progression(96),
        "aspects": list(ASPECTS),
        "alternatives": True,
        "limit": MAX_LIMIT,
        "detail": "full",
    }


# --- theory_lookup --------------------------------------------------------------------------

QUERIES = (
    "chord",
    "identify_chord",
    "scale",
    "identify_key",
    "interval",
    "roman",
    "chord_scales",
    "substitutions",
    "key_relations",
    "transpose",
    "convert",
    "instrument",
    "tempo_math",
)

_LIMIT_FIELD: Any = Field(default=5, ge=1, le=50, description="Maximum rows to return (1-50).")


class _ChordArgs(_Args):
    symbol: str = Field(min_length=1, description="Chord symbol such as 'Cmaj7', 'F#m7b5', 'G7/B'.")
    key: str | None = Field(default=None, description="Key for note spelling, e.g. 'Eb major'.")


class _IdentifyChordArgs(_Args):
    notes: list[NoteRef] = Field(
        min_length=1,
        max_length=12,
        description="Sounding notes as names with octave ('C4') or MIDI numbers; the lowest is "
        "the bass.",
    )
    limit: int = _LIMIT_FIELD


class _ScaleArgs(_Args):
    scale: str = Field(
        min_length=1,
        description="Root and scale: 'C major', 'A minor', 'D dorian', 'C blues', "
        "'F# harmonicMinor' (names from music_catalog kind=scales).",
    )


class _IdentifyKeyArgs(_Args):
    notes: list[NoteRef] = Field(
        min_length=1,
        max_length=128,
        description="Notes as names ('C', 'F#4') or MIDI numbers; octave is ignored, repeats "
        "count as weight.",
    )
    limit: int = Field(default=3, ge=1, le=50, description="Maximum readings (1-50).")


class _IntervalArgs(_Args):
    name: str | None = Field(
        default=None, description="Interval name such as 'M3', 'P5', 'A4', '-m6' (descending)."
    )
    semitones: int | None = Field(
        default=None, ge=0, le=48, description="Interval size in semitones (0-48)."
    )
    from_: str | None = Field(
        default=None, alias="from", description="Lower note with octave ('C4'); needs 'to'."
    )
    to: str | None = Field(default=None, description="Upper note with octave ('E4'); needs 'from'.")


class _RomanArgs(_Args):
    key: str = Field(min_length=1, description="Key, e.g. 'C major' or 'A minor'.")
    chord: str | None = Field(
        default=None, description="Chord symbol to name as a numeral ('G7' -> 'V7')."
    )
    roman: str | None = Field(
        default=None,
        description="Numeral to turn into a chord ('V7', 'bVII', 'ii').",
    )


class _ChordScalesArgs(_Args):
    chord: str = Field(min_length=1, description="Chord symbol, e.g. 'G7'.")
    scale: str | None = Field(
        default=None,
        description="A scale name such as 'mixolydian': returns its available tensions and "
        "avoid notes over the chord (default: rank the chord's scales).",
    )
    limit: int = _LIMIT_FIELD


class _SubstitutionsArgs(_Args):
    chord: str = Field(min_length=1, description="Chord symbol to substitute, e.g. 'G7'.")
    key: str = Field(min_length=1, description="Key the chord sits in, e.g. 'C major'.")
    melody: list[str] | None = Field(
        default=None,
        description="Melody pitch classes ('G', 'B') a substitute must keep (default: none).",
    )
    interchange: bool = Field(
        default=False, description="Also list the modal-interchange (borrowed) chords of the key."
    )


class _KeyRelationsArgs(_Args):
    key: str = Field(min_length=1, description="Key, e.g. 'A minor'.")


class _TransposeArgs(_Args):
    semitones: int = Field(ge=-48, le=48, description="Shift in semitones (negative = down).")
    note: str | None = Field(default=None, description="Note to transpose, e.g. 'C4' or 'Bb'.")
    chord: str | None = Field(default=None, description="Chord symbol to transpose, e.g. 'Am7'.")
    spelling: Literal["sharp", "flat"] | None = Field(
        default=None, description="Prefer sharps or flats for the result (default: library's)."
    )


class _ConvertArgs(_Args):
    note: str | None = Field(
        default=None, description="Note name with octave in any system: 'C#4', 'Do4', 'ハ4'."
    )
    midi: int | None = Field(default=None, ge=0, le=127, description="MIDI note number.")
    frequency: float | None = Field(
        default=None, gt=0, le=30000, allow_inf_nan=False, description="Frequency in Hz."
    )
    cents_between: list[float] | None = Field(
        default=None,
        min_length=2,
        max_length=2,
        description="Two frequencies in Hz [a, b]: the interval a -> b in cents.",
    )
    name_system: str | None = Field(
        default=None, description="A note name to identify the naming system of ('Do', 'ハ')."
    )


class _InstrumentArgs(_Args):
    name: str = Field(
        min_length=1,
        description="Instrument: bass4, bass5, guitar, guitar_drop_d, drums, or a transposing "
        "instrument such as clarinetBb, altoSax, hornF.",
    )
    note: str | None = Field(
        default=None,
        description="Written note with octave for a transposing instrument ('C5'); returns the "
        "sounding pitch.",
    )


class _TempoMathArgs(_Args):
    bpm: float = Field(
        gt=0, le=1000, allow_inf_nan=False, description="Tempo in quarter notes/min."
    )
    note_value: str | None = Field(
        default=None,
        pattern=GRID_PATTERN,
        description="Note value as '1/N' with optional 't' (triplet) or '.' (dotted), e.g. "
        "'1/8.' (default: a table of common values).",
    )


_LOOKUP_MODELS: dict[str, type[_Args]] = {
    "chord": _ChordArgs,
    "identify_chord": _IdentifyChordArgs,
    "scale": _ScaleArgs,
    "identify_key": _IdentifyKeyArgs,
    "interval": _IntervalArgs,
    "roman": _RomanArgs,
    "chord_scales": _ChordScalesArgs,
    "substitutions": _SubstitutionsArgs,
    "key_relations": _KeyRelationsArgs,
    "transpose": _TransposeArgs,
    "convert": _ConvertArgs,
    "instrument": _InstrumentArgs,
    "tempo_math": _TempoMathArgs,
}


def _spelled(notes: list[dict[str, Any]]) -> list[str]:
    lib = cantus()
    return [lib.format_note(n) for n in notes]


def _q_chord(tool: str, a: _ChordArgs) -> dict[str, Any]:
    lib = cantus()
    chord = _chord(tool, a.symbol)
    if a.key is not None:
        key = _resolve_key(tool, a.key)
        notes = lib.spell_chord(chord, key["tonic"], key)
    else:
        notes = lib.spell_chord_from_root(chord, chord["rootSpelling"])
    pcs = lib.chord_pitch_classes(chord, include_bass=True)
    return {
        "summary": f"{_symbol(chord)}: {', '.join(_spelled(notes))} ({chord['quality']}).",
        "symbol": _symbol(chord),
        "root_pc": chord["rootPc"],
        "quality": chord["quality"],
        "intervals": chord["intervals"],
        "pitch_classes": pcs,
        "notes": _spelled(notes),
        "bass_pc": chord.get("bassPc"),
    }


def _q_identify_chord(tool: str, a: _IdentifyChordArgs) -> dict[str, Any]:
    lib = cantus()
    pitches = sorted(_midi(tool, n) for n in a.notes)
    found = lib.detect_chord(pitches)
    if not found:
        return {"summary": "No chord fits these notes (undetermined).", "candidates": []}
    rows = []
    for c in found[: a.limit]:
        args = [c["rootPc"], c["quality"]] + ([c["bassPc"]] if c.get("bassPc") is not None else [])
        rows.append(
            {
                "symbol": _symbol(lib.make_chord(*args)),
                "exact": c["exact"],
                "inversion": c.get("inversion"),
                "missing_pcs": c["missingPcs"],
                "extra_pcs": c["extraPcs"],
            }
        )
    return {
        "summary": f"Best reading: {rows[0]['symbol']}"
        + (" (exact match)." if rows[0]["exact"] else " (approximate match)."),
        "candidates": rows,
    }


def _q_scale(tool: str, a: _ScaleArgs) -> dict[str, Any]:
    lib = cantus()
    key = _resolve_key(tool, a.scale, "scale")
    pcs = lib.scale_tones_in_degree_order(key)
    names = _spelled(lib.spell_pitch_classes(pcs, key["tonic"], key))
    return {
        "summary": f"{_key_label(key)}: {' '.join(names)}.",
        "name": _key_label(key),
        "pitch_classes": pcs,
        "notes": names,
        "mode_mask": lib.scale_of(key)["modeMask12"],
    }


def _q_identify_key(tool: str, a: _IdentifyKeyArgs) -> dict[str, Any]:
    lib = cantus()
    pcs = [_pitch_class(tool, n) for n in a.notes]
    found = lib.detect_key(pcs, explain=True)
    if not found:
        return {"summary": "No key fits these notes (undetermined).", "candidates": []}
    rows = []
    for c in found[: a.limit]:
        root = c["key"]["rootPc"]
        tonics = _MINOR_TONICS if c["mode"] == "minor" else _MAJOR_TONICS
        label = "minor" if c["scaleName"] == "naturalMinor" else c["scaleName"]
        rows.append(
            {
                "name": f"{tonics[root]} {label}",
                "score": round(float(c["score"]), 3),
                "fit": round(float(c["fit"]), 3),
                "rationale": c.get("rationale"),
            }
        )
    return {
        "summary": f"Most likely key: {rows[0]['name']} (score {_fmt(rows[0]['score'])}).",
        "candidates": rows,
    }


def _q_interval(tool: str, a: _IntervalArgs) -> dict[str, Any]:
    lib = cantus()
    mode = _exactly_one(
        tool,
        "interval",
        {
            "name": a.name,
            "semitones": a.semitones,
            "from/to": (a.from_, a.to) if a.from_ is not None or a.to is not None else None,
        },
    )
    if mode == "from/to":
        if a.from_ is None or a.to is None:
            raise ToolError(f"{tool}: 'from' and 'to' go together. Give both notes.")
        iv = lib.spelled_interval(_note(tool, a.from_, "from"), _note(tool, a.to, "to"))
    elif mode == "name":
        assert a.name is not None
        try:
            iv = lib.parse_interval(a.name)
        except lib.CantusError as exc:
            raise ToolError(
                f"{tool}: interval '{a.name}' is not recognised ({exc}). Use names like 'M3', "
                "'P5', 'A4', 'd5' or '-m6'."
            ) from exc
    else:
        assert a.semitones is not None
        cls = lib.classify_interval(a.semitones)
        return {
            "summary": f"{a.semitones} semitones is {_article(_CONSONANCE[cls])} "
            "(two-voice reading).",
            "semitones": a.semitones,
            "consonance": _CONSONANCE[cls],
        }
    two_voice = lib.classify_spelled_interval(iv)
    steps = abs(iv["semitones"])
    return {
        "summary": f"{iv['quality']}{iv['number']} = {steps} semitones"
        f"{' descending' if iv['descending'] else ''}, {_article(_CONSONANCE[two_voice])}.",
        "number": iv["number"],
        "quality": iv["quality"],
        "semitones": iv["semitones"],
        "descending": iv["descending"],
        "consonance": _CONSONANCE[two_voice],
    }


def _q_roman(tool: str, a: _RomanArgs) -> dict[str, Any]:
    lib = cantus()
    _exactly_one(tool, "roman", {"chord": a.chord, "roman": a.roman})
    key = _resolve_key(tool, a.key)
    if a.roman is not None:
        try:
            chord = lib.roman_to_chord(a.roman, key)
        except lib.CantusError as exc:
            raise ToolError(
                f"{tool}: numeral '{a.roman}' is not readable ({exc}). Use numerals like "
                "'V7', 'ii', 'bVII', 'viio'."
            ) from exc
        return {
            "summary": f"{a.roman} in {_key_label(key)} is {_symbol(chord)}.",
            "roman": a.roman,
            "symbol": _symbol(chord),
            "root_pc": chord["rootPc"],
            "quality": chord["quality"],
        }
    assert a.chord is not None
    chord = _chord(tool, a.chord)
    reading = lib.analyze_chord(chord, key)
    explain = lib.explain_roman(chord, key)
    return {
        "summary": f"{_symbol(chord)} in {_key_label(key)} is {explain['roman']} "
        f"({reading['function']}).",
        "symbol": _symbol(chord),
        "roman": explain["roman"],
        "function": reading["function"],
        "borrowed": reading["borrowed"],
        "source": reading.get("source"),
        "rationale": explain["rationale"],
        "alternatives": explain.get("alternatives", []),
    }


def _q_chord_scales(tool: str, a: _ChordScalesArgs) -> dict[str, Any]:
    lib = cantus()
    chord = _chord(tool, a.chord)
    if a.scale is not None:
        try:
            tensions = lib.available_tensions(chord, a.scale)
            avoid = lib.avoid_notes(chord, a.scale)
        except lib.CantusError as exc:
            raise ToolError(
                f"{tool}: scale '{a.scale}' is not usable ({exc}). Use a name from "
                "music_catalog kind=scales, e.g. 'mixolydian'."
            ) from exc
        return {
            "summary": f"Over {_symbol(chord)} in {a.scale}: tensions {tensions}, avoid {avoid} "
            "(pitch classes).",
            "scale": a.scale,
            "tension_pcs": tensions,
            "avoid_pcs": avoid,
        }
    report = lib.chord_scale_report(chord, a.limit)
    return {
        "summary": f"{len(report)} scale(s) fit {_symbol(chord)}; best: "
        f"{report[0]['name'] if report else 'none (undetermined)'}.",
        "scales": [
            {
                "name": r["name"],
                "tension_pcs": r["tensions"],
                "avoid_pcs": r["avoid"],
                "passing_pcs": r["passing"],
            }
            for r in report
        ],
    }


def _q_substitutions(tool: str, a: _SubstitutionsArgs) -> dict[str, Any]:
    lib = cantus()
    chord = _chord(tool, a.chord)
    key = _resolve_key(tool, a.key)
    extra = {"melody_pcs": [_pitch_class(tool, m) for m in a.melody]} if a.melody else {}
    subs = lib.substitute_chord(chord, key, **extra)
    data: dict[str, Any] = {
        "summary": f"{len(subs)} substitute(s) for {_symbol(chord)} in {_key_label(key)}.",
        "substitutions": [
            {
                "symbol": _symbol(s["chord"]),
                "type": s["type"],
                "roman": s["roman"],
                "function": s["function"],
            }
            for s in subs
        ],
    }
    if a.interchange:
        data["interchange"] = [
            {"symbol": _symbol(p["chord"]), "roman": p["roman"], "source": p["source"]}
            for p in lib.modal_interchange_palette(key)
        ]
    return data


def _q_key_relations(tool: str, a: _KeyRelationsArgs) -> dict[str, Any]:
    lib = cantus()
    key = _resolve_key(tool, a.key)
    rows = [
        {"relation": r["relation"], "key": _key_label(r)}
        for r in lib.related_keys_of(key["tonic"], key)
    ]
    relative = _key_label(lib.relative_key_of(key["tonic"], key))
    parallel = _key_label(lib.parallel_key_of(key["tonic"], key))
    return {
        "summary": f"{_key_label(key)}: relative {relative}, parallel {parallel}.",
        "key": _key_label(key),
        "relative": relative,
        "parallel": parallel,
        "related": rows,
    }


def _q_transpose(tool: str, a: _TransposeArgs) -> dict[str, Any]:
    lib = cantus()
    _exactly_one(tool, "transpose", {"note": a.note, "chord": a.chord})
    if a.note is not None:
        try:
            note = lib.parse_note(a.note)
        except lib.CantusError as exc:
            raise ToolError(f"{tool}: note '{a.note}' is not a note name ({exc}).") from exc
        out = lib.transpose_note(
            note, a.semitones, **({"spelling": a.spelling} if a.spelling else {})
        )
        return {
            "summary": f"{a.note} {a.semitones:+d} semitones = {lib.format_note(out)}.",
            "result": lib.format_note(out),
        }
    assert a.chord is not None
    _chord(tool, a.chord)
    opts = {"spelling": a.spelling} if a.spelling else {}
    out_symbol = lib.transpose_chord_symbol(a.chord, a.semitones, *([opts] if opts else []))
    return {
        "summary": f"{a.chord} {a.semitones:+d} semitones = {out_symbol}.",
        "result": out_symbol,
    }


def _q_convert(tool: str, a: _ConvertArgs) -> dict[str, Any]:
    lib = cantus()
    mode = _exactly_one(
        tool,
        "convert",
        {
            "note": a.note,
            "midi": a.midi,
            "frequency": a.frequency,
            "cents_between": a.cents_between,
            "name_system": a.name_system,
        },
    )
    if mode == "cents_between":
        assert a.cents_between is not None
        if min(a.cents_between) <= 0:
            raise ToolError(f"{tool}: cents_between needs two positive frequencies in Hz.")
        cents = float(lib.cents_between_freq(*a.cents_between))
        return {
            "summary": f"{_fmt(a.cents_between[0])} Hz to {_fmt(a.cents_between[1])} Hz is "
            f"{_fmt(round(cents, 3))} cents.",
            "cents": round(cents, 3),
        }
    if mode == "name_system":
        assert a.name_system is not None
        try:
            system = lib.detect_note_name_system(a.name_system)
        except lib.CantusError as exc:
            raise ToolError(
                f"{tool}: '{a.name_system}' is not a note name in any known system ({exc}). "
                f"Systems: {', '.join(NOTE_SYSTEMS)}; e.g. 'C', 'Do', 'ハ', 'fis'."
            ) from exc
        return {
            "summary": f"'{a.name_system}' is written in the {system} system.",
            "system": system,
        }

    cents_off = 0.0
    if mode == "note":
        assert a.note is not None
        note = _note(tool, a.note)
        midi = int(lib.note_to_midi(note))
    elif mode == "midi":
        assert a.midi is not None
        midi = a.midi
        note = lib.midi_to_note(midi)
    else:
        assert a.frequency is not None
        step = float(lib.step_of(a.frequency))
        midi = round(step)
        cents_off = float(lib.cents_from_nearest_step(a.frequency))
        note = lib.midi_to_note(midi)
    hz = float(lib.frequency_of(midi))
    names = {s: lib.format_note(note, system=s) for s in NOTE_SYSTEMS}
    data: dict[str, Any] = {
        "summary": f"{names['english']} = MIDI {midi} = {_fmt(round(hz, 3))} Hz"
        + (f" ({cents_off:+.1f} cents off the input)." if mode == "frequency" else "."),
        "midi": midi,
        "frequency_hz": round(hz, 4),
        "pitch_class": midi % 12,
        "names": names,
    }
    if mode == "note":
        data["detected_system"] = _detect_system(a.note)
    if mode == "frequency":
        data["cents_from_nearest_step"] = round(cents_off, 3)
    return data


def _detect_system(text: str | None) -> str | None:
    lib = cantus()
    try:
        return str(lib.detect_note_name_system(text))
    except lib.CantusError:
        return None


def _q_instrument(tool: str, a: _InstrumentArgs) -> dict[str, Any]:
    lib = cantus()
    transposing = list(lib.TRANSPOSING_INSTRUMENTS)
    if a.name in PLAYABILITY_PROFILES:
        profile = instrument_profile(tool, a.name)
        rng = lib.instrument_range(profile)
        data: dict[str, Any] = {
            "summary": f"{profile['name']}: MIDI {rng['low']}-{rng['high']}, polyphony "
            f"{profile['polyphony']}.",
            "name": profile["name"],
            "range": {
                "low": rng["low"],
                "high": rng["high"],
                "low_name": lib.format_note(lib.midi_to_note(rng["low"])),
                "high_name": lib.format_note(lib.midi_to_note(rng["high"])),
            },
            "polyphony": profile["polyphony"],
            "articulations": profile["articulations"],
        }
        for key in ("tuning", "frets", "maxStretch", "limbs"):
            if key in profile:
                data[key] = profile[key]
        return data
    if a.name not in transposing:
        pool = [*PLAYABILITY_PROFILES, *transposing]
        raise ToolError(
            f"{tool}: " + unknown_name_message("instrument", a.name, pool) + " Use music_catalog "
            "kind=instruments for the list."
        )
    iv = lib.instrument_transposition(a.name)
    data = {
        "summary": f"{a.name} sounds {abs(iv['semitones'])} semitones "
        f"{'below' if iv['semitones'] < 0 else 'above'} written pitch.",
        "name": a.name,
        "transposition_semitones": iv["semitones"],
        "interval": f"{iv['quality']}{iv['number']}" + (" down" if iv["descending"] else " up"),
    }
    if a.note is not None:
        written = _note(tool, a.note, "written note")
        sounding = lib.to_sounding_pitch(written, a.name)
        data["written"] = lib.format_note(written)
        data["sounding"] = lib.format_note(sounding)
        data["summary"] += f" Written {data['written']} sounds {data['sounding']}."
    return data


def _q_tempo_math(tool: str, a: _TempoMathArgs) -> dict[str, Any]:
    beat_ms = 60000.0 / a.bpm
    if a.note_value is not None:
        beats = parse_grid(tool, a.note_value)
        return {
            "summary": f"At {_fmt(a.bpm)} BPM a {a.note_value} note lasts "
            f"{_fmt(round(beats * beat_ms, 3))} ms.",
            "ms": round(beats * beat_ms, 4),
            "beats": round(beats, 6),
        }
    rows = []
    for n in (1, 2, 4, 8, 16, 32):
        for suffix in ("", ".", "t"):
            if suffix == "t" and n == 1:
                continue
            value = f"1/{n}{suffix}"
            beats = parse_grid(tool, value)
            rows.append(
                {"note_value": value, "ms": round(beats * beat_ms, 3), "beats": round(beats, 6)}
            )
    return {
        "summary": f"At {_fmt(a.bpm)} BPM a quarter note lasts {_fmt(round(beat_ms, 3))} ms "
        f"({_fmt(round(1000.0 / beat_ms, 4))} beats/s).",
        "beat_ms": round(beat_ms, 4),
        "values": rows,
    }


_QUERY_HANDLERS: dict[str, Callable[[str, Any], dict[str, Any]]] = {
    "chord": _q_chord,
    "identify_chord": _q_identify_chord,
    "scale": _q_scale,
    "identify_key": _q_identify_key,
    "interval": _q_interval,
    "roman": _q_roman,
    "chord_scales": _q_chord_scales,
    "substitutions": _q_substitutions,
    "key_relations": _q_key_relations,
    "transpose": _q_transpose,
    "convert": _q_convert,
    "instrument": _q_instrument,
    "tempo_math": _q_tempo_math,
}

_LOOKUP_ARGS_TABLE = (
    "args per query: chord {symbol, key?}; identify_chord {notes, limit?}; scale {scale}; "
    "identify_key {notes, limit?}; interval {name | semitones | from+to}; roman {key, chord | "
    "roman}; chord_scales {chord, scale?, limit?}; substitutions {chord, key, melody?, "
    "interchange?}; key_relations {key}; transpose {semitones, note | chord, spelling?}; "
    "convert {note | midi | frequency | cents_between | name_system}; instrument {name, note?}; "
    "tempo_math {bpm, note_value?}."
)


class TheoryLookupInput(StrictModel):
    """Arguments of theory_lookup."""

    query: Literal[*QUERIES] = Field(  # type: ignore[valid-type]
        description="What to look up: " + ", ".join(QUERIES) + ".",
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments of the query; unknown keys are rejected with suggestions. "
        + _LOOKUP_ARGS_TABLE,
    )
    _parsed: Any = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_args(self) -> TheoryLookupInput:
        self._parsed = _parse_args("theory_lookup", self.query, _LOOKUP_MODELS, self.args)
        return self


async def _lookup(args: TheoryLookupInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = "theory"
    data = await jobs.run_blocking(_QUERY_HANDLERS[args.query], ctx.tool, args._parsed, ctx=ctx)
    return ToolResult({**data, "query": args.query})


def _lookup_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "query": "substitutions",
        "args": {"chord": "G7", "key": "C major", "interchange": True},
    }


# --- theory_check ---------------------------------------------------------------------------

CHECKS = ("part_writing", "species", "playability", "voice_leading")


class _PartWritingArgs(_Args):
    voicings: list[list[NoteRef]] = Field(
        min_length=1,
        max_length=512,
        description="One list of voices per chord, lowest voice first; notes are names with "
        "octave ('C3') or MIDI numbers.",
    )
    chords: list[str] = Field(
        min_length=1,
        max_length=512,
        description="One chord symbol per voicing, e.g. ['C', 'Dm'].",
    )
    key: str = Field(min_length=1, description="Key, e.g. 'C major'.")


class _SpeciesArgs(_Args):
    cantus_firmus: list[NoteRef] = Field(
        min_length=2, max_length=128, description="The fixed melody (names with octave or MIDI)."
    )
    counterpoint: list[NoteRef] = Field(
        min_length=2, max_length=512, description="The line written against it."
    )
    species: Annotated[int, OneOf(1, 2, 3, 4, 5)] = Field(
        description="Species of counterpoint, 1-5 (note ratio 1:1, 2:1, 4:1, syncopated, free)."
    )
    key: str = Field(min_length=1, description="Mode of the exercise, e.g. 'D dorian'.")
    above: bool = Field(
        default=True, description="Whether the counterpoint sits above the cantus firmus."
    )


class _PlayabilityArgs(_Args):
    source: SourceArg = Field(description=SOURCE_HELP)
    instrument: Literal[*PLAYABILITY_PROFILES] = Field(  # type: ignore[valid-type]
        description="Instrument: " + ", ".join(PLAYABILITY_PROFILES) + "."
    )
    bpm: float = Field(
        default=120.0,
        gt=0,
        le=1000,
        allow_inf_nan=False,
        description="Tempo for the timing checks.",
    )
    tracks: list[TrackRef] | None = Field(default=None, min_length=1, description=_TRACKS_HELP)


class _VoiceLeadingArgs(_Args):
    from_: list[NoteRef] = Field(
        alias="from",
        min_length=1,
        max_length=16,
        description="Source voicing, one entry per voice.",
    )
    to: list[NoteRef] = Field(
        min_length=1,
        max_length=16,
        description="Target voicing with the same number of voices.",
    )


_CHECK_MODELS: dict[str, type[_Args]] = {
    "part_writing": _PartWritingArgs,
    "species": _SpeciesArgs,
    "playability": _PlayabilityArgs,
    "voice_leading": _VoiceLeadingArgs,
}

_CHECK_ARGS_TABLE = (
    "args per check: part_writing {voicings, chords, key}; species {cantus_firmus, "
    "counterpoint, species, key, above?}; playability {source, instrument, bpm?, tracks?}; "
    "voice_leading {from, to}."
)


class TheoryCheckInput(StrictModel):
    """Arguments of theory_check."""

    check: Literal[*CHECKS] = Field(  # type: ignore[valid-type]
        description="What to check: " + ", ".join(CHECKS) + "."
    )
    args: dict[str, Any] = Field(
        description="Arguments of the check; unknown keys are rejected with suggestions. "
        + _CHECK_ARGS_TABLE
    )
    detail: Detail = DETAIL_FIELD
    _parsed: Any = PrivateAttr(default=None)

    @model_validator(mode="after")
    def _check_args(self) -> TheoryCheckInput:
        self._parsed = _parse_args("theory_check", self.check, _CHECK_MODELS, self.args)
        return self


def _violation(v: dict[str, Any]) -> dict[str, Any]:
    return {
        "kind": v["kind"],
        "voices": v.get("voices", []),
        "from_index": v.get("fromIndex"),
        "to_index": v.get("toIndex"),
        "rationale": v["rationale"],
    }


def _violation_summary(what: str, rows: list[dict[str, Any]], note: str = "") -> str:
    if not rows:
        return f"No {what} violations found{note}."
    kinds: dict[str, int] = {}
    for r in rows:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1
    listed = ", ".join(f"{k} x{n}" if n > 1 else k for k, n in kinds.items())
    return f"{len(rows)} {what} violation{'s' if len(rows) != 1 else ''}: {listed}{note}."


def _check_part_writing(tool: str, a: _PartWritingArgs, full: bool) -> dict[str, Any]:
    lib = cantus()
    if len(a.voicings) != len(a.chords):
        raise ToolError(
            f"{tool}: part_writing needs one chord per voicing (received {len(a.voicings)} "
            f"voicings and {len(a.chords)} chords). Pass matching lists."
        )
    voicings = [[_note(tool, n, f"voicing {i} note") for n in v] for i, v in enumerate(a.voicings)]
    chords = [_chord(tool, s) for s in a.chords]
    key = _resolve_key(tool, a.key)
    found = [_violation(v) for v in lib.check_part_writing(voicings, chords, key)]
    return {
        "summary": _violation_summary("part-writing", found),
        "violations": found,
        "voicings_checked": len(voicings),
    }


def _check_species(tool: str, a: _SpeciesArgs, full: bool) -> dict[str, Any]:
    lib = cantus()
    cf = [_note(tool, n, "cantus firmus note") for n in a.cantus_firmus]
    cp = [_note(tool, n, "counterpoint note") for n in a.counterpoint]
    key = _resolve_key(tool, a.key, "mode")
    found = [
        _violation(v)
        for v in lib.check_species(cf, cp, a.species, a.key, counterpoint_above=a.above)
    ]
    return {
        "summary": _violation_summary(
            f"species-{a.species} counterpoint", found, f" (mode {_key_label(key)})"
        ),
        "violations": found,
    }


def _check_playability(tool: str, a: _PlayabilityArgs, full: bool) -> dict[str, Any]:
    lib = cantus()
    score = load_source(tool, a.source)
    drums = a.instrument == "drums"
    notes = _flat_notes(tool, score, a.tracks, drums=drums)
    if not notes:
        raise ToolError(
            f"{tool}: the source has no {'drum' if drums else 'non-drum'} notes to check for "
            f"{a.instrument}. Pass a source with such a track or pick another instrument."
        )
    profile = instrument_profile(tool, a.instrument)
    result = lib.playability(notes, profile, a.bpm)
    rows = []
    for issue in result["issues"]:
        idx = issue.get("notes") or []
        rows.append(
            {
                "kind": issue["type"],
                "voices": [],
                "from_index": min(idx) if idx else None,
                "to_index": max(idx) if idx else None,
                "rationale": issue["message"],
                "notes": idx,
                "start_beat": issue.get("startBeat"),
                "impossible": issue.get("impossible"),
                "layer": issue.get("layer"),
            }
        )
    impossible = sum(1 for r in rows if r["impossible"])
    data: dict[str, Any] = {
        "summary": f"{len(notes)} notes on {profile['name']} at {_fmt(a.bpm)} BPM: difficulty "
        f"{_fmt(round(float(result['difficulty']), 2))}, {len(rows)} issue"
        f"{'s' if len(rows) != 1 else ''} ({impossible} impossible).",
        "difficulty": round(float(result["difficulty"]), 4),
        "notes_checked": len(notes),
        "violations": rows,
    }
    if full:
        data["placements"] = result["placements"]
    return data


def _check_voice_leading(tool: str, a: _VoiceLeadingArgs, full: bool) -> dict[str, Any]:
    lib = cantus()
    if len(a.from_) != len(a.to):
        raise ToolError(
            f"{tool}: voice_leading compares voicings with the same number of voices "
            f"(received {len(a.from_)} and {len(a.to)}). Pass lists of equal length."
        )
    src = [_midi(tool, n, "from note") for n in a.from_]
    dst = [_midi(tool, n, "to note") for n in a.to]
    cost = float(lib.voice_leading_cost(src, dst))
    moves = [
        {
            "voice": i,
            "from": lib.format_note(lib.midi_to_note(s)),
            "to": lib.format_note(lib.midi_to_note(t)),
            "semitones": t - s,
        }
        for i, (s, t) in enumerate(zip(src, dst, strict=True))
    ]
    return {
        "summary": f"Voice-leading cost {_fmt(round(cost, 3))} (lower is smoother; total motion "
        f"{sum(abs(m['semitones']) for m in moves)} semitones).",
        "cost": cost,
        "moves": moves,
        "violations": [],
    }


_CHECK_HANDLERS: dict[str, Callable[[str, Any, bool], dict[str, Any]]] = {
    "part_writing": _check_part_writing,
    "species": _check_species,
    "playability": _check_playability,
    "voice_leading": _check_voice_leading,
}


async def _check(args: TheoryCheckInput, ctx: ToolContext) -> ToolResult:
    source = args._parsed.source if args.check == "playability" else None
    ctx.stem = _stem(source)
    data = await jobs.run_blocking(
        _CHECK_HANDLERS[args.check], ctx.tool, args._parsed, args.detail == "full", ctx=ctx
    )
    return ToolResult({**data, "check": args.check})


def _check_probe(fx: Fixtures) -> dict[str, Any]:
    first = ["C3", "G3", "E4"]
    second = ["D3", "A3", "F4"]
    return {
        "check": "part_writing",
        "args": {
            "voicings": [first if i % 2 == 0 else second for i in range(400)],
            "chords": ["C" if i % 2 == 0 else "Dm" for i in range(400)],
            "key": "C major",
        },
        "detail": "full",
    }


# --- theory_call ----------------------------------------------------------------------------

_CODE_HINTS = {
    "INVALID_INPUT": "an argument was rejected; check the order and shape of 'args' (a "
    "positional JSON array; a trailing object holds the options)",
    "NO_SOLUTION": "the request is valid but has no solution",
    "BUDGET_EXCEEDED": "the request is too large; shorten the input",
    "BAD_REQUEST": "the request is malformed; 'args' must be a JSON array",
    "UNKNOWN_OP": "no such op; list names with music_catalog kind=theory_ops",
}


class TheoryCallInput(StrictModel):
    """Arguments of theory_call."""

    op: str = Field(
        min_length=1,
        max_length=100,
        description="libcantus op name in its TypeScript spelling, e.g. 'detectKey' or "
        "'chordPitchClasses' (list them with music_catalog kind=theory_ops).",
    )
    args: list[Any] = Field(
        default_factory=list,
        max_length=64,
        description="Positional arguments as a JSON array; a trailing object carries the "
        'options, e.g. [\'C4\', {"system": "italian"}].',
    )


def _explain_call_failure(op: str, code: str, message: str, at: Any) -> ToolError:
    where = f" at index {at}" if at is not None else ""
    hint = _CODE_HINTS.get(code, "libcantus reported an error")
    return ToolError(
        f"theory_call: {op} failed with {code}{where}: {message}. {hint[0].upper()}{hint[1:]}."
    )


async def _call(args: TheoryCallInput, ctx: ToolContext) -> ToolResult:
    ctx.stem = "theory"
    entry = theory_op(ctx.tool, args.op)
    if entry["callbacks"] or entry["handles"]:
        what = "callbacks" if entry["callbacks"] else "retained handles"
        raise ToolError(
            f"theory_call: op '{args.op}' needs {what}, which cannot cross the process "
            "boundary. Use theory_analyze for chord, key and phrase analysis or midi_compose "
            "for generation."
        )
    payload = json.dumps(args.args, ensure_ascii=False, allow_nan=False).encode("utf-8")
    done = await jobs.run_process(
        [sys.executable, "-m", "libcantus", args.op, "-"],
        stdin_bytes=payload,
        timeout=CALL_TIMEOUT_SECONDS,
        ctx=ctx,
    )
    if done.returncode != 0:
        text = done.stderr.decode("utf-8", "replace").strip()
        try:
            err = json.loads(text.splitlines()[-1] if text else "")
        except json.JSONDecodeError:
            err = None
        if isinstance(err, dict) and "code" in err:
            raise _explain_call_failure(
                args.op, str(err["code"]), str(err.get("message", "")), err.get("at")
            )
        raise ToolError(
            f"theory_call: {args.op} exited with status {done.returncode}"
            f"{': ' + text[-300:] if text else ''}. Check that libcantus is built."
        )
    try:
        result = json.loads(done.stdout.decode("utf-8"))
    except (json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise ToolError(
            f"theory_call: {args.op} returned output that is not JSON ({exc})."
        ) from exc
    if result is None:
        summary = f"{args.op} returned null (undetermined)."
    elif isinstance(result, list):
        summary = f"{args.op} returned a list of {len(result)} item(s)."
    elif isinstance(result, dict):
        summary = f"{args.op} returned an object with {len(result)} field(s)."
    else:
        summary = f"{args.op} returned {json.dumps(result, ensure_ascii=False)[:80]}."
    return ToolResult({"summary": summary, "op": args.op, "result": result})


def _call_probe(fx: Fixtures) -> dict[str, Any]:
    return {"op": "progressions", "args": []}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="theory_analyze",
            title="Analyse harmony of a score or chords",
            description=(
                "Analyses the harmony of a MIDI file, score JSON, note list or chord list: the "
                "key (with runner-up readings), key changes (modulations), the chord per "
                "segment, Roman numerals, cadences, phrases, a reduced progression, the rhythm "
                "(syncopation, density) and recurring motifs, each with the library's "
                "rationale; a reading that cannot be made is reported as undetermined. Use it "
                "to find the key or chords of a .mid file, to name a progression with Roman "
                "numerals, or to check where the cadences fall (for audio first use "
                "audio_analyze or audio_transcribe). Not for looking up a single chord, scale "
                "or interval (use theory_lookup) and not for rule checking (use theory_check). "
                'Example: {"chords": [{"symbol": "C", "startBeat": 0, "endBeat": 4}, '
                '{"symbol": "G7", "startBeat": 4, "endBeat": 8}, {"symbol": "C", "startBeat": '
                '8, "endBeat": 12}], "aspects": ["key", "roman", "cadences"]}.'
            ),
            input_model=TheoryAnalyzeInput,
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
            name="theory_lookup",
            title="Look up chords, scales, intervals and keys",
            description=(
                "Answers music-theory vocabulary questions: spell a chord, identify a chord or "
                "key from notes, list a scale, name an interval, convert a chord to a Roman "
                "numeral and back, rank chord scales, suggest substitutions, find related "
                "keys, transpose a note or chord, convert between note names, MIDI numbers, "
                "frequencies and cents, look up instrument ranges and transpositions, and "
                "turn BPM and a note value into milliseconds. Use it for any quick theory "
                "fact. Not for analysing a whole piece (use theory_analyze), for checking "
                "rules (use theory_check) or for ops without a query (use theory_call). "
                "Example: "
                '{"query": "chord", "args": {"symbol": "Cmaj7/E", "key": "C major"}}. '
                + _LOOKUP_ARGS_TABLE
            ),
            input_model=TheoryLookupInput,
            handler=_lookup,
            read_only=True,
            truncatable=(
                "candidates",
                "values",
                "substitutions",
                "interchange",
                "scales",
                "related",
            ),
            budget_probe=_lookup_probe,
        ),
        ToolDef(
            name="theory_check",
            title="Check part writing, counterpoint and playability",
            description=(
                "Checks music against rules: four-part writing (parallel fifths and octaves, "
                "spacing, voice crossing), species counterpoint exercises (species 1-5 against "
                "a cantus firmus), whether a bass, guitar or drum part is playable (range, "
                "stretch, limb conflicts, difficulty), and the voice-leading cost between two "
                "voicings. Violations come back as kind, voices, from_index, to_index and a "
                "rationale. Use it to proofread a harmony exercise or to see whether a "
                "generated bassline can be played. Not for naming the harmony (use "
                "theory_analyze) or for looking up facts (use theory_lookup). Example: "
                '{"check": "part_writing", "args": {"voicings": [["C3","G3","E4"],'
                '["D3","A3","F4"]], "chords": ["C","Dm"], "key": "C major"}}. ' + _CHECK_ARGS_TABLE
            ),
            input_model=TheoryCheckInput,
            handler=_check,
            read_only=True,
            truncatable=("violations", "placements", "moves"),
            budget_probe=_check_probe,
        ),
        ToolDef(
            name="theory_call",
            title="Call any libcantus op",
            description=(
                "Runs any libcantus operation by its TypeScript name with positional JSON "
                "arguments and returns the JSON result; it is the escape hatch for theory the "
                "other tools do not expose. Use it when theory_lookup has no matching query, "
                "after finding the op name with music_catalog kind=theory_ops. Ops that need "
                "callbacks or retained handles are refused up front; for chord timelines, "
                "cadences, phrases and reductions use theory_analyze, and for generation use "
                "midi_compose. A failed call reports the library's error code and message. "
                'Example: {"op": "transposeChordSymbol", "args": ["Am7", 2]}.'
            ),
            input_model=TheoryCallInput,
            handler=_call,
            read_only=True,
            truncatable=("result",),
            budget_probe=_call_probe,
        ),
    ]
