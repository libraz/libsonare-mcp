"""The theory_check tool over libcantus.

``theory_check`` runs one rule check on notes, voicings or a line and returns typed readings in
this server's naming, each with the library's rationale. Positions are quarter-note PPQ;
libcantus failures reach the server unchanged and are reported by error code.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Annotated, Any, Literal

import libcantus
from pydantic import Field, model_validator

from ..core import cantus_ops, catalog, jobs, project, theory_notes
from ..core.errors import ToolError
from ..core.piece import fmt
from ..core.project import DEFAULT_TEMPO_BPM, MAX_TEMPO_BPM
from ..core.response import num
from ..core.schema import (
    DetailArgs,
    Fixtures,
    OneOf,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.theory_notes import NoteRef, SourceArg

CHECK = "theory_check"

NAMING_ALLOW: dict[str, str] = {
    "difficulty": "libcantus playability difficulty score",
    "cost": "libcantus voice-leading cost, summed semitone motion with penalties",
    "layer": "libcantus playability check layer number",
    "fret": "fret number on the string",
    "species": "counterpoint species number 1-5",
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
        default=DEFAULT_TEMPO_BPM,
        gt=0,
        le=MAX_TEMPO_BPM,
        description="Tempo for the timing checks.",
    )

    @model_validator(mode="after")
    def _note_total(self) -> PlayabilityCheck:
        theory_notes.check_note_total(self.source)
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
    return f"{theory_notes.plural(len(rows), what + ' violation')}: {listed}{note}."


def _check_part_writing(tool: str, c: PartWritingCheck, full: bool) -> dict[str, Any]:
    if len(c.voicings) != len(c.chords):
        raise ToolError(
            f"{tool}: partWriting needs one chord per voicing (received {len(c.voicings)} "
            f"voicings and {len(c.chords)} chords). Pass lists of the same length."
        )
    voicings = [
        [theory_notes.note(tool, n, f"voicing {i} note") for n in v]
        for i, v in enumerate(c.voicings)
    ]
    chords = [libcantus.parse_chord_symbol(s) for s in c.chords]
    found = [_violation(v) for v in libcantus.check_part_writing(voicings, chords, c.key)]
    return {
        "summary": _violation_summary("part-writing", found),
        "voicing_count": len(voicings),
        "violations": found,
    }


def _check_species(tool: str, c: SpeciesCheck, full: bool) -> dict[str, Any]:
    cf = [theory_notes.note(tool, n, "cantus firmus note") for n in c.cantus_firmus]
    cp = [theory_notes.note(tool, n, "counterpoint note") for n in c.counterpoint]
    mode = cantus_ops.key_label(libcantus.resolve_key(c.key))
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
        notes = theory_notes.inline_notes(c.source, drums)
    else:
        kind, path = project.reference_kind(tool, c.source)
        if kind == "audio":
            raise theory_notes.audio_has_no_notes(tool, "playability")
        notes = theory_notes.reference_notes(tool, kind, path, drums)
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
        "summary": f"{theory_notes.plural(len(notes), 'note')} on {profile['name']} at "
        f"{fmt(c.tempo_bpm)} BPM: difficulty {fmt(float(found['difficulty']))}, "
        f"{theory_notes.plural(len(rows), 'issue')} ({impossible} impossible).",
        "difficulty": num(found["difficulty"], 4),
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
    src = [theory_notes.midi(tool, n, "from_voicing note") for n in c.from_voicing]
    dst = [theory_notes.midi(tool, n, "to_voicing note") for n in c.to_voicing]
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
        "summary": f"Voice-leading cost {fmt(cost)} (lower is smoother; total motion "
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
    ctx.stem = theory_notes.stem(source)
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


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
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
    ]
