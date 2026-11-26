"""MIDI tool: midi_edit.

The edit ops are pure transforms over note rows ``{pitch, start_ppq, length_ppq, velocity,
channel}`` (libcantus for humanize, groove, key-aware shifts and range folding). Editing a
project rewrites one MIDI clip per track in place (or into ``output``); editing a .mid or
inline tracks writes a new .mid. Ops that change tracks, programs or the tempo map rebuild a
.mid from its notes and are refused on a project, whose tracks belong to project_edit.
"""

from __future__ import annotations

import math
import re
from collections import defaultdict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

import libcantus
from pydantic import Field, model_validator

from ..core import cantus_ops, catalog, jobs
from ..core.catalog import PLAYABILITY_PROFILES, cantus, instrument_profile
from ..core.errors import ToolError
from ..core.piece import (
    SOURCE_HELP,
    OutputArgs,
    Part,
    Piece,
    Source,
    TrackRef,
    check_mid_name,
    describe,
    fmt,
    load_piece,
    midi_file,
    probe_notes,
    smf_bytes,
    summary_first,
    track_rows,
    write_bytes,
    write_target,
)
from ..core.pitch import PITCH_CLASS_NAMES, note_name
from ..core.project import MAX_TEMPO_BPM, MIN_PROJECT_TEMPO_BPM, PROJECT_SUFFIX, project_file, save
from ..core.project_midi import replace_notes
from ..core.schema import (
    DEFAULT_VELOCITY,
    MAX_OPS,
    MAX_SEED,
    Fixtures,
    PpqRange,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

EDIT = "midi_edit"

_GRID_BODY = r"1/(1|2|4|8|16|32|64)"
GRID_PATTERN = rf"^{_GRID_BODY}[t.]?$"
GROOVE_PATTERN = r"^1/(4|8|16|32|64)$|^1/(8|16|32)t$"
INTERVAL_PATTERN = r"^-?(?:P|M|m|AA|A|dd|d)[1-9][0-9]*$"
FOLD_INSTRUMENTS = tuple(n for n in PLAYABILITY_PROFILES if n != "drums")
_LETTER_PC = (0, 2, 4, 5, 7, 9, 11)
_GRID = re.compile(rf"^{_GRID_BODY}([t.]?)$")
_PITCHED_OPS = ("transpose", "transform", "arpeggiate", "foldToRange", "splitByPitch", "setProgram")
# Ops that change tracks or maps: a .mid is rebuilt from its notes, a project is refused.
_STRUCTURE_OPS = ("mergeTracks", "splitByPitch", "retime", "setTempo", "setProgram")
# libcantus modeMask12 of the natural minor scale (pitch classes 0 2 3 5 7 8 10).
MINOR_MASK = 1453

NAMING_ALLOW: dict[str, str] = {
    "pitch_min": "lowest MIDI note number to keep",
    "pitch_max": "highest MIDI note number to keep",
    "pivot": "MIDI note number the inversion mirrors around",
    "pitch_low": "lowest MIDI note number of a track",
    "pitch_high": "highest MIDI note number of a track",
    "velocity_min": "lowest MIDI velocity of a track",
    "velocity_max": "highest MIDI velocity of a track",
    "velocity_mean": "mean MIDI velocity of a track",
}


# --- midi_edit --------------------------------------------------------------------------


class TransposeOp(StrictModel):
    """Shift pitches by semitones, a named interval, or to a target key."""

    op: Literal["transpose"] = Field(description="Operation name: 'transpose'.")
    shift_semitones: int | None = Field(
        default=None, ge=-96, le=96, description="Shift by this many semitones (negative = down)."
    )
    interval: str | None = Field(
        default=None,
        pattern=INTERVAL_PATTERN,
        description="Shift by a named interval such as 'M3', 'P5' or '-m6' (leading '-' = down).",
    )
    to_key: str | None = Field(
        default=None,
        description="Move the key to this key name (e.g. 'D major', 'F# minor') by the shortest "
        "distance, at most a tritone. The source key is detected from the notes; a target in "
        "the other mode counts from the detected key's relative key.",
    )
    diatonic: bool = Field(
        default=False,
        description="With 'interval': move by scale degrees inside the detected key (a 'M3' "
        "becomes two degrees up) instead of by fixed semitones.",
    )

    @model_validator(mode="after")
    def _one_amount(self) -> TransposeOp:
        given = [
            k for k in ("shift_semitones", "interval", "to_key") if getattr(self, k) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of shift_semitones, interval, to_key (received "
                f"{', '.join(given) if given else 'none'})"
            )
        if self.diatonic and self.interval is None:
            raise ValueError(
                "diatonic needs 'interval' (e.g. 'M3'); shift_semitones and to_key are fixed"
            )
        return self


class QuantizeOp(StrictModel):
    """Pull note starts and ends toward a grid."""

    op: Literal["quantize"] = Field(description="Operation name: 'quantize'.")
    grid: str = Field(
        default="1/16",
        pattern=GRID_PATTERN,
        description="Note grid '1/N' (N = 1, 2, 4, 8, 16, 32 or 64) with an optional 't' "
        "(triplet) or '.' (dotted); '1/4' is one quarter note (default '1/16').",
    )
    strength_ratio: float = Field(
        default=1.0,
        ge=0,
        le=1,
        description="How far notes move to the grid, 0 (not at all) to 1 (exactly; default).",
    )
    swing_ratio: float = Field(
        default=0.0,
        ge=0,
        le=1,
        description="Delay of odd grid lines as a fraction of half a grid step, 0-1 (default 0).",
    )


class HumanizeOp(StrictModel):
    """Add small random timing and velocity deviations (libcantus humanize)."""

    op: Literal["humanize"] = Field(description="Operation name: 'humanize'.")
    timing_ppq: float = Field(
        default=0.02,
        ge=0,
        le=1,
        description="Maximum onset jitter in quarter notes, plus or minus (default 0.02).",
    )
    velocity: int = Field(
        default=8, ge=0, le=127, description="Maximum velocity jitter, plus or minus (default 8)."
    )
    seed: int = Field(
        default=0,
        ge=0,
        le=MAX_SEED,
        description="Random seed; the same seed gives the same result (default 0).",
    )


class VelocityOp(StrictModel):
    """Scale, set or compress note velocities."""

    op: Literal["velocity"] = Field(description="Operation name: 'velocity'.")
    scale_ratio: float | None = Field(
        default=None, gt=0, le=4, description="Multiply every velocity by this."
    )
    velocity: int | None = Field(
        default=None, ge=1, le=127, description="Give every note this velocity (1-127)."
    )
    compress_ratio: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="Pull velocities toward their mean: 0 = unchanged, 1 = all equal.",
    )

    @model_validator(mode="after")
    def _one_mode(self) -> VelocityOp:
        given = [
            k for k in ("scale_ratio", "velocity", "compress_ratio") if getattr(self, k) is not None
        ]
        if len(given) != 1:
            raise ValueError(
                "pass exactly one of scale_ratio, velocity, compress_ratio (received "
                f"{', '.join(given) if given else 'none'})"
            )
        return self


class FilterOp(StrictModel):
    """Keep only notes inside a pitch and/or position window."""

    op: Literal["filter"] = Field(description="Operation name: 'filter'.")
    pitch_min: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes below this MIDI pitch."
    )
    pitch_max: int | None = Field(
        default=None, ge=0, le=127, description="Drop notes above this MIDI pitch."
    )
    range: PpqRange | None = Field(
        default=None, description="Keep only notes starting inside this window (quarter notes)."
    )

    @model_validator(mode="after")
    def _something(self) -> FilterOp:
        if (
            self.pitch_min is not None
            and self.pitch_max is not None
            and self.pitch_min > self.pitch_max
        ):
            raise ValueError(f"pitch_min ({self.pitch_min}) is above pitch_max ({self.pitch_max})")
        if self.pitch_min is None and self.pitch_max is None and self.range is None:
            raise ValueError("pass at least one of pitch_min, pitch_max, range")
        return self


class FoldToRangeOp(StrictModel):
    """Move notes by octaves into an instrument's playable range (libcantus fold_into_range)."""

    op: Literal["foldToRange"] = Field(description="Operation name: 'foldToRange'.")
    instrument: str = Field(
        description="Instrument whose range to fold into: " + ", ".join(FOLD_INSTRUMENTS) + "."
    )


class TransformOp(StrictModel):
    """Melodic inversion and/or retrograde."""

    op: Literal["transform"] = Field(description="Operation name: 'transform'.")
    kind: Literal["invert", "retrograde", "retrogradeInvert"] = Field(
        description="'invert' mirrors pitches around the pivot, 'retrograde' reverses time, "
        "'retrogradeInvert' does both."
    )
    pivot: int | None = Field(
        default=None,
        ge=0,
        le=127,
        description="MIDI pitch to mirror around (default: the track's first note).",
    )


class ArpeggiateOp(StrictModel):
    """Turn each chord into an arpeggio."""

    op: Literal["arpeggiate"] = Field(description="Operation name: 'arpeggiate'.")
    pattern: Literal["up", "down", "upDown"] = Field(description="Order of the chord tones.")
    rate: str = Field(
        default="1/16",
        pattern=GRID_PATTERN,
        description="Step length as a note grid such as '1/16' or '1/8t' (default '1/16').",
    )


class GrooveOp(StrictModel):
    """Impose the timing and velocity feel of another source (libcantus groove template)."""

    op: Literal["groove"] = Field(description="Operation name: 'groove'.")
    reference: Source = Field(
        description="Where the feel comes from: " + SOURCE_HELP + " Its first time signature "
        "must match the edited one."
    )
    subdivision: str = Field(
        default="1/16",
        pattern=GROOVE_PATTERN,
        description="Grid the feel is read on: '1/4', '1/8', '1/16', '1/32', '1/64' or a "
        "triplet '1/8t', '1/16t', '1/32t' (default '1/16').",
    )


class MergeTracksOp(StrictModel):
    """Merge tracks into the first one named."""

    op: Literal["mergeTracks"] = Field(description="Operation name: 'mergeTracks'.")
    tracks: list[TrackRef] | None = Field(
        default=None,
        min_length=2,
        description="Tracks to merge (ids or unique names), at least two, all drum or all "
        "pitched; the result keeps the first one's id, name, channel and program (default: "
        "every selected pitched track).",
    )


class SplitByPitchOp(StrictModel):
    """Split each selected track into '<name> low' and '<name> high' at a pitch."""

    op: Literal["splitByPitch"] = Field(description="Operation name: 'splitByPitch'.")
    pitch: int = Field(
        ge=1,
        le=127,
        description="MIDI pitch 1-127 to split at: notes at or above it go to a new '<name> "
        "high' track, the rest stay on the track, renamed '<name> low'.",
    )


class RetimeOp(StrictModel):
    """Stretch note positions and lengths by a factor."""

    op: Literal["retime"] = Field(description="Operation name: 'retime'.")
    factor_ratio: float = Field(
        ge=0.0625,
        le=16,
        allow_inf_nan=False,
        description="Multiplier for every position and length in quarter notes: 2 doubles "
        "them, 0.5 halves them. With every track selected the tempo map and time signatures "
        "move with the notes.",
    )


class SetTempoOp(StrictModel):
    """Replace the tempo map with one constant tempo."""

    op: Literal["setTempo"] = Field(description="Operation name: 'setTempo'.")
    tempo_bpm: float = Field(
        ge=MIN_PROJECT_TEMPO_BPM,
        le=MAX_TEMPO_BPM,
        allow_inf_nan=False,
        description="Quarter notes per minute for the whole piece, whatever 'track' selects.",
    )


class SetProgramOp(StrictModel):
    """Change the General MIDI program of the selected tracks."""

    op: Literal["setProgram"] = Field(description="Operation name: 'setProgram'.")
    program: int = Field(
        ge=0, le=127, description="General MIDI program 0-127 (0 = acoustic piano)."
    )


MidiOp = Annotated[
    TransposeOp
    | QuantizeOp
    | HumanizeOp
    | VelocityOp
    | FilterOp
    | FoldToRangeOp
    | TransformOp
    | ArpeggiateOp
    | GrooveOp
    | MergeTracksOp
    | SplitByPitchOp
    | RetimeOp
    | SetTempoOp
    | SetProgramOp,
    Field(discriminator="op"),
]


class MidiEditInput(OutputArgs):
    """Arguments of midi_edit."""

    source: Source = Field(
        description="What to edit. A .mid file or inline tracks give a new .mid; a project file "
        "is rewritten in place (or into 'output', a .sonare.json) and each edited track must "
        "have one MIDI clip. " + SOURCE_HELP
    )
    track: TrackRef | None = Field(
        default=None,
        description="Edit only this track: its id (integer from 1) or its unique name. Omit to "
        "edit every track.",
    )
    ops: list[MidiOp] = Field(
        min_length=1,
        max_length=MAX_OPS,
        description="Operations applied in order, each an object with an 'op' name plus its "
        "fields (1-64). Drum tracks are skipped by transpose, transform, arpeggiate, "
        "foldToRange, splitByPitch and setProgram. mergeTracks, splitByPitch, retime, setTempo "
        "and setProgram need a .mid file or inline tracks.",
    )

    @model_validator(mode="after")
    def _output_kind(self) -> MidiEditInput:
        is_project = isinstance(self.source, str) and self.source.endswith(PROJECT_SUFFIX)
        if is_project:
            if self.output is not None and not self.output.endswith(PROJECT_SUFFIX):
                raise ValueError(
                    f"output '{self.output}' must end in {PROJECT_SUFFIX} for a project source"
                )
        else:
            check_mid_name(self.output)
        return self


# --- edit engine ------------------------------------------------------------------------

Note = dict[str, Any]


def _clean(value: float) -> float:
    return max(0.0, round(value, 9))


def _sorted(rows: list[Note]) -> list[Note]:
    return sorted(rows, key=lambda n: (n["start_ppq"], n["pitch"]))


def _grid_ppq(text: str) -> float:
    """Length in quarter notes of a grid such as ``1/16``, ``1/8t`` or ``1/4.``."""
    match = _GRID.match(text)
    assert match is not None  # the schema pattern guarantees it
    return 4.0 / int(match.group(1)) * {"": 1.0, "t": 2.0 / 3.0, ".": 1.5}[match.group(2)]


def _events(rows: list[Note]) -> list[dict[str, Any]]:
    return [cantus_ops.note_event(n) for n in rows]


def _from_events(events: list[dict[str, Any]], channel: int) -> list[Note]:
    return _sorted(
        [
            {
                "pitch": int(e["pitch"]),
                "start_ppq": _clean(float(e["startBeat"])),
                "length_ppq": float(e["durationBeat"]),
                "velocity": min(127, max(1, round(e.get("velocity") or DEFAULT_VELOCITY))),
                "channel": channel,
            }
            for e in events
        ]
    )


def _per_channel(rows: list[Note], fn: Callable[[list[Note], int], list[Note]]) -> list[Note]:
    """Apply ``fn(notes, channel)`` to each channel's notes so every note keeps its channel."""
    groups: dict[int, list[Note]] = defaultdict(list)
    for n in rows:
        groups[n["channel"]].append(n)
    return _sorted([n for channel, group in sorted(groups.items()) for n in fn(group, channel)])


def _shift(where: str, rows: list[Note], fn: Callable[[int], int]) -> list[Note]:
    out: list[Note] = []
    for n in rows:
        pitch = int(fn(n["pitch"]))
        if not 0 <= pitch <= 127:
            raise ToolError(
                f"{EDIT}: {where}: pitch {n['pitch']} would become {pitch}, outside 0-127. Use a "
                "smaller shift or select fewer tracks."
            )
        out.append({**n, "pitch": pitch})
    return out


def _quantize(rows: list[Note], grid: float, strength: float, swing: float) -> list[Note]:
    def snap(x: float) -> float:
        index = math.floor(x / grid + 0.5)
        target = index * grid + (swing * grid / 2.0 if index % 2 == 1 else 0.0)
        return x + strength * (target - x)

    out: list[Note] = []
    for n in rows:
        start = snap(n["start_ppq"])
        length = snap(n["start_ppq"] + n["length_ppq"]) - start
        out.append(
            {
                **n,
                "start_ppq": _clean(start),
                "length_ppq": _clean(length) if length > 1e-9 else grid,
            }
        )
    return _sorted(out)


def _velocity(rows: list[Note], op: VelocityOp) -> list[Note]:
    if not rows:
        return []
    values = [float(n["velocity"]) for n in rows]
    mean = sum(values) / len(values)
    if op.scale_ratio is not None:
        new = [v * op.scale_ratio for v in values]
    elif op.velocity is not None:
        new = [float(op.velocity)] * len(values)
    else:
        assert op.compress_ratio is not None
        new = [mean + (v - mean) * (1.0 - op.compress_ratio) for v in values]
    return [{**n, "velocity": min(127, max(1, round(v)))} for n, v in zip(rows, new, strict=True)]


def _transform(where: str, rows: list[Note], op: TransformOp) -> list[Note]:
    if not rows:
        return []
    out = [dict(n) for n in rows]
    if op.kind in ("invert", "retrogradeInvert"):
        first = min(rows, key=lambda n: (n["start_ppq"], n["pitch"]))
        axis = op.pivot if op.pivot is not None else first["pitch"]
        low, high = (
            2 * axis - max(n["pitch"] for n in rows),
            2 * axis - min(n["pitch"] for n in rows),
        )
        if low < 0 or high > 127:
            raise ToolError(
                f"{EDIT}: {where}: inverting around pitch {axis} gives pitches {low}..{high}, "
                "outside 0-127. Pass a 'pivot' nearer the middle of the notes' range."
            )
        for n in out:
            n["pitch"] = 2 * axis - n["pitch"]
    if op.kind in ("retrograde", "retrogradeInvert"):
        low = min(n["start_ppq"] for n in rows)
        high = max(n["start_ppq"] + n["length_ppq"] for n in rows)
        for n in out:
            n["start_ppq"] = _clean(low + high - (n["start_ppq"] + n["length_ppq"]))
    return _sorted(out)


def _arpeggiate(rows: list[Note], pattern: str, rate: float) -> list[Note]:
    groups: dict[float, list[Note]] = defaultdict(list)
    for n in rows:
        groups[_clean(n["start_ppq"])].append(n)
    out: list[Note] = []
    for start, group in groups.items():
        if len(group) < 2:
            out.extend(group)
            continue
        velocity = {n["pitch"]: n["velocity"] for n in group}
        up = sorted(velocity)
        sequence = {"up": up, "down": up[::-1], "upDown": up + up[-2:0:-1]}[pattern]
        end = start + max(n["length_ppq"] for n in group)
        steps = max(1, math.ceil((end - start) / rate - 1e-9))
        for k in range(steps):
            at = start + k * rate
            pitch = sequence[k % len(sequence)]
            out.append(
                {
                    "pitch": pitch,
                    "start_ppq": _clean(at),
                    "length_ppq": _clean(min(rate, end - at)),
                    "velocity": velocity[pitch],
                    "channel": group[0]["channel"],
                }
            )
    return _sorted(out)


def _key_pc(name: str) -> tuple[int, str]:
    parsed = cantus().parse_key_name(name)
    tonic = parsed["tonic"]
    return (_LETTER_PC[tonic["letter"]] + tonic["alter"]) % 12, parsed["mode"]


def _lib_error(where: str, exc: libcantus.CantusError) -> ToolError:
    return ToolError(
        f"{EDIT}: {where}: libcantus rejected the request ({exc}). Check the value against the "
        "op's description."
    )


Handled = tuple[list[Part], str]
"""What an op handler reports: the tracks it touched and a detail line."""


@dataclass
class _State:
    """The parts being edited plus what the ops report."""

    piece: Piece
    selected: list[Part]
    warnings: list[str] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)
    restructured: bool = False

    def parts_for(self, op: str) -> list[Part]:
        """The selected parts, minus drum tracks for ops that make no sense on them."""
        if op not in _PITCHED_OPS:
            return list(self.selected)
        drums = [p for p in self.selected if p.is_drum]
        if drums:
            names = ", ".join(f"'{p.name}'" for p in drums)
            self.warnings.append(f"{op} skipped the drum track {names}")
        return [p for p in self.selected if not p.is_drum]

    def meter(self, where: str) -> dict[str, int]:
        """The first time signature, which bar-based edits use for the whole piece."""
        first = self.piece.meter[0]
        out = {"numerator": int(first["numerator"]), "denominator": int(first["denominator"])}
        later = {(int(m["numerator"]), int(m["denominator"])) for m in self.piece.meter[1:]}
        message = (
            f"{where}: the piece changes meter; bar positions were computed in "
            f"{out['numerator']}/{out['denominator']} throughout"
        )
        if later - {(out["numerator"], out["denominator"])} and message not in self.warnings:
            self.warnings.append(message)
        return out

    def detected_key(self, where: str) -> dict[str, Any]:
        """The key of the selected pitched notes, estimated by libcantus."""
        rows = [n for p in self.selected if not p.is_drum for n in p.notes]
        if not rows:
            raise ToolError(
                f"{EDIT}: {where}: there are no pitched notes to detect a key from. Select a "
                "pitched track, or transpose by shift_semitones."
            )
        best = cantus().detect_key_from_notes(_events(_sorted(rows)))[0]["key"]
        minor = best["modeMask12"] == MINOR_MASK
        self.warnings.append(
            f"{where}: no key is stored with the notes; used the key estimated from them "
            f"({PITCH_CLASS_NAMES[best['rootPc']]} {'minor' if minor else 'major'}), "
            "which can be wrong."
        )
        return dict(best)

    def record(self, n: int, op: str, parts: list[Part] | None = None, detail: str = "") -> None:
        row: dict[str, Any] = {"op_index": n, "op": op}
        if parts is not None:
            row["tracks"] = [p.name for p in parts]
        if detail:
            row["detail"] = detail
        self.applied.append(row)


def _transpose(op: TransposeOp, st: _State, parts: list[Part], where: str) -> Handled:
    lc = cantus()
    if op.to_key is not None:
        target, mode = _key_pc(op.to_key)
        detected = st.detected_key(where)
        # A target in the other mode is reached from the detected key's relative key.
        source = int(detected["rootPc"])
        detected_minor = detected["modeMask12"] == MINOR_MASK
        if mode == "minor" and not detected_minor:
            source += 9
        elif mode != "minor" and detected_minor:
            source += 3
        shortest = (target - source) % 12
        steps = shortest - 12 if shortest > 6 else shortest
        label = f"to {op.to_key} ({steps:+d} semitones)"
    elif op.interval is not None:
        interval = lc.parse_interval(op.interval)
        if op.diatonic:
            degrees = (-1 if interval["descending"] else 1) * (interval["number"] - 1)
            key = st.detected_key(where)
            for p in parts:
                p.notes = _shift(
                    where,
                    p.notes,
                    lambda pitch, d=degrees: lc.shift_by_scale_degrees(pitch, d, key),
                )
            return parts, f"{op.interval} diatonic ({degrees:+d} degrees)"
        steps = interval["semitones"]
        label = f"{op.interval} ({steps:+d} semitones)"
    else:
        assert op.shift_semitones is not None
        steps = op.shift_semitones
        label = f"{steps:+d} semitones"
    for p in parts:
        p.notes = _shift(where, p.notes, lambda pitch, s=steps: pitch + s)
    return parts, label


def _humanize(op: HumanizeOp, st: _State, parts: list[Part], where: str) -> Handled:
    lc = cantus()
    meter = st.meter(where)
    for p in parts:

        def run(group: list[Note], channel: int, part: Part = p) -> list[Note]:
            moved = lc.humanize(
                _events(group),
                ts=meter,
                timing=op.timing_ppq,
                velocity=op.velocity,
                ctx={"seed": op.seed},
                part=f"{part.name}#{part.id}",
            )
            return _from_events(moved, channel)

        p.notes = _per_channel(p.notes, run)
    return parts, f"timing +-{fmt(op.timing_ppq)} quarter notes, seed {op.seed}"


def _groove(op: GrooveOp, st: _State, parts: list[Part], where: str) -> Handled:
    lc = cantus()
    donor = load_piece(EDIT, op.reference)
    own, theirs = st.meter(where), donor.meter[0]
    if (theirs["numerator"], theirs["denominator"]) != (own["numerator"], own["denominator"]):
        raise ToolError(
            f"{EDIT}: {where}: the groove source is in {theirs['numerator']}/"
            f"{theirs['denominator']} but the notes are in {own['numerator']}/"
            f"{own['denominator']}. Use a groove source in the same time signature."
        )
    donor_events = _events(_sorted([n for p in donor.parts for n in p.notes]))
    if not donor_events:
        raise ToolError(f"{EDIT}: {where}: the groove source has no notes. Pass one with notes.")
    steps = round(1.0 / _grid_ppq(op.subdivision))
    template = lc.extract_groove_template(donor_events, own, steps)
    for p in parts:
        p.notes = _per_channel(
            p.notes,
            lambda group, channel: _from_events(
                lc.apply_groove_template(_events(group), template, own), channel
            ),
        )
    return parts, f"feel of the source on a {op.subdivision} grid"


def _merge(op: MergeTracksOp, st: _State, parts: list[Part], where: str) -> Handled:
    if op.tracks is not None:
        picked = [p for ref in op.tracks for p in st.piece.pick(EDIT, ref)]
    else:
        picked = [p for p in st.selected if not p.is_drum]
    pool = list({p.id: p for p in picked}.values())
    if len(pool) < 2:
        raise ToolError(
            f"{EDIT}: {where}: merging needs two or more tracks but got {len(pool)}. Pass "
            "'tracks' with at least two different ids or names."
        )
    if len({p.is_drum for p in pool if p.notes}) > 1:
        raise ToolError(
            f"{EDIT}: {where}: the tracks mix drum and pitched parts. Merge drum tracks and "
            "pitched tracks in separate ops."
        )
    keep, channel = pool[0], pool[0].channel
    keep.notes = _sorted([{**x, "channel": channel} for p in pool for x in p.notes])
    gone = {p.id for p in pool[1:]}
    st.piece.parts = [p for p in st.piece.parts if p.id not in gone]
    st.selected = [p for p in st.selected if p.id not in gone]
    return [keep], f"{len(pool)} tracks into '{keep.name}'"


def _split(op: SplitByPitchOp, st: _State, parts: list[Part], where: str) -> Handled:
    next_id = max(p.id for p in st.piece.parts) + 1
    for p in parts:
        p.default_channel = p.channel
        high = Part(
            next_id,
            f"{p.name} high",
            p.program,
            [x for x in p.notes if x["pitch"] >= op.pitch],
            p.channel,
        )
        next_id += 1
        p.name, p.notes = f"{p.name} low", [x for x in p.notes if x["pitch"] < op.pitch]
        for rows in (st.piece.parts, st.selected):
            rows.insert(rows.index(p) + 1, high)
    return parts, f"at {note_name(op.pitch)}"


def _retime(op: RetimeOp, st: _State, parts: list[Part], where: str) -> Handled:
    f = op.factor_ratio
    for p in parts:
        p.notes = _sorted(
            [
                {**x, "start_ppq": _clean(x["start_ppq"] * f), "length_ppq": x["length_ppq"] * f}
                for x in p.notes
            ]
        )
    if len(parts) == len(st.piece.parts):
        st.piece.tempo = [{**t, "start_ppq": t["start_ppq"] * f} for t in st.piece.tempo]
        st.piece.meter = [{**m, "start_ppq": m["start_ppq"] * f} for m in st.piece.meter]
    else:
        st.warnings.append(
            "retime stretched only the selected tracks; the tempo map and time signatures "
            "are unchanged"
        )
    return parts, f"x{fmt(f)}"


def _project_refusal(where: str, op: str) -> ToolError:
    return ToolError(
        f"{EDIT}: {where}: '{op}' changes tracks, programs or the tempo map, which midi_edit "
        "does not do to a project file. Use project_edit (addTrack, addMidiClip, setProgram, "
        "setTempoSegments) on the project, or edit a .mid file or inline tracks."
    )


def _apply_set_tempo(op: SetTempoOp, st: _State, parts: list[Part], where: str) -> Handled:
    st.piece.tempo = [{"start_ppq": 0.0, "tempo_bpm": op.tempo_bpm}]
    return [], f"{fmt(op.tempo_bpm)} BPM"


def _apply_set_program(op: SetProgramOp, st: _State, parts: list[Part], where: str) -> Handled:
    for p in parts:
        p.program = op.program
    return parts, f"program {op.program}"


def _apply_quantize(op: QuantizeOp, st: _State, parts: list[Part], where: str) -> Handled:
    for p in parts:
        p.notes = _quantize(p.notes, _grid_ppq(op.grid), op.strength_ratio, op.swing_ratio)
    return parts, f"grid {op.grid}, strength {fmt(op.strength_ratio)}"


def _apply_velocity(op: VelocityOp, st: _State, parts: list[Part], where: str) -> Handled:
    for p in parts:
        p.notes = _velocity(p.notes, op)
    return parts, "scale" if op.scale_ratio is not None else "set" if op.velocity else "compress"


def _apply_filter(op: FilterOp, st: _State, parts: list[Part], where: str) -> Handled:
    low = op.pitch_min if op.pitch_min is not None else 0
    high = op.pitch_max if op.pitch_max is not None else 127
    start, end = (op.range.start_ppq, op.range.end_ppq) if op.range else (0.0, math.inf)
    before = sum(len(p.notes) for p in parts)
    for p in parts:
        p.notes = [
            x for x in p.notes if low <= x["pitch"] <= high and start <= x["start_ppq"] < end
        ]
    return parts, f"kept {sum(len(p.notes) for p in parts)} of {before} notes"


def _apply_fold(op: FoldToRangeOp, st: _State, parts: list[Part], where: str) -> Handled:
    catalog.require_name(f"{EDIT}: {where}", "instrument", op.instrument, FOLD_INSTRUMENTS)
    profile = instrument_profile(EDIT, op.instrument)
    lc = cantus()
    for p in parts:
        p.notes = _shift(where, p.notes, lambda pitch: lc.fold_into_range(pitch, profile))
    return parts, f"into the {op.instrument} range"


def _apply_transform(op: TransformOp, st: _State, parts: list[Part], where: str) -> Handled:
    for p in parts:
        p.notes = _transform(where, p.notes, op)
    return parts, op.kind


def _apply_arpeggiate(op: ArpeggiateOp, st: _State, parts: list[Part], where: str) -> Handled:
    for p in parts:
        p.notes = _arpeggiate(p.notes, op.pattern, _grid_ppq(op.rate))
    return parts, f"{op.pattern} at {op.rate}"


_HANDLERS: dict[type, Callable[[Any, _State, list[Part], str], Handled]] = {
    TransposeOp: _transpose,
    QuantizeOp: _apply_quantize,
    HumanizeOp: _humanize,
    VelocityOp: _apply_velocity,
    FilterOp: _apply_filter,
    FoldToRangeOp: _apply_fold,
    TransformOp: _apply_transform,
    ArpeggiateOp: _apply_arpeggiate,
    GrooveOp: _groove,
    MergeTracksOp: _merge,
    SplitByPitchOp: _split,
    RetimeOp: _retime,
    SetTempoOp: _apply_set_tempo,
    SetProgramOp: _apply_set_program,
}


def _apply(n: int, op: Any, st: _State) -> None:
    """Apply op number ``n`` to the selected parts of ``st``."""
    where = f"ops[{n}] ({op.op})"
    if op.op in _STRUCTURE_OPS:
        if st.piece.kind == "project":
            raise _project_refusal(where, op.op)
        st.restructured = True
    parts, detail = _HANDLERS[type(op)](op, st, st.parts_for(op.op), where)
    st.record(n, op.op, parts, detail)


def _apply_all(piece: Piece, selected: list[Part], ops: list[Any], ctx: ToolContext) -> _State:
    st = _State(piece, selected)
    report = jobs.thread_progress(ctx, 0.1, 0.8)
    for n, op in enumerate(ops):
        jobs.stop_if_canceled(ctx)
        report(n / len(ops), op.op)
        try:
            _apply(n, op, st)
        except libcantus.CantusError as exc:
            raise _lib_error(f"ops[{n}] ({op.op})", exc) from exc
    return st


def _edit_blocking(
    args: MidiEditInput, ctx: ToolContext
) -> tuple[Piece, _State, dict[int, list[Note]]]:
    piece = load_piece(ctx.tool, args.source)
    selected = piece.pick(ctx.tool, args.track)
    before = {p.id: [dict(n) for n in p.notes] for p in piece.parts}
    state = _apply_all(piece, selected, args.ops, ctx)
    return piece, state, before


async def _edit(args: MidiEditInput, ctx: ToolContext) -> ToolResult:
    await ctx.progress(0.0, "loading")
    piece, st, before = await jobs.run_blocking(_edit_blocking, args, ctx, ctx=ctx)
    if isinstance(args.source, str):
        ctx.stem = piece.stem
    changed = [p for p in piece.parts if p.notes != before.get(p.id)]
    n_before = sum(len(v) for v in before.values())
    n_after = sum(len(p.notes) for p in piece.parts)
    await ctx.progress(0.85, "writing")
    if piece.kind == "project":
        # load_piece reads a project piece from its file, so it has a loaded project and a path.
        assert piece.loaded is not None and piece.loaded.path is not None
        project = piece.loaded.project
        for p in changed:
            replace_notes(ctx.tool, project, p.id, p.notes)
        if args.dry_run:
            target = args.output or piece.loaded.path
        else:
            target = save(ctx.tool, piece.loaded, output=args.output, overwrite=args.overwrite)
        files = [project_file(target)]
    else:
        if piece.kind == "midi" and not st.restructured:
            assert piece.project is not None
            for p in changed:
                replace_notes(ctx.tool, piece.project, p.id, p.notes)
            data = piece.project.export_smf()
        else:
            data = smf_bytes(piece.parts, piece.tempo, piece.meter)
        out = write_target(ctx.tool, args, piece.stem, "edit")
        if not args.dry_run:
            write_bytes(ctx.tool, out, data)
        files = [midi_file(out.path)]
    warnings = [*piece.warnings, *st.warnings]
    if piece.kind == "midi" and st.restructured:
        warnings.append(
            "rebuilt the .mid from its notes, programs, tempo map and time signatures; its "
            "other events (controllers, pitch bends, lyrics) were dropped"
        )
    if not changed and not st.restructured:
        warnings.append("the ops changed no notes")
    if n_after == 0:
        warnings.append("the edited notes are empty")
    verb = "would write" if args.dry_run else "wrote"
    done = ", ".join(dict.fromkeys(a["op"] for a in st.applied))
    data_out: dict[str, Any] = {
        "summary": (
            f"Applied {done}; {verb} {files[0]['path']} with {describe(piece.parts)} "
            f"(notes {n_before} -> {n_after})."
        ),
        "applied": st.applied,
        "n_notes_before": n_before,
        "n_notes_after": n_after,
        "tracks": track_rows(piece.parts, args.detail == "full"),
        "files": files,
    }
    return ToolResult(summary_first(data_out, warnings))


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    tracks = [
        {"name": "lead", "program": 80, "notes": probe_notes(64)},
        {"name": "kick", "is_drum": True, "notes": probe_notes(8)},
    ]
    return {
        "source": tracks,
        "ops": [
            {"op": "transpose", "shift_semitones": 2},
            {"op": "quantize", "grid": "1/8"},
            {"op": "humanize", "seed": 1},
            {"op": "velocity", "scale_ratio": 0.9},
        ],
        "dry_run": True,
    }


# --- tool table -------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=EDIT,
            title="Edit MIDI notes",
            description=(
                "Transforms notes with an ordered list of operations: transpose (semitones, "
                "interval, or to a key), quantize with swing, humanize, change velocity, filter "
                "notes, fold into an instrument range, invert or reverse, arpeggiate, and apply "
                "the groove of another file; on a .mid file or inline tracks also merge "
                "tracks, split a track by pitch, retime, set one tempo and set the program. A "
                "project file is rewritten in place (or into 'output'); a .mid file or inline "
                "tracks give a new .mid. Use it for any change to existing notes; pass 'track' "
                "to touch one track, and drums are skipped by transpose, transform, arpeggiate, "
                "foldToRange, splitByPitch and setProgram. Track, tempo and program changes on a "
                "project belong to project_edit (addTrack, setTempoSegments, setProgram). Not "
                "for reading (use midi_read). Example: "
                '{"source": "song.mid", "ops": [{"op": "transpose", "shift_semitones": -2}, '
                '{"op": "quantize", "grid": "1/16", "strength_ratio": 0.8}]}.'
            ),
            input_model=MidiEditInput,
            handler=_edit,
            read_only=False,
            truncatable=("tracks", "applied"),
            budget_probe=_edit_probe,
        ),
    ]
