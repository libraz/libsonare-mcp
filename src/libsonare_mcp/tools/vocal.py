"""Voice tool: audio_vocal.

audio_vocal runs pitch correction to a scale, tune-to-MIDI, a voice changer (preset, config
document, MIDI-driven notes), or per-note edits through a vocal edit session or a polyphonic
analysis, and reports the measured pitch change in cents from a pYIN track before and after.

Pitch tools work on the mono downmix. Heavy calls run in worker threads and report progress
per stage.
"""

from __future__ import annotations

import dataclasses
import re
from collections.abc import Sequence
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, audio_write, catalog, jobs, project
from ..core.audio_io import RANGE_HELP_CUT, AudioBuffer
from ..core.audio_write import AudioWriteArgs
from ..core.errors import ToolError, library_message
from ..core.piece import TrackRef, smf_track_index
from ..core.pitch import note_name
from ..core.response import num
from ..core.schema import (
    DetailArgs,
    Fixtures,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

VOCAL = "audio_vocal"

MAX_SHIFT_SEMITONES = 24.0
FORMANT_RANGE = (0.55, 1.65)
MAX_RETUNE_MS = 1000.0
MAX_EDITS = 256
GAIN_DB_MIN = -120.0
GAIN_DB_MAX = 24.0
PYIN_HOP = 512
CORRECTED_MIN_CENTS = 5.0
KEY_MODES = ("major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian")
_KEY = re.compile(r"^([A-Ga-g])([#b]?)\s+(" + "|".join(KEY_MODES) + ")$", re.IGNORECASE)
_ROOT_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "confidence": "a 0-1 rating the core gives a detected key, not a physical quantity",
    "vibrato_scale": "a factor on the note's own vibrato depth (1 keeps it)",
    "drift_scale": "a factor on the note's own slow pitch drift (1 keeps it)",
}


# --- audio_vocal ----------------------------------------------------------------------------


def _parse_key(text: str) -> tuple[int, str]:
    """``'F# minor'`` -> (pitch class, mode)."""
    match = _KEY.match(text.strip())
    if match is None:
        raise ValueError(
            f"key '{text}' is not 'detect' or '<root> <mode>' such as 'C major' or 'F# minor' "
            f"(modes: {', '.join(KEY_MODES)})"
        )
    letter, accidental, mode = match.groups()
    pitch_class = _ROOT_PC[letter.upper()] + {"": 0, "#": 1, "b": -1}[accidental]
    return pitch_class % 12, mode.lower()


class AutoTuneOptions(StrictModel):
    """Options of mode 'autoTune' (pitch correction)."""

    key: str = Field(
        default="detect",
        description=(
            "'detect' to find the key from the audio, or a key such as 'C major' or "
            "'F# minor' (modes: major, minor, dorian, phrygian, lydian, mixolydian, locrian)."
        ),
    )
    retune_amount: float = Field(
        default=1.0,
        ge=0.0,
        le=1.0,
        description="How far each note is pulled to the scale, 0 (untouched) to 1 (full).",
    )
    retune_speed_ms: float = Field(
        default=20.0,
        ge=0.0,
        le=MAX_RETUNE_MS,
        description="Retune time constant in ms: 0 snaps instantly (robotic), larger glides.",
    )
    target_midi: float | None = Field(
        default=None,
        ge=0,
        le=127,
        description="Pull every voiced frame to this one pitch (a MIDI number) instead of a "
        "scale; excludes 'key'.",
    )

    @field_validator("key")
    @classmethod
    def _key(cls, value: str) -> str:
        if value != "detect":
            _parse_key(value)
        return value

    @model_validator(mode="after")
    def _one_target(self) -> AutoTuneOptions:
        if self.target_midi is not None and self.key != "detect":
            raise ValueError("target_midi and key exclude each other; pass one")
        return self


UnmatchedPolicy = Literal["leave", "mute", "nearest"]


class TuneToMidiOptions(StrictModel):
    """Options of mode 'tuneToMidi'."""

    reference: str = Field(
        description=(
            "The melody to follow: a .mid/.midi file whose times are on the audio file's own "
            "timeline (with 'range', the same seconds as the file, not the window)."
        )
    )
    track: TrackRef = Field(
        default=1,
        description="The track of the .mid file that carries the melody, by its id (integer "
        "from 1) or its unique name as midi_read lists them. Default 1, the first.",
    )
    unmatched_policy: UnmatchedPolicy = Field(
        default="leave",
        description=(
            "What happens to a sung note that overlaps no reference note: 'leave' keeps it "
            "as sung, 'mute' silences it, 'nearest' follows the closest reference note."
        ),
    )
    max_correction_semitones: float = Field(
        default=2.0,
        ge=0.0,
        le=12.0,
        description="Largest correction applied to one note, in semitones (0-12, default 2).",
    )


class VoiceChangeOptions(catalog.VoiceChangerChoice):
    """Options of mode 'voiceChange'."""

    midi: str | None = Field(
        default=None,
        description=(
            "A .mid/.midi file whose notes play the voice changer (harmony voices, vocoder "
            "carrier), on the audio file's own timeline. Needs preset or config."
        ),
    )
    track: TrackRef = Field(
        default=1,
        description="The track of 'midi' that carries the notes, by its id (integer from 1) or "
        "its unique name as midi_read lists them. Default 1, the first.",
    )
    pitch_semitones: float | None = Field(
        default=None,
        ge=-MAX_SHIFT_SEMITONES,
        le=MAX_SHIFT_SEMITONES,
        description=(
            f"Pitch shift in semitones, +-{MAX_SHIFT_SEMITONES:g} (default 0). Excludes preset "
            "and config."
        ),
    )
    formant_factor: float | None = Field(
        default=None,
        ge=FORMANT_RANGE[0],
        le=FORMANT_RANGE[1],
        description=(
            f"Formant warp {FORMANT_RANGE[0]}-{FORMANT_RANGE[1]} applied after the pitch "
            "shift, relative to it (1 = formants follow the pitch; default 1). Excludes preset "
            "and config."
        ),
    )

    @model_validator(mode="after")
    def _check(self) -> VoiceChangeOptions:
        manual = self.pitch_semitones is not None or self.formant_factor is not None
        kinds = [self.preset is not None, self.config is not None, manual]
        if sum(kinds) > 1:
            raise ValueError(
                "preset, config and pitch_semitones/formant_factor exclude each other; pass one"
            )
        if not any(kinds):
            raise ValueError("pass a preset, a config, or pitch_semitones and/or formant_factor")
        if self.midi is not None and manual:
            raise ValueError("midi needs a preset or a config; the plain shift plays no notes")
        return self


class NoteEdit(StrictModel):
    """The change to one detected note; omitted fields keep the note as sung."""

    note_index: int = Field(
        ge=0,
        description="0-based index into the detected notes (a dry run lists them).",
    )
    target_midi: float | None = Field(
        default=None, ge=0, le=127, description="Pitch to move the note to, as a MIDI number."
    )
    amount: float | None = Field(
        default=None,
        ge=0,
        le=1,
        description="With target_midi: how far to move, 0 to 1 (default 1).",
    )
    speed_ms: float | None = Field(
        default=None, ge=0, le=MAX_RETUNE_MS, description="With target_midi: glide time in ms."
    )
    transpose_semitones: float | None = Field(
        default=None,
        ge=-MAX_SHIFT_SEMITONES,
        le=MAX_SHIFT_SEMITONES,
        description="Shift the note by this many semitones, on top of any target.",
    )
    formant_shift_semitones: float | None = Field(
        default=None,
        ge=-MAX_SHIFT_SEMITONES,
        le=MAX_SHIFT_SEMITONES,
        description="Shift the note's formants; libsonare's range is checked per call.",
    )
    vibrato_scale: float | None = Field(
        default=None, ge=0, le=4, description="Factor on the note's vibrato depth, 0-4."
    )
    drift_scale: float | None = Field(
        default=None, ge=0, le=4, description="Factor on the note's slow pitch drift, 0-4."
    )
    gain_db: float | None = Field(
        default=None, ge=GAIN_DB_MIN, le=GAIN_DB_MAX, description="Gain on the note in dB."
    )
    muted: bool | None = Field(default=None, description="Silence the note.")

    @model_validator(mode="after")
    def _check(self) -> NoteEdit:
        if self.target_midi is None and (self.amount is not None or self.speed_ms is not None):
            raise ValueError("amount and speed_ms apply only together with target_midi")
        changes = self.model_dump(exclude={"note_index"}, exclude_none=True)
        if not changes:
            raise ValueError(f"note {self.note_index}: the edit changes nothing")
        return self


class EditNotesOptions(StrictModel):
    """Options of mode 'editNotes'."""

    edits: list[NoteEdit] = Field(
        default_factory=list,
        max_length=MAX_EDITS,
        description=(
            f"Up to {MAX_EDITS} note edits, one per note. Leave empty with dry_run to list "
            "the detected notes first."
        ),
    )
    polyphonic: bool = Field(
        default=False,
        description=(
            "Detect several simultaneous notes (chords, a piano, a choir) instead of one "
            "line. Edits then support target_midi, transpose_semitones, "
            "formant_shift_semitones, gain_db and muted."
        ),
    )

    @field_validator("edits")
    @classmethod
    def _unique(cls, value: list[NoteEdit]) -> list[NoteEdit]:
        seen = [e.note_index for e in value]
        if len(set(seen)) != len(seen):
            raise ValueError("each note_index may appear once in edits")
        return value


VocalMode = Literal["autoTune", "tuneToMidi", "voiceChange", "editNotes"]
_GROUPS = {
    "autoTune": "auto_tune",
    "tuneToMidi": "tune_to_midi",
    "voiceChange": "voice_change",
    "editNotes": "edit_notes",
}


class VocalArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_vocal."""

    path: str = Field(
        description="Input audio file path: a vocal or other single line (editNotes with "
        "polyphonic also takes chords)."
    )
    mode: VocalMode = Field(
        description=(
            "'autoTune' corrects pitch to a scale, 'tuneToMidi' follows a reference melody, "
            "'voiceChange' shifts pitch and formants or applies a voice preset, 'editNotes' "
            "moves, shifts or mutes individual detected notes."
        )
    )
    auto_tune: AutoTuneOptions | None = Field(
        default=None, description="Options for mode 'autoTune' (all optional)."
    )
    tune_to_midi: TuneToMidiOptions | None = Field(
        default=None, description="Options for mode 'tuneToMidi'; 'reference' is required."
    )
    voice_change: VoiceChangeOptions | None = Field(
        default=None, description="Options for mode 'voiceChange'; a preset or a shift is required."
    )
    edit_notes: EditNotesOptions | None = Field(
        default=None, description="Options for mode 'editNotes'; edits are required unless dry_run."
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP_CUT)

    @model_validator(mode="after")
    def _check_mode(self) -> VocalArgs:
        own = _GROUPS[self.mode]
        for group in _GROUPS.values():
            if getattr(self, group) is not None and group != own:
                raise ValueError(f"'{group}' options do not apply to mode '{self.mode}'")
        if self.mode in ("tuneToMidi", "voiceChange") and getattr(self, own) is None:
            raise ValueError(f"mode '{self.mode}' needs its '{own}' options")
        missing = self.edit_notes is None or not self.edit_notes.edits
        if self.mode == "editNotes" and not self.dry_run and missing:
            raise ValueError("mode 'editNotes' needs edit_notes.edits (or dry_run to list notes)")
        return self


def _pyin(data: np.ndarray, sr: int) -> Any:
    return libsonare.pitch_pyin(cast(Any, data), sr, hop_length=PYIN_HOP)


def _pitch_change_stats(before: Any, after: Any) -> dict[str, Any]:
    """Cents moved between two pYIN tracks, over frames voiced in both."""
    n = min(len(before.f0), len(after.f0))
    f0_b = np.asarray(before.f0[:n], dtype=np.float64)
    f0_a = np.asarray(after.f0[:n], dtype=np.float64)
    voiced = (
        np.asarray(before.voiced_flag[:n], dtype=bool)
        & np.asarray(after.voiced_flag[:n], dtype=bool)
        & (f0_b > 0)
        & (f0_a > 0)
    )
    if not voiced.any():
        return {"voiced_frames": 0}
    cents = 1200.0 * np.log2(f0_a[voiced] / f0_b[voiced])
    return {
        "voiced_frames": int(voiced.sum()),
        "corrected_frames": int((np.abs(cents) >= CORRECTED_MIN_CENTS).sum()),
        "median_cents": num(np.median(cents), 2),
        "mean_abs_cents": num(np.mean(np.abs(cents)), 2),
        "p95_abs_cents": num(np.percentile(np.abs(cents), 95), 2),
        "max_abs_cents": num(np.max(np.abs(cents)), 2),
    }


def _reference_targets(
    tool: str, label: str, reference: str, track: TrackRef, offset_sec: float
) -> list[libsonare.NoteTarget]:
    """The notes of a .mid track, moved onto the processed window's timeline."""
    kind, path = project.reference_kind(tool, reference)
    if kind != "midi":
        raise ToolError(
            f"{tool}: {label} {path.name} is not a .mid/.midi file. Write the notes with "
            "midi_write first."
        )
    smf = path.read_bytes()
    try:
        index = smf_track_index(f"{tool}: {label} {path.name}", smf, track)
        targets = libsonare.note_targets_from_smf(smf, track_index=index)
    except libsonare.SonareError as exc:
        raise ToolError(
            library_message(
                f"{tool}: {label} {path.name}", exc, fix="Pass a .mid file midi_read can read."
            )
        ) from exc
    if not targets:
        raise ToolError(
            f"{tool}: {label} track {track!r} of {path.name} has no notes. Pass the track of "
            "the notes (midi_read lists the tracks)."
        )
    return [
        libsonare.NoteTarget(t.start_sec - offset_sec, t.end_sec - offset_sec, t.target_midi)
        for t in targets
        if t.end_sec > offset_sec
    ]


def _note_row(index: int, start_sec: float, end_sec: float, pitch: float | None) -> dict[str, Any]:
    return {
        "note_index": index,
        "start_sec": num(start_sec, 3),
        "end_sec": num(end_sec, 3),
        "pitch": num(pitch, 2),
        "name": None if pitch is None else note_name(round(pitch)),
    }


def _note_rows(notes: Sequence[libsonare.VocalNote], sr: int, offset_sec: float) -> list[Any]:
    return [
        _note_row(
            index,
            offset_sec + note.source_start_sample / sr,
            offset_sec + note.source_end_sample / sr,
            note.center_midi,
        )
        for index, note in enumerate(notes)
    ]


def _note_edit(base: libsonare.VocalNoteEdit, edit: NoteEdit) -> libsonare.VocalNoteEdit:
    changes: dict[str, Any] = {}
    if edit.target_midi is not None:
        changes |= {
            "target_mode": "center",
            "target_midi": edit.target_midi,
            "amount": 1.0 if edit.amount is None else edit.amount,
        }
        if edit.speed_ms is not None:
            changes["speed_ms"] = edit.speed_ms
    if edit.formant_shift_semitones is not None:
        changes |= {
            "formant_mode": "shift",
            "formant_shift_semitones": edit.formant_shift_semitones,
        }
    for name in ("transpose_semitones", "vibrato_scale", "drift_scale", "gain_db", "muted"):
        value = getattr(edit, name)
        if value is not None:
            changes[name] = value
    return dataclasses.replace(base, **changes)


def _check_formants(tool: str, edits: Sequence[NoteEdit], caps: Any) -> None:
    low, high = caps.minimum_formant_shift_semitones, caps.maximum_formant_shift_semitones
    for edit in edits:
        shift = edit.formant_shift_semitones
        if shift is not None and not low <= shift <= high:
            raise ToolError(
                f"{tool}: note {edit.note_index}: formant_shift_semitones {shift:g} is outside "
                f"libsonare's {low:.2f} to {high:.2f}. Pass a value inside it."
            )


def _edit_notes(
    data: np.ndarray, sr: int, opts: EditNotesOptions, offset_sec: float, render: bool
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """Detect the notes, apply the edits in one session, and render when asked."""
    if opts.polyphonic:
        return _edit_polyphonic_notes(data, sr, opts, offset_sec, render)
    with libsonare.VocalEditSession(np.ascontiguousarray(data, dtype=np.float32), sr) as session:
        notes = session.notes().notes
        facts: dict[str, Any] = {"notes": _note_rows(notes, sr, offset_sec)}
        _bad_index(opts.edits, len(notes))
        _check_formants(VOCAL, opts.edits, session.capabilities())
        facts["n_edited"] = len(opts.edits)
        if not render:
            return None, facts
        draft = session.begin_edit()
        changes = [
            libsonare.VocalSetNoteEdit(
                notes[e.note_index].id, _note_edit(notes[e.note_index].edit, e)
            )
            for e in opts.edits
        ]
        draft.apply(changes, draft.token().generation)
        draft.commit()
        out = np.asarray(session.render().samples, dtype=np.float32)
    return out, facts


_POLYPHONIC_UNSUPPORTED = ("amount", "speed_ms", "vibrato_scale", "drift_scale")


def _bad_index(edits: Sequence[NoteEdit], n_notes: int) -> None:
    bad = [e.note_index for e in edits if e.note_index >= n_notes]
    if bad:
        raise ToolError(
            f"{VOCAL}: note_index {bad[0]} does not exist; {n_notes} note(s) were "
            "detected (0-based). Run with dry_run: true to list them."
        )


def _edit_polyphonic_notes(
    data: np.ndarray, sr: int, opts: EditNotesOptions, offset_sec: float, render: bool
) -> tuple[np.ndarray | None, dict[str, Any]]:
    """The editNotes flow over a polyphonic analysis: several notes may sound at once."""
    for edit in opts.edits:
        given = [n for n in _POLYPHONIC_UNSUPPORTED if getattr(edit, n) is not None]
        if given:
            raise ToolError(
                f"{VOCAL}: note {edit.note_index}: {given[0]} is not available with "
                "polyphonic: true. Drop it, or edit a single line without polyphonic."
            )
    with libsonare.PolyphonicAnalysis(np.ascontiguousarray(data, dtype=np.float32), sr) as analysis:
        notes = analysis.notes()
        centers = [69.0 + n.median_cents / 100.0 for n in notes]
        rows = []
        for index, (note, center) in enumerate(zip(notes, centers, strict=True)):
            start, end = audio_io.sample_span_sec(note, sr)
            rows.append(_note_row(index, offset_sec + start, offset_sec + end, center))
        facts: dict[str, Any] = {"notes": rows}
        _bad_index(opts.edits, len(notes))
        facts["n_edited"] = len(opts.edits)
        if not render:
            return None, facts
        for edit in opts.edits:
            target = (
                0.0 if edit.target_midi is None else edit.target_midi - centers[edit.note_index]
            )
            analysis.set_note_edit(
                edit.note_index,
                libsonare.NoteEditInput(
                    pitch_semitones=target + (edit.transpose_semitones or 0.0),
                    gain_db=edit.gain_db or 0.0,
                    muted=bool(edit.muted),
                    formant_semitones=edit.formant_shift_semitones or 0.0,
                ),
            )
        out = np.asarray(analysis.render(), dtype=np.float32)
    return out, facts


def _auto_tune(
    data: np.ndarray, sr: int, before: Any, opts: AutoTuneOptions
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Mode 'autoTune': to one pitch (``target_midi``) or to the scale of a key."""
    if opts.target_midi is not None:
        target = {"midi": opts.target_midi, "name": note_name(round(opts.target_midi))}
        return (
            _retune_to(data, sr, before, opts),
            opts.model_dump(exclude={"key"}),
            {"target": target},
        )
    key: Any = "detect" if opts.key == "detect" else _auto_tune_key(opts.key)
    tuned = libsonare.auto_tune(
        cast(Any, data),
        sr,
        key,
        retune_amount=opts.retune_amount,
        retune_speed_ms=opts.retune_speed_ms,
    )
    used = f"{tuned.key.root} {tuned.key.mode}"
    key_record: dict[str, Any] = {"name": used}
    if opts.key == "detect":
        key_record["confidence"] = num(tuned.key.confidence, 3)
    applied = {**opts.model_dump(exclude={"target_midi"}), "key_used": used}
    return np.asarray(tuned.samples, dtype=np.float32), applied, {"key": key_record}


def _retune_to(data: np.ndarray, sr: int, before: Any, opts: AutoTuneOptions) -> np.ndarray:
    """Pull every voiced frame to one MIDI pitch along the measured pYIN track."""
    return np.asarray(
        libsonare.pitch_correct_timevarying(
            cast(Any, data),
            sr,
            np.nan_to_num(np.asarray(before.f0, dtype=np.float64)).tolist(),
            PYIN_HOP,
            target_mode="midi",
            target_midi=cast(float, opts.target_midi),
            retune_amount=opts.retune_amount,
            retune_speed_ms=opts.retune_speed_ms,
            voiced=[int(v) for v in before.voiced_flag],
        ),
        dtype=np.float32,
    )


def _voice_change_with_notes(
    data: np.ndarray, sr: int, config: Any, targets: Sequence[libsonare.NoteTarget]
) -> np.ndarray:
    """Stream the voice changer block by block, playing the notes at their sample times."""
    events = sorted(
        [(max(0, round(t.start_sec * sr)), 1, round(t.target_midi)) for t in targets]
        + [(max(0, round(t.end_sec * sr)), 0, round(t.target_midi)) for t in targets]
    )
    with libsonare.RealtimeVoiceChanger(sr, num_channels=1, config=config) as changer:
        block, latency = changer.max_block_size, changer.latency_samples
        padded = np.concatenate([data, np.zeros(latency, np.float32)])
        out: list[np.ndarray] = []
        k = 0
        for start in range(0, len(padded), block):
            while k < len(events) and events[k][0] < start + block:
                _, on, note = events[k]
                if on:
                    changer.note_on(note)
                else:
                    changer.note_off(note)
                k += 1
            chunk = np.ascontiguousarray(padded[start : start + block])
            out.append(np.asarray(changer.process_planar([chunk])[0], np.float32))
        changer.all_notes_off()
    return np.concatenate(out)[latency : latency + len(data)]


def _tune_to_midi(
    data: np.ndarray,
    sr: int,
    before: Any,
    opts: TuneToMidiOptions,
    targets: Sequence[libsonare.NoteTarget],
    report: Any,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Mode 'tuneToMidi': pull the detected notes onto the reference notes."""
    report(0.4, "notes")
    notes = libsonare.extract_notes(
        cast(Any, data),
        sr,
        before.f0,
        sr / PYIN_HOP,
        voiced=[int(v) for v in before.voiced_flag],
    )
    assigned = libsonare.assign_note_targets(
        notes,
        sr,
        targets,
        unmatched_policy=opts.unmatched_policy,
        max_correction_semitones=opts.max_correction_semitones,
    )
    report(0.6, "render")
    out = np.asarray(libsonare.render_notes(cast(Any, data), sr, assigned.notes), np.float32)
    facts = {
        "n_notes": len(notes),
        "n_assigned": assigned.assigned_count,
        "n_reference_notes": len(targets),
    }
    return out, opts.model_dump(), facts


def _voice_change(
    data: np.ndarray, sr: int, opts: VoiceChangeOptions, targets: Sequence[libsonare.NoteTarget]
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Mode 'voiceChange': a preset or config, notes from a MIDI track, or a plain shift."""
    facts: dict[str, Any] = {}
    config = opts.config if opts.config is not None else opts.preset
    if opts.midi is not None:
        out = _voice_change_with_notes(data, sr, config, targets)
        facts["n_midi_notes"] = len(targets)
    elif config is not None:
        out = np.asarray(
            libsonare.realtime_voice_changer_render(cast(Any, data), sr, config=cast(Any, config)),
            np.float32,
        )
    else:
        out = np.asarray(
            libsonare.voice_change(
                cast(Any, data),
                sr,
                opts.pitch_semitones or 0.0,
                1.0 if opts.formant_factor is None else opts.formant_factor,
            ),
            dtype=np.float32,
        )
    return out, opts.model_dump(exclude_none=True), facts


def _auto_tune_key(text: str) -> tuple[libsonare.PitchClass, Any]:
    pitch_class, mode = _parse_key(text)
    return libsonare.PitchClass(pitch_class), mode


def _vocal_blocking(
    args: VocalArgs,
    buffer: AudioBuffer,
    targets: Sequence[libsonare.NoteTarget],
    ctx: ToolContext,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Returns the processed mono audio, the applied parameters and mode-specific facts."""
    report = jobs.thread_progress(ctx)
    sr = buffer.sample_rate
    data = buffer.mono()
    report(0.1, "analyze")
    before = _pyin(data, sr)
    facts: dict[str, Any] = {}
    if args.mode == "autoTune":
        report(0.4, "pitch correction")
        out, applied, facts = _auto_tune(data, sr, before, args.auto_tune or AutoTuneOptions())
    elif args.mode == "tuneToMidi":
        opts_t = cast(TuneToMidiOptions, args.tune_to_midi)
        out, applied, facts = _tune_to_midi(data, sr, before, opts_t, targets, report)
    elif args.mode == "voiceChange":
        opts_v = cast(VoiceChangeOptions, args.voice_change)
        report(0.4, "voice change")
        out, applied, facts = _voice_change(data, sr, opts_v, targets)
    else:
        opts_e = cast(EditNotesOptions, args.edit_notes)
        report(0.3, "edit notes")
        rendered, facts = _edit_notes(data, sr, opts_e, audio_io.window_offset(buffer), render=True)
        out = cast(np.ndarray, rendered)
        applied = opts_e.model_dump(exclude_none=True)
    report(0.7, "measure")
    facts["pitch_change_cents"] = _pitch_change_stats(before, _pyin(out, sr))
    return out, applied, facts


def _vocal_tag(args: VocalArgs) -> str:
    return audio_write.output_tag(VOCAL, args.mode)


SET_CLIP_SOURCE_HINT = (
    "to put the result back into a project, pass it to project_edit op 'setClipSource' on "
    "the clip it came from"
)


async def _reference_for(
    args: VocalArgs, buffer: AudioBuffer, ctx: ToolContext
) -> list[libsonare.NoteTarget]:
    """The notes of the MIDI track the mode follows, or none when it takes no reference."""
    if args.mode == "tuneToMidi":
        opts_t = cast(TuneToMidiOptions, args.tune_to_midi)
        label, reference, track = "reference", opts_t.reference, opts_t.track
    elif args.mode == "voiceChange" and (opts := args.voice_change) and opts.midi is not None:
        label, reference, track = "midi", opts.midi, opts.track
    else:
        return []
    return await jobs.run_blocking(
        _reference_targets,
        VOCAL,
        label,
        reference,
        track,
        audio_io.window_offset(buffer),
        ctx=ctx,
    )


async def _vocal(args: VocalArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, VOCAL, args.path, args.range, warnings, ctx=ctx
    )
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(VOCAL, buffer)
    audio_io.check_heavy(VOCAL, buffer)
    if args.mode == "voiceChange" and (opts := args.voice_change):
        catalog.check_voice_changer(VOCAL, opts)
    targets = await _reference_for(args, buffer, ctx)
    audio_io.mono_warning(VOCAL, buffer, warnings)
    if args.dry_run:
        shape_only = buffer.channels[:1]
        entry = audio_write.write_audio_output(
            VOCAL,
            args,
            shape_only,
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            tag=_vocal_tag(args),
            warnings=warnings,
        )
        data: dict[str, Any] = {
            "summary": f"Would apply {args.mode} to {stem} and write {entry['path']}.",
            "input": audio_io.input_json(buffer),
            "mode": args.mode,
        }
        if args.mode == "editNotes":
            opts_e = args.edit_notes or EditNotesOptions()
            _, facts = await jobs.run_blocking(
                _edit_notes,
                buffer.mono(),
                buffer.sample_rate,
                opts_e,
                audio_io.window_offset(buffer),
                False,
                ctx=ctx,
            )
            data |= facts
            data["summary"] = (
                f"Found {len(facts['notes'])} note(s) in {stem}; would write {entry['path']}."
            )
            audio_io.limit_rows(data, args)
        return ToolResult({**data, "files": [entry], "warnings": warnings})
    await ctx.progress(0.05, "process")
    out, applied, facts = await jobs.run_blocking(
        _vocal_blocking, args, buffer, targets, ctx, ctx=ctx
    )
    await ctx.progress(0.85, "encode")

    def write() -> dict[str, Any]:
        return audio_write.write_audio_output(
            VOCAL,
            args,
            out[None, :],
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            tag=_vocal_tag(args),
            warnings=warnings,
        )

    entry = await jobs.run_blocking(write, ctx=ctx)
    stats = facts["pitch_change_cents"]
    if stats.get("voiced_frames", 0) == 0:
        warnings.append("no voiced pitch was found in the audio, so no pitch change is reported")
        change = "no voiced pitch found"
    else:
        change = (
            f"median pitch change {stats['median_cents']} cents, mean {stats['mean_abs_cents']} "
            f"cents, max {stats['max_abs_cents']} cents"
        )
    if args.mode == "tuneToMidi":
        if facts["n_notes"] == 0:
            warnings.append("no notes were found in the audio, so the output equals the input")
        elif facts["n_assigned"] == 0:
            warnings.append(
                "no sung note overlapped a reference note; check that the reference lines up "
                "with the audio's timeline"
            )
    data = {
        "summary": f"Applied {args.mode} to {stem}: {change}; wrote {entry['path']}.",
        "input": audio_io.input_json(buffer),
        "mode": args.mode,
        "applied": applied,
        **facts,
    }
    if args.mode == "editNotes":
        data["next"] = SET_CLIP_SOURCE_HINT
        audio_io.limit_rows(data, args)
    return ToolResult({**data, "files": [entry], "warnings": warnings})


def _vocal_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.sine_440), "mode": "autoTune", "auto_tune": {"key": "A minor"}}


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=VOCAL,
            title="Correct or change a voice",
            description=(
                "Edits the pitch of a vocal or other single melodic line and writes a new "
                "file. Mode 'autoTune' corrects pitch, snapping notes to a scale (detected or "
                "named key); "
                "'tuneToMidi' moves each sung note onto the matching note of a reference .mid; "
                "'voiceChange' shifts pitch and formants or applies a voice preset; "
                "'editNotes' detects the notes and moves, transposes, re-gains or mutes chosen "
                "ones in one call (a dry run lists the notes and their indices). The result "
                "reports the measured pitch change in cents. To put an edited take back into a "
                "project, pass the output to project_edit 'setClipSource'. Do not use it to "
                "measure intonation (audio_pitch), for EQ or effects (audio_process) or to "
                "transpose a whole mix (audio_edit). Stereo input is processed as its mono "
                'downmix. Example: {"path": "take.wav", "mode": "editNotes", "edit_notes": '
                '{"edits": [{"note_index": 3, "target_midi": 64}]}}.'
            ),
            input_model=VocalArgs,
            handler=_vocal,
            read_only=False,
            truncatable=("notes",),
            budget_probe=_vocal_probe,
        ),
    ]
