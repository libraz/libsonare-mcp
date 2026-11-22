"""Voice and melody tools: component separation, vocal correction and transcription.

audio_separate splits audio into HPSS (harmonic / percussive, optionally residual), NMF
components, or a nearest-neighbour-filter background / foreground pair; it is signal processing,
not learned stem separation. audio_vocal runs auto-tune, tune-to-MIDI, a voice changer (preset,
config document, MIDI-driven notes), or per-note edits through a vocal edit session or a
polyphonic analysis, and reports the measured pitch change in cents from a pYIN track before
and after. audio_transcribe writes a .mid
whose tempo map is the given tempo, a project's (``context``) or one derived from the audio.

Pitch tools work on the mono downmix. Heavy calls run in worker threads and report progress
per stage.
"""

from __future__ import annotations

import dataclasses
import functools
import json
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, catalog, jobs, leadsheet, paths, project
from ..core.audio_io import AudioBuffer, AudioWriteArgs, MultiAudioWriteArgs
from ..core.errors import ToolError
from ..core.schema import DetailArgs, Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange

SEPARATE = "audio_separate"
VOCAL = "audio_vocal"
TRANSCRIBE = "audio_transcribe"

MAX_COMPONENTS = 16
FORMANT_RANGE = (0.55, 1.65)
MAX_SHIFT_SEMITONES = 24.0
MAX_RETUNE_MS = 1000.0
MAX_TEMPO_BPM = 1000.0
MAX_QUANTIZE_PPQ = 4.0
MAX_EDITS = 256
GAIN_DB_MIN = -120.0
GAIN_DB_MAX = 24.0
PYIN_HOP = 512
STFT_FFT = 2048
STFT_HOP = 512
CORRECTED_MIN_CENTS = 5.0
CONCISE_ROWS = 20
FULL_ROWS = 200
NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
KEY_MODES = ("major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian")
_KEY = re.compile(r"^([A-Ga-g])([#b]?)\s+(" + "|".join(KEY_MODES) + ")$", re.IGNORECASE)
_ROOT_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
TRANSCRIPTION_TRACK = "transcription"

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "confidence": "a 0-1 rating the core gives a detected key, not a physical quantity",
    "vibrato_scale": "a factor on the note's own vibrato depth (1 keeps it)",
    "drift_scale": "a factor on the note's own slow pitch drift (1 keeps it)",
}

RANGE_HELP = (
    "Only process this window ({start_sec, end_sec}, in seconds); the output contains just "
    "the window. Omit for the whole file."
)


# --- shared helpers -------------------------------------------------------------------------


def _r(value: float | None, digits: int = 2) -> float | None:
    return None if value is None else round(float(value), digits)


def _stem(buffer: AudioBuffer, fallback: str) -> str:
    return buffer.info.path.stem if buffer.info.path is not None else Path(fallback).stem


def _input_json(buffer: AudioBuffer) -> dict[str, Any]:
    return {
        "format": buffer.info.format,
        "duration_sec": _r(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "channel_count": buffer.n_channels,
    }


def _note_name(pitch: int) -> str:
    return f"{NOTE_NAMES[pitch % 12]}{pitch // 12 - 1}"


def _rms_db(data: np.ndarray) -> float | None:
    power = float(np.mean(np.square(data, dtype=np.float64))) if data.size else 0.0
    return _r(10 * np.log10(power)) if power > 0 else None


def _mono_warning(tool: str, buffer: AudioBuffer, warnings: list[str]) -> None:
    if buffer.n_channels > 1:
        warnings.append(f"{tool} works on the mono downmix of the {buffer.n_channels} channels")


def _window_start(buffer: AudioBuffer) -> float:
    return buffer.window[0] if buffer.window is not None else 0.0


# --- audio_separate -------------------------------------------------------------------------


class SeparateArgs(MultiAudioWriteArgs, DetailArgs):
    """Arguments of audio_separate."""

    path: str = Field(description="Input audio file path.")
    method: Literal["hpss", "nmf", "nnFilter"] = Field(
        default="hpss",
        description=(
            "'hpss' splits into a harmonic (sustained) and a percussive (transient) part; "
            "'nmf' factorizes the spectrogram into n_components parts, each with the "
            "original phase, that add back up to the input; 'nnFilter' splits into a "
            "repeating background and the foreground that does not repeat (a voice over a "
            "loop), with the phase rebuilt by Griffin-Lim."
        ),
    )
    with_residual: bool = Field(
        default=False,
        description=(
            "hpss only: also write the residual (what neither part claimed). This switches "
            "to binary masks, because with soft masks the residual is silent."
        ),
    )
    n_components: int = Field(
        default=4,
        ge=2,
        le=MAX_COMPONENTS,
        description=f"nmf only: number of components, 2-{MAX_COMPONENTS} (default 4).",
    )
    nmf_init: libsonare.NmfInit = Field(
        default="nndsvd",
        description="nmf only: 'nndsvd' (deterministic, default) or 'random' initialization.",
    )
    aggregate: libsonare.NnFilterAggregate = Field(
        default="median",
        description="nnFilter only: how similar frames are combined: 'median' (default), "
        "'mean', 'min' or 'max'.",
    )
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

    @model_validator(mode="after")
    def _check_method(self) -> SeparateArgs:
        if self.method != "hpss" and self.with_residual:
            raise ValueError("with_residual applies to method 'hpss' only; drop it or use hpss")
        return self


def _part_labels(args: SeparateArgs) -> list[str]:
    if args.method == "nmf":
        return [f"component-{i + 1}" for i in range(args.n_components)]
    if args.method == "nnFilter":
        return ["background", "foreground"]
    return ["harmonic", "percussive", *(["residual"] if args.with_residual else [])]


def _separate_blocking(
    args: SeparateArgs, buffer: AudioBuffer, ctx: ToolContext
) -> list[tuple[str, np.ndarray]]:
    sr = buffer.sample_rate
    names = _part_labels(args)
    if args.method == "nmf":
        ctx.progress_from_thread(0.1, "nmf")
        if buffer.n_channels == 1:
            mono = libsonare.decompose_stems(
                cast(Any, buffer.channels[0]),
                sr,
                n_components=args.n_components,
                init=args.nmf_init,
            )
            parts = [np.asarray(c, dtype=np.float32)[None, :] for c in mono.components]
        else:
            linked = libsonare.decompose_stems_linked(
                np.ascontiguousarray(buffer.channels),
                sr,
                n_components=args.n_components,
                init=args.nmf_init,
            )
            parts = [np.asarray(c, dtype=np.float32) for c in linked.components]
        return list(zip(names, parts, strict=True))
    rows: dict[str, list[np.ndarray]] = {name: [] for name in names}
    for index, channel in enumerate(buffer.channels):
        if ctx.cancelled():
            break
        ctx.progress_from_thread(0.1 + 0.6 * index / buffer.n_channels, args.method)
        data = np.ascontiguousarray(channel)
        if args.method == "nnFilter":
            for name, part in zip(names, _nn_filter_parts(data, sr, args.aggregate), strict=True):
                rows[name].append(part)
            continue
        out = libsonare.hpss(
            cast(Any, data),
            sr,
            hard_mask=args.with_residual,
            with_residual=args.with_residual,
        )
        for name in names:
            rows[name].append(np.asarray(getattr(out, name), dtype=np.float32))
    return [(name, np.stack(rows[name])) for name in names]


def _nn_filter_parts(
    data: np.ndarray, sr: int, aggregate: libsonare.NnFilterAggregate
) -> list[np.ndarray]:
    """Background and foreground of one channel, each rebuilt by Griffin-Lim.

    The background is the magnitude the nearest-neighbour filter keeps; soft masks split the
    spectrogram between the two parts.
    """
    magnitude = np.asarray(libsonare.stft(cast(Any, data), sr, STFT_FFT, STFT_HOP).magnitude)
    n_features, n_frames = magnitude.shape
    filtered = np.asarray(
        libsonare.nn_filter(cast(Any, magnitude.ravel()), n_features, n_frames, aggregate=aggregate)
    ).reshape(magnitude.shape)
    background = np.minimum(magnitude, filtered)
    foreground = magnitude - background
    power = np.square(background) + np.square(foreground) + 1e-12
    parts = []
    for part in (background, foreground):
        masked = magnitude * np.square(part) / power
        audio = np.asarray(
            libsonare.griffin_lim(masked, sr, n_fft=STFT_FFT, hop_length=STFT_HOP), np.float32
        )
        out = np.zeros(len(data), dtype=np.float32)
        out[: min(len(data), len(audio))] = audio[: len(data)]
        parts.append(out)
    return parts


async def _separate(args: SeparateArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, SEPARATE, args.path, args.range, warnings, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(SEPARATE, buffer)
    audio_io.check_heavy(SEPARATE, buffer)
    labels = _part_labels(args)
    if args.dry_run:
        shape = buffer.channels
        files = audio_io.write_audio_outputs(
            SEPARATE,
            args,
            [(label, shape) for label in labels],
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            warnings=warnings,
        )
        return ToolResult(
            {
                "summary": f"Would split {stem} by {args.method} into {len(files)} files.",
                "input": _input_json(buffer),
                "method": args.method,
                "files": files,
                "warnings": warnings,
            }
        )
    await ctx.progress(0.05, "separate")
    parts = await jobs.run_blocking(_separate_blocking, args, buffer, ctx, ctx=ctx)
    await ctx.progress(0.8, "encode")
    total_power = float(sum(np.sum(np.square(p, dtype=np.float64)) for _, p in parts)) or 1.0

    def write() -> list[dict[str, Any]]:
        return audio_io.write_audio_outputs(
            SEPARATE,
            args,
            parts,
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            warnings=warnings,
        )

    files = await jobs.run_blocking(write, ctx=ctx)
    table = [
        {
            "part": label,
            "rms_db": _rms_db(data),
            "energy_ratio": _r(float(np.sum(np.square(data, dtype=np.float64))) / total_power, 4),
            "path": f["path"],
        }
        for (label, data), f in zip(parts, files, strict=True)
    ]
    warnings.append(
        "these are signal-processing components (HPSS / NMF / nearest-neighbour filter), not "
        "vocal, drum or bass stems"
    )
    if args.method == "nnFilter":
        warnings.append(
            "the nnFilter parts carry an estimated phase (Griffin-Lim, not the input's), so they "
            "sound smeared and do not add back up to the input"
        )
    return ToolResult(
        {
            "summary": f"Split {stem} by {args.method} into {len(files)} files.",
            "input": _input_json(buffer),
            "method": args.method,
            "parts": table,
            "files": files,
            "warnings": warnings,
        }
    )


def _separate_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "method": "nmf",
        "n_components": MAX_COMPONENTS,
        "dry_run": True,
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


class AutotuneOptions(StrictModel):
    """Options of mode 'autotune'."""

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
    def _one_target(self) -> AutotuneOptions:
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
    track_index: int = Field(
        default=0,
        ge=0,
        description="0-based track of the .mid file that carries the melody (default 0).",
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


class VoiceChangeOptions(StrictModel):
    """Options of mode 'voiceChange'."""

    preset: str | None = Field(
        default=None,
        description=(
            "A voice changer preset name (music_catalog kind 'voicePresets'). Excludes "
            "config, pitch_semitones and formant_factor."
        ),
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description=(
            "A whole voice changer document: retune, formant, eq, gate, compressor, de-esser, "
            "reverb, harmony, vocoder, character and pitch correction. Start from a preset's "
            "'document' (music_catalog kind 'voicePresets' with an id) and change fields. "
            "Excludes preset, pitch_semitones and formant_factor."
        ),
    )
    midi: str | None = Field(
        default=None,
        description=(
            "A .mid/.midi file whose notes play the voice changer (harmony voices, vocoder "
            "carrier), on the audio file's own timeline. Needs preset or config."
        ),
    )
    track_index: int = Field(
        default=0, ge=0, description="0-based track of 'midi' that carries the notes (default 0)."
    )
    pitch_semitones: float | None = Field(
        default=None,
        ge=-MAX_SHIFT_SEMITONES,
        le=MAX_SHIFT_SEMITONES,
        description=f"Pitch shift in semitones, +-{MAX_SHIFT_SEMITONES:g} (default 0).",
    )
    formant_factor: float | None = Field(
        default=None,
        ge=FORMANT_RANGE[0],
        le=FORMANT_RANGE[1],
        description=(
            f"Formant warp {FORMANT_RANGE[0]}-{FORMANT_RANGE[1]} applied after the pitch "
            "shift, relative to it (1 = formants follow the pitch; default 1)."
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


VocalMode = Literal["autotune", "tuneToMidi", "voiceChange", "editNotes"]
_GROUPS = {
    "autotune": "autotune",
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
            "'autotune' snaps pitch to a scale, 'tuneToMidi' follows a reference melody, "
            "'voiceChange' shifts pitch and formants or applies a voice preset, 'editNotes' "
            "moves, shifts or mutes individual detected notes."
        )
    )
    autotune: AutotuneOptions | None = Field(
        default=None, description="Options for mode 'autotune' (all optional)."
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
    range: TimeRange | None = Field(default=None, description=RANGE_HELP)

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
        "median_cents": _r(np.median(cents)),
        "mean_abs_cents": _r(np.mean(np.abs(cents))),
        "p95_abs_cents": _r(np.percentile(np.abs(cents), 95)),
        "max_abs_cents": _r(np.max(np.abs(cents))),
    }


def _reference_targets(
    tool: str, label: str, reference: str, track_index: int, offset_sec: float
) -> list[libsonare.NoteTarget]:
    """The notes of a .mid track, moved onto the processed window's timeline."""
    kind, path = project.reference_kind(tool, reference)
    if kind != "midi":
        raise ToolError(
            f"{tool}: {label} {path.name} is not a .mid/.midi file. Write the notes with "
            "midi_write first."
        )
    try:
        targets = libsonare.note_targets_from_smf(path.read_bytes(), track_index=track_index)
    except libsonare.SonareError as exc:
        raise ToolError(
            f"{tool}: {label} track {track_index} of {path.name} cannot be read ({exc}). "
            "Pass the track_index of the notes (midi_read lists the tracks)."
        ) from exc
    if not targets:
        raise ToolError(
            f"{tool}: {label} track {track_index} of {path.name} has no notes. Pass the "
            "track_index of the notes."
        )
    return [
        libsonare.NoteTarget(t.start_sec - offset_sec, t.end_sec - offset_sec, t.target_midi)
        for t in targets
        if t.end_sec > offset_sec
    ]


def _note_rows(notes: Sequence[libsonare.VocalNote], sr: int, offset_sec: float) -> list[Any]:
    rows = []
    for index, note in enumerate(notes):
        pitch = note.center_midi
        rows.append(
            {
                "note_index": index,
                "start_sec": _r(offset_sec + note.source_start_sample / sr, 3),
                "end_sec": _r(offset_sec + note.source_end_sample / sr, 3),
                "pitch": _r(pitch),
                "name": None if pitch is None else _note_name(round(pitch)),
            }
        )
    return rows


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


def _sample(position: int | None) -> int:
    # PolyphonicAnalysis is built with the sample rate, so its notes carry sample positions.
    assert position is not None
    return position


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
        rows = [
            {
                "note_index": index,
                "start_sec": _r(offset_sec + _sample(note.onset_sample) / sr, 3),
                "end_sec": _r(offset_sec + _sample(note.offset_sample) / sr, 3),
                "pitch": _r(center),
                "name": _note_name(round(center)),
            }
            for index, (note, center) in enumerate(zip(notes, centers, strict=True))
        ]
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
                libsonare.NoteEdit(
                    pitch_semitones=target + (edit.transpose_semitones or 0.0),
                    gain_db=edit.gain_db or 0.0,
                    muted=bool(edit.muted),
                    formant_semitones=edit.formant_shift_semitones or 0.0,
                ),
            )
        out = np.asarray(analysis.render(), dtype=np.float32)
    return out, facts


def _autotune(
    data: np.ndarray, sr: int, before: Any, opts: AutotuneOptions
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Mode 'autotune': to one pitch (``target_midi``) or to the scale of a key."""
    if opts.target_midi is not None:
        target = {"midi": opts.target_midi, "name": _note_name(round(opts.target_midi))}
        return (
            _retune_to(data, sr, before, opts),
            opts.model_dump(exclude={"key"}),
            {"target": target},
        )
    key: Any = "detect" if opts.key == "detect" else _autotune_key(opts.key)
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
        key_record["confidence"] = _r(tuned.key.confidence, 3)
    applied = {**opts.model_dump(exclude={"target_midi"}), "key_used": used}
    return np.asarray(tuned.samples, dtype=np.float32), applied, {"key": key_record}


def _retune_to(data: np.ndarray, sr: int, before: Any, opts: AutotuneOptions) -> np.ndarray:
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


def _check_voice_config(config: dict[str, Any]) -> None:
    verdict = libsonare.validate_realtime_voice_changer_preset_json(json.dumps(config))
    if not verdict["ok"]:
        raise ToolError(
            f"{VOCAL}: voice_change.config is not a voice changer document: {verdict['error']}. "
            "Start from a preset's document (music_catalog kind 'voicePresets' with an id)."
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
        padded = np.concatenate([data.astype(np.float32), np.zeros(latency, np.float32)])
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


def _autotune_key(text: str) -> tuple[libsonare.PitchClass, Any]:
    pitch_class, mode = _parse_key(text)
    return libsonare.PitchClass(pitch_class), mode


def _vocal_blocking(
    args: VocalArgs,
    buffer: AudioBuffer,
    targets: Sequence[libsonare.NoteTarget],
    ctx: ToolContext,
) -> tuple[np.ndarray, dict[str, Any], dict[str, Any]]:
    """Returns the processed mono audio, the applied parameters and mode-specific facts."""
    sr = buffer.sample_rate
    data = buffer.mono()
    ctx.progress_from_thread(0.1, "analyse")
    before = _pyin(data, sr)
    facts: dict[str, Any] = {}
    if args.mode == "autotune":
        ctx.progress_from_thread(0.4, "autotune")
        out, applied, facts = _autotune(data, sr, before, args.autotune or AutotuneOptions())
    elif args.mode == "tuneToMidi":
        opts_t = cast(TuneToMidiOptions, args.tune_to_midi)
        ctx.progress_from_thread(0.4, "notes")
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
            unmatched_policy=opts_t.unmatched_policy,
            max_correction_semitones=opts_t.max_correction_semitones,
        )
        ctx.progress_from_thread(0.6, "render")
        out = np.asarray(libsonare.render_notes(cast(Any, data), sr, assigned.notes), np.float32)
        applied = opts_t.model_dump()
        facts |= {
            "n_notes": len(notes),
            "n_assigned": assigned.assigned_count,
            "n_reference_notes": len(targets),
        }
    elif args.mode == "voiceChange":
        opts_v = cast(VoiceChangeOptions, args.voice_change)
        ctx.progress_from_thread(0.4, "voice change")
        config = opts_v.config if opts_v.config is not None else opts_v.preset
        if opts_v.midi is not None:
            out = _voice_change_with_notes(data, sr, config, targets)
            facts["n_midi_notes"] = len(targets)
        elif config is not None:
            out = np.asarray(
                libsonare.realtime_voice_changer_render(
                    cast(Any, data), sr, config=cast(Any, config)
                ),
                np.float32,
            )
        else:
            out = np.asarray(
                libsonare.voice_change(
                    cast(Any, data),
                    sr,
                    opts_v.pitch_semitones or 0.0,
                    1.0 if opts_v.formant_factor is None else opts_v.formant_factor,
                ),
                dtype=np.float32,
            )
        applied = opts_v.model_dump(exclude_none=True)
    else:
        opts_e = cast(EditNotesOptions, args.edit_notes)
        ctx.progress_from_thread(0.3, "edit notes")
        rendered, facts = _edit_notes(data, sr, opts_e, _window_start(buffer), render=True)
        out = cast(np.ndarray, rendered)
        applied = opts_e.model_dump(exclude_none=True)
    ctx.progress_from_thread(0.7, "measure")
    facts["pitch_change_cents"] = _pitch_change_stats(before, _pyin(out, sr))
    return out, applied, facts


def _vocal_tag(args: VocalArgs) -> str:
    return audio_io.output_tag(VOCAL, args.mode)


def _limit_rows(data: dict[str, Any], args: VocalArgs) -> None:
    rows = data.get("notes")
    limit = FULL_ROWS if args.detail == "full" else CONCISE_ROWS
    if rows is not None and len(rows) > limit:
        data["notes"] = rows[:limit]
        data.setdefault("truncated", []).append(
            {"field": "notes", "returned": limit, "total": len(rows)}
        )


SET_CLIP_SOURCE_HINT = (
    "to put the result back into a project, pass it to project_edit op 'setClipSource' on "
    "the clip it came from"
)


async def _vocal(args: VocalArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, VOCAL, args.path, args.range, warnings, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(VOCAL, buffer)
    audio_io.check_heavy(VOCAL, buffer)
    if args.mode == "voiceChange" and (opts := args.voice_change) and opts.preset is not None:
        catalog.require_name(VOCAL, "voice preset", opts.preset, catalog.voice_preset_names())
    targets: list[libsonare.NoteTarget] = []
    if args.mode == "tuneToMidi":
        opts_t = cast(TuneToMidiOptions, args.tune_to_midi)
        targets = await jobs.run_blocking(
            _reference_targets,
            VOCAL,
            "reference",
            opts_t.reference,
            opts_t.track_index,
            _window_start(buffer),
            ctx=ctx,
        )
    if args.mode == "voiceChange" and (opts := args.voice_change):
        if opts.config is not None:
            _check_voice_config(opts.config)
        if opts.midi is not None:
            targets = await jobs.run_blocking(
                _reference_targets,
                VOCAL,
                "midi",
                opts.midi,
                opts.track_index,
                _window_start(buffer),
                ctx=ctx,
            )
    _mono_warning(VOCAL, buffer, warnings)
    mono = buffer.channels[:1]
    if args.dry_run:
        entry = audio_io.write_audio_output(
            VOCAL,
            args,
            mono,
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            tag=_vocal_tag(args),
            warnings=warnings,
        )
        data: dict[str, Any] = {
            "summary": f"Would apply {args.mode} to {stem} and write {entry['path']}.",
            "input": _input_json(buffer),
            "mode": args.mode,
        }
        if args.mode == "editNotes":
            opts_e = args.edit_notes or EditNotesOptions()
            _, facts = await jobs.run_blocking(
                _edit_notes,
                buffer.mono(),
                buffer.sample_rate,
                opts_e,
                _window_start(buffer),
                False,
                ctx=ctx,
            )
            data |= facts
            data["summary"] = (
                f"Found {len(facts['notes'])} note(s) in {stem}; would write {entry['path']}."
            )
            _limit_rows(data, args)
        return ToolResult({**data, "files": [entry], "warnings": warnings})
    await ctx.progress(0.05, "process")
    out, applied, facts = await jobs.run_blocking(
        _vocal_blocking, args, buffer, targets, ctx, ctx=ctx
    )
    await ctx.progress(0.85, "encode")

    def write() -> dict[str, Any]:
        return audio_io.write_audio_output(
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
        "input": _input_json(buffer),
        "mode": args.mode,
        "applied": applied,
        **facts,
    }
    if args.mode == "editNotes":
        data["next"] = SET_CLIP_SOURCE_HINT
        _limit_rows(data, args)
    return ToolResult({**data, "files": [entry], "warnings": warnings})


def _vocal_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.sine_440), "mode": "autotune", "autotune": {"key": "A minor"}}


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
    segments, meters, origin = _tempo_map(args)
    sr = buffer.sample_rate
    scratch = libsonare.Project()
    scratch.set_sample_rate(sr)
    warnings = project.set_tempo_segments_keep_audio(TRANSCRIBE, scratch, segments)
    if meters:
        scratch.set_time_signatures(meters)
    track = project.add_midi_track(scratch, TRANSCRIPTION_TRACK)
    start = _window_start(buffer)
    # Leading silence keeps the notes on the file's timeline.
    samples = np.concatenate(
        [np.zeros(round(start * sr), dtype=np.float32), buffer.mono().astype(np.float32)]
    )
    fastest = max(max(s["tempo_bpm"], s.get("end_tempo_bpm", 0.0)) for s in segments)
    # An upper bound on the length in PPQ; the exported file ends at its last event.
    length_ppq = len(samples) / sr * fastest / 60.0 + 1.0
    clip = scratch.add_clip(track, 0.0, length_ppq, is_midi=True)
    ctx.progress_from_thread(0.3, "transcribe")
    if args.tempo_bpm is not None:
        # A constant tempo needs no tempo map; the transcriber places notes on it directly.
        result = libsonare.transcribe(
            samples, sr, tempo_bpm=args.tempo_bpm, polyphonic=args.polyphonic
        )
        scratch.set_midi_events(clip, result.events)
    else:
        scratch.transcribe_to_clip(clip, samples, sr, polyphonic=args.polyphonic)
    if args.quantize_ppq is not None:
        scratch.bake_midi_fx(clip, {"quantizePpq": args.quantize_ppq, "quantizeStrength": 1.0})
    data = scratch.export_smf()
    rows = [
        {
            "pitch": round(t.target_midi),
            "name": _note_name(round(t.target_midi)),
            "start_sec": _r(t.start_sec, 3),
            "end_sec": _r(t.end_sec, 3),
        }
        for t in libsonare.note_targets_from_smf(data)
    ]
    return data, rows, origin, warnings


async def _transcribe(args: TranscribeArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, TRANSCRIBE, args.path, args.range, warnings, ctx=ctx
    )
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(TRANSCRIBE, buffer)
    audio_io.check_heavy(TRANSCRIBE, buffer)
    _mono_warning(TRANSCRIBE, buffer, warnings)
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
                "input": _input_json(buffer),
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
    limit = FULL_ROWS if args.detail == "full" else CONCISE_ROWS
    out: dict[str, Any] = {
        "input": _input_json(buffer),
        "note_count": len(rows),
        "tempo_source": origin,
        "polyphonic": args.polyphonic,
        "notes": rows[:limit],
    }
    if len(rows) > limit:
        out["truncated"] = [{"field": "notes", "returned": limit, "total": len(rows)}]
    if rows:
        low, high = min(r["pitch"] for r in rows), max(r["pitch"] for r in rows)
        out["summary"] = (
            f"Transcribed {len(rows)} notes from {stem}, {_note_name(low)} to "
            f"{_note_name(high)}; wrote {target.path}."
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
            name=SEPARATE,
            title="Separate audio into HPSS, NMF or repetition components",
            description=(
                "Splits an audio file into component files: method 'hpss' gives a harmonic "
                "(sustained tones) and a percussive (hits, transients) part, optionally with a "
                "residual; method 'nmf' factorizes the spectrogram into 2-16 components that "
                "add back up to the input (linked across channels for stereo, seeded by "
                "'nmf_init'); method 'nnFilter' splits a repeating background from a "
                "non-repeating foreground by nearest-neighbour filtering of the spectrogram. "
                "Separation is signal-based (HPSS, NMF, nearest-neighbour masks), NOT a "
                "learned stem-separation model: the components are not named instruments, and "
                "a vocal cannot be cleanly isolated from a mix. Use it to pull drums "
                "away from sustained pads, to listen to what an NMF component holds, or as "
                "preparation for analysis. Do not use it to cut a file in time (audio_split) "
                "or to correct a voice (audio_vocal). Long inputs are limited; pass a 'range'. "
                'Example: {"path": "song.wav", "method": "hpss", "with_residual": true}.'
            ),
            input_model=SeparateArgs,
            handler=_separate,
            read_only=False,
            truncatable=("parts", "files"),
            budget_probe=_separate_probe,
        ),
        ToolDef(
            name=VOCAL,
            title="Correct or change a voice",
            description=(
                "Edits the pitch of a vocal or other single melodic line and writes a new "
                "file. Mode 'autotune' snaps notes to a scale (detected or named key); "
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
