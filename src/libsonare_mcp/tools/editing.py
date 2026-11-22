"""Editing tool: format conversion and edit ops (#13).

audio_edit applies an ordered list of ops (``ops: []`` is a pure format conversion) to the
decoded audio in memory and writes one file; every time an op takes refers to the audio as
it is when that op runs and is rejected, never clamped, when it does not fit. Cutting into
several files is audio_split and synthesis is audio_generate. Joining files is not done
here: project_create with layout "sequence" concatenates.

pitchShift, timeStretch, resample, moveRegion, stretchRegion, editHits and spectralEdit
process channels independently, so inter-channel phase is not preserved; the result
carries a warning. ``to_key`` and ``tempo_bpm`` run
libsonare's key and tempo detection on the audio as it stands and move by the shortest
interval (key) or the tempo ratio (BPM).
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, jobs, leadsheet
from ..core.audio_io import (
    LOW_CONFIDENCE,
    TIME_EPS,
    AudioBuffer,
    AudioWriteArgs,
)
from ..core.errors import ToolError
from ..core.pitch import PITCH_CLASS_NAMES
from ..core.response import round_to
from ..core.schema import (
    DetailArgs,
    Fixtures,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
    op_field,
)
from ..core.timefmt import TimeValue

EDIT = "audio_edit"

MAX_OPS = 64
MAX_INTERVALS = 256
MAX_HIT_EDITS = 1024
STRETCH_RANGE = (0.25, 4.0)
PHASE_WARNING = (
    "{op} processed each channel independently, so inter-channel phase coherence is not "
    "guaranteed; check stereo imaging if it matters"
)
NOTE_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

FadeCurve = Literal["linear", "equalPower", "exponential"]
TrimMode = Literal["peak", "lufsGated"]
SpectralMode = Literal["gain", "attenuate", "mute", "heal"]
SpectralWindow = Literal["hann", "hamming", "blackman", "rectangular"]
SURROUND_CHANNELS = (6, 8)

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "hit": "the 1-based position of a detected percussive hit, an ordinal rather than a quantity",
}


# --- audio_edit: ops ------------------------------------------------------------------------


def _rows(data: np.ndarray) -> list[np.ndarray]:
    """Writable contiguous float32 rows (libsonare wraps buffers without copying)."""
    return [np.array(row, dtype=np.float32, copy=True) for row in np.atleast_2d(data)]


def _stack(rows: list[Any]) -> np.ndarray:
    length = min(len(r) for r in rows)
    return np.stack([np.asarray(r, dtype=np.float32)[:length] for r in rows])


def _time_field(what: str) -> Any:
    return Field(description=f"{what}, in seconds from the start of the audio as it is then.")


class TrimOp(StrictModel):
    """Keep only a window."""

    op: Literal["trim"] = op_field("trim")
    start_sec: TimeValue = _time_field("Window start (kept)")
    end_sec: TimeValue = _time_field(
        "Window end (kept); must be after start_sec and within the audio"
    )

    @model_validator(mode="after")
    def _ordered(self) -> TrimOp:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class CutOp(StrictModel):
    """Remove a window and join the rest."""

    op: Literal["cut"] = op_field("cut")
    start_sec: TimeValue = _time_field("Start of the removed window")
    end_sec: TimeValue = _time_field(
        "End of the removed window; must be after start_sec and within the audio"
    )

    @model_validator(mode="after")
    def _ordered(self) -> CutOp:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class FadeInOp(StrictModel):
    """Fade the start in from silence."""

    op: Literal["fadeIn"] = op_field("fadeIn")
    duration_sec: float = Field(gt=0, le=3600, description="Fade length in seconds.")
    curve: FadeCurve = Field(
        default="equalPower",
        description="'linear', 'equalPower' (constant power, default) or 'exponential' (t^2).",
    )


class FadeOutOp(StrictModel):
    """Fade the end out to silence."""

    op: Literal["fadeOut"] = op_field("fadeOut")
    duration_sec: float = Field(gt=0, le=3600, description="Fade length in seconds.")
    curve: FadeCurve = Field(
        default="equalPower",
        description="'linear', 'equalPower' (constant power, default) or 'exponential' (t^2).",
    )


class GainOp(StrictModel):
    """Change the level."""

    op: Literal["gain"] = op_field("gain")
    gain_db: float = Field(ge=-120, le=60, description="Gain in dB; negative is quieter.")


class NormalizeOp(StrictModel):
    """Scale to a peak, RMS or integrated-loudness target."""

    op: Literal["normalize"] = op_field("normalize")
    mode: Literal["peak", "rms", "lufs"] = Field(
        description="'peak' (sample peak, dBFS), 'rms' (all channels, dBFS) or 'lufs' (integrated)."
    )
    target_dbfs: float | None = Field(
        default=None,
        ge=-120,
        le=0,
        description="Target level in dBFS for mode 'peak' or 'rms' (at most 0). "
        "Default: -1 for peak, -20 for rms.",
    )
    target_lufs: float | None = Field(
        default=None,
        ge=-70,
        le=0,
        description="Target integrated loudness in LUFS for mode 'lufs' (-70..0). Default: -14.",
    )

    @model_validator(mode="after")
    def _target_matches_mode(self) -> NormalizeOp:
        if self.mode == "lufs" and self.target_dbfs is not None:
            raise ValueError("mode 'lufs' takes target_lufs, not target_dbfs")
        if self.mode != "lufs" and self.target_lufs is not None:
            raise ValueError(f"mode '{self.mode}' takes target_dbfs, not target_lufs")
        return self


class ResampleOp(StrictModel):
    """Change the sample rate."""

    op: Literal["resample"] = op_field("resample")
    sample_rate: int = Field(
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description="New sample rate in Hz.",
    )


class ChannelsOp(StrictModel):
    """Change the channel layout."""

    op: Literal["channels"] = op_field("channels")
    to: Literal["mono", "stereo", "left", "right", "swap"] = Field(
        description="'mono' averages all channels, 'stereo' makes two channels (duplicates a "
        "mono source; alternating channels are averaged into left and right for 3+), 'left' / "
        "'right' keep one channel of a stereo file as mono, 'swap' exchanges left and right. "
        "A 5.1 or 7.1 file folds to 'mono' or 'stereo' with the ITU-R BS.775 matrix."
    )
    include_lfe: bool = Field(
        default=False,
        description="5.1 / 7.1 sources folded to 'mono' or 'stereo': mix the LFE channel in "
        "(default false: the LFE is dropped).",
    )


class ReverseOp(StrictModel):
    """Play backwards."""

    op: Literal["reverse"] = op_field("reverse")


class PadOp(StrictModel):
    """Add silence at the start and/or the end."""

    op: Literal["pad"] = op_field("pad")
    before_sec: float = Field(
        default=0.0, ge=0, le=3600, description="Silence added before the audio, in seconds."
    )
    after_sec: float = Field(
        default=0.0, ge=0, le=3600, description="Silence added after the audio, in seconds."
    )

    @model_validator(mode="after")
    def _nonzero(self) -> PadOp:
        if self.before_sec == 0 and self.after_sec == 0:
            raise ValueError("pad needs before_sec or after_sec greater than 0")
        return self


class RepeatOp(StrictModel):
    """Repeat the whole audio back to back."""

    op: Literal["repeat"] = op_field("repeat")
    play_count: int = Field(
        ge=2, le=1000, description="Total number of plays, the original included (2 = twice)."
    )


class TrimSilenceOp(StrictModel):
    """Remove leading and trailing silence."""

    op: Literal["trimSilence"] = op_field("trimSilence")
    mode: TrimMode = Field(
        default="peak",
        description="'peak' (silence is below a level relative to the peak, default) or "
        "'lufsGated' (silence is what a loudness gate rejects; robust against noise floors).",
    )
    threshold_db: float = Field(
        default=-60.0,
        ge=-120,
        lt=0,
        description="mode 'peak': level below the peak, in dB, that counts as silence "
        "(default -60).",
    )
    gate_lufs: float = Field(
        default=-60.0,
        ge=-120,
        le=0,
        description="mode 'lufsGated': gate level in LUFS; windows quieter than this are "
        "silence (default -60).",
    )
    padding_sec: float = Field(
        default=0.0,
        ge=0,
        le=60,
        description="Silence kept before the first and after the last sound, in seconds "
        "(default 0).",
    )

    @model_validator(mode="after")
    def _knobs_match_mode(self) -> TrimSilenceOp:
        given = self.model_fields_set
        if self.mode == "peak" and "gate_lufs" in given:
            raise ValueError("'gate_lufs' applies only to mode 'lufsGated'")
        if self.mode == "lufsGated" and "threshold_db" in given:
            raise ValueError("'threshold_db' applies only to mode 'peak'")
        return self


class DcRemoveOp(StrictModel):
    """Remove the DC offset of every channel."""

    op: Literal["dcRemove"] = op_field("dcRemove")


def _parse_key(text: str) -> tuple[int, str | None]:
    """Tonic pitch class and 'major' / 'minor' / ``None`` for 'C', 'F# minor', 'Bbm'."""
    match = re.fullmatch(r"\s*([A-Ga-g])([#b]?)\s*(.*?)\s*", text)
    if match is None:
        raise ValueError(f"'{text}' is not a key; use e.g. 'C', 'F# minor', 'Bb major' or 'Am'")
    letter, accidental, rest = match.groups()
    mode: str | None
    if rest == "":
        mode = None
    elif rest in ("m", "min", "minor", "Min", "Minor"):
        mode = "minor"
    elif rest in ("M", "maj", "major", "Maj", "Major"):
        mode = "major"
    else:
        raise ValueError(f"'{text}' has an unknown mode '{rest}'; use 'major' or 'minor'")
    pitch = NOTE_NAMES[letter.upper()] + {"#": 1, "b": -1, "": 0}[accidental]
    return pitch % 12, mode


class PitchShiftOp(StrictModel):
    """Shift the pitch without changing the length."""

    op: Literal["pitchShift"] = op_field("pitchShift")
    pitch_semitones: float | None = Field(
        default=None, ge=-24, le=24, description="Shift in semitones (positive = up)."
    )
    to_key: str | None = Field(
        default=None,
        description="Target key such as 'C', 'F# minor' or 'Bb major'. The detected key of the "
        "audio is moved to it by the shortest interval (at most 6 semitones); a different "
        "mode is treated as the relative key. Give either pitch_semitones or to_key.",
    )

    @field_validator("to_key")
    @classmethod
    def _valid_key(cls, value: str | None) -> str | None:
        if value is not None:
            _parse_key(value)
        return value

    @model_validator(mode="after")
    def _one_target(self) -> PitchShiftOp:
        if (self.pitch_semitones is None) == (self.to_key is None):
            raise ValueError("give exactly one of pitch_semitones and to_key")
        return self


class TimeStretchOp(StrictModel):
    """Change the speed without changing the pitch."""

    op: Literal["timeStretch"] = op_field("timeStretch")
    speed_ratio: float | None = Field(
        default=None,
        ge=STRETCH_RANGE[0],
        le=STRETCH_RANGE[1],
        description="Speed factor: 2 is twice as fast (half as long), 0.5 half speed.",
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=1000,
        description="Make the detected tempo of the audio equal this BPM.",
    )
    duration_sec: float | None = Field(
        default=None, gt=0, le=3600, description="Make the audio exactly this many seconds long."
    )

    @model_validator(mode="after")
    def _one_target(self) -> TimeStretchOp:
        given = [v for v in (self.speed_ratio, self.tempo_bpm, self.duration_sec) if v is not None]
        if len(given) != 1:
            raise ValueError("give exactly one of speed_ratio, tempo_bpm and duration_sec")
        return self


class MoveRegionOp(StrictModel):
    """Move a note-sized region to another position, keeping its length."""

    op: Literal["moveRegion"] = op_field("moveRegion")
    start_sec: TimeValue = _time_field("Start of the region to move")
    end_sec: TimeValue = _time_field("End of the region to move; must be after start_sec")
    target_start_sec: TimeValue = _time_field("Where the region's start lands")

    @model_validator(mode="after")
    def _ordered(self) -> MoveRegionOp:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class StretchRegionOp(StrictModel):
    """Lengthen or shorten one region without changing its pitch."""

    op: Literal["stretchRegion"] = op_field("stretchRegion")
    start_sec: TimeValue = _time_field("Start of the region")
    end_sec: TimeValue = _time_field("End of the region; must be after start_sec")
    stretch_ratio: float = Field(
        ge=STRETCH_RANGE[0],
        le=STRETCH_RANGE[1],
        description="Length of the region afterwards relative to before: 2 doubles it, 0.5 "
        "halves it. The audio around it keeps its speed, so the whole file gets longer or "
        "shorter by the difference.",
    )

    @model_validator(mode="after")
    def _ordered(self) -> StretchRegionOp:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class Interval(StrictModel):
    """A window of the audio at the moment the op runs."""

    start_sec: TimeValue = Field(description="Window start in seconds.")
    end_sec: TimeValue = Field(description="Window end in seconds; must be after start_sec.")

    @model_validator(mode="after")
    def _ordered(self) -> Interval:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


class RearrangeOp(StrictModel):
    """Rebuild the audio from slices of itself, in the order given."""

    op: Literal["rearrange"] = op_field("rearrange")
    intervals: list[Interval] = Field(
        min_length=1,
        max_length=MAX_INTERVALS,
        description="Slices to concatenate in this order; they may repeat, overlap and "
        "reorder, e.g. a verse, a chorus, the verse again.",
    )
    align_zeros: bool = Field(
        default=True,
        description="Snap each cut to the nearest zero crossing to avoid clicks (default "
        "true). All channels are cut at the same samples.",
    )


class HitEdit(StrictModel):
    """The change to one detected percussive hit."""

    hit: int = Field(
        ge=1,
        description="Which hit: 1-based, in time order among the percussive hits detected "
        "on the audio as it is when the op runs.",
    )
    time_offset_sec: float = Field(
        default=0.0,
        ge=-10,
        le=10,
        description="Move the hit by this many seconds; negative is earlier (default 0).",
    )
    gain_db: float = Field(
        default=0.0, ge=-60, le=24, description="Change the hit's level in dB (default 0)."
    )
    muted: bool = Field(
        default=False,
        description="Remove the hit, leaving the tonal material under it (default false).",
    )


class EditHitsOp(StrictModel):
    """Move, level or mute individual percussive hits."""

    op: Literal["editHits"] = op_field("editHits")
    hits: list[HitEdit] = Field(
        min_length=1,
        max_length=MAX_HIT_EDITS,
        description="Edits by hit number; hits not listed stay as they are.",
    )

    @model_validator(mode="after")
    def _unique(self) -> EditHitsOp:
        numbers = [h.hit for h in self.hits]
        if len(set(numbers)) != len(numbers):
            raise ValueError("each hit may be edited once")
        return self


class SpectralEditOp(StrictModel):
    """Change one time x frequency rectangle of the spectrogram."""

    op: Literal["spectralEdit"] = op_field("spectralEdit")
    start_sec: TimeValue = _time_field("Start of the region")
    end_sec: TimeValue = _time_field("End of the region; must be after start_sec")
    low_hz: float = Field(ge=0, description="Lower edge of the region in Hz.")
    high_hz: float = Field(gt=0, description="Upper edge of the region in Hz, up to Nyquist.")
    mode: SpectralMode = Field(
        description="'gain' (scale the region by gain_db), 'attenuate' (reduce it by gain_db), "
        "'mute' (silence it) or 'heal' (fill it from its surroundings)."
    )
    gain_db: float = Field(
        default=0.0,
        ge=-120,
        le=24,
        description="Level change in dB for modes 'gain' and 'attenuate' (default 0).",
    )
    window: SpectralWindow = Field(
        default="hann", description="Analysis window of the transform (default 'hann')."
    )

    @model_validator(mode="after")
    def _region(self) -> SpectralEditOp:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        if self.high_hz <= self.low_hz:
            raise ValueError(
                f"high_hz ({self.high_hz}) must be greater than low_hz ({self.low_hz})"
            )
        if "gain_db" in self.model_fields_set and self.mode in ("mute", "heal"):
            raise ValueError(f"'gain_db' does not apply to mode '{self.mode}'")
        return self


EditOp = Annotated[
    TrimOp
    | CutOp
    | FadeInOp
    | FadeOutOp
    | GainOp
    | NormalizeOp
    | ResampleOp
    | ChannelsOp
    | ReverseOp
    | PadOp
    | RepeatOp
    | TrimSilenceOp
    | DcRemoveOp
    | PitchShiftOp
    | TimeStretchOp
    | MoveRegionOp
    | StretchRegionOp
    | RearrangeOp
    | EditHitsOp
    | SpectralEditOp,
    Field(discriminator="op"),
]


class EditArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_edit."""

    path: str = Field(description="Input audio file (wav, flac, mp3, ogg, aiff, ...).")
    ops: list[EditOp] = Field(
        default_factory=list,
        max_length=MAX_OPS,
        description=(
            "Operations applied in order, each an object with an 'op' name plus its fields: "
            "trim, cut, fadeIn, fadeOut, gain, normalize, resample, channels, reverse, pad, "
            "repeat, trimSilence, dcRemove, pitchShift, timeStretch, moveRegion, "
            "stretchRegion, rearrange, editHits, spectralEdit. Times (start_sec, "
            "end_sec) refer to the audio as it is when the op runs. An empty list only "
            "converts the file to the format, bit depth, quality, sample rate and name given "
            "by the write arguments."
        ),
    )


@dataclass
class _Edit:
    """The audio being edited plus what the ops report."""

    channels: np.ndarray
    sample_rate: int
    warnings: list[str] = field(default_factory=list)
    applied: list[dict[str, Any]] = field(default_factory=list)

    @property
    def frames(self) -> int:
        return int(self.channels.shape[1])

    @property
    def duration(self) -> float:
        return self.frames / self.sample_rate

    def window(self, op: str, start: float, end: float) -> tuple[int, int]:
        """Sample indices of ``[start, end)``; rejects a window past the end."""
        if end > self.duration + TIME_EPS:
            raise ToolError(
                f"{EDIT}: {op} end_sec {end:g} is past the end of the audio at that point "
                f"(length {self.duration:.3f} s). Use an end_sec inside 0..{self.duration:.3f}."
            )
        first = min(round(start * self.sample_rate), self.frames - 1)
        last = max(first + 1, min(round(end * self.sample_rate), self.frames))
        return first, last

    def warn_phase(self, op: str) -> None:
        message = PHASE_WARNING.format(op=op)
        if self.channels.shape[0] > 1 and message not in self.warnings:
            self.warnings.append(message)

    def record(self, op: str, **detail: Any) -> None:
        self.applied.append({"op": op, **detail})


def _fade_curve(curve: str, count: int) -> np.ndarray:
    """Rising gain from 0 to 1 over ``count`` samples."""
    t = np.linspace(0.0, 1.0, count, dtype=np.float64)
    if curve == "linear":
        return t
    if curve == "exponential":
        return t * t
    return np.sin(t * np.pi / 2)


def _fade(state: _Edit, op: FadeInOp | FadeOutOp) -> None:
    count = round(op.duration_sec * state.sample_rate)
    if count > state.frames:
        raise ToolError(
            f"{EDIT}: {op.op} of {op.duration_sec:g} s is longer than the audio at that point "
            f"({state.duration:.3f} s). Use a duration_sec up to {state.duration:.3f}."
        )
    curve = _fade_curve(op.curve, count).astype(np.float32)
    data = state.channels.copy()
    if isinstance(op, FadeInOp):
        data[:, :count] *= curve
    else:
        data[:, state.frames - count :] *= curve[::-1]
    state.channels = data
    state.record(op.op, duration_sec=op.duration_sec, curve=op.curve)


def _normalize(state: _Edit, op: NormalizeOp) -> None:
    defaults = {"peak": -1.0, "rms": -20.0, "lufs": -14.0}
    given = op.target_lufs if op.mode == "lufs" else op.target_dbfs
    target = defaults[op.mode] if given is None else given
    data = state.channels.astype(np.float64)
    if op.mode == "peak":
        level = float(np.max(np.abs(data), initial=0.0))
        measured = 20 * math.log10(level) if level > 0 else -math.inf
    elif op.mode == "rms":
        level = float(np.sqrt(np.mean(data**2)))
        measured = 20 * math.log10(level) if level > 0 else -math.inf
    else:
        interleaved = audio_io.interleave(state.channels)
        measured = libsonare.lufs_interleaved(
            interleaved, state.channels.shape[0], state.sample_rate
        ).integrated_lufs
    if not math.isfinite(measured):
        raise ToolError(
            f"{EDIT}: normalize {op.mode} cannot measure the audio at that point (it is silent "
            "or below the loudness gate). Remove the op or normalize a louder passage."
        )
    gain = target - measured
    state.channels = (data * audio_io.db_to_gain(gain)).astype(np.float32)
    unit = "lufs" if op.mode == "lufs" else "dbfs"
    state.record(
        "normalize",
        mode=op.mode,
        **{f"target_{unit}": target, f"measured_{unit}": round_to(measured, 2)},
    )


def _channels(state: _Edit, op: ChannelsOp) -> None:
    data = state.channels
    count = data.shape[0]
    surround = count in SURROUND_CHANNELS and op.to in ("mono", "stereo")
    if "include_lfe" in op.model_fields_set and not surround:
        raise ToolError(
            f"{EDIT}: channels include_lfe applies to a 5.1 or 7.1 file folded to 'mono' or "
            f"'stereo'; this audio has {count} channels and 'to' is '{op.to}'. Drop include_lfe."
        )
    if surround:
        out = libsonare.downmix(data, cast(Any, op.to), include_lfe=op.include_lfe)
    elif op.to == "mono":
        out = audio_io.mono(data).reshape(1, -1)
    elif op.to == "stereo":
        if count == 1:
            _check_size(state, "channels to stereo", state.frames, "Keep the audio mono", 2)
            out = np.repeat(data, 2, axis=0)
        elif count == 2:
            out = data
        else:
            out = np.stack([data[0::2].mean(axis=0), data[1::2].mean(axis=0)]).astype(np.float32)
            state.warnings.append(
                f"{count} channels were folded to stereo by averaging even and odd channels "
                "(channel layout assumed alternating left/right)"
            )
    elif op.to == "swap":
        if count != 2:
            raise ToolError(f"{EDIT}: channels swap needs a stereo file; this one has {count}.")
        out = data[::-1]
    else:
        index = 0 if op.to == "left" else 1
        if count < 2:
            raise ToolError(
                f"{EDIT}: channels {op.to} needs a stereo file; this one has {count} channel."
            )
        out = data[index : index + 1]
    state.channels = np.ascontiguousarray(out, dtype=np.float32)
    state.record("channels", to=op.to, channel_count=int(state.channels.shape[0]))


def _lufs_gated_range(state: _Edit, op: TrimSilenceOp) -> tuple[int, int]:
    gate = {"mode": "lufsGated", "gate_lufs": op.gate_lufs, "padding_sec": 0.0}
    if state.channels.shape[0] == 2:
        left, right = _rows(state.channels)
        stereo = libsonare.mastering_repair_trim_silence_stereo(
            left, right, state.sample_rate, **cast(Any, gate)
        )
        span = stereo.report.range
    else:
        mono = np.ascontiguousarray(audio_io.mono(state.channels), dtype=np.float32)
        span = libsonare.mastering_repair_trim_silence(
            mono, state.sample_rate, **cast(Any, gate)
        ).report.range
    return int(span.first), int(span.last_exclusive)


def _trim_silence(state: _Edit, op: TrimSilenceOp) -> None:
    if op.mode == "lufsGated":
        first, last = _lufs_gated_range(state, op)
        found = f"below {op.gate_lufs:g} LUFS"
    else:
        kept = libsonare.trim_silence(cast(Any, audio_io.mono(state.channels)), -op.threshold_db)
        first, last = kept.start_sample, kept.end_sample
        found = f"at threshold {op.threshold_db:g} dB"
    if last <= first:
        raise ToolError(
            f"{EDIT}: trimSilence found only silence {found}. "
            "Raise the threshold (e.g. threshold_db -40 or gate_lufs -50) or drop the op."
        )
    pad = round(op.padding_sec * state.sample_rate)
    first, last = max(0, first - pad), min(state.frames, last + pad)
    state.channels = np.ascontiguousarray(state.channels[:, first:last])
    state.record(
        "trimSilence",
        mode=op.mode,
        kept_start_sec=round_to(first / state.sample_rate),
        kept_end_sec=round_to(last / state.sample_rate),
    )


def _detect_key(state: _Edit) -> tuple[int, str, float]:
    """The key audio_analyze reports for the audio at this point, as major or minor."""
    mono = audio_io.mono(state.channels)
    analysis = leadsheet.full_analysis(mono, state.sample_rate)
    ranked = leadsheet.ranked_keys(mono, state.sample_rate, analysis)
    best = next(k for k in ranked if k["mode"] in ("major", "minor"))
    return int(best["tonic_pc"]), str(best["mode"]), float(best["confidence"])


def _shortest(semitones: int) -> int:
    move = semitones % 12
    return move - 12 if move > 6 else move


def _pitch_shift(state: _Edit, op: PitchShiftOp) -> None:
    detail: dict[str, Any] = {}
    if op.to_key is not None:
        target_pc, target_mode = _parse_key(op.to_key)
        root, mode, confidence = _detect_key(state)
        if target_mode is not None and target_mode != mode:
            # A different mode means the relative key: compare in the detected mode.
            target_pc = (target_pc + (3 if mode == "major" else 9)) % 12
        semitones: float = _shortest(target_pc - root)
        detail = {"detected_key": f"{PITCH_CLASS_NAMES[root]} {mode}", "to_key": op.to_key}
        if confidence < LOW_CONFIDENCE:
            state.warnings.append(
                f"key detection confidence is {confidence:.2f}; the shift to {op.to_key} may "
                "be wrong, pass 'pitch_semitones' to be explicit"
            )
    else:
        semitones = cast(float, op.pitch_semitones)
    if semitones != 0:
        sr = state.sample_rate
        _per_channel(state, lambda row: libsonare.pitch_shift(cast(Any, row), sr, float(semitones)))
        state.warn_phase("pitchShift")
    elif op.to_key is not None:
        state.warnings.append(f"the audio is already in {op.to_key}; pitchShift changed nothing")
    state.record("pitchShift", pitch_semitones=semitones, **detail)


def _time_stretch(state: _Edit, op: TimeStretchOp) -> None:
    detail: dict[str, Any] = {}
    if op.speed_ratio is not None:
        rate = op.speed_ratio
    elif op.tempo_bpm is not None:
        found = libsonare.analyze_bpm(cast(Any, audio_io.mono(state.channels)), state.sample_rate)
        rate = op.tempo_bpm / float(found.bpm)
        detail = {"detected_tempo_bpm": round_to(found.bpm, 2), "tempo_bpm": op.tempo_bpm}
        if found.confidence < LOW_CONFIDENCE:
            state.warnings.append(
                f"tempo detection confidence is {found.confidence:.2f}; check half and double "
                "time or pass 'speed_ratio' to be explicit"
            )
    else:
        rate = state.duration / cast(float, op.duration_sec)
        detail = {"duration_sec": op.duration_sec}
    if not STRETCH_RANGE[0] <= rate <= STRETCH_RANGE[1]:
        raise ToolError(
            f"{EDIT}: timeStretch needs a rate of {rate:.3f}, outside "
            f"{STRETCH_RANGE[0]}..{STRETCH_RANGE[1]}. Choose a closer target or stretch in "
            "several steps."
        )
    sr = state.sample_rate
    _check_size(state, "timeStretch", state.frames / rate, "Stretch less")
    _per_channel(state, lambda row: libsonare.time_stretch(cast(Any, row), sr, rate))
    state.warn_phase("timeStretch")
    state.record("timeStretch", speed_ratio=round_to(rate, 4), **detail)


def _per_channel(state: _Edit, transform: Any) -> None:
    """Replace every channel by ``transform(row)``; channels are processed independently."""
    state.channels = _stack([transform(row) for row in _rows(state.channels)])


def _move_region(state: _Edit, op: MoveRegionOp) -> None:
    first, last = state.window(op.op, op.start_sec, op.end_sec)
    sr = state.sample_rate
    target = round(op.target_start_sec * sr)
    if target + (last - first) > state.frames:
        raise ToolError(
            f"{EDIT}: moveRegion target_start_sec {op.target_start_sec:g} puts the region past "
            f"the end of the audio at that point (length {state.duration:.3f} s). Use a "
            f"target_start_sec up to {(state.frames - (last - first)) / sr:.3f}."
        )
    _per_channel(
        state,
        lambda row: libsonare.note_move(
            cast(Any, row), sr, onset_sample=first, offset_sample=last, target_onset_sample=target
        ),
    )
    state.warn_phase("moveRegion")
    state.record(
        "moveRegion",
        start_sec=op.start_sec,
        end_sec=op.end_sec,
        target_start_sec=op.target_start_sec,
    )


def _stretch_region(state: _Edit, op: StretchRegionOp) -> None:
    first, last = state.window(op.op, op.start_sec, op.end_sec)
    sr = state.sample_rate
    grown = state.frames + (last - first) * (op.stretch_ratio - 1)
    _check_size(state, "stretchRegion", grown, "Stretch the region less")
    _per_channel(
        state,
        lambda row: libsonare.note_stretch(
            cast(Any, row),
            sr,
            onset_sample=first,
            offset_sample=last,
            stretch_ratio=op.stretch_ratio,
        ),
    )
    state.warn_phase("stretchRegion")
    state.record(
        "stretchRegion", start_sec=op.start_sec, end_sec=op.end_sec, stretch_ratio=op.stretch_ratio
    )


def _rearrange(state: _Edit, op: RearrangeOp) -> None:
    pairs = np.array([state.window(op.op, i.start_sec, i.end_sec) for i in op.intervals])
    mono = np.ascontiguousarray(audio_io.mono(state.channels), dtype=np.float32)
    cuts = libsonare.remix_aligned_intervals(
        cast(Any, mono), state.sample_rate, pairs, op.align_zeros
    )
    total = int(np.sum(cuts[:, 1] - cuts[:, 0]))
    _check_size(state, "rearrange", total, "Use fewer or shorter intervals")
    state.channels = np.ascontiguousarray(
        np.concatenate([state.channels[:, a:b] for a, b in cuts], axis=1)
    )
    state.record(
        "rearrange",
        interval_count=len(op.intervals),
        align_zeros=op.align_zeros,
        duration_sec=round_to(state.duration),
    )


def _edit_hits(state: _Edit, op: EditHitsOp) -> None:
    sr = state.sample_rate
    mono = np.ascontiguousarray(audio_io.mono(state.channels), dtype=np.float32)
    events = libsonare.extract_percussive_events(mono, sr)
    rendered: list[libsonare.PercussiveEvent | libsonare.PercussiveEventInput] = [*events]
    for item in op.hits:
        if item.hit > len(events):
            raise ToolError(
                f"{EDIT}: editHits hit {item.hit} does not exist; {len(events)} percussive "
                f"hits were detected at that point. Use hit 1..{max(1, len(events))}."
            )
        hit = events[item.hit - 1]
        rendered[item.hit - 1] = libsonare.PercussiveEventInput(
            onset_sample=hit.onset_sample,
            offset_sample=hit.offset_sample,
            edit=libsonare.PercussiveEventEditInput(
                time_offset_sec=item.time_offset_sec, gain_db=item.gain_db, muted=item.muted
            ),
        )
    _per_channel(
        state, lambda row: libsonare.render_percussive_events(cast(Any, row), sr, rendered)
    )
    state.warn_phase("editHits")
    state.record(
        "editHits",
        detected_hit_count=len(events),
        edited=[
            {"hit": h.hit, "at_sec": round_to(cast(int, events[h.hit - 1].onset_sample) / sr)}
            for h in op.hits
        ],
    )


def _spectral_edit(state: _Edit, op: SpectralEditOp) -> None:
    state.window(op.op, op.start_sec, op.end_sec)
    sr = state.sample_rate
    if op.high_hz > sr / 2:
        raise ToolError(
            f"{EDIT}: spectralEdit high_hz {op.high_hz:g} is above Nyquist ({sr / 2:g} Hz at "
            f"{sr} Hz). Use a high_hz up to {sr / 2:g}."
        )
    region = libsonare.SpectralRegionOp(
        start_sec=op.start_sec,
        end_sec=op.end_sec,
        low_hz=op.low_hz,
        high_hz=op.high_hz,
        gain_db=op.gain_db,
        mode=op.mode,
    )
    _per_channel(
        state,
        lambda row: libsonare.spectral_edit(cast(Any, row), sr, [region], window=op.window),
    )
    state.warn_phase("spectralEdit")
    state.record("spectralEdit", **op.model_dump(exclude={"op"}))


def _apply(state: _Edit, op: Any) -> None:
    name = op.op
    if name == "trim":
        first, last = state.window(name, op.start_sec, op.end_sec)
        state.channels = np.ascontiguousarray(state.channels[:, first:last])
        state.record(name, start_sec=op.start_sec, end_sec=op.end_sec)
    elif name == "cut":
        first, last = state.window(name, op.start_sec, op.end_sec)
        if last - first >= state.frames:
            raise ToolError(f"{EDIT}: cut would remove the whole audio. Use a smaller window.")
        state.channels = np.ascontiguousarray(
            np.concatenate([state.channels[:, :first], state.channels[:, last:]], axis=1)
        )
        state.record(name, start_sec=op.start_sec, end_sec=op.end_sec)
    elif name in ("fadeIn", "fadeOut"):
        _fade(state, op)
    elif name == "gain":
        state.channels = (
            state.channels.astype(np.float64) * audio_io.db_to_gain(op.gain_db)
        ).astype(np.float32)
        state.record(name, gain_db=op.gain_db)
    elif name == "normalize":
        _normalize(state, op)
    elif name == "resample":
        if op.sample_rate != state.sample_rate:
            frames = state.frames * op.sample_rate / state.sample_rate
            _check_size(state, f"resample to {op.sample_rate} Hz", frames, "Choose a lower rate")
            state.channels = audio_io.resample_channels(
                state.channels, state.sample_rate, op.sample_rate
            )
            state.warn_phase("resample")
        state.sample_rate = op.sample_rate
        state.record(name, sample_rate=op.sample_rate)
    elif name == "channels":
        _channels(state, op)
    elif name == "reverse":
        state.channels = np.ascontiguousarray(state.channels[:, ::-1])
        state.record(name)
    elif name == "pad":
        count = state.channels.shape[0]
        head, tail = (round(sec * state.sample_rate) for sec in (op.before_sec, op.after_sec))
        _check_size(state, "pad", state.frames + head + tail, "Pad less")
        before = np.zeros((count, head), np.float32)
        after = np.zeros((count, tail), np.float32)
        state.channels = np.concatenate([before, state.channels, after], axis=1)
        state.record(name, before_sec=op.before_sec, after_sec=op.after_sec)
    elif name == "repeat":
        frames = state.frames * op.play_count
        _check_size(state, f"repeat x{op.play_count}", frames, "Use a smaller play_count")
        state.channels = np.tile(state.channels, (1, op.play_count))
        state.record(name, play_count=op.play_count)
    elif name == "trimSilence":
        _trim_silence(state, op)
    elif name == "dcRemove":
        offsets = state.channels.mean(axis=1, keepdims=True)
        state.channels = (state.channels - offsets).astype(np.float32)
        state.record(name, offsets=[round_to(v, 6) for v in offsets.reshape(-1)])
    elif name == "pitchShift":
        _pitch_shift(state, op)
    elif name == "timeStretch":
        _time_stretch(state, op)
    elif name == "moveRegion":
        _move_region(state, op)
    elif name == "stretchRegion":
        _stretch_region(state, op)
    elif name == "rearrange":
        _rearrange(state, op)
    elif name == "editHits":
        _edit_hits(state, op)
    elif name == "spectralEdit":
        _spectral_edit(state, op)
    limit = audio_io.max_seconds()
    if state.duration > limit:
        raise ToolError(
            f"{EDIT}: after {name} the audio is {state.duration:.0f} s, over the {limit:g} s "
            "limit. Use a shorter input or fewer repeats."
        )


def _check_size(
    state: _Edit, what: str, frames: float, fix: str, channels: int | None = None
) -> None:
    """Refuse an op whose result would pass the output budget, before it allocates."""
    width = state.channels.shape[0] if channels is None else channels
    audio_io.check_output_size(EDIT, what, frames, width, fix)


_TAG_NAMES = {"fadeIn": "fade", "fadeOut": "fade"}


def _tag(args: EditArgs) -> str:
    names: list[str] = []
    for op in args.ops:
        short = _TAG_NAMES.get(op.op, re.sub(r"(?<!^)(?=[A-Z])", "-", op.op))
        if short not in names:
            names.append(short)
    return audio_io.output_tag(EDIT, *names[:3])


def _edit_blocking(
    args: EditArgs, buffer: AudioBuffer, stem: str, ctx: ToolContext
) -> tuple[_Edit, dict[str, Any]]:
    report = jobs.thread_progress(ctx)
    state = _Edit(np.asarray(buffer.channels, dtype=np.float32), buffer.sample_rate)
    total = max(1, len(args.ops))
    for index, op in enumerate(args.ops):
        jobs.stop_if_canceled(ctx)
        report(0.9 * index / total, op.op)
        _apply(state, op)
    audio_io.clip_warning(state.channels, state.warnings)
    report(0.9, "encode")
    entry = audio_io.write_audio_output(
        EDIT,
        args,
        state.channels,
        state.sample_rate,
        source=buffer.info,
        stem=stem,
        tag=_tag(args),
        warnings=state.warnings,
    )
    return state, entry


async def _edit(args: EditArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(audio_io.load_audio, EDIT, args.path, ctx=ctx)
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    ops_json = [op.model_dump(exclude_none=True) for op in args.ops]
    if args.dry_run:
        warnings: list[str] = []
        plan = audio_io.write_audio_output(
            EDIT,
            args,
            buffer.channels,
            buffer.sample_rate,
            source=buffer.info,
            stem=stem,
            tag=_tag(args),
            warnings=warnings,
        )
        return ToolResult(
            {
                "summary": f"Would apply {len(ops_json)} op(s) and write {plan['path']}; "
                "the length shown is the input's.",
                **({"input": audio_io.input_json(buffer)} if args.detail == "full" else {}),
                "ops": ops_json,
                "files": [plan],
                "warnings": warnings,
            }
        )
    await ctx.progress(0.0, "edit")
    state, entry = await jobs.run_blocking(_edit_blocking, args, buffer, stem, ctx, ctx=ctx)
    names = ", ".join(a["op"] for a in state.applied)
    head = f"Applied {names}" if names else f"Converted {stem} to {entry['format']}"
    return ToolResult(
        {
            "summary": f"{head}; wrote {entry['path']} ({entry['duration']:.3f} s, "
            f"{entry['channels']} ch, {entry['sample_rate']} Hz).",
            **({"input": audio_io.input_json(buffer)} if args.detail == "full" else {}),
            "applied": state.applied,
            "files": [entry],
            "warnings": state.warnings,
        }
    )


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    ops: list[dict[str, Any]] = [{"op": "gain", "gain_db": -0.1 * (i % 5)} for i in range(MAX_OPS)]
    return {"path": str(fx.song_3min), "ops": ops, "dry_run": True}


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=EDIT,
            title="Convert or edit audio",
            description=(
                "Converts an audio file to another format (wav, flac, ogg, opus, mp3, aiff, "
                "m4a; bit depth, quality, sample rate) and/or edits it with an ordered list "
                "of ops: trim, cut, fadeIn, fadeOut, gain, normalize (peak, rms, lufs), "
                "resample, channels (mono, stereo, left, right, swap), reverse, pad, repeat, "
                "trimSilence (peak or lufsGated), dcRemove, pitchShift (pitch_semitones or "
                "to_key), timeStretch (speed_ratio, tempo_bpm or duration_sec), moveRegion and "
                "stretchRegion (one note or phrase), rearrange (rebuild from slices of the "
                "audio), editHits (move, level or mute percussive hits) and spectralEdit "
                "(change a time x frequency rectangle). Text tags are carried over. Use it for "
                "'convert to mp3', 'cut from 30 s to 60 s', 'fade out the last 3 seconds', "
                "'-3 dB' or 'make it 90 BPM'; ops: [] is a pure conversion. Do not use it for "
                "EQ, compression or effects (use audio_process), loudness mastering with a "
                "true-peak ceiling (use audio_master), joining several files (create a "
                'project with project_create layout "sequence" and render it with '
                "project_render) or cutting into several files (use audio_split). Example: "
                '{"path": "song.wav", "ops": [{"op": "trim", "start_sec": 30, "end_sec": 60}, '
                '{"op": "fadeOut", "duration_sec": 3}], "format": "mp3"}.'
            ),
            input_model=EditArgs,
            handler=_edit,
            read_only=False,
            truncatable=("ops", "applied"),
            budget_probe=_edit_probe,
        ),
    ]
