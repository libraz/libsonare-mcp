"""Editing tools: format conversion and edit ops, splitting, and signal generation (#13-#15).

audio_edit applies an ordered list of ops (``ops: []`` is a pure format conversion) to the
decoded audio in memory and writes one file; every time an op takes refers to the audio as
it is when that op runs and is rejected, never clamped, when it does not fit. audio_split
cuts one file into several by times, silence, sections, bars or beats and writes them
all-or-nothing. audio_generate synthesizes a test signal, metronome or room impulse response.
Joining files is not done here: project_create with layout "sequence" concatenates.

pitchShift, timeStretch and resample process channels independently, so inter-channel
phase is not preserved; the result carries a warning. ``to_key`` and ``tempo_bpm`` run
libsonare's key and tempo detection on the audio as it stands and move by the shortest
interval (key) or the tempo ratio (BPM).
"""

from __future__ import annotations

import itertools
import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, cache, jobs
from ..core.audio_io import AudioBuffer, AudioWriteArgs, MultiAudioWriteArgs
from ..core.errors import ToolError
from ..core.schema import DetailArgs, Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeValue

EDIT = "audio_edit"
SPLIT = "audio_split"
GENERATE = "audio_generate"

MAX_OPS = 64
MAX_PARTS = 999
MAX_GENERATE_SECONDS = 600.0
LOW_CONFIDENCE = 0.5
TIME_EPS = 1e-9
STRETCH_RANGE = (0.25, 4.0)
CLICK_SECONDS = 0.05
CLICK_HZ = 1000.0
CLICK_LEVEL = 0.5
DEFAULT_LEVEL = 0.5
DEFAULT_RATE = 48000
PHASE_WARNING = (
    "{op} processed each channel independently, so inter-channel phase coherence is not "
    "guaranteed; check stereo imaging if it matters"
)
NOTE_NAMES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "from_bar": "a 1-based bar number, an ordinal rather than a quantity",
    "index": "the 1-based position of an output file, an ordinal rather than a quantity",
}

FadeCurve = Literal["linear", "equalPower", "exponential"]


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _rows(data: np.ndarray) -> list[np.ndarray]:
    """Writable contiguous float32 rows (libsonare wraps buffers without copying)."""
    return [np.array(row, dtype=np.float32, copy=True) for row in np.atleast_2d(data)]


def _stack(rows: list[Any]) -> np.ndarray:
    length = min(len(r) for r in rows)
    return np.stack([np.asarray(r, dtype=np.float32)[:length] for r in rows])


def _stem(buffer: AudioBuffer, fallback: str) -> str:
    return buffer.info.path.stem if buffer.info.path is not None else Path(fallback).stem


def _clip_warning(data: np.ndarray, warnings: list[str]) -> None:
    if float(np.max(np.abs(data), initial=0.0)) > 1.0:
        warnings.append(
            "the output has samples above 0 dBFS; integer and lossy formats clip them. Lower "
            "the gain or use a float32 format"
        )


# --- audio_edit: ops ------------------------------------------------------------------------


def _op_field(name: str) -> Any:
    return Field(description=f"Operation name: '{name}'.")


def _time_field(what: str) -> Any:
    return Field(description=f"{what}, in seconds from the start of the audio as it is then.")


class TrimOp(StrictModel):
    """Keep only a window."""

    op: Literal["trim"] = _op_field("trim")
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

    op: Literal["cut"] = _op_field("cut")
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

    op: Literal["fadeIn"] = _op_field("fadeIn")
    duration_sec: float = Field(gt=0, le=3600, description="Fade length in seconds.")
    curve: FadeCurve = Field(
        default="equalPower",
        description="'linear', 'equalPower' (constant power, default) or 'exponential' (t^2).",
    )


class FadeOutOp(StrictModel):
    """Fade the end out to silence."""

    op: Literal["fadeOut"] = _op_field("fadeOut")
    duration_sec: float = Field(gt=0, le=3600, description="Fade length in seconds.")
    curve: FadeCurve = Field(
        default="equalPower",
        description="'linear', 'equalPower' (constant power, default) or 'exponential' (t^2).",
    )


class GainOp(StrictModel):
    """Change the level."""

    op: Literal["gain"] = _op_field("gain")
    gain_db: float = Field(ge=-120, le=60, description="Gain in dB; negative is quieter.")


class NormalizeOp(StrictModel):
    """Scale to a peak, RMS or integrated-loudness target."""

    op: Literal["normalize"] = _op_field("normalize")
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

    op: Literal["resample"] = _op_field("resample")
    sample_rate: int = Field(
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description="New sample rate in Hz.",
    )


class ChannelsOp(StrictModel):
    """Change the channel layout."""

    op: Literal["channels"] = _op_field("channels")
    to: Literal["mono", "stereo", "left", "right", "swap"] = Field(
        description="'mono' averages all channels, 'stereo' makes two channels (duplicates a "
        "mono source; alternating channels are averaged into left and right for 3+), 'left' / "
        "'right' keep one channel of a stereo file as mono, 'swap' exchanges left and right."
    )


class ReverseOp(StrictModel):
    """Play backwards."""

    op: Literal["reverse"] = _op_field("reverse")


class PadOp(StrictModel):
    """Add silence at the start and/or the end."""

    op: Literal["pad"] = _op_field("pad")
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

    op: Literal["repeat"] = _op_field("repeat")
    play_count: int = Field(
        ge=2, le=1000, description="Total number of plays, the original included (2 = twice)."
    )


class TrimSilenceOp(StrictModel):
    """Remove leading and trailing silence."""

    op: Literal["trimSilence"] = _op_field("trimSilence")
    threshold_db: float = Field(
        default=-60.0,
        ge=-120,
        lt=0,
        description="Level below the peak, in dB, that counts as silence (default -60).",
    )


class DcRemoveOp(StrictModel):
    """Remove the DC offset of every channel."""

    op: Literal["dcRemove"] = _op_field("dcRemove")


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

    op: Literal["pitchShift"] = _op_field("pitchShift")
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

    op: Literal["timeStretch"] = _op_field("timeStretch")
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
    | TimeStretchOp,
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
            "repeat, trimSilence, dcRemove, pitchShift, timeStretch. Times (start_sec, "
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
        interleaved = np.ascontiguousarray(state.channels.T).reshape(-1)
        measured = libsonare.lufs_interleaved(
            interleaved, state.channels.shape[0], state.sample_rate
        ).integrated_lufs
    if not math.isfinite(measured):
        raise ToolError(
            f"{EDIT}: normalize {op.mode} cannot measure the audio at that point (it is silent "
            "or below the loudness gate). Remove the op or normalize a louder passage."
        )
    gain = target - measured
    state.channels = (data * 10 ** (gain / 20)).astype(np.float32)
    unit = "lufs" if op.mode == "lufs" else "dbfs"
    state.record(
        "normalize", mode=op.mode, **{f"target_{unit}": target, f"measured_{unit}": _r(measured, 2)}
    )


def _channels(state: _Edit, op: ChannelsOp) -> None:
    data = state.channels
    count = data.shape[0]
    if op.to == "mono":
        out = audio_io.mono(data).reshape(1, -1)
    elif op.to == "stereo":
        if count == 1:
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


def _trim_silence(state: _Edit, op: TrimSilenceOp) -> None:
    kept = libsonare.trim_silence(cast(Any, audio_io.mono(state.channels)), -op.threshold_db)
    first, last = kept.start_sample, kept.end_sample
    if last <= first:
        raise ToolError(
            f"{EDIT}: trimSilence found only silence at threshold {op.threshold_db:g} dB. "
            "Raise threshold_db (e.g. -40) or drop the op."
        )
    state.channels = np.ascontiguousarray(state.channels[:, first:last])
    state.record(
        "trimSilence",
        kept_start_sec=_r(first / state.sample_rate),
        kept_end_sec=_r(last / state.sample_rate),
    )


def _detect_key(state: _Edit) -> tuple[int, str, float]:
    found = libsonare.detect_key(
        cast(Any, audio_io.mono(state.channels)), state.sample_rate, modes=["major", "minor"]
    )
    return int(found.root), str(found.mode), float(found.confidence)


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
        names = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
        detail = {"detected_key": f"{names[root]} {mode}", "to_key": op.to_key}
        if confidence < LOW_CONFIDENCE:
            state.warnings.append(
                f"key detection confidence is {confidence:.2f}; the shift to {op.to_key} may "
                "be wrong, pass 'pitch_semitones' to be explicit"
            )
    else:
        semitones = cast(float, op.pitch_semitones)
    if semitones != 0:
        sr = state.sample_rate
        rows = [
            libsonare.pitch_shift(cast(Any, row), sr, float(semitones))
            for row in _rows(state.channels)
        ]
        state.channels = _stack(rows)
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
        detail = {"detected_tempo_bpm": _r(found.bpm, 2), "tempo_bpm": op.tempo_bpm}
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
    rows = [libsonare.time_stretch(cast(Any, row), sr, rate) for row in _rows(state.channels)]
    state.channels = _stack(rows)
    state.warn_phase("timeStretch")
    state.record("timeStretch", speed_ratio=_r(rate, 4), **detail)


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
        state.channels = (state.channels.astype(np.float64) * 10 ** (op.gain_db / 20)).astype(
            np.float32
        )
        state.record(name, gain_db=op.gain_db)
    elif name == "normalize":
        _normalize(state, op)
    elif name == "resample":
        if op.sample_rate != state.sample_rate:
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
        before = np.zeros((count, round(op.before_sec * state.sample_rate)))
        after = np.zeros((count, round(op.after_sec * state.sample_rate)))
        state.channels = np.concatenate([before, state.channels, after], axis=1).astype(np.float32)
        state.record(name, before_sec=op.before_sec, after_sec=op.after_sec)
    elif name == "repeat":
        if state.duration * op.play_count > audio_io.max_seconds():
            raise ToolError(
                f"{EDIT}: repeat x{op.play_count} would be {state.duration * op.play_count:.0f} "
                f"s, over the {audio_io.max_seconds():g} s limit. Use a smaller play_count."
            )
        state.channels = np.tile(state.channels, (1, op.play_count))
        state.record(name, play_count=op.play_count)
    elif name == "trimSilence":
        _trim_silence(state, op)
    elif name == "dcRemove":
        offsets = state.channels.mean(axis=1, keepdims=True)
        state.channels = (state.channels - offsets).astype(np.float32)
        state.record(name, offsets=[_r(v, 6) for v in offsets.reshape(-1)])
    elif name == "pitchShift":
        _pitch_shift(state, op)
    elif name == "timeStretch":
        _time_stretch(state, op)
    limit = audio_io.max_seconds()
    if state.duration > limit:
        raise ToolError(
            f"{EDIT}: after {name} the audio is {state.duration:.0f} s, over the {limit:g} s "
            "limit. Use a shorter input or fewer repeats."
        )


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
    state = _Edit(np.asarray(buffer.channels, dtype=np.float32), buffer.sample_rate)
    total = max(1, len(args.ops))
    for index, op in enumerate(args.ops):
        if ctx.cancelled():
            break
        ctx.progress_from_thread(0.9 * index / total, op.op)
        _apply(state, op)
    _clip_warning(state.channels, state.warnings)
    ctx.progress_from_thread(0.9, "encode")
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


def _input_json(buffer: AudioBuffer) -> dict[str, Any]:
    return {
        "format": buffer.info.format,
        "duration_sec": _r(buffer.duration),
        "sample_rate": buffer.sample_rate,
        "channel_count": buffer.n_channels,
    }


async def _edit(args: EditArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(audio_io.load_audio, EDIT, args.path, ctx=ctx)
    stem = _stem(buffer, args.path)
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
                **({"input": _input_json(buffer)} if args.detail == "full" else {}),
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
            **({"input": _input_json(buffer)} if args.detail == "full" else {}),
            "applied": state.applied,
            "files": [entry],
            "warnings": state.warnings,
        }
    )


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    ops: list[dict[str, Any]] = [{"op": "gain", "gain_db": -0.1 * (i % 5)} for i in range(MAX_OPS)]
    return {"path": str(fx.song_3min), "ops": ops, "dry_run": True}


# --- audio_split ----------------------------------------------------------------------------

SplitBy = Literal["times", "silence", "sections", "bars", "beats"]


class SplitArgs(MultiAudioWriteArgs, DetailArgs):
    """Arguments of audio_split."""

    path: str = Field(description="Input audio file (wav, flac, mp3, ogg, aiff, ...).")
    by: SplitBy = Field(
        description=(
            "How to find the cut points: 'times' (the given seconds), 'silence' (one file per "
            "non-silent stretch), 'sections' (detected song sections), 'bars' or 'beats' "
            "(every N bars / beats of the detected grid)."
        )
    )
    times_sec: list[TimeValue] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_PARTS - 1,
        description="For by='times': increasing cut points inside the audio, in seconds.",
    )
    every_count: int = Field(
        default=4,
        ge=1,
        le=1000,
        description="For by='bars' / 'beats': a file every this many bars / beats (default 4).",
    )
    from_bar: int = Field(
        default=1,
        ge=1,
        description="For by='bars': 1-based bar at which counting starts; audio before it "
        "becomes its own file when greater than 1 (default 1).",
    )
    top_db: float = Field(
        default=40.0,
        gt=0,
        le=120,
        description="For by='silence': dB below the peak that counts as silence (default 40).",
    )

    @model_validator(mode="after")
    def _by_arguments(self) -> SplitArgs:
        given = self.model_fields_set
        if self.by == "times":
            if self.times_sec is None:
                raise ValueError("by='times' needs 'times_sec'")
            if any(b <= a for a, b in zip(self.times_sec, self.times_sec[1:], strict=False)):
                raise ValueError("times_sec must be strictly increasing")
            if self.times_sec[0] <= 0:
                raise ValueError(
                    "times_sec must be greater than 0 (a cut at 0 makes an empty file)"
                )
        elif self.times_sec is not None:
            raise ValueError("'times_sec' applies only to by='times'")
        if "every_count" in given and self.by not in ("bars", "beats"):
            raise ValueError("'every_count' applies only to by='bars' or 'beats'")
        if "from_bar" in given and self.by != "bars":
            raise ValueError("'from_bar' applies only to by='bars'")
        if "top_db" in given and self.by != "silence":
            raise ValueError("'top_db' applies only to by='silence'")
        return self


@dataclass
class _Part:
    start: int
    end: int
    label: str


def _analysis(buffer: AudioBuffer, ctx: ToolContext) -> Any:
    def compute() -> Any:
        ctx.progress_from_thread(0.1, "analysing")
        return libsonare.analyze(cast(Any, buffer.mono()), buffer.sample_rate)

    return cache.analysis_cache().get_or_compute(
        buffer.key, "split.analyze", {}, buffer.window, compute
    )


def _numbered(bounds: list[int], total: int, names: list[str] | None = None) -> list[_Part]:
    edges = [0, *bounds, total]
    parts = []
    for i, (a, b) in enumerate(itertools.pairwise(edges)):
        label = f"{i + 1:03d}" + (f"-{names[i]}" if names and names[i] else "")
        parts.append(_Part(a, b, label))
    return parts


def _split_blocking(
    args: SplitArgs, buffer: AudioBuffer, ctx: ToolContext
) -> tuple[list[_Part], list[str]]:
    sr = buffer.sample_rate
    total = buffer.frames
    warnings: list[str] = []
    names: list[str] | None = None
    if args.by == "times":
        cuts = cast(list[float], args.times_sec)
        if cuts[-1] >= buffer.duration - TIME_EPS:
            raise ToolError(
                f"{SPLIT}: cut time {cuts[-1]:g} s is not inside the audio (length "
                f"{buffer.duration:.3f} s). Use times_sec below {buffer.duration:.3f}."
            )
        bounds = [round(t * sr) for t in cuts]
    elif args.by == "silence":
        spans = libsonare.split_silence(cast(Any, buffer.mono()), args.top_db)
        if len(spans) == 0:
            raise ToolError(
                f"{SPLIT}: the whole file is below {args.top_db:g} dB of its peak. Lower top_db "
                "or choose another 'by'."
            )
        parts = [_Part(int(a), int(b), f"{i + 1:03d}") for i, (a, b) in enumerate(spans)]
        _check_count(len(parts), "top_db")
        return parts, warnings
    elif args.by == "sections":
        audio_io.check_heavy(SPLIT, buffer)
        found = libsonare.analyze_sections(cast(Any, buffer.mono()), sr).sections
        starts = [float(s.start_sec) for s in found]
        bounds = [round(t * sr) for t in starts[1:] if 0 < t < buffer.duration]
        names = [re.sub(r"[^a-z0-9]+", "-", (s.type or "").lower()) for s in found]
        names = names[: len(bounds) + 1]
        if not bounds:
            raise ToolError(
                f"{SPLIT}: only one section was found, so there is nothing to split. "
                "Use by='bars' or by='times'."
            )
    else:
        audio_io.check_heavy(SPLIT, buffer)
        result = _analysis(buffer, ctx)
        beats = [float(b.time_sec) for b in result.beats]
        if result.time_signature.confidence < LOW_CONFIDENCE:
            warnings.append(
                f"meter confidence is {result.time_signature.confidence:.2f} "
                f"({result.time_signature.numerator}/{result.time_signature.denominator}); bar "
                "and beat boundaries may be off. Use by='times' for exact cuts"
            )
        if args.by == "beats":
            if len(beats) <= args.every_count:
                raise ToolError(
                    f"{SPLIT}: only {len(beats)} beats were found, not enough for a file every "
                    f"{args.every_count}. Lower 'every_count'."
                )
            picks = list(range(args.every_count, len(beats), args.every_count))
            picks = _merge_tail_index(picks, len(beats), args.every_count)
            cuts_s = [beats[i] for i in picks]
        else:
            downs = [float(b.time_sec) for b in result.downbeats]
            if args.from_bar > len(downs):
                raise ToolError(
                    f"{SPLIT}: from_bar {args.from_bar} is past the last of {len(downs)} detected "
                    f"bars. Use from_bar 1..{len(downs)}."
                )
            first = args.from_bar - 1
            picks = list(range(first, len(downs), args.every_count))
            if args.from_bar == 1:
                picks = picks[1:]
            picks = _merge_tail_index(picks, len(downs), args.every_count)
            cuts_s = [downs[i] for i in picks]
        bounds = [round(t * sr) for t in cuts_s if 0 < round(t * sr) < total]
        if not bounds:
            raise ToolError(
                f"{SPLIT}: the grid gives a single file with every_count={args.every_count}. "
                "Lower 'every_count'."
            )
    parts = _numbered(bounds, total, names)
    _check_count(len(parts), "every_count")
    return parts, warnings


def _merge_tail_index(picks: list[int], count: int, every: int) -> list[int]:
    """Drop the last pick when fewer than ``every`` grid points follow it."""
    if len(picks) >= 2 and count - picks[-1] < every:
        return picks[:-1]
    return picks


def _check_count(count: int, knob: str) -> None:
    if count > MAX_PARTS:
        raise ToolError(
            f"{SPLIT}: this would make {count} files (at most {MAX_PARTS}). Adjust '{knob}' "
            "to get fewer."
        )


async def _split(args: SplitArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(audio_io.load_audio, SPLIT, args.path, ctx=ctx)
    stem = _stem(buffer, args.path)
    ctx.stem = stem
    sr = buffer.sample_rate
    parts, warnings = await jobs.run_blocking(_split_blocking, args, buffer, ctx, ctx=ctx)
    await ctx.progress(0.6, "encode")

    def write() -> list[dict[str, Any]]:
        return audio_io.write_audio_outputs(
            SPLIT,
            args,
            [(p.label, buffer.channels[:, p.start : p.end]) for p in parts],
            sr,
            source=buffer.info,
            stem=stem,
            warnings=warnings,
        )

    files = await jobs.run_blocking(write, ctx=ctx)
    table = [
        {
            "index": i + 1,
            "start_sec": _r(p.start / sr),
            "end_sec": _r(p.end / sr),
            "duration_sec": _r((p.end - p.start) / sr),
            "path": f["path"],
        }
        for i, (p, f) in enumerate(zip(parts, files, strict=True))
    ]
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} {len(files)} files from {stem} split by {args.by}.",
            **({"input": _input_json(buffer)} if args.detail == "full" else {}),
            "parts": table,
            "files": files,
            "warnings": warnings,
        }
    )


def _split_probe(fx: Fixtures) -> dict[str, Any]:
    times = [round(0.5 + 0.8 * i, 3) for i in range(200)]
    return {"path": str(fx.song_3min), "by": "times", "times_sec": times, "dry_run": True}


# --- audio_generate -------------------------------------------------------------------------

GenerateKind = Literal["tone", "chirp", "noise", "click", "silence", "roomIr"]
KIND_FIELDS: dict[str, frozenset[str]] = {
    "tone": frozenset({"frequency_hz", "amplitude"}),
    "chirp": frozenset({"fmin_hz", "fmax_hz", "linear", "amplitude"}),
    "noise": frozenset({"color", "seed", "amplitude"}),
    "click": frozenset({"tempo_bpm", "numerator", "bar_count", "accent_db"}),
    "silence": frozenset(),
    "roomIr": frozenset(
        {"length_m", "width_m", "height_m", "absorption", "source", "listener", "seed"}
    ),
}
ROOM_DEFAULT = (7.0, 5.0, 3.0)
SOURCE_DEFAULT = (1.0, 1.0, 1.2)
LISTENER_DEFAULT = (5.0, 4.0, 1.7)
Position = Annotated[list[float], Field(min_length=3, max_length=3)]


class GenerateArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_generate."""

    kind: GenerateKind = Field(
        description="Signal: tone (sine), chirp (sweep), noise (white or pink), click "
        "(metronome with accented downbeats), silence, or roomIr (synthetic room impulse "
        "response)."
    )
    duration_sec: float | None = Field(
        default=None,
        gt=0,
        le=MAX_GENERATE_SECONDS,
        description="Length in seconds. Required for every kind except click (default: "
        "'bar_count' worth of beats) and roomIr (default: the response's natural length; a "
        "given value trims or zero-pads it).",
    )
    sample_rate: int | None = Field(
        default=DEFAULT_RATE,
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description="Sample rate in Hz of the generated audio and the file (default 48000).",
    )
    frequency_hz: float | None = Field(
        default=None, gt=0, description="tone: frequency in Hz (default 440), below Nyquist."
    )
    amplitude: float | None = Field(
        default=None,
        gt=0,
        le=1,
        description="tone, chirp, noise: peak level 0..1 (default 0.5).",
    )
    fmin_hz: float | None = Field(
        default=None, gt=0, description="chirp: start frequency in Hz (default 20)."
    )
    fmax_hz: float | None = Field(
        default=None, gt=0, description="chirp: end frequency in Hz (default 20000), below Nyquist."
    )
    linear: bool | None = Field(
        default=None, description="chirp: linear sweep when true, logarithmic when false (default)."
    )
    color: Literal["white", "pink"] | None = Field(
        default=None, description="noise: 'white' (default) or 'pink' (1/f)."
    )
    seed: int | None = Field(
        default=None,
        ge=0,
        le=0xFFFFFFFF,
        description="noise, roomIr: random seed 0..4294967295 (default 0); the same seed "
        "gives the same audio.",
    )
    tempo_bpm: float | None = Field(
        default=None, ge=20, le=400, description="click: tempo in BPM (default 120)."
    )
    numerator: int | None = Field(
        default=None, ge=1, le=16, description="click: beats per bar (default 4)."
    )
    bar_count: int | None = Field(
        default=None,
        ge=1,
        le=10000,
        description="click: number of bars (default: fill duration_sec).",
    )
    accent_db: float | None = Field(
        default=None,
        ge=0,
        le=12,
        description="click: extra level in dB on the first beat of each bar (default 6).",
    )
    length_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room length in metres (default 7)."
    )
    width_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room width in metres (default 5)."
    )
    height_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room height in metres (default 3)."
    )
    absorption: float | None = Field(
        default=None,
        gt=0,
        lt=1,
        description="roomIr: average wall absorption coefficient (default 0.2); lower is more "
        "reverberant.",
    )
    source: Position | None = Field(
        default=None,
        description="roomIr: [x, y, z] of the sound source in metres, inside the room "
        "(default: the same relative spot as in the default room).",
    )
    listener: Position | None = Field(
        default=None,
        description="roomIr: [x, y, z] of the listener in metres, inside the room "
        "(default: the same relative spot as in the default room).",
    )

    @model_validator(mode="after")
    def _kind_arguments(self) -> GenerateArgs:
        allowed = KIND_FIELDS[self.kind]
        for name in self.model_fields_set & set().union(*KIND_FIELDS.values()):
            if name not in allowed:
                owners = ", ".join(k for k, v in KIND_FIELDS.items() if name in v)
                raise ValueError(f"'{name}' applies only to kind {owners}, not '{self.kind}'")
        rate = self.sample_rate or DEFAULT_RATE
        nyquist = rate / 2
        if self.kind in ("tone", "chirp", "noise", "silence") and self.duration_sec is None:
            raise ValueError(f"kind '{self.kind}' needs 'duration_sec'")
        if self.kind == "click" and self.duration_sec is None and self.bar_count is None:
            raise ValueError("kind 'click' needs 'bar_count' or 'duration_sec'")
        if self.frequency_hz is not None and self.frequency_hz >= nyquist:
            raise ValueError(f"frequency_hz must be below Nyquist ({nyquist:g} Hz at {rate} Hz)")
        fmin, fmax = self.fmin_hz or 20.0, self.fmax_hz or 20000.0
        if self.kind == "chirp":
            if fmax >= nyquist:
                raise ValueError(f"fmax_hz must be below Nyquist ({nyquist:g} Hz at {rate} Hz)")
            if fmin >= fmax:
                raise ValueError(f"fmin_hz ({fmin:g}) must be below fmax_hz ({fmax:g})")
        if self.kind == "roomIr":
            dims = self.room()
            for label, point in (("source", self.source_pos()), ("listener", self.listener_pos())):
                if not all(0 < p < d for p, d in zip(point, dims, strict=True)):
                    raise ValueError(
                        f"{label} {list(point)} must lie strictly inside the room {list(dims)}"
                    )
        return self

    def room(self) -> tuple[float, float, float]:
        d = ROOM_DEFAULT
        return (self.length_m or d[0], self.width_m or d[1], self.height_m or d[2])

    def _scaled(
        self, base: tuple[float, float, float], given: list[float] | None
    ) -> tuple[float, float, float]:
        if given is not None:
            return (given[0], given[1], given[2])
        x, y, z = (b / r * s for b, r, s in zip(base, ROOM_DEFAULT, self.room(), strict=True))
        return (x, y, z)

    def source_pos(self) -> tuple[float, float, float]:
        return self._scaled(SOURCE_DEFAULT, self.source)

    def listener_pos(self) -> tuple[float, float, float]:
        return self._scaled(LISTENER_DEFAULT, self.listener)


def _pink(rng: np.random.Generator, count: int) -> np.ndarray:
    spectrum = np.fft.rfft(rng.standard_normal(count))
    freqs = np.fft.rfftfreq(count)
    shaping = np.zeros_like(freqs)
    shaping[1:] = 1.0 / np.sqrt(freqs[1:])
    return np.fft.irfft(spectrum * shaping, count)


def _click_track(args: GenerateArgs, rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    tempo = args.tempo_bpm or 120.0
    numerator = args.numerator or 4
    accent = 6.0 if args.accent_db is None else args.accent_db
    period = 60.0 / tempo
    if args.bar_count is not None:
        beats = args.bar_count * numerator
        seconds = args.duration_sec if args.duration_sec is not None else beats * period
    else:
        seconds = cast(float, args.duration_sec)
        beats = math.ceil(seconds / period)
    length = round(seconds * rate)
    times = [i * period for i in range(beats) if i * period < seconds]
    base = min(CLICK_LEVEL, 10 ** (-accent / 20))
    signal = np.asarray(
        libsonare.clicks(times, rate, length, CLICK_HZ, CLICK_SECONDS), dtype=np.float32
    )
    signal *= base
    gain = 10 ** (accent / 20)
    span = round(CLICK_SECONDS * rate)
    for i, t in enumerate(times):
        if i % numerator == 0:
            first = round(t * rate)
            signal[first : first + span] *= gain
    return signal, {
        "tempo_bpm": tempo,
        "numerator": numerator,
        "accent_db": accent,
        "beat_count": len(times),
    }


def _synthesize(args: GenerateArgs) -> tuple[np.ndarray, dict[str, Any]]:
    rate = args.sample_rate or DEFAULT_RATE
    level = DEFAULT_LEVEL if args.amplitude is None else args.amplitude
    kind = args.kind
    if kind == "silence":
        return np.zeros(round(cast(float, args.duration_sec) * rate), np.float32), {}
    if kind == "tone":
        freq = args.frequency_hz or 440.0
        wave = libsonare.tone(freq, rate, cast(float, args.duration_sec), 0.0, level)
        return np.asarray(wave, np.float32), {"frequency_hz": freq, "amplitude": level}
    if kind == "chirp":
        fmin, fmax = args.fmin_hz or 20.0, args.fmax_hz or 20000.0
        linear = bool(args.linear)
        wave = libsonare.chirp(fmin, fmax, rate, cast(float, args.duration_sec), linear)
        return np.asarray(wave, np.float32) * level, {
            "fmin_hz": fmin,
            "fmax_hz": fmax,
            "linear": linear,
            "amplitude": level,
        }
    if kind == "noise":
        rng = np.random.default_rng(args.seed or 0)
        count = round(cast(float, args.duration_sec) * rate)
        color = args.color or "white"
        raw = _pink(rng, count) if color == "pink" else rng.standard_normal(count)
        peak = float(np.max(np.abs(raw), initial=0.0)) or 1.0
        return (raw / peak * level).astype(np.float32), {
            "color": color,
            "seed": args.seed or 0,
            "amplitude": level,
        }
    if kind == "click":
        return _click_track(args, rate)
    result = libsonare.synthesize_rir(
        *args.room(),
        source=args.source_pos(),
        listener=args.listener_pos(),
        absorption=0.2 if args.absorption is None else args.absorption,
        sample_rate=rate,
        seed=args.seed or 0,
    )
    wave = np.asarray(result.rir, np.float32)
    if args.duration_sec is not None:
        count = round(args.duration_sec * rate)
        wave = np.pad(wave[:count], (0, max(0, count - len(wave))))
    detail = {
        "room_m": list(args.room()),
        "source": list(args.source_pos()),
        "listener": list(args.listener_pos()),
        "absorption": 0.2 if args.absorption is None else args.absorption,
        "seed": args.seed or 0,
    }
    return wave, detail


def _generate_blocking(args: GenerateArgs, ctx: ToolContext) -> dict[str, Any]:
    signal, detail = _synthesize(args)
    warnings: list[str] = []
    _clip_warning(signal, warnings)
    entry = audio_io.write_audio_output(
        GENERATE,
        args,
        signal.reshape(1, -1),
        args.sample_rate or DEFAULT_RATE,
        source=None,
        stem=args.kind,
        tag=audio_io.output_tag(GENERATE),
        warnings=warnings,
    )
    signal = {"kind": args.kind, **(detail if args.detail == "full" else {})}
    return {"signal": signal, "file": entry, "warnings": warnings}


async def _generate(args: GenerateArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = args.kind
    out = await jobs.run_blocking(_generate_blocking, args, ctx, ctx=ctx)
    entry = out["file"]
    verb = "Would write" if args.dry_run else "Wrote"
    return ToolResult(
        {
            "summary": f"{verb} a {args.kind} signal to {entry['path']} "
            f"({entry['duration']:.3f} s, {entry['sample_rate']} Hz).",
            "signal": out["signal"],
            "files": [entry],
            "warnings": out["warnings"],
        }
    )


def _generate_probe(fx: Fixtures) -> dict[str, Any]:
    return {"kind": "chirp", "duration_sec": 600, "sample_rate": 384000, "dry_run": True}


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
                "trimSilence, dcRemove, pitchShift (pitch_semitones or to_key) and timeStretch "
                "(speed_ratio, tempo_bpm or duration_sec). Text tags are carried over. Use it for "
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
        ToolDef(
            name=SPLIT,
            title="Split audio into several files",
            description=(
                "Cuts one audio file into several files at given times, at silences, at "
                "detected song sections, or every N bars or beats of the detected beat grid; "
                "a trailing remainder joins the last file, and all files are written or none "
                "are. Use it to chop a recording into tracks, slice a song into 4-bar loops, "
                "or separate takes. Do not use it to keep one window (use audio_edit trim), "
                "to join files (use project_create with layout sequence) or to separate "
                "instruments (use audio_separate). Example: "
                '{"path": "session.wav", "by": "silence", "top_db": 45}.'
            ),
            input_model=SplitArgs,
            handler=_split,
            read_only=False,
            truncatable=("parts", "files"),
            budget_probe=_split_probe,
        ),
        ToolDef(
            name=GENERATE,
            title="Generate test signals, clicks or room impulse responses",
            description=(
                "Synthesizes audio from scratch: a sine tone, a frequency sweep (chirp), white "
                "or pink noise (seeded), a metronome click track with accented downbeats at a "
                "BPM and time signature, silence, or a synthetic room impulse response from "
                "room size, absorption, source and listener positions. The default sample "
                "rate is 48000 Hz and the file is mono. Use it for test signals, a click to "
                "play along to, or an IR for convolution reverb. Do not use it to render MIDI "
                "or a project (use project_render) or to process existing audio (use "
                "audio_edit or audio_process). Example: "
                '{"kind": "click", "tempo_bpm": 100, "numerator": 3, "bar_count": 8}.'
            ),
            input_model=GenerateArgs,
            handler=_generate,
            read_only=False,
            truncatable=(),
            budget_probe=_generate_probe,
        ),
    ]
