"""Generation tool: audio_generate (#15).

audio_generate synthesizes a test signal, metronome, room impulse response or the audio a
saved feature matrix describes.
"""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, audio_write, jobs, paths
from ..core.audio_io import DEFAULT_SAMPLE_RATE
from ..core.audio_write import AudioWriteArgs
from ..core.errors import ToolError, library_message
from ..core.project import DEFAULT_TEMPO_BPM, MAX_TEMPO_BPM
from ..core.response import num
from ..core.schema import (
    MAX_SEED,
    DetailArgs,
    Fixtures,
    TimeSignature,
    ToolContext,
    ToolDef,
    ToolResult,
)

GENERATE = "audio_generate"

MAX_GENERATE_SECONDS = 600.0
MIN_GENERATE_SECONDS = 0.001
CLICK_SECONDS = 0.05
CLICK_HZ = 1000.0
CLICK_LEVEL = 0.5
DEFAULT_LEVEL = 0.5
# libsonare's own defaults for the feature transforms (hop is n_fft / 4 for linear scales).
DEFAULT_FEATURE_FFT = 2048
DEFAULT_CONSTANT_Q_HOP = 512

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
}


GenerateKind = Literal["tone", "chirp", "noise", "click", "silence", "roomIr", "fromFeatures"]
MaterialPreset = Literal["none", "concrete", "wood", "curtain", "carpet", "glass"]
FeatureKind = Literal["stft", "mel", "mfcc", "cqt", "vqt"]
KIND_FIELDS: dict[str, frozenset[str]] = {
    "tone": frozenset({"frequency_hz", "amplitude"}),
    "chirp": frozenset({"fmin_hz", "fmax_hz", "linear", "amplitude"}),
    "noise": frozenset({"color", "seed", "amplitude"}),
    "click": frozenset({"tempo_bpm", "time_signature", "bar_count", "accent_db"}),
    "silence": frozenset(),
    "roomIr": frozenset(
        {
            "length_m",
            "width_m",
            "height_m",
            "absorption",
            "material_preset",
            "like",
            "source",
            "listener",
            "seed",
        }
    ),
    "fromFeatures": frozenset(
        {
            "features_path",
            "feature_kind",
            "n_fft",
            "hop_length",
            "n_mels",
            "fmin_hz",
            "bins_per_octave",
            "gamma",
            "n_iter",
        }
    ),
}
FEATURE_FIELDS: dict[str, frozenset[str]] = {
    "stft": frozenset({"n_fft", "hop_length", "n_iter"}),
    "mel": frozenset({"n_fft", "hop_length", "fmin_hz", "n_iter"}),
    "mfcc": frozenset({"n_mels", "n_fft", "hop_length", "fmin_hz", "n_iter"}),
    "cqt": frozenset({"hop_length", "fmin_hz", "bins_per_octave", "n_iter"}),
    "vqt": frozenset({"hop_length", "fmin_hz", "bins_per_octave", "gamma", "n_iter"}),
}
# Room properties a measured room (``like``) replaces.
ROOM_FIELDS = frozenset({"length_m", "width_m", "height_m", "absorption", "material_preset"})
MAX_GRIFFIN_LIM_ITERATIONS = 500
ROOM_DEFAULT = (7.0, 5.0, 3.0)
ROOM_ABSORPTION_DEFAULT = 0.2
CHIRP_FMIN_HZ = 20.0
CHIRP_FMAX_HZ = 20000.0
SOURCE_DEFAULT = (1.0, 1.0, 1.2)
LISTENER_DEFAULT = (5.0, 4.0, 1.7)
Position = Annotated[list[float], Field(min_length=3, max_length=3)]


class GenerateArgs(AudioWriteArgs, DetailArgs):
    """Arguments of audio_generate."""

    kind: GenerateKind = Field(
        description="Signal: tone (sine), chirp (sweep), noise (white or pink), click "
        "(metronome with accented downbeats), silence, roomIr (synthetic room impulse "
        "response) or fromFeatures (audio rebuilt from a feature matrix saved by "
        "audio_features with aggregate 'export')."
    )
    duration_sec: float | None = Field(
        default=None,
        ge=MIN_GENERATE_SECONDS,
        le=MAX_GENERATE_SECONDS,
        description=f"Length in seconds, at least {MIN_GENERATE_SECONDS:g}. Required for every "
        "kind except click (default: 'bar_count' bars), roomIr (default: the response's "
        "natural length; a given value trims or zero-pads it) and fromFeatures (the matrix "
        "sets the length).",
    )
    sample_rate: int | None = Field(
        default=DEFAULT_SAMPLE_RATE,
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description="Sample rate in Hz of the generated audio and the file (default 48000). "
        "For fromFeatures: the rate the features were computed at.",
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
        default=None,
        gt=0,
        description="chirp: start frequency in Hz (default 20). fromFeatures mel / mfcc / cqt "
        "/ vqt: lowest frequency of the features (default 0 for mel and mfcc, 32.7 for cqt "
        "and vqt).",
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
        le=MAX_SEED,
        description="noise, roomIr: random seed 0..4294967295 (default 0); the same seed "
        "gives the same audio.",
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=MAX_TEMPO_BPM,
        description=f"click: tempo in quarter notes per minute (default {DEFAULT_TEMPO_BPM:g}).",
    )
    time_signature: TimeSignature | None = Field(
        default=None,
        description="click: the meter; one click per beat unit, accented on each downbeat, so "
        "6/8 clicks eighth notes in bars of six (default 4/4).",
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
    material_preset: MaterialPreset | None = Field(
        default=None,
        description="roomIr: wall material whose frequency-dependent absorption replaces "
        "'absorption': none (default), concrete, wood, curtain, carpet or glass.",
    )
    like: str | None = Field(
        default=None,
        description="roomIr: a recording made in the room to imitate; its size and "
        "absorption are estimated from the audio. Replaces length_m, width_m, height_m, "
        "absorption and material_preset; 'source' and 'listener' still place the positions.",
    )
    features_path: str | None = Field(
        default=None,
        description="fromFeatures: a .npy file with a 2-D float matrix (rows x frames), as "
        "audio_features writes with aggregate 'export'.",
    )
    feature_kind: FeatureKind | None = Field(
        default=None,
        description="fromFeatures: what the matrix is: 'stft' (magnitude spectrogram), 'mel' "
        "(mel power spectrogram), 'mfcc', 'cqt' or 'vqt' (magnitude).",
    )
    n_fft: int | None = Field(
        default=None,
        ge=16,
        le=65536,
        description="fromFeatures stft / mel / mfcc: FFT size of the features (stft default: "
        "(rows - 1) * 2; mel and mfcc default 2048).",
    )
    hop_length: int | None = Field(
        default=None,
        ge=1,
        le=65536,
        description="fromFeatures: hop of the features in samples (default: n_fft / 4 for "
        "stft, mel and mfcc; 512 for cqt and vqt).",
    )
    n_mels: int | None = Field(
        default=None,
        ge=1,
        le=1024,
        description="fromFeatures mfcc: number of mel bins the coefficients came from "
        "(default 128).",
    )
    bins_per_octave: int | None = Field(
        default=None,
        ge=1,
        le=96,
        description="fromFeatures cqt / vqt: bins per octave of the features (default 12).",
    )
    gamma: float | None = Field(
        default=None,
        ge=0,
        description="fromFeatures vqt: bandwidth offset of the transform (default: the library's).",
    )
    n_iter: int | None = Field(
        default=None,
        ge=1,
        le=MAX_GRIFFIN_LIM_ITERATIONS,
        description="fromFeatures: phase-reconstruction iterations; more is smoother and "
        "slower (default 32).",
    )
    length_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room length in meters (default 7)."
    )
    width_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room width in meters (default 5)."
    )
    height_m: float | None = Field(
        default=None, ge=1, le=100, description="roomIr: room height in meters (default 3)."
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
        description="roomIr: [x, y, z] of the sound source in meters, inside the room "
        "(default: the same relative spot as in the default room).",
    )
    listener: Position | None = Field(
        default=None,
        description="roomIr: [x, y, z] of the listener in meters, inside the room "
        "(default: the same relative spot as in the default room).",
    )

    @property
    def rate(self) -> int:
        """The output sample rate, with the default applied."""
        return self.sample_rate or DEFAULT_SAMPLE_RATE

    @model_validator(mode="after")
    def _kind_arguments(self) -> GenerateArgs:
        self._check_scope()
        self._check_duration()
        self._check_frequencies()
        if self.kind == "fromFeatures":
            self._feature_arguments()
        if self.kind == "roomIr":
            self._room_arguments()
        return self

    def _check_scope(self) -> None:
        allowed = KIND_FIELDS[self.kind]
        for name in self.model_fields_set & set().union(*KIND_FIELDS.values()):
            if name not in allowed:
                owners = ", ".join(k for k, v in KIND_FIELDS.items() if name in v)
                raise ValueError(f"'{name}' applies only to kind {owners}, not '{self.kind}'")

    def _check_duration(self) -> None:
        if self.kind in ("tone", "chirp", "noise", "silence") and self.duration_sec is None:
            raise ValueError(f"kind '{self.kind}' needs 'duration_sec'")
        if self.kind == "click" and self.duration_sec is None:
            if self.bar_count is None:
                raise ValueError("kind 'click' needs 'bar_count' or 'duration_sec'")
            tempo, meter, _ = _click_grid(self)
            seconds = _click_seconds(self)
            if seconds > MAX_GENERATE_SECONDS:
                raise ValueError(
                    f"{self.bar_count} bars of {meter.numerator}/{meter.denominator} at "
                    f"{tempo:g} BPM last {seconds:g} s, over the {MAX_GENERATE_SECONDS:g} s "
                    "limit; pass fewer bars or a faster tempo"
                )

    def _check_frequencies(self) -> None:
        nyquist = self.rate / 2
        if self.frequency_hz is not None and self.frequency_hz >= nyquist:
            raise ValueError(
                f"frequency_hz must be below Nyquist ({nyquist:g} Hz at {self.rate} Hz)"
            )
        if self.kind == "chirp":
            fmin, fmax = self.fmin_hz or CHIRP_FMIN_HZ, self.fmax_hz or CHIRP_FMAX_HZ
            if fmax >= nyquist:
                raise ValueError(
                    f"fmax_hz must be below Nyquist ({nyquist:g} Hz at {self.rate} Hz)"
                )
            if fmin >= fmax:
                raise ValueError(f"fmin_hz ({fmin:g}) must be below fmax_hz ({fmax:g})")

    def _room_arguments(self) -> None:
        if self.like is not None:
            clash = sorted(self.model_fields_set & ROOM_FIELDS)
            if clash:
                raise ValueError(f"'like' takes the room from a recording; drop {', '.join(clash)}")
            return
        dims = self.room()
        for label, point in (("source", self.source_pos()), ("listener", self.listener_pos())):
            if not all(0 < p < d for p, d in zip(point, dims, strict=True)):
                raise ValueError(
                    f"{label} {list(point)} must lie strictly inside the room {list(dims)}"
                )

    def _feature_arguments(self) -> None:
        if self.features_path is None or self.feature_kind is None:
            raise ValueError("kind 'fromFeatures' needs 'features_path' and 'feature_kind'")
        if self.duration_sec is not None:
            raise ValueError(
                "kind 'fromFeatures' takes its length from the features; drop duration_sec"
            )
        allowed = FEATURE_FIELDS[self.feature_kind]
        for name in sorted(self.model_fields_set & set().union(*FEATURE_FIELDS.values())):
            if name not in allowed:
                raise ValueError(f"'{name}' does not apply to feature_kind '{self.feature_kind}'")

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


def _click_grid(args: GenerateArgs) -> tuple[float, TimeSignature, float]:
    """The click's tempo, meter and seconds between clicks (one per beat unit)."""
    tempo = args.tempo_bpm or DEFAULT_TEMPO_BPM
    meter = args.time_signature or TimeSignature(numerator=4, denominator=4)
    return tempo, meter, 60.0 / tempo * 4 / meter.denominator


def _click_seconds(args: GenerateArgs) -> float:
    """The length of ``bar_count`` bars of the click."""
    _, meter, period = _click_grid(args)
    return cast(int, args.bar_count) * meter.numerator * period


def _click_track(args: GenerateArgs, rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    tempo, meter, period = _click_grid(args)
    numerator = meter.numerator
    accent = 6.0 if args.accent_db is None else args.accent_db
    if args.bar_count is not None:
        beats = args.bar_count * numerator
        seconds = args.duration_sec if args.duration_sec is not None else _click_seconds(args)
    else:
        seconds = cast(float, args.duration_sec)
        beats = math.ceil(seconds / period)
    length = round(seconds * rate)
    times = [i * period for i in range(beats) if i * period < seconds]
    base = min(CLICK_LEVEL, audio_io.db_to_gain(-accent))
    signal = np.asarray(
        libsonare.clicks(times, rate, length, CLICK_HZ, CLICK_SECONDS), dtype=np.float32
    )
    signal *= base
    gain = audio_io.db_to_gain(accent)
    span = round(CLICK_SECONDS * rate)
    for i, t in enumerate(times):
        if i % numerator == 0:
            first = round(t * rate)
            signal[first : first + span] *= gain
    return signal, {
        "tempo_bpm": tempo,
        "time_signature": meter.model_dump(),
        "accent_db": accent,
        "beat_count": len(times),
    }


def _synthesize(args: GenerateArgs) -> tuple[np.ndarray, dict[str, Any]]:
    rate = args.rate
    level = DEFAULT_LEVEL if args.amplitude is None else args.amplitude
    kind = args.kind
    if kind == "silence":
        return np.zeros(round(cast(float, args.duration_sec) * rate), np.float32), {}
    if kind == "tone":
        freq = args.frequency_hz or 440.0
        wave = libsonare.tone(freq, rate, cast(float, args.duration_sec), 0.0, level)
        return np.asarray(wave, np.float32), {"frequency_hz": freq, "amplitude": level}
    if kind == "chirp":
        fmin, fmax = args.fmin_hz or CHIRP_FMIN_HZ, args.fmax_hz or CHIRP_FMAX_HZ
        linear = bool(args.linear)
        wave = libsonare.chirp(fmin, fmax, rate, cast(float, args.duration_sec), linear)
        return np.asarray(wave, np.float32) * level, {
            "fmin_hz": fmin,
            "fmax_hz": fmax,
            "linear": linear,
            "amplitude": level,
        }
    if kind == "noise":
        seed = args.seed or 0
        rng = np.random.default_rng(seed)
        count = round(cast(float, args.duration_sec) * rate)
        color = args.color or "white"
        raw = _pink(rng, count) if color == "pink" else rng.standard_normal(count)
        peak = float(np.max(np.abs(raw), initial=0.0)) or 1.0
        return (raw / peak * level).astype(np.float32), {
            "color": color,
            "seed": seed,
            "amplitude": level,
        }
    if kind == "click":
        return _click_track(args, rate)
    if kind == "fromFeatures":
        return _from_features(args, rate)
    return _room_ir(args, rate)


def _room_ir(args: GenerateArgs, rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    seed = args.seed or 0
    material = args.material_preset or "none"
    if args.like is not None:
        take = audio_io.load_audio(GENERATE, args.like)
        audio_io.check_heavy(GENERATE, take)
        estimate = libsonare.estimate_room(cast(Any, take.mono()), take.sample_rate)
        placement = {
            name: tuple(given)
            for name, given in (("source", args.source), ("listener", args.listener))
            if given is not None
        }
        try:
            geometry = libsonare.room_geometry_from_estimate(estimate, **cast(Any, placement))
        except libsonare.SonareError as exc:
            raise ToolError(
                library_message(
                    GENERATE,
                    exc,
                    args.model_dump(exclude_none=True),
                    fix="Pass a recording with an audible reverb tail, or give length_m, "
                    "width_m and height_m instead of 'like'.",
                )
            ) from exc
        result = libsonare.synthesize_rir(**cast(Any, geometry), sample_rate=rate, seed=seed)
        detail: dict[str, Any] = {
            "like": str(take.info.path),
            "room_m": [geometry["length_m"], geometry["width_m"], geometry["height_m"]],
            "source": list(geometry["source"]),
            "listener": list(geometry["listener"]),
            "absorption": num(geometry.get("absorption", ROOM_ABSORPTION_DEFAULT)),
            "estimate_confidence": num(estimate.confidence),
            "seed": seed,
        }
    else:
        absorption = ROOM_ABSORPTION_DEFAULT if args.absorption is None else args.absorption
        result = libsonare.synthesize_rir(
            *args.room(),
            source=args.source_pos(),
            listener=args.listener_pos(),
            absorption=absorption,
            material_preset=material,
            sample_rate=rate,
            seed=seed,
        )
        detail = {
            "room_m": list(args.room()),
            "source": list(args.source_pos()),
            "listener": list(args.listener_pos()),
            "absorption": absorption,
            "material_preset": material,
            "seed": seed,
        }
    wave = np.asarray(result.rir, np.float32)
    if args.duration_sec is not None:
        count = round(args.duration_sec * rate)
        wave = np.pad(wave[:count], (0, max(0, count - len(wave))))
    return wave, detail


def _given(**values: Any) -> dict[str, Any]:
    """The keywords that were set; an unset one keeps the library's own default."""
    return {k: v for k, v in values.items() if v is not None}


def _load_matrix(args: GenerateArgs) -> np.ndarray:
    path = paths.resolve_input(GENERATE, cast(str, args.features_path))
    if path.suffix.lower() != ".npy":
        raise ToolError(
            f"{GENERATE}: {path.name} is not a .npy file. Export the features with "
            "audio_features aggregate 'export' and export_format 'npy'."
        )
    size = path.stat().st_size
    if size > audio_io.MAX_FILE_BYTES:
        raise ToolError(
            f"{GENERATE}: features_path {path.name} is {size:,} bytes; this tool reads at most "
            f"{audio_io.MAX_FILE_BYTES:,}. Export a shorter range."
        )
    try:
        matrix = np.load(path, allow_pickle=False)
    except (OSError, ValueError) as exc:
        raise ToolError(
            f"{GENERATE}: cannot read {path.name} as a numpy array ({exc}). Pass a .npy file "
            "written by audio_features."
        ) from exc
    if matrix.ndim != 2 or matrix.size == 0 or not np.issubdtype(matrix.dtype, np.number):
        raise ToolError(
            f"{GENERATE}: the features in {path.name} must be a non-empty 2-D numeric matrix "
            f"(rows x frames); this one has shape {list(matrix.shape)}."
        )
    if not np.isfinite(matrix).all():
        raise ToolError(
            f"{GENERATE}: features_path {path.name} holds NaN or infinite values; the features "
            "must be finite. Export them again from audio that analyses cleanly."
        )
    return np.ascontiguousarray(matrix, dtype=np.float32)


def _from_features(args: GenerateArgs, rate: int) -> tuple[np.ndarray, dict[str, Any]]:
    matrix = _load_matrix(args)
    rows, frames = matrix.shape
    feature = cast(str, args.feature_kind)
    n_fft = args.n_fft
    hop = args.hop_length
    default_fft = (rows - 1) * 2 if feature == "stft" else DEFAULT_FEATURE_FFT
    effective_hop = hop or (
        DEFAULT_CONSTANT_Q_HOP if feature in ("cqt", "vqt") else (n_fft or default_fft) // 4
    )
    if frames * effective_hop / rate > MAX_GENERATE_SECONDS:
        raise ToolError(
            f"{GENERATE}: the features cover {frames * effective_hop / rate:.0f} s, over the "
            f"{MAX_GENERATE_SECONDS:g} s limit. Export a shorter range."
        )
    audio_io.check_output_size(
        GENERATE, "fromFeatures", frames * effective_hop, 1, "Export a shorter range"
    )
    common = _given(n_iter=args.n_iter, hop_length=hop)
    if feature == "stft":
        wave = libsonare.griffin_lim(matrix, rate, **_given(n_fft=n_fft), **common)
    elif feature == "mel":
        wave = libsonare.mel_to_audio(
            matrix, rate, **_given(n_fft=n_fft, fmin=args.fmin_hz), **common
        )
    elif feature == "mfcc":
        wave = libsonare.mfcc_to_audio(
            matrix,
            **_given(n_mels=args.n_mels, sr=rate, n_fft=n_fft, fmin=args.fmin_hz),
            **common,
        )
    else:
        octave = _given(fmin_hz=args.fmin_hz, bins_per_octave=args.bins_per_octave)
        if feature == "cqt":
            wave = libsonare.cqt_to_audio(matrix, rate, **octave, **common)
        else:
            wave = libsonare.vqt_to_audio(
                matrix, rate, **octave, **_given(gamma=args.gamma), **common
            )
    detail = {"feature_kind": feature, "rows": rows, "frame_count": frames}
    return np.asarray(wave, np.float32), detail


def _planned_seconds(args: GenerateArgs) -> float | None:
    """The length the request asks for, before synthesis; ``None`` when the core sets it."""
    if args.duration_sec is not None:
        return args.duration_sec
    if args.kind == "click":
        return _click_seconds(args)
    return None


def _generate_blocking(args: GenerateArgs) -> dict[str, Any]:
    seconds = _planned_seconds(args)
    if seconds is not None:
        rate = args.rate
        audio_io.check_output_size(
            GENERATE,
            f"a {args.kind} signal",
            seconds * rate,
            1,
            "Ask for a shorter signal or a lower rate",
        )
    signal, detail = _synthesize(args)
    warnings: list[str] = []
    audio_io.clip_warning(signal, warnings)
    entry = audio_write.write_audio_output(
        GENERATE,
        args,
        signal.reshape(1, -1),
        args.rate,
        source=None,
        stem=args.kind,
        tag=audio_write.output_tag(GENERATE),
        warnings=warnings,
    )
    described = {"kind": args.kind, **(detail if args.detail == "full" else {})}
    return {"signal": described, "file": entry, "warnings": warnings}


async def _generate(args: GenerateArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = args.kind
    out = await jobs.run_blocking(_generate_blocking, args, ctx=ctx)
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
            name=GENERATE,
            title="Generate test signals, clicks or room impulse responses",
            description=(
                "Synthesizes audio from scratch: a sine tone, a frequency sweep (chirp), white "
                "or pink noise (seeded), a metronome click track with accented downbeats at a "
                "BPM and time signature, silence, a synthetic room impulse response from "
                "room size, absorption or wall material, source and listener positions (or "
                "imitating the room of a recording with 'like'), or audio rebuilt from a "
                "feature matrix exported by audio_features (fromFeatures). The default sample "
                "rate is 48000 Hz and the file is mono. Use it for test signals, a click to "
                "play along to, or an IR for convolution reverb. Do not use it to render MIDI "
                "or a project (use project_render) or to process existing audio (use "
                "audio_edit or audio_process). Example: "
                '{"kind": "click", "tempo_bpm": 100, "time_signature": {"numerator": 3, '
                '"denominator": 4}, "bar_count": 8}.'
            ),
            input_model=GenerateArgs,
            handler=_generate,
            read_only=False,
            truncatable=(),
            budget_probe=_generate_probe,
        ),
    ]
