"""Separation tool: audio_separate.

audio_separate splits audio into HPSS (harmonic / percussive, optionally residual), NMF
components, or a nearest-neighbour-filter background / foreground pair; it is signal processing,
not learned stem separation. Heavy calls run in worker threads and report progress per stage.
"""

from __future__ import annotations

from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, jobs
from ..core.audio_io import (
    RANGE_HELP_CUT,
    AudioBuffer,
    MultiAudioWriteArgs,
)
from ..core.response import round_or_none
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

SEPARATE = "audio_separate"

MAX_COMPONENTS = 16
STFT_FFT = 2048
STFT_HOP = 512

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
}


# --- audio_separate -------------------------------------------------------------------------


def _rms_db(data: np.ndarray) -> float | None:
    power = float(np.mean(np.square(data, dtype=np.float64))) if data.size else 0.0
    return round_or_none(10 * np.log10(power)) if power > 0 else None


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
    range: TimeRange | None = Field(default=None, description=RANGE_HELP_CUT)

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
    report = jobs.thread_progress(ctx)
    sr = buffer.sample_rate
    names = _part_labels(args)
    if args.method == "nmf":
        report(0.1, "nmf")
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
        jobs.stop_if_canceled(ctx)
        report(0.1 + 0.6 * index / buffer.n_channels, args.method)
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
    stem = audio_io.stem(buffer, args.path)
    ctx.stem = stem
    audio_io.require_channels(SEPARATE, buffer)
    audio_io.check_heavy(SEPARATE, buffer)
    labels = _part_labels(args)
    audio_io.check_output_size(
        SEPARATE,
        f"{len(labels)} parts",
        buffer.frames * len(labels),
        buffer.n_channels,
        "Ask for fewer components or a shorter range",
    )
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
                "input": audio_io.input_json(buffer),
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
            "energy_ratio": round_or_none(
                float(np.sum(np.square(data, dtype=np.float64))) / total_power, 4
            ),
            "path": f["path"],
        }
        for (label, data), f in zip(parts, files, strict=True)
    ]
    warnings.append(
        "these are signal-processing components (HPSS / NMF / nearest-neighbor filter), not "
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
            "input": audio_io.input_json(buffer),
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
                "non-repeating foreground by nearest-neighbor filtering of the spectrogram. "
                "Separation is signal-based (HPSS, NMF, nearest-neighbor masks), NOT a "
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
    ]
