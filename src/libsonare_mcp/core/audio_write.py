"""The one write path every audio-writing tool uses.

Writing goes through soundfile (m4a through ffmpeg). Format, bit depth, quality and
sample rate default to the input's; PCM is quantized with TPDF dither; text tags carry
over for WAV/FLAC/OGG/Opus/AIFF; every written file is re-opened and an empty or short
file is an error. Every function here blocks: call it through ``core.jobs.run_blocking``.
"""

from __future__ import annotations

import math
import re
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, cast, get_args

import numpy as np
import soundfile as sf
from pydantic import Field, field_validator, model_validator

from . import audio_io, paths
from .audio_io import (
    FFMPEG_TIMEOUT_ENV,
    MAX_SAMPLE_RATE,
    MIN_SAMPLE_RATE,
    SUFFIX_FORMATS,
    TAG_FORMATS,
    AudioInfo,
    BitDepth,
    as_planes,
    check_output_size,
    ffmpeg_reason,
    ffmpeg_timeout,
    resample_channels,
    tool_short_name,
)
from .errors import ToolError
from .response import num
from .schema import StrictModel

AudioFormat = Literal["wav", "flac", "ogg", "opus", "mp3", "aiff", "m4a"]
WRITE_FORMATS: tuple[str, ...] = get_args(AudioFormat)
PCM_FORMATS = frozenset({"wav", "flac", "aiff"})
QUALITY_FORMATS = frozenset({"ogg", "opus", "mp3"})
DEFAULT_QUALITY = 0.3
DEFAULT_BIT_DEPTH: BitDepth = 24
OPUS_SAMPLE_RATE = 48000
_M4A_BITRATE = "192k"
# A written file shorter than this share of the frames, less the slack, counts as truncated.
_TRUNCATION_FLOOR = 0.9
_TRUNCATION_SLACK_FRAMES = 4096
# Frames per soundfile write: libsndfile 1.2.2's Vorbis encoder crashes the process on one
# write of about 4M frames (90 s at 48 kHz); 2^20 at a time is safe.
_WRITE_BLOCK_FRAMES = 1 << 20
# libsndfile refuses an mp3 compression level of exactly 1.0; just below it is the same size.
_MP3_MAX_LEVEL = 0.999
MP3_SAMPLE_RATES = (8000, 11025, 12000, 16000, 22050, 24000, 32000, 44100, 48000)
_SF_CONTAINERS = {
    "wav": "WAV",
    "flac": "FLAC",
    "aiff": "AIFF",
    "ogg": "OGG",
    "opus": "OGG",
    "mp3": "MP3",
}
_PCM_SUBTYPES: dict[Any, str] = {16: "PCM_16", 24: "PCM_24", "float32": "FLOAT"}
_LOSSY_SUBTYPES = {"ogg": "VORBIS", "opus": "OPUS", "mp3": "MPEG_LAYER_III"}
_RATE_FIX = "Pass a lower sample_rate or a shorter range"


def writable_formats() -> list[str]:
    """The entries of ``WRITE_FORMATS`` this host can encode, decided by the encoder's tables."""
    containers = sf.available_formats()
    writable = []
    for fmt in WRITE_FORMATS:
        if fmt == "m4a":
            ok = audio_io.ffmpeg_path() is not None
        else:
            container = _SF_CONTAINERS[fmt]
            subtype = _LOSSY_SUBTYPES.get(fmt)
            ok = container in containers and (
                subtype is None or subtype in sf.available_subtypes(container)
            )
        if ok:
            writable.append(fmt)
    return writable


def _format_problem(
    fmt: str, bit_depth: BitDepth | None, quality: float | None, sample_rate: int | None
) -> str | None:
    """Why this format/encoding combination is invalid, or ``None``."""
    if bit_depth is not None and quality is not None:
        return "bit_depth and quality are mutually exclusive; pass at most one"
    if bit_depth is not None and fmt not in PCM_FORMATS:
        return f"bit_depth applies to wav, flac and aiff, not {fmt}; drop it or change format"
    if bit_depth == "float32" and fmt == "flac":
        return "flac stores 16 or 24 bit; use bit_depth 16 or 24, or format wav for float32"
    if quality is not None and fmt not in QUALITY_FORMATS:
        return f"quality applies to ogg, opus and mp3, not {fmt}; drop it or change format"
    if fmt == "opus" and sample_rate is not None and sample_rate != OPUS_SAMPLE_RATE:
        return (
            f"opus output is always {OPUS_SAMPLE_RATE} Hz; "
            f"drop sample_rate or pass {OPUS_SAMPLE_RATE}"
        )
    if fmt == "mp3" and sample_rate is not None and sample_rate not in MP3_SAMPLE_RATES:
        rates = ", ".join(str(r) for r in MP3_SAMPLE_RATES)
        return f"mp3 supports sample rates {rates}; pass one of them"
    return None


class AudioFormatArgs(StrictModel):
    """Encoding fields shared by the single- and multi-file write arguments."""

    format: AudioFormat | None = Field(
        default=None,
        description=(
            "Output format: wav, flac, ogg (Vorbis), opus, mp3, aiff, or m4a (AAC, needs "
            "ffmpeg). Default: the explicit output's extension, else the input's format, "
            "else wav."
        ),
    )
    bit_depth: BitDepth | None = Field(
        default=None,
        description=(
            "PCM bit depth for wav/flac/aiff: 16, 24 or 'float32' (32-bit float; not flac). "
            "Default: the input's depth, else 24. Excludes quality."
        ),
    )
    quality: float | None = Field(
        default=None,
        ge=0.0,
        le=1.0,
        description=(
            "Lossy encoder setting for ogg/opus/mp3, 0..1 (soundfile compression_level, "
            "variable bit rate): 0 = best quality, 1 = smallest file. On 48 kHz stereo music, "
            "mp3 0 / 0.3 / 1 is about 192 / 120 / 55 kbit/s (no 320 kbit/s setting), ogg "
            "about 330 / 150 / 45 and opus about 510 / 360 / 13. "
            f"Default {DEFAULT_QUALITY}. Excludes bit_depth."
        ),
    )
    sample_rate: int | None = Field(
        default=None,
        ge=MIN_SAMPLE_RATE,
        le=MAX_SAMPLE_RATE,
        description=(
            "Output sample rate in Hz; the audio is resampled when it differs. Default: the "
            "input's rate. Opus is always 48000."
        ),
    )
    overwrite: bool = Field(
        default=False,
        description="Replace an existing output file. Without it an existing file is an error.",
    )
    dry_run: bool = Field(
        default=False,
        description="Report the resolved output plan and paths without processing or writing.",
    )

    @field_validator("bit_depth", mode="before")
    @classmethod
    def _integral_depth(cls, value: Any) -> Any:
        # Literal matching would accept 16.0 for 16; strict input wants the integer.
        if isinstance(value, float):
            raise ValueError("bit_depth must be the integer 16 or 24, or the string 'float32'")
        return value

    @model_validator(mode="after")
    def _check_encoding(self) -> AudioFormatArgs:
        if self.bit_depth is not None and self.quality is not None:
            raise ValueError("bit_depth and quality are mutually exclusive; pass at most one")
        if self.format is not None:
            problem = _format_problem(self.format, self.bit_depth, self.quality, self.sample_rate)
            if problem is not None:
                raise ValueError(problem)
        return self


class AudioWriteArgs(AudioFormatArgs):
    """Write arguments of a tool that produces one audio file."""

    output: str | None = Field(
        default=None,
        description=(
            "Output file path. Default: an auto-named new file '<input stem>.<tool>.<ext>' "
            "in the output directory."
        ),
    )


class MultiAudioWriteArgs(AudioFormatArgs):
    """Write arguments of a tool that produces several audio files."""

    output_dir: str | None = Field(
        default=None, description="Directory for the output files. Default: the output directory."
    )
    prefix: str | None = Field(
        default=None,
        description=(
            "File name prefix; files are named '<prefix>.<tool>.<part>.<ext>'. "
            "Default: the input's stem."
        ),
    )

    @model_validator(mode="after")
    def _check_prefix(self) -> MultiAudioWriteArgs:
        if self.prefix is not None and (
            not self.prefix.strip() or re.search(r"[/\\]", self.prefix)
        ):
            raise ValueError("prefix must be a non-empty file name part without '/' or '\\'")
        return self


@dataclass(frozen=True)
class WritePlan:
    """A fully resolved encoding: what will be written, before any path is chosen."""

    format: str
    sample_rate: int
    channels: int
    bit_depth: BitDepth | None
    quality: float | None
    tags: Mapping[str, str]
    warnings: tuple[str, ...] = ()

    def describe(self) -> dict[str, Any]:
        """JSON-able encoding parameters for dry-run responses."""
        return {
            "format": self.format,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "bit_depth": self.bit_depth,
            "quality": self.quality,
            "tags": dict(self.tags),
        }


def output_tag(tool: str, *ops: str) -> str:
    """The auto-name tag ``<tool short name>[.<op>-<op>...]`` (``audio_edit`` -> ``edit``)."""
    short = tool_short_name(tool)
    parts = [re.sub(r"[^a-z0-9]+", "-", op.lower()).strip("-") for op in ops]
    parts = [p for p in parts if p]
    return f"{short}.{'-'.join(parts)}" if parts else short


def resolve_plan(
    tool: str,
    args: AudioFormatArgs,
    *,
    sample_rate: int,
    channels: int,
    source: AudioInfo | None,
    output: str | None = None,
) -> WritePlan:
    """Resolve format, sample rate, depth and quality against the input's defaults."""
    warnings: list[str] = []
    fmt = args.format
    suffix_fmt = SUFFIX_FORMATS.get(Path(output).suffix.lower()) if output else None
    if fmt is None and output is not None:
        if suffix_fmt is None:
            raise ToolError(
                f"{tool}: cannot tell the format of output {output!r} from its extension. "
                f"Use one of {', '.join(sorted(SUFFIX_FORMATS))} or pass 'format'."
            )
        fmt = suffix_fmt
    elif fmt is not None and suffix_fmt is not None and suffix_fmt != fmt:
        raise ToolError(
            f"{tool}: output {output!r} has a .{suffix_fmt} extension but format is {fmt!r}. "
            "Make them agree."
        )
    writable = writable_formats()
    if fmt is None:
        src = source.format if source is not None else None
        if src in writable:
            fmt = src
        else:
            fmt = "wav"
            if source is not None:
                warnings.append(f"the input format ({src}) cannot be written here; wrote wav")
    explicit_rate = args.sample_rate
    problem = _format_problem(fmt, args.bit_depth, args.quality, explicit_rate)
    if problem is not None:
        raise ToolError(f"{tool}: {problem}.")
    if fmt == "m4a" and audio_io.ffmpeg_path() is None:
        raise ToolError(
            f"{tool}: m4a output needs ffmpeg, which is not on PATH. Install ffmpeg, or "
            "choose format wav, flac, ogg, opus or mp3."
        )
    if fmt not in writable:
        raise ToolError(
            f"{tool}: this host cannot write {fmt}. Choose one of {', '.join(writable)}."
        )
    if fmt == "mp3" and channels > 2:
        raise ToolError(
            f"{tool}: mp3 holds at most 2 channels and the audio has {channels}. Choose "
            "wav or flac, or downmix with audio_edit."
        )
    rate = explicit_rate or sample_rate
    if fmt == "opus":
        rate = OPUS_SAMPLE_RATE
    elif fmt == "mp3" and rate not in MP3_SAMPLE_RATES:
        rate = min((r for r in MP3_SAMPLE_RATES if r >= rate), default=MP3_SAMPLE_RATES[-1])
        warnings.append(f"mp3 cannot store {sample_rate} Hz; resampled to {rate} Hz")
    depth: BitDepth | None = None
    quality: float | None = None
    if fmt in PCM_FORMATS:
        depth = args.bit_depth
        if depth is None and source is not None:
            depth = source.bit_depth
        if depth is None or (fmt == "flac" and depth == "float32"):
            depth = DEFAULT_BIT_DEPTH
    elif fmt in QUALITY_FORMATS:
        quality = DEFAULT_QUALITY if args.quality is None else args.quality
    tags = dict(source.tags) if source is not None and fmt in TAG_FORMATS else {}
    return WritePlan(fmt, int(rate), channels, depth, quality, tags, tuple(warnings))


def tpdf_quantize(data: np.ndarray, bits: int, seed: int = 0) -> np.ndarray:
    """Quantize ``(ch, n)`` float audio to integers with TPDF dither (±1 LSB triangular).

    Returns int16 for 16 bit; for 24 bit, int32 holding the sample in the top 24 bits,
    which is how soundfile expects 24-bit integer frames.
    """
    rng = np.random.default_rng(seed)
    scale = float(2 ** (bits - 1))
    noise = rng.random(data.shape) - rng.random(data.shape)
    q = np.clip(np.round(np.asarray(data, np.float64) * scale + noise), -scale, scale - 1)
    if bits == 16:
        return q.astype(np.int16)
    return q.astype(np.int32) << (32 - bits)


def _encode_m4a(tool: str, path: Path, data: np.ndarray, sample_rate: int) -> None:
    exe = audio_io.ffmpeg_path()
    if exe is None:
        raise ToolError(
            f"{tool}: m4a output needs ffmpeg, which is not on PATH. Install ffmpeg, or choose "
            "another format."
        )
    with tempfile.TemporaryDirectory(prefix="sonare-mcp-") as tmp:
        wav = Path(tmp) / "in.wav"
        sf.write(wav, data.T, sample_rate, subtype="FLOAT")
        cmd = [exe, "-nostdin", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac"]
        cmd += ["-b:a", _M4A_BITRATE, "-f", "mp4", str(path)]
        try:
            done = subprocess.run(cmd, capture_output=True, timeout=ffmpeg_timeout(), check=False)
        except subprocess.TimeoutExpired as exc:
            raise ToolError(
                f"{tool}: ffmpeg did not finish encoding m4a within {ffmpeg_timeout():g} s. Choose "
                f"another format, or raise {FFMPEG_TIMEOUT_ENV}."
            ) from exc
    if done.returncode != 0:
        raise ToolError(
            f"{tool}: ffmpeg failed to encode m4a ({ffmpeg_reason(done)}). Choose another format."
        )


def _verify(tool: str, path: Path, plan: WritePlan, frames: int) -> None:
    if plan.format == "m4a":
        if path.stat().st_size == 0:
            raise ToolError(f"{tool}: the m4a encoder wrote an empty file. Choose another format.")
        return
    try:
        written = sf.info(str(path)).frames
    except Exception:
        written = 0
    if written <= 0 or written < frames * _TRUNCATION_FLOOR - _TRUNCATION_SLACK_FRAMES:
        raise ToolError(
            f"{tool}: the {plan.format} encoder wrote an empty or truncated file "
            f"({written} of {frames} frames; a known libsndfile issue with OGG). "
            "Write to flac or wav instead."
        )


def encode(tool: str, path: Path, channels: np.ndarray, plan: WritePlan) -> None:
    """Encode ``(ch, n)`` audio already at ``plan.sample_rate`` to ``path`` and verify it."""
    data = as_planes(channels)
    if plan.format == "m4a":
        _encode_m4a(tool, path, data, plan.sample_rate)
    else:
        container = _SF_CONTAINERS[plan.format]
        if plan.format in PCM_FORMATS:
            subtype = _PCM_SUBTYPES[plan.bit_depth]
            if plan.bit_depth == "float32":
                frames: np.ndarray = data
            else:
                frames = tpdf_quantize(data, cast(int, plan.bit_depth))
        else:
            subtype = _LOSSY_SUBTYPES[plan.format]
            frames = data
        try:
            with sf.SoundFile(
                str(path),
                "w",
                samplerate=plan.sample_rate,
                channels=data.shape[0],
                subtype=subtype,
                format=container,
                compression_level=(
                    min(plan.quality, _MP3_MAX_LEVEL)
                    if plan.format == "mp3" and plan.quality is not None
                    else plan.quality
                ),
            ) as handle:
                for key, value in plan.tags.items():
                    setattr(handle, key, value)
                interleaved = np.ascontiguousarray(frames.T)
                for start in range(0, len(interleaved), _WRITE_BLOCK_FRAMES):
                    handle.write(interleaved[start : start + _WRITE_BLOCK_FRAMES])
        except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
            raise ToolError(
                f"{tool}: writing {plan.format} failed ({exc}). Choose another format or "
                "sample rate."
            ) from exc
    _verify(tool, path, plan, data.shape[1])


def _entry(path: Path, plan: WritePlan, frames: int) -> dict[str, Any]:
    return {
        "path": str(path),
        "kind": "audio",
        "format": plan.format,
        "duration": num(frames / plan.sample_rate, 6),
        "sample_rate": plan.sample_rate,
        "channels": plan.channels,
    }


def _out_frames(frames: int, src_rate: int, plan: WritePlan) -> int:
    return math.ceil(frames * plan.sample_rate / src_rate)


def _sized_plan(
    tool: str,
    args: AudioWriteArgs,
    *,
    sample_rate: int,
    channels: int,
    frames: int,
    source: AudioInfo | None,
) -> tuple[WritePlan, int]:
    """The resolved plan and output frame count, refused when the output is over budget."""
    plan = resolve_plan(
        tool, args, sample_rate=sample_rate, channels=channels, source=source, output=args.output
    )
    out_frames = _out_frames(frames, sample_rate, plan)
    check_output_size(tool, f"the {plan.format} output", out_frames, channels, _RATE_FIX)
    return plan, out_frames


def plan_audio_output(
    tool: str,
    args: AudioWriteArgs,
    *,
    sample_rate: int,
    channels: int,
    frames: int,
    source: AudioInfo | None,
    stem: str,
    tag: str,
) -> dict[str, Any]:
    """Dry run of :func:`write_audio_output`: the file entry and plan, nothing reserved."""
    plan, out_frames = _sized_plan(
        tool, args, sample_rate=sample_rate, channels=channels, frames=frames, source=source
    )
    target = paths.resolve_output(
        tool,
        args.output,
        stem=stem,
        tag=tag,
        ext=plan.format,
        overwrite=args.overwrite,
        reserve=False,
    )
    return {
        **_entry(target.path, plan, out_frames),
        "exists": target.path.exists(),
        "plan": plan.describe(),
        "warnings": list(plan.warnings),
    }


def write_audio_output(
    tool: str,
    args: AudioWriteArgs,
    channels: np.ndarray,
    sample_rate: int,
    *,
    source: AudioInfo | None,
    stem: str,
    tag: str,
    warnings: list[str] | None = None,
) -> dict[str, Any]:
    """Write one audio file per ``args`` and return its ``files`` entry.

    ``channels`` is ``(ch, n)`` float audio at ``sample_rate``; ``source`` supplies the
    format / depth / tag defaults (``None`` for generated audio); ``tag`` comes from
    :func:`output_tag`. Plan warnings are appended to ``warnings``. With ``args.dry_run``
    this returns :func:`plan_audio_output` instead.
    """
    data = as_planes(channels)
    if args.dry_run:
        dry = plan_audio_output(
            tool,
            args,
            sample_rate=sample_rate,
            channels=data.shape[0],
            frames=data.shape[1],
            source=source,
            stem=stem,
            tag=tag,
        )
        notes = dry.pop("warnings")
        if warnings is not None:
            warnings.extend(notes)
        return dry
    plan, _ = _sized_plan(
        tool,
        args,
        sample_rate=sample_rate,
        channels=data.shape[0],
        frames=data.shape[1],
        source=source,
    )
    data = resample_channels(data, sample_rate, plan.sample_rate)
    target = paths.resolve_output(
        tool, args.output, stem=stem, tag=tag, ext=plan.format, overwrite=args.overwrite
    )
    path = paths.atomic_write(tool, target, lambda tmp: encode(tool, tmp, data, plan))
    if warnings is not None:
        warnings.extend(plan.warnings)
    return _entry(path, plan, data.shape[1])


def _multi_names(
    tool: str, args: MultiAudioWriteArgs, labels: Sequence[str], stem: str, ext: str
) -> list[str]:
    prefix = args.prefix or stem
    short = tool_short_name(tool)
    names = []
    for label in labels:
        part = re.sub(r"[^A-Za-z0-9_-]+", "-", label).strip("-") or "part"
        names.append(f"{prefix}.{short}.{part}.{ext}")
    if len(set(names)) != len(names):
        raise ToolError(f"{tool}: output part names collide ({', '.join(labels)}).")
    return names


def write_audio_outputs(
    tool: str,
    args: MultiAudioWriteArgs,
    parts: Sequence[tuple[str, np.ndarray]],
    sample_rate: int,
    *,
    source: AudioInfo | None,
    stem: str,
    warnings: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Write several audio files all-or-nothing and return their ``files`` entries.

    ``parts`` is ``(label, (ch, n) audio)`` per file; a label is ``"001"`` or a component
    name and names the file ``<prefix>.<tool short>.<label>.<ext>``. With ``args.dry_run``
    the entries are planned (with ``exists`` flags) and nothing is written.
    """
    if not parts:
        raise ToolError(f"{tool}: there is nothing to write (no output parts).")
    datas = [as_planes(d) for _, d in parts]
    plan = resolve_plan(
        tool, args, sample_rate=sample_rate, channels=datas[0].shape[0], source=source
    )
    width = datas[0].shape[0]
    total = sum(_out_frames(d.shape[1], sample_rate, plan) * d.shape[0] for d in datas) / width
    check_output_size(tool, f"the {len(datas)} {plan.format} outputs", total, width, _RATE_FIX)
    if warnings is not None:
        warnings.extend(plan.warnings)
    directory = paths.expand(tool, args.output_dir) if args.output_dir else paths.output_dir(tool)
    names = _multi_names(tool, args, [label for label, _ in parts], stem, plan.format)
    if args.dry_run:
        return [
            {
                **_entry(
                    directory / name,
                    replace(plan, channels=d.shape[0]),
                    _out_frames(d.shape[1], sample_rate, plan),
                ),
                "exists": (directory / name).exists(),
            }
            for name, d in zip(names, datas, strict=True)
        ]
    resampled = [resample_channels(d, sample_rate, plan.sample_rate) for d in datas]
    plans = [replace(plan, channels=d.shape[0]) for d in resampled]

    def writer(data: np.ndarray, part_plan: WritePlan):
        return lambda tmp: encode(tool, tmp, data, part_plan)

    written = paths.atomic_write_many(
        tool,
        directory,
        {name: writer(d, p) for name, d, p in zip(names, resampled, plans, strict=True)},
        overwrite=args.overwrite,
    )
    return [
        _entry(path, p, d.shape[1]) for path, d, p in zip(written, resampled, plans, strict=True)
    ]
