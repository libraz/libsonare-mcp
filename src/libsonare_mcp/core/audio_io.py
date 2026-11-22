"""Audio decoding, limits and buffers, and the one write path every audio-writing tool uses.

Decoding is routed by leading bytes, then by extension: WAV/MP3 go to libsonare's
decoder (every channel kept), FLAC/OGG/Opus/AIFF to soundfile, anything else to ffmpeg
on PATH when present. Decoded buffers are cached by file identity and are read-only;
analysis gets a mono downmix at the file's own sample rate (:func:`to_sonare`).

Writing goes through soundfile (m4a through ffmpeg). Format, bit depth, quality and
sample rate default to the input's; PCM is quantized with TPDF dither; text tags carry
over for WAV/FLAC/OGG/Opus/AIFF; every written file is re-opened and an empty or short
file is an error. Every function here blocks: call it through ``core.jobs.run_blocking``.
"""

from __future__ import annotations

import math
import os
import re
import shutil
import subprocess
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
import soundfile as sf
from pydantic import Field, field_validator, model_validator

from . import cache, paths
from .errors import ToolError
from .response import ABSENT, Absent, Reported, num
from .schema import DetailArgs, StrictModel, ToolContext
from .timefmt import TimeRange, check_range

MAX_FILE_BYTES = 500 * 1024 * 1024
MAX_SECONDS_ENV = "SONARE_MCP_MAX_SECONDS"
DEFAULT_MAX_SECONDS = 3600.0
MAX_HEAVY_SECONDS_ENV = "SONARE_MCP_MAX_HEAVY_SECONDS"
DEFAULT_MAX_HEAVY_SECONDS = 900.0
MAX_OUTPUT_SAMPLES_ENV = "SONARE_MCP_MAX_OUTPUT_SAMPLES"
# The default output budget is max_seconds of stereo at 96 kHz: an hour of high-resolution
# audio fits, an hour at 384 kHz (about 11 GB as float32) does not.
_BUDGET_RATE = 96000
_BUDGET_CHANNELS = 2
FFMPEG_TIMEOUT_ENV = "SONARE_MCP_FFMPEG_TIMEOUT"
DEFAULT_FFMPEG_TIMEOUT = 120.0
MIN_SAMPLE_RATE = 8000
MAX_SAMPLE_RATE = 384000

Route = Literal["libsonare", "soundfile", "ffmpeg"]
AudioFormat = Literal["wav", "flac", "ogg", "opus", "mp3", "aiff", "m4a"]
BitDepth = Literal[16, 24, "float32"]

WRITE_FORMATS: tuple[str, ...] = ("wav", "flac", "ogg", "opus", "mp3", "aiff", "m4a")
PCM_FORMATS = frozenset({"wav", "flac", "aiff"})
QUALITY_FORMATS = frozenset({"ogg", "opus", "mp3"})
TAG_FORMATS = frozenset({"wav", "flac", "ogg", "opus", "aiff"})
DEFAULT_QUALITY = 0.3
DEFAULT_BIT_DEPTH: BitDepth = 24
OPUS_SAMPLE_RATE = 48000
# The rate a tool renders or generates at when the request names none.
DEFAULT_SAMPLE_RATE = 48000
_SNIFF_BYTES = 96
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

_SONARE_FORMATS = frozenset({"wav", "mp3"})
_SOUNDFILE_FORMATS = frozenset({"flac", "ogg", "opus", "aiff"})
_SUFFIX_FORMATS = {
    ".wav": "wav",
    ".wave": "wav",
    ".mp3": "mp3",
    ".flac": "flac",
    ".ogg": "ogg",
    ".oga": "ogg",
    ".opus": "opus",
    ".aif": "aiff",
    ".aiff": "aiff",
    ".aifc": "aiff",
    ".m4a": "m4a",
}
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
_SUBTYPE_DEPTHS: dict[str, BitDepth] = {
    "PCM_S8": 16,
    "PCM_U8": 16,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": "float32",
    "FLOAT": "float32",
    "DOUBLE": "float32",
}


def _env_float(name: str, default: float) -> float:
    return float(os.environ.get(name, default))


def max_seconds() -> float:
    """Longest decodable input in seconds (``SONARE_MCP_MAX_SECONDS``)."""
    return _env_float(MAX_SECONDS_ENV, DEFAULT_MAX_SECONDS)


def max_output_samples() -> int:
    """Most samples (frames x channels) one produced buffer may hold
    (``SONARE_MCP_MAX_OUTPUT_SAMPLES``)."""
    default = max_seconds() * _BUDGET_RATE * _BUDGET_CHANNELS
    return int(_env_float(MAX_OUTPUT_SAMPLES_ENV, default))


def check_output_size(tool: str, what: str, frames: float, channels: int, fix: str) -> None:
    """Refuse an output whose size the caller controls before it is allocated.

    ``what`` names the step ("pad", "the render"); ``fix`` is the caller-side remedy, a clause
    that reads before ", or raise <env>".
    """
    count = math.ceil(frames)
    samples = count * channels
    budget = max_output_samples()
    if samples > budget:
        raise ToolError(
            f"{tool}: {what} would make {samples:,} samples ({count:,} frames x {channels} "
            f"channels), over the output budget of {budget:,}. {fix}, or raise "
            f"{MAX_OUTPUT_SAMPLES_ENV}."
        )


_RATE_FIX = "Pass a lower sample_rate or a shorter range"


def max_heavy_seconds() -> float:
    """Longest input heavy analyses accept (``SONARE_MCP_MAX_HEAVY_SECONDS``)."""
    return _env_float(MAX_HEAVY_SECONDS_ENV, DEFAULT_MAX_HEAVY_SECONDS)


def ffmpeg_timeout() -> float:
    """Seconds an ffmpeg conversion may take (``SONARE_MCP_FFMPEG_TIMEOUT``)."""
    return _env_float(FFMPEG_TIMEOUT_ENV, DEFAULT_FFMPEG_TIMEOUT)


def ffmpeg_path() -> str | None:
    """The ffmpeg executable on PATH, or ``None``."""
    return shutil.which("ffmpeg")


@dataclass(frozen=True)
class AudioInfo:
    """What a source file is: container format, encoding and text tags."""

    path: Path | None
    format: str
    subtype: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    route: Route | None = None

    @property
    def bit_depth(self) -> BitDepth | None:
        """The PCM depth the file's encoding corresponds to, ``None`` for lossy codecs."""
        return _SUBTYPE_DEPTHS.get(self.subtype or "")

    def to_json(self) -> dict[str, Any]:
        """JSON-able summary for tool responses."""
        return {
            "path": str(self.path) if self.path else None,
            "format": self.format,
            "subtype": self.subtype,
            "bit_depth": self.bit_depth,
            "tags": dict(self.tags),
        }


@dataclass(frozen=True)
class AudioBuffer:
    """Decoded audio: ``channels`` is float32 of shape ``(n_channels, frames)``, read-only.

    ``key`` is the source file's cache identity (``None`` for generated audio) and
    ``window`` the ``(start, end)`` seconds it was sliced to, if any.
    """

    channels: np.ndarray
    sample_rate: int
    info: AudioInfo
    key: cache.FileKey | None = None
    window: tuple[float, float] | None = None

    @property
    def n_channels(self) -> int:
        """Number of channels."""
        return int(self.channels.shape[0])

    @property
    def frames(self) -> int:
        """Samples per channel."""
        return int(self.channels.shape[1])

    @property
    def duration(self) -> float:
        """Length in seconds."""
        return self.frames / self.sample_rate

    def mono(self) -> np.ndarray:
        """Mean of all channels as a contiguous float32 vector."""
        return mono(self.channels)


def mono(channels: np.ndarray) -> np.ndarray:
    """Average ``(ch, n)`` channels into one contiguous float32 vector."""
    data = np.asarray(channels, dtype=np.float32)
    if data.ndim == 1:
        return np.ascontiguousarray(data)
    if data.shape[0] == 1:
        return np.ascontiguousarray(data[0])
    return np.ascontiguousarray(data.mean(axis=0, dtype=np.float64).astype(np.float32))


def interleave(channels: np.ndarray) -> Any:
    """``(channels, frames)`` planes as one frame-interleaved contiguous vector."""
    return cast(Any, np.ascontiguousarray(channels.T).reshape(-1))


def as_f32(samples: Any) -> Any:
    """``samples`` as a contiguous float32 array (no copy when it already is one)."""
    return cast(Any, np.ascontiguousarray(samples, dtype=np.float32))


def db_to_gain(db: float) -> float:
    """A level change in dB as a linear amplitude factor."""
    return float(libsonare.db_to_amplitude([db])[0])


def amplitude_db(amplitude: float) -> float:
    """An amplitude (or amplitude ratio) in dB; -inf when it is 0."""
    return 20.0 * math.log10(amplitude) if amplitude > 0 else -math.inf


def power_db(power: float) -> float:
    """A power (or power ratio) in dB; -inf when it is 0."""
    return 10.0 * math.log10(power) if power > 0 else -math.inf


def stem(buffer: AudioBuffer, fallback: str) -> str:
    """The input file's stem, or ``fallback``'s when the buffer has no file."""
    return buffer.info.path.stem if buffer.info.path is not None else Path(fallback).stem


def cached(buffer: AudioBuffer, function: str, args: dict[str, Any], compute: Any) -> Any:
    """``compute()``, cached per input file, window, function and arguments."""
    return cache.analysis_cache().get_or_compute(buffer.key, function, args, buffer.window, compute)


def sample_span_sec(record: Any, sample_rate: int) -> tuple[float, float]:
    """A note or event record's ``[onset_sample, offset_sample)`` bounds in seconds."""
    return record.onset_sample / sample_rate, record.offset_sample / sample_rate


def to_sonare(buffer: AudioBuffer) -> libsonare.Audio:
    """A libsonare ``Audio`` of the mono downmix at the buffer's own sample rate."""
    return libsonare.Audio.from_buffer(cast(Any, buffer.mono()), buffer.sample_rate)


# --- decoding ---------------------------------------------------------------------------


def _is_mp3_sync(head: bytes) -> bool:
    # MPEG audio frame sync with a non-zero layer field (ADTS AAC has layer 0).
    return len(head) >= 2 and head[0] == 0xFF and head[1] & 0xE0 == 0xE0 and head[1] & 0x06 != 0


def sniff_format(head: bytes, suffix: str) -> str:
    """Name the container from the first bytes, falling back to the extension."""
    if head[:4] in (b"RIFF", b"RF64") and head[8:12] == b"WAVE":
        return "wav"
    if head[:4] == b"fLaC":
        return "flac"
    if head[:4] == b"OggS":
        return "opus" if b"OpusHead" in head[:_SNIFF_BYTES] else "ogg"
    if head[:4] == b"FORM" and head[8:12] in (b"AIFF", b"AIFC"):
        return "aiff"
    if head[:3] == b"ID3" or _is_mp3_sync(head):
        return "mp3"
    if head[4:8] == b"ftyp":
        return "m4a"
    suffix = suffix.lower()
    return _SUFFIX_FORMATS.get(suffix, suffix.lstrip(".") or "unknown")


def decode_route(fmt: str) -> Route:
    """Which decoder reads ``fmt``."""
    if fmt in _SONARE_FORMATS:
        return "libsonare"
    if fmt in _SOUNDFILE_FORMATS:
        return "soundfile"
    return "ffmpeg"


def _cannot_read(tool: str, path: Path, why: str) -> ToolError:
    return ToolError(
        f"{tool}: cannot read {path}: {why}. Check that it is a complete audio file; "
        "re-export it as WAV or FLAC if it plays elsewhere."
    )


_UNREADABLE_CODES = (libsonare.ErrorCode.INVALID_FORMAT, libsonare.ErrorCode.DECODE_FAILED)


def _decode_libsonare(tool: str, path: Path) -> tuple[np.ndarray, int]:
    try:
        decoded = libsonare.decode_channels(path.read_bytes())
    except libsonare.SonareError as exc:
        if exc.code not in _UNREADABLE_CODES:
            raise
        raise _cannot_read(tool, path, str(exc)) from exc
    return np.asarray(decoded.channels, dtype=np.float32), int(decoded.sample_rate)


def _decode_soundfile(tool: str, path: Path) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
        raise _cannot_read(tool, path, str(exc)) from exc
    return np.ascontiguousarray(data.T), int(sr)


def _ffmpeg_reason(done: subprocess.CompletedProcess[bytes]) -> str:
    """The last line ffmpeg printed to stderr, for an error message."""
    why = done.stderr.decode("utf-8", "replace").strip().splitlines()
    return why[-1] if why else "no output"


def _decode_ffmpeg(tool: str, path: Path) -> tuple[np.ndarray, int]:
    exe = ffmpeg_path()
    if exe is None:
        raise ToolError(
            f"{tool}: {path.name} is in a format this server reads only through ffmpeg, "
            "and ffmpeg is not on PATH. Install ffmpeg, or convert the file to WAV or FLAC."
        )
    with tempfile.TemporaryDirectory(prefix="sonare-mcp-") as tmp:
        out = Path(tmp) / "decoded.wav"
        cmd = [exe, "-nostdin", "-v", "error", "-y", "-i", str(path), "-vn"]
        cmd += ["-c:a", "pcm_f32le", "-f", "wav", str(out)]
        timeout = ffmpeg_timeout()
        try:
            done = subprocess.run(cmd, capture_output=True, timeout=timeout, check=False)
        except subprocess.TimeoutExpired as exc:
            raise ToolError(
                f"{tool}: ffmpeg did not decode {path.name} within {timeout:g} s. "
                f"Convert it to WAV or FLAC first, or raise {FFMPEG_TIMEOUT_ENV}."
            ) from exc
        if done.returncode != 0 or not out.exists():
            raise _cannot_read(tool, path, f"ffmpeg failed ({_ffmpeg_reason(done)})")
        return _decode_soundfile(tool, out)


@dataclass(frozen=True)
class _Header:
    subtype: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    sample_rate: int | None = None
    frames: int | None = None


def _probe(path: Path, fmt: str) -> _Header:
    """What soundfile reads from the header; tags only for tag-carrying formats."""
    try:
        with sf.SoundFile(path) as handle:
            tags = handle.copy_metadata() if fmt in TAG_FORMATS else {}
            return _Header(
                subtype=handle.subtype,
                tags={k: v for k, v in tags.items() if isinstance(v, str) and v},
                sample_rate=int(handle.samplerate),
                frames=int(handle.frames),
            )
    except Exception:
        return _Header()


def _check_rate_and_length(tool: str, path: Path, sr: int, frames: int) -> None:
    if not MIN_SAMPLE_RATE <= sr <= MAX_SAMPLE_RATE:
        raise ToolError(
            f"{tool}: {path.name} has sample rate {sr} Hz; supported rates are "
            f"{MIN_SAMPLE_RATE}..{MAX_SAMPLE_RATE} Hz. Resample it first."
        )
    duration = frames / sr
    limit = max_seconds()
    if duration > limit:
        raise ToolError(
            f"{tool}: {path.name} is {duration:.1f} s long, over the {limit:g} s input limit. "
            f"Split the file first, or raise {MAX_SECONDS_ENV}."
        )


def _decode(tool: str, path: Path) -> AudioBuffer:
    size = path.stat().st_size
    if size == 0:
        raise _cannot_read(tool, path, "the file is empty (0 bytes)")
    if size > MAX_FILE_BYTES:
        raise ToolError(
            f"{tool}: {path.name} is {size / 2**20:.3g} MiB, over the "
            f"{MAX_FILE_BYTES / 2**20:.3g} MiB input limit. "
            "Split or compress the file first."
        )
    with path.open("rb") as handle:
        head = handle.read(_SNIFF_BYTES)
    fmt = sniff_format(head, path.suffix)
    route = decode_route(fmt)
    header = _probe(path, fmt) if route != "ffmpeg" else _Header()
    # Reject from the header first so the message names the cause, not a decoder error.
    if header.sample_rate and header.frames is not None and header.frames > 0:
        _check_rate_and_length(tool, path, header.sample_rate, header.frames)
    if route == "libsonare":
        data, sr = _decode_libsonare(tool, path)
    elif route == "soundfile":
        data, sr = _decode_soundfile(tool, path)
    else:
        data, sr = _decode_ffmpeg(tool, path)
    data = np.atleast_2d(data)
    if data.shape[1] == 0:
        raise _cannot_read(tool, path, "it contains no audio samples")
    _check_rate_and_length(tool, path, sr, data.shape[1])
    data.flags.writeable = False
    info = AudioInfo(path=path, format=fmt, subtype=header.subtype, tags=header.tags, route=route)
    return AudioBuffer(channels=data, sample_rate=sr, info=info, key=cache.file_key(path))


def load_audio(tool: str, path_str: str) -> AudioBuffer:
    """Resolve and decode an input file (through the decode cache); see module docstring.

    Raises ``ToolError`` for a missing, empty, corrupt, oversized or too long file and for
    a sample rate outside 8000..384000 Hz.
    """
    path = paths.resolve_input(tool, path_str)
    key = cache.file_key(path)
    store = cache.decode_cache()
    hit = store.get(key)
    if hit is not None:
        return hit
    buffer = _decode(tool, path)
    store.put(key, buffer, buffer.channels.nbytes)
    return buffer


def slice_range(
    tool: str,
    buffer: AudioBuffer,
    window: TimeRange | None,
    warnings: list[str] | None = None,
) -> AudioBuffer:
    """The part of ``buffer`` inside ``window`` (whole buffer for ``None``).

    An ``end_sec`` past the end is clipped and, when ``warnings`` is given, reported there;
    a ``start_sec`` past the end is rejected.
    """
    if window is None:
        return buffer
    start, end, warning = check_range(tool, window, buffer.duration)
    if warning is not None and warnings is not None:
        warnings.append(warning)
    first = round(start * buffer.sample_rate)
    last = max(first + 1, min(round(end * buffer.sample_rate), buffer.frames))
    return replace(buffer, channels=buffer.channels[:, first:last], window=(start, end))


def load_range(
    tool: str, path_str: str, window: TimeRange | None, warnings: list[str] | None = None
) -> AudioBuffer:
    """:func:`load_audio` followed by :func:`slice_range`."""
    return slice_range(tool, load_audio(tool, path_str), window, warnings)


def check_heavy(tool: str, buffer: AudioBuffer) -> None:
    """Reject audio longer than ``SONARE_MCP_MAX_HEAVY_SECONDS`` for heavy analyses."""
    limit = max_heavy_seconds()
    if buffer.duration > limit:
        raise ToolError(
            f"{tool}: the audio is {buffer.duration:.1f} s long; this operation accepts at "
            f"most {limit:g} s. Pass a 'range' of {limit:g} s or less."
        )


def require_channels(tool: str, buffer: AudioBuffer, *, allow_multichannel: bool = False) -> None:
    """Reject more than two channels unless the tool handles any channel count."""
    if buffer.n_channels > 2 and not allow_multichannel:
        raise ToolError(
            f"{tool}: the file has {buffer.n_channels} channels; this tool handles mono or "
            'stereo. Convert it first with audio_edit ops [{"op": "channels", '
            '"to": "stereo"}].'
        )


def _planes(channels: Any) -> np.ndarray:
    """``(ch, n)`` float32 planes from a vector or matrix of samples."""
    return np.atleast_2d(np.asarray(channels, dtype=np.float32))


def resample_channels(channels: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample each channel independently with libsonare (no inter-channel phase lock)."""
    data = _planes(channels)
    if src_rate == dst_rate:
        return data
    rows = [
        np.asarray(libsonare.resample(cast(Any, row), src_rate, dst_rate), np.float32)
        for row in data
    ]
    return np.stack(rows)


# --- writing ----------------------------------------------------------------------------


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


def tool_short_name(tool: str) -> str:
    """The tool name without its family prefix (``audio_edit`` -> ``edit``)."""
    return tool.split("_", 1)[-1]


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
    """Resolve format, sample rate, depth and quality against the input's defaults (§2.1)."""
    warnings: list[str] = []
    fmt = args.format
    suffix_fmt = _SUFFIX_FORMATS.get(Path(output).suffix.lower()) if output else None
    if fmt is None and output is not None:
        if suffix_fmt is None:
            raise ToolError(
                f"{tool}: cannot tell the format of output {output!r} from its extension. "
                f"Use one of {', '.join(sorted(_SUFFIX_FORMATS))} or pass 'format'."
            )
        fmt = suffix_fmt
    elif fmt is not None and suffix_fmt is not None and suffix_fmt != fmt:
        raise ToolError(
            f"{tool}: output {output!r} has a .{suffix_fmt} extension but format is {fmt!r}. "
            "Make them agree."
        )
    if fmt is None:
        src = source.format if source is not None else None
        if src in WRITE_FORMATS and (src != "m4a" or ffmpeg_path() is not None):
            fmt = src
        else:
            fmt = "wav"
            if source is not None:
                warnings.append(f"the input format ({src}) cannot be written here; wrote wav")
    explicit_rate = args.sample_rate
    problem = _format_problem(fmt, args.bit_depth, args.quality, explicit_rate)
    if problem is not None:
        raise ToolError(f"{tool}: {problem}.")
    if fmt == "m4a" and ffmpeg_path() is None:
        raise ToolError(
            f"{tool}: m4a output needs ffmpeg, which is not on PATH. Install ffmpeg, or "
            "choose format wav, flac, ogg, opus or mp3."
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
    exe = ffmpeg_path()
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
            f"{tool}: ffmpeg failed to encode m4a ({_ffmpeg_reason(done)}). Choose another format."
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
    data = _planes(channels)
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
        "duration": round(frames / plan.sample_rate, 6),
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
    """Write one audio file per ``args`` and return its §1 ``files`` entry.

    ``channels`` is ``(ch, n)`` float audio at ``sample_rate``; ``source`` supplies the
    format / depth / tag defaults (``None`` for generated audio); ``tag`` comes from
    :func:`output_tag`. Plan warnings are appended to ``warnings``. With ``args.dry_run``
    this returns :func:`plan_audio_output` instead.
    """
    data = _planes(channels)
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
    datas = [_planes(d) for _, d in parts]
    plan = resolve_plan(
        tool, args, sample_rate=sample_rate, channels=datas[0].shape[0], source=source
    )
    width = datas[0].shape[0]
    total = sum(_out_frames(d.shape[1], sample_rate, plan) * d.shape[0] for d in datas) / width
    check_output_size(tool, f"the {len(datas)} {plan.format} outputs", total, width, _RATE_FIX)
    if warnings is not None:
        warnings.extend(plan.warnings)
    directory = paths.expand(tool, args.output_dir) if args.output_dir else paths.output_dir()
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


RANGE_HELP = (
    "Analyze only this window ({start_sec, end_sec}, in seconds); times in the result stay on "
    "the file's own timeline. Omit for the whole file."
)
RANGE_HELP_CLIPPED = (
    "Analyze only this window ({start_sec, end_sec}, in seconds); an end_sec past the file "
    "length is clipped. Omit for the whole file."
)


def window_offset(buffer: AudioBuffer) -> float:
    return buffer.window[0] if buffer.window else 0.0


def window_json(buffer: AudioBuffer) -> dict[str, Reported] | Absent:
    """The analysed range on the file timeline; left out when the whole file was read."""
    if buffer.window is None:
        return ABSENT
    return {"start_sec": num(buffer.window[0], 3), "end_sec": num(buffer.window[1], 3)}


def accept_loaded(
    ctx: ToolContext, buffer: AudioBuffer, *, multichannel: bool = False, heavy: bool = False
) -> AudioBuffer:
    """Check a decoded input's channels and limits, and name the response spill after it."""
    require_channels(ctx.tool, buffer, allow_multichannel=multichannel)
    if heavy:
        check_heavy(ctx.tool, buffer)
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem
    return buffer


# --- shared by the tool modules -------------------------------------------------------------

# Tolerance, in seconds, when comparing a time with a boundary of the audio.
# A detected key, tempo or meter rated below this is reported with a low-confidence warning.
LOW_CONFIDENCE = 0.5
CONCISE_ROWS = 20
FULL_ROWS = 200

RANGE_HELP_CUT = (
    "Only process this window ({start_sec, end_sec}, in seconds); the output contains just "
    "the window. Omit for the whole file."
)


def clip_warning(
    data: np.ndarray,
    warnings: list[str],
    remedy: str = "Lower the gain or use a float32 format",
) -> None:
    """Warn when ``data`` has samples above 0 dBFS; ``remedy`` ends the sentence."""
    if float(np.max(np.abs(data), initial=0.0)) > 1.0:
        warnings.append(
            f"the output has samples above 0 dBFS; integer and lossy formats clip them. {remedy}"
        )


def input_json(buffer: AudioBuffer) -> dict[str, Any]:
    return {
        "format": buffer.info.format,
        "duration_sec": num(buffer.duration, 3),
        "sample_rate": buffer.sample_rate,
        "channel_count": buffer.n_channels,
    }


def mono_warning(tool: str, buffer: AudioBuffer, warnings: list[str]) -> None:
    if buffer.n_channels > 1:
        warnings.append(f"{tool} works on the mono downmix of the {buffer.n_channels} channels")


def limit_rows(data: dict[str, Any], args: DetailArgs) -> None:
    rows = data.get("notes")
    limit = FULL_ROWS if args.detail == "full" else CONCISE_ROWS
    if rows is not None and len(rows) > limit:
        data["notes"] = rows[:limit]
        data.setdefault("truncated", []).append(
            {"field": "notes", "returned": limit, "total": len(rows)}
        )
