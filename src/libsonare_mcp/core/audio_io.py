"""Audio decoding, limits and buffers; writing is ``core.audio_write``.

Decoding is routed by leading bytes, then by extension: WAV/MP3 go to libsonare's
decoder (every channel kept), FLAC/OGG/Opus/AIFF to soundfile, anything else to ffmpeg
on PATH when present. Decoded buffers are cached by file identity and are read-only;
analysis gets a mono downmix at the file's own sample rate (:func:`to_sonare`).

Every function here that reads a file blocks: call it through ``core.jobs.run_blocking``.
"""

from __future__ import annotations

import math
import shutil
import subprocess
import tempfile
from collections.abc import Mapping
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
import soundfile as sf

from . import cache, paths
from .errors import ToolError, env_number
from .response import ABSENT, Absent, Reported, num
from .schema import DetailArgs, ToolContext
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
BitDepth = Literal[16, 24, "float32"]

TAG_FORMATS = frozenset({"wav", "flac", "ogg", "opus", "aiff"})
# The rate a tool renders or generates at when the request names none.
DEFAULT_SAMPLE_RATE = 48000
_SNIFF_BYTES = 96

_SONARE_FORMATS = frozenset({"wav", "mp3"})
_SOUNDFILE_FORMATS = frozenset({"flac", "ogg", "opus", "aiff"})
SUFFIX_FORMATS = {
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
_SUBTYPE_DEPTHS: dict[str, BitDepth] = {
    "PCM_S8": 16,
    "PCM_U8": 16,
    "PCM_16": 16,
    "PCM_24": 24,
    "PCM_32": "float32",
    "FLOAT": "float32",
    "DOUBLE": "float32",
}


_FFMPEG_LIMIT_MARGIN_SEC = 1.0


def _env_float(name: str, default: float, minimum: float = 0.0) -> float:
    return env_number(name, default, minimum=minimum, open_bound=True)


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
    return SUFFIX_FORMATS.get(suffix, suffix.lstrip(".") or "unknown")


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


def _decode_libsonare(tool: str, path: Path) -> tuple[np.ndarray, int, dict[str, str]]:
    """Samples, rate and the container's text tags."""
    data = path.read_bytes()
    try:
        decoded = libsonare.decode_channels(data)
    except libsonare.SonareError as exc:
        if exc.code not in _UNREADABLE_CODES:
            raise
        raise _cannot_read(tool, path, str(exc)) from exc
    tags = {k: v for k, v in libsonare.read_audio_tags(data).items() if v}
    return np.asarray(decoded.channels, dtype=np.float32), int(decoded.sample_rate), tags


def _decode_soundfile(tool: str, path: Path) -> tuple[np.ndarray, int]:
    try:
        data, sr = sf.read(path, dtype="float32", always_2d=True)
    except (sf.LibsndfileError, RuntimeError, ValueError) as exc:
        raise _cannot_read(tool, path, str(exc)) from exc
    return np.ascontiguousarray(data.T), int(sr)


def ffmpeg_reason(done: subprocess.CompletedProcess[bytes]) -> str:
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
        # Decode just past the input limit so an oversized file is refused, not fully decoded.
        cmd += ["-t", f"{max_seconds() + _FFMPEG_LIMIT_MARGIN_SEC:.3f}"]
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
            raise _cannot_read(tool, path, f"ffmpeg failed ({ffmpeg_reason(done)})")
        return _decode_soundfile(tool, out)


@dataclass(frozen=True)
class _Header:
    subtype: str | None = None
    tags: Mapping[str, str] = field(default_factory=dict)
    sample_rate: int | None = None
    frames: int | None = None


def _probe(path: Path, fmt: str) -> _Header:
    """What soundfile reads from the header; tags only for tag-carrying formats.

    The libsonare route replaces these tags with the ones the library reads.
    """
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
    tags = header.tags
    if route == "libsonare":
        data, sr, tags = _decode_libsonare(tool, path)
    elif route == "soundfile":
        data, sr = _decode_soundfile(tool, path)
    else:
        data, sr = _decode_ffmpeg(tool, path)
    data = np.atleast_2d(data)
    if data.shape[1] == 0:
        raise _cannot_read(tool, path, "it contains no audio samples")
    _check_rate_and_length(tool, path, sr, data.shape[1])
    data.flags.writeable = False
    info = AudioInfo(path=path, format=fmt, subtype=header.subtype, tags=tags, route=route)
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
    # A start within half a sample of the end still keeps the last sample.
    first = min(round(start * buffer.sample_rate), buffer.frames - 1)
    last = max(first + 1, min(round(end * buffer.sample_rate), buffer.frames))
    return replace(buffer, channels=buffer.channels[:, first:last], window=(start, end))


def load_range(
    tool: str, path_str: str, window: TimeRange | None, warnings: list[str] | None = None
) -> AudioBuffer:
    """:func:`load_audio` followed by :func:`slice_range`."""
    return slice_range(tool, load_audio(tool, path_str), window, warnings)


def check_heavy(tool: str, buffer: AudioBuffer, *, seconds: float | None = None) -> None:
    """Reject audio longer than ``SONARE_MCP_MAX_HEAVY_SECONDS`` for heavy analyses.

    ``seconds`` is the audio processed from the file start through the end of the range, for
    an operation that also processes the lead-in before the range.
    """
    limit = max_heavy_seconds()
    if seconds is None and buffer.duration > limit:
        raise ToolError(
            f"{tool}: the audio is {buffer.duration:.1f} s long; this operation accepts at "
            f"most {limit:g} s. Pass a 'range' of {limit:g} s or less."
        )
    if seconds is not None and seconds > limit:
        raise ToolError(
            f"{tool}: the range ends {seconds:.1f} s into the file and this operation processes "
            f"everything before it; it accepts at most {limit:g} s. Pass a 'range' that ends at "
            f"{limit:g} s or earlier."
        )


def require_channels(tool: str, buffer: AudioBuffer, *, allow_multichannel: bool = False) -> None:
    """Reject more than two channels unless the tool handles any channel count."""
    if buffer.n_channels > 2 and not allow_multichannel:
        raise ToolError(
            f"{tool}: the file has {buffer.n_channels} channels; this tool handles mono or "
            'stereo. Convert it first with audio_edit ops [{"op": "channels", '
            '"to": "stereo"}].'
        )


def as_planes(channels: Any) -> np.ndarray:
    """``(ch, n)`` float32 planes from a vector or matrix of samples."""
    return np.atleast_2d(np.asarray(channels, dtype=np.float32))


def resample_channels(channels: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Resample each channel independently with libsonare (no inter-channel phase lock)."""
    data = as_planes(channels)
    if src_rate == dst_rate:
        return data
    rows = [
        np.asarray(libsonare.resample(cast(Any, row), src_rate, dst_rate), np.float32)
        for row in data
    ]
    return np.stack(rows)


def tool_short_name(tool: str) -> str:
    """The tool name without its family prefix (``audio_edit`` -> ``edit``)."""
    return tool.split("_", 1)[-1]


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
