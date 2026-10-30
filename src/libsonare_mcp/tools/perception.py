"""Seeing tools: audio_visualize and midi_visualize (#11-#12), both read-only.

Both return one PNG drawn by ``core.render`` plus the numbers the picture shows (axis
ranges, value range, seconds or beats per pixel) so exact values come from the numeric
tools. audio_visualize analyses the mono downmix at the file's own sample rate; the
spectrogram resamples linear STFT rows onto log-spaced rows (area-weighted, in dB) so the
bass is readable, and mel rows are HTK mel as ``render`` expects. Long audio is sampled
with a larger hop so a matrix never exceeds ``MAX_FRAMES`` columns. ``save`` writes the PNG
as a new file in the output directory.
"""

from __future__ import annotations

import math
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field

from ..core import audio_io, cache, jobs, paths, render
from ..core.catalog import cantus
from ..core.errors import ToolError, is_library_error
from ..core.schema import Fixtures, StrictModel, ToolContext, ToolDef, ToolResult
from ..core.score import (
    SOURCE_HELP,
    Score,
    beats_to_seconds,
    load_source,
    select_tracks,
    timeline_to_json,
)
from ..core.timefmt import TimeRange, format_time

VISUALIZE = "audio_visualize"
MIDI_VISUALIZE = "midi_visualize"

N_FFT = 2048
# Most spectral frames (matrix columns) analysed per call; longer audio gets a larger hop.
MAX_FRAMES = 4000
SIMILARITY_FRAMES = 1500
MIN_SECONDS = 0.1
TEMPOGRAM_MAX_SECONDS = 120.0
TEMPOGRAM_WIN = 384
TEMPO_BPM = (30.0, 300.0)
LOG_ROWS = 384
LOG_FMIN_HZ = 30.0
MEL_BINS = 128
MEL_FMIN_HZ = 20.0
CQT_FMIN_HZ = 32.70319566257483
CQT_BINS_PER_OCTAVE = 36
CQT_MAX_BINS = 252
MOMENTARY_SECONDS = 0.4
SHORT_TERM_SECONDS = 3.0
METER_HOP_SECONDS = 0.1
MAX_BAR_LINES = 20000

AudioKind = Literal[
    "waveform",
    "spectrogram",
    "mel",
    "cqt",
    "chroma",
    "pitch",
    "loudness",
    "tempogram",
    "self_similarity",
    "onsets",
]
HEAVY_KINDS = ("cqt", "pitch", "self_similarity")

# The numeric tools that give the exact values behind each picture.
_NEXT = {
    "waveform": "audio_info (peak, RMS, clipping)",
    "spectrogram": "audio_features or audio_diagnose",
    "mel": "audio_features",
    "cqt": "audio_pitch or audio_analyze",
    "chroma": "audio_analyze (key, chords)",
    "pitch": "audio_pitch",
    "loudness": "audio_loudness",
    "tempogram": "audio_analyze (tempo)",
    "self_similarity": "audio_analyze (sections)",
    "onsets": "audio_analyze (aspect onsets)",
}
_LABEL = {
    "mel": "mel spectrogram",
    "cqt": "constant-Q transform",
    "self_similarity": "self-similarity matrix",
    "onsets": "onset strength",
}


def _vec(samples: np.ndarray) -> Any:
    return cast(Any, np.ascontiguousarray(samples, dtype=np.float32))


def _hms(seconds: float) -> str:
    return format_time(seconds)


def _draw(tool: str, fn: Callable[..., tuple[bytes, dict[str, Any]]], *a: Any, **k: Any):
    """Call a render function, prefixing its errors with the tool name."""
    try:
        return fn(*a, **k)
    except ToolError as exc:
        raise ToolError(f"{tool}: {exc}") from exc


def _save_png(tool: str, stem: str, tag: str, png: bytes) -> dict[str, Any]:
    """Write the PNG as a new auto-named file in the output directory."""
    target = paths.resolve_output(tool, None, stem=stem, tag=tag, ext="png", overwrite=False)

    def write(path: Any) -> None:
        path.write_bytes(png)

    try:
        path = paths.atomic_write(tool, target, write)
    except OSError as exc:
        raise ToolError(
            f"{tool}: cannot write the image ({exc.strerror}). Set SONARE_MCP_OUTPUT_DIR to a "
            "writable directory or pass save: false."
        ) from exc
    return {"path": str(path), "kind": "image", "format": "png", "bytes": len(png)}


_WIDTH_FIELD: Any = Field(
    default=render.DEFAULT_WIDTH,
    ge=render.MIN_WIDTH,
    le=render.MAX_SIDE,
    description=f"Image width in pixels ({render.MIN_WIDTH}-{render.MAX_SIDE}, default 1200).",
)
_HEIGHT_FIELD: Any = Field(
    default=render.DEFAULT_HEIGHT,
    ge=render.MIN_HEIGHT,
    le=render.MAX_SIDE,
    description=f"Image height in pixels ({render.MIN_HEIGHT}-{render.MAX_SIDE}, default 480).",
)
_SAVE_FIELD: Any = Field(
    default=False,
    description="Also write the PNG as a new file in the output directory (path in 'files').",
)


# --- #11 audio_visualize ----------------------------------------------------------------


class VisualizeArgs(StrictModel):
    path: str = Field(description="Audio file to draw.")
    kind: AudioKind = Field(
        description=(
            "What to draw: waveform (amplitude), spectrogram (log-frequency dB), mel (mel "
            "spectrogram), cqt (constant-Q, note axis), chroma (12 pitch classes), pitch "
            "(f0 curve), loudness (momentary and short-term LUFS), tempogram (tempo over "
            "time), self_similarity (time-by-time chroma similarity), onsets (onset "
            "strength with detected onsets marked)."
        )
    )
    range: TimeRange | None = Field(
        default=None,
        description="Draw only this window ({start, end}, seconds or 'm:ss'). Omit for the "
        "whole file; a window of a few seconds to a minute reads best.",
    )
    width: int = _WIDTH_FIELD
    height: int = _HEIGHT_FIELD
    save: bool = _SAVE_FIELD


def _base_hop(sr: int) -> int:
    """About 11.6 ms, a multiple of 64 samples."""
    return max(128, round(sr * 0.0116 / 64) * 64)


def _hop(n: int, sr: int, max_frames: int = MAX_FRAMES) -> int:
    return max(_base_hop(sr), math.ceil(n / max_frames))


class _View:
    """One audio window being drawn: the mono samples and the labels that go with it."""

    def __init__(self, buffer: audio_io.AudioBuffer, args: VisualizeArgs, name: str) -> None:
        self.buffer = buffer
        self.args = args
        self.sr = buffer.sample_rate
        self.t0 = buffer.window[0] if buffer.window else 0.0
        self.t1 = self.t0 + buffer.duration
        self.name = name
        self.warnings: list[str] = []
        self.mono = buffer.mono()

    @property
    def span(self) -> tuple[float, float]:
        return (self.t0, self.t1)

    def title(self, what: str) -> str:
        return f"{self.name}  {what}  {_hms(self.t0)}-{_hms(self.t1)}  {self.sr} Hz"

    def cached(self, function: str, params: dict[str, Any], compute: Callable[[], Any]) -> Any:
        return cache.analysis_cache().get_or_compute(
            self.buffer.key, f"audio_visualize.{function}", params, self.buffer.window, compute
        )

    def hop(self, max_frames: int = MAX_FRAMES) -> int:
        hop = _hop(self.mono.size, self.sr, max_frames)
        if hop > 2 * N_FFT:
            self.warnings.append(
                f"The audio is long, so spectral frames of {N_FFT} samples are taken every "
                f"{hop / self.sr * 1000:.0f} ms and about {N_FFT / hop:.0%} of it is analysed. "
                "Pass a shorter 'range' to see all of it."
            )
        return hop

    def draw(self, fn: Callable[..., tuple[bytes, dict[str, Any]]], *a: Any, **k: Any):
        return _draw(VISUALIZE, fn, *a, width=self.args.width, height=self.args.height, **k)


def _stft_db(view: _View, hop: int) -> np.ndarray:
    def compute() -> np.ndarray:
        rows, cols, flat = libsonare.stft_db(_vec(view.mono), view.sr, N_FFT, hop)
        return np.asarray(flat, dtype=np.float32).reshape(rows, cols)

    return view.cached("stft_db", {"hop": hop}, compute)


def log_rows(db: np.ndarray, sr: int, lo: float, hi: float, rows: int) -> np.ndarray:
    """Resample linear STFT rows (bin k at k*sr/N_FFT Hz) onto ``rows`` log-spaced rows.

    Each output row averages, in dB, the bins its frequency interval overlaps, weighted by
    the overlap, so narrow low-frequency rows reuse one bin and wide high rows pool many.
    """
    edges = lo * (hi / lo) ** np.linspace(0.0, 1.0, rows + 1)
    u = edges * N_FFT / sr
    k = np.arange(db.shape[0], dtype=np.float64)
    top = np.minimum(u[1:, None], k[None, :] + 0.5)
    bottom = np.maximum(u[:-1, None], k[None, :] - 0.5)
    weights = np.clip(top - bottom, 0.0, None)
    weights /= weights.sum(axis=1, keepdims=True)
    return (weights.astype(np.float32) @ db).astype(np.float32)


def _waveform(view: _View) -> tuple[bytes, dict[str, Any], str]:
    png, meta = view.draw(
        render.waveform,
        view.buffer.channels,
        view.sr,
        view.t0,
        title=view.title("waveform"),
    )
    return png, meta, f"peak {meta['peak']:.3f}, {meta['channels']} channel(s)"


def _spectrogram(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    db = _stft_db(view, hop)
    hi = view.sr / 2
    rows = log_rows(db, view.sr, LOG_FMIN_HZ, hi, LOG_ROWS)
    axis = render.YAxis("hz_log", LOG_FMIN_HZ, hi, "frequency (Hz, log scale)")
    png, meta = view.draw(
        render.heatmap,
        rows,
        x_range=view.span,
        y_axis=axis,
        title=view.title(f"spectrogram (n_fft {N_FFT}, hop {hop})"),
    )
    meta["analysis"] = {"n_fft": N_FFT, "hop": hop, "rows": "log-spaced from linear STFT bins"}
    return png, meta, f"{LOG_FMIN_HZ:g} Hz-{hi / 1000:g} kHz on a log axis"


def _mel(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    hi = view.sr / 2

    def compute() -> np.ndarray:
        res = libsonare.mel_spectrogram(
            _vec(view.mono), view.sr, N_FFT, hop, MEL_BINS, MEL_FMIN_HZ, hi, True
        )
        return np.asarray(res.db, dtype=np.float32).reshape(res.n_mels, res.n_frames)

    db = view.cached("mel", {"hop": hop}, compute)
    axis = render.YAxis("mel", MEL_FMIN_HZ, hi, "frequency (Hz, mel scale)")
    png, meta = view.draw(
        render.heatmap,
        db,
        x_range=view.span,
        y_axis=axis,
        title=view.title(f"mel spectrogram ({MEL_BINS} bands, hop {hop})"),
    )
    meta["analysis"] = {"n_fft": N_FFT, "hop": hop, "n_mels": MEL_BINS}
    return png, meta, f"{MEL_BINS} HTK mel bands, {MEL_FMIN_HZ:g} Hz-{hi / 1000:g} kHz"


def _cqt(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    ceiling = view.sr / 2 * 0.95
    bins = min(CQT_MAX_BINS, int(CQT_BINS_PER_OCTAVE * math.log2(ceiling / CQT_FMIN_HZ)) + 1)
    if bins < CQT_BINS_PER_OCTAVE:
        raise ToolError(
            f"{VISUALIZE}: sample rate {view.sr} Hz is too low for a constant-Q view. "
            "Use kind spectrogram or mel."
        )

    def compute() -> tuple[np.ndarray, list[float]]:
        res = libsonare.cqt(_vec(view.mono), view.sr, hop, CQT_FMIN_HZ, bins, CQT_BINS_PER_OCTAVE)
        mag = np.asarray(res.magnitude, dtype=np.float32).reshape(res.n_bins, res.n_frames)
        return 20.0 * np.log10(np.maximum(mag, 1e-6)), list(res.frequencies)

    db, freqs = view.cached("cqt", {"hop": hop, "bins": bins}, compute)
    axis = render.YAxis("notes", float(freqs[0]), float(freqs[-1]), "pitch (log frequency)")
    png, meta = view.draw(
        render.heatmap,
        db,
        x_range=view.span,
        y_axis=axis,
        title=view.title(f"constant-Q ({CQT_BINS_PER_OCTAVE} bins/octave, hop {hop})"),
    )
    meta["analysis"] = {"hop": hop, "bins": bins, "bins_per_octave": CQT_BINS_PER_OCTAVE}
    return png, meta, f"{freqs[0]:.1f}-{freqs[-1]:.0f} Hz, {bins} bins"


def _chroma_features(view: _View, hop: int) -> np.ndarray:
    def compute() -> np.ndarray:
        res = libsonare.chroma(_vec(view.mono), view.sr, N_FFT, hop)
        return np.asarray(res.features, dtype=np.float32).reshape(res.n_chroma, res.n_frames)

    return view.cached("chroma", {"hop": hop}, compute)


def _chroma(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    feats = _chroma_features(view, hop)
    top = max(float(feats.max()), 1e-6)
    png, meta = view.draw(
        render.heatmap,
        feats,
        x_range=view.span,
        y_axis=render.YAxis("pitch_class", label="pitch class"),
        title=view.title(f"chroma (hop {hop})"),
        value_range=(0.0, top),
        value_label="energy",
    )
    meta["analysis"] = {"n_fft": N_FFT, "hop": hop}
    return png, meta, "12 pitch classes, C at the bottom"


def _pitch(view: _View) -> tuple[bytes, dict[str, Any], str]:
    audio_io.check_heavy(VISUALIZE, view.buffer)
    hop = view.hop()

    def compute() -> tuple[np.ndarray, np.ndarray]:
        res = libsonare.pitch_pyin(_vec(view.mono), view.sr, N_FFT, hop)
        return np.asarray(res.f0, dtype=np.float64), np.asarray(res.voiced_flag, dtype=bool)

    f0, voiced = view.cached("pitch", {"hop": hop}, compute)
    ok = voiced & np.isfinite(f0) & (f0 > 0)
    if int(ok.sum()) < 2:
        raise ToolError(
            f"{VISUALIZE}: no pitched (voiced) frames were found in this window. Pick a window "
            "with a sung or played melody, or use kind chroma or spectrogram for polyphonic "
            "or noisy material."
        )
    t = view.t0 + np.arange(f0.size) * hop / view.sr
    png, meta = view.draw(
        render.curves,
        t,
        {"f0 (Hz)": np.where(ok, f0, np.nan)},
        y_label="fundamental frequency",
        title=view.title(f"pitch (pYIN, hop {hop})"),
        x_range=view.span,
        y_scale="notes",
    )
    meta["analysis"] = {"hop": hop, "voiced_share": round(float(ok.mean()), 3)}
    return png, meta, f"{float(ok.mean()):.0%} of frames pitched"


def _loudness(view: _View) -> tuple[bytes, dict[str, Any], str]:
    if view.buffer.duration < MOMENTARY_SECONDS:
        raise ToolError(
            f"{VISUALIZE}: loudness needs at least {MOMENTARY_SECONDS:g} s of audio "
            f"(received {view.buffer.duration:.2f} s). Pass a longer 'range'."
        )
    channels = view.buffer.channels

    def compute() -> tuple[np.ndarray, np.ndarray]:
        inter = _vec(channels.T.reshape(-1))
        momentary, short = libsonare.lufs_series_interleaved(inter, channels.shape[0], view.sr)
        return np.asarray(momentary, dtype=np.float64), np.asarray(short, dtype=np.float64)

    momentary, short = view.cached("loudness", {}, compute)
    # curves() takes one time base, so resample each series onto the momentary grid.
    grid = view.t0 + np.arange(momentary.size) * METER_HOP_SECONDS + MOMENTARY_SECONDS / 2
    aligned: dict[str, np.ndarray] = {}
    for label, values, window in (
        ("short-term (3 s)", short, SHORT_TERM_SECONDS),
        ("momentary (400 ms)", momentary, MOMENTARY_SECONDS),
    ):
        if values.size == 0:
            continue
        own = view.t0 + np.arange(values.size) * METER_HOP_SECONDS + window / 2
        vals = np.where(np.isfinite(values), values, np.nan)
        out = np.full(grid.size, np.nan)
        idx = np.round((grid - own[0]) / METER_HOP_SECONDS).astype(int)
        inside = (idx >= 0) & (idx < vals.size)
        out[inside] = vals[idx[inside]]
        aligned[label] = out
    finite = np.concatenate([a[np.isfinite(a)] for a in aligned.values()])
    if finite.size == 0:
        raise ToolError(f"{VISUALIZE}: the window is digital silence. Pass a window with sound.")
    png, meta = view.draw(
        render.curves,
        grid,
        aligned,
        y_label="LUFS",
        title=view.title("loudness"),
        x_range=view.span,
    )
    meta["analysis"] = {
        "momentary_blocks": int(momentary.size),
        "short_term_blocks": int(short.size),
    }
    return png, meta, f"{float(finite.min()):.1f} to {float(finite.max()):.1f} LUFS"


def _tempogram(view: _View) -> tuple[bytes, dict[str, Any], str]:
    if view.buffer.duration > TEMPOGRAM_MAX_SECONDS:
        raise ToolError(
            f"{VISUALIZE}: the tempogram needs a window of at most {TEMPOGRAM_MAX_SECONDS:g} s "
            f"(received {view.buffer.duration:.1f} s). Pass a 'range' of that length or less."
        )
    hop = _base_hop(view.sr)

    def compute() -> np.ndarray:
        env = libsonare.onset_envelope(_vec(view.mono), view.sr, N_FFT, hop, MEL_BINS)
        cols, flat = libsonare.tempogram(env, view.sr, hop, TEMPOGRAM_WIN)
        return np.asarray(flat, dtype=np.float32).reshape(-1, cols)

    lags = view.cached("tempogram", {"hop": hop}, compute)
    # Rows are autocorrelation lags in frames; re-sample them onto linear BPM rows.
    bpm = np.arange(TEMPO_BPM[0], TEMPO_BPM[1] + 1.0)
    lag = np.clip(60.0 * view.sr / (hop * bpm), 0.0, lags.shape[0] - 1.001)
    i0 = np.floor(lag).astype(int)
    frac = (lag - i0).astype(np.float32)[:, None]
    rows = lags[i0] * (1 - frac) + lags[i0 + 1] * frac
    png, meta = view.draw(
        render.heatmap,
        rows,
        x_range=view.span,
        y_axis=render.YAxis("linear", TEMPO_BPM[0], TEMPO_BPM[1], "tempo (BPM)"),
        title=view.title(f"tempogram (autocorrelation, hop {hop})"),
        value_range=(0.0, 1.0),
        value_label="strength",
    )
    meta["analysis"] = {"hop": hop, "lag_window_frames": TEMPOGRAM_WIN}
    return png, meta, f"{TEMPO_BPM[0]:g}-{TEMPO_BPM[1]:g} BPM"


def _self_similarity(view: _View) -> tuple[bytes, dict[str, Any], str]:
    audio_io.check_heavy(VISUALIZE, view.buffer)
    hop = view.hop(SIMILARITY_FRAMES)
    feats = _chroma_features(view, hop)

    def compute() -> np.ndarray:
        res = libsonare.recurrence_matrix(
            cast(Any, feats.reshape(-1)),
            feats.shape[0],
            feats.shape[1],
            k=max(1, feats.shape[1] // 4),
            metric="cosine",
            mode="affinity",
            sym=True,
        )
        matrix = np.asarray(res.values, dtype=np.float32).reshape(res.rows, res.cols)
        np.fill_diagonal(matrix, 1.0)
        return matrix

    matrix = view.cached("recurrence", {"hop": hop}, compute)
    png, meta = view.draw(
        render.square_matrix,
        matrix,
        x_range=view.span,
        title=view.title(f"self-similarity of chroma (hop {hop})"),
    )
    meta["analysis"] = {"hop": hop, "features": "chroma", "frames": int(matrix.shape[0])}
    return png, meta, f"{matrix.shape[0]} x {matrix.shape[1]} frames"


def _onsets(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()

    def compute() -> tuple[np.ndarray, np.ndarray]:
        x = _vec(view.mono)
        env = libsonare.onset_envelope(x, view.sr, N_FFT, hop, MEL_BINS)
        found = libsonare.detect_onsets(x, view.sr, n_fft=N_FFT, hop_length=hop)
        return np.asarray(env, dtype=np.float64), np.asarray(found, dtype=np.float64)

    env, found = view.cached("onsets", {"hop": hop}, compute)
    t = view.t0 + np.arange(env.size) * hop / view.sr
    png, meta = view.draw(
        render.curves,
        t,
        {"onset strength": env},
        y_label="onset strength",
        title=view.title(f"onsets (hop {hop})"),
        x_range=view.span,
        markers=view.t0 + found,
    )
    meta["analysis"] = {"hop": hop, "onsets": int(found.size)}
    return png, meta, f"{found.size} onsets marked"


_KINDS: dict[str, Callable[[_View], tuple[bytes, dict[str, Any], str]]] = {
    "waveform": _waveform,
    "spectrogram": _spectrogram,
    "mel": _mel,
    "cqt": _cqt,
    "chroma": _chroma,
    "pitch": _pitch,
    "loudness": _loudness,
    "tempogram": _tempogram,
    "self_similarity": _self_similarity,
    "onsets": _onsets,
}


def _image_note(meta: dict[str, Any]) -> str:
    image = meta["image"]
    note = f"{image['width']}x{image['height']} PNG"
    if image["reduced_to_fit_size_limit"]:
        note += " (reduced to fit the size limit)"
    return note


async def _visualize(args: VisualizeArgs, ctx: ToolContext) -> ToolResult:
    buffer = await jobs.run_blocking(audio_io.load_range, ctx.tool, args.path, args.range, ctx=ctx)
    audio_io.require_channels(ctx.tool, buffer)
    name = buffer.info.path.name if buffer.info.path is not None else "audio"
    ctx.stem = buffer.info.path.stem if buffer.info.path is not None else "audio"
    if args.kind in HEAVY_KINDS:
        audio_io.check_heavy(ctx.tool, buffer)
    if args.kind != "waveform" and buffer.duration < MIN_SECONDS:
        raise ToolError(
            f"{ctx.tool}: the window is {buffer.duration * 1000:.0f} ms long; {args.kind} needs "
            f"at least {MIN_SECONDS * 1000:.0f} ms. Pass a longer 'range' or kind waveform."
        )
    view = _View(buffer, args, name)
    await ctx.progress(0.1, f"drawing {args.kind}")
    png, meta, detail = await jobs.run_blocking(_KINDS[args.kind], view, ctx=ctx)
    await ctx.progress(0.9, "encoding")

    files: list[dict[str, Any]] = []
    if args.save:
        files.append(_save_png(ctx.tool, ctx.stem, audio_io.output_tag(ctx.tool, args.kind), png))
    where = f"{_hms(view.t0)}-{_hms(view.t1)}"
    shown = _LABEL.get(args.kind, args.kind)
    data: dict[str, Any] = {
        "summary": (
            f"Drew the {shown} of {name} ({where}, {detail}; {_image_note(meta)}, "
            f"{meta.get('seconds_per_pixel', 0):g} s per pixel). This is a picture: get exact "
            f"values from {_NEXT[args.kind]}."
        ),
        "kind": args.kind,
        "sample_rate": buffer.sample_rate,
        "window": {"start": round(view.t0, 3), "end": round(view.t1, 3)},
        "view": meta,
    }
    if files:
        data["files"] = files
    data["warnings"] = view.warnings
    return ToolResult(data, image=png)


def _visualize_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.song_3min), "kind": "spectrogram", "width": 1400, "height": 1400}


# --- #12 midi_visualize -----------------------------------------------------------------


class MidiBeatRange(StrictModel):
    start_beat: float = Field(
        ge=0, allow_inf_nan=False, description="Window start in quarter-note beats."
    )
    end_beat: float = Field(
        gt=0,
        allow_inf_nan=False,
        description="Window end in quarter-note beats; must be after start_beat.",
    )


class MidiVisualizeArgs(StrictModel):
    source: str | dict[str, Any] | list[dict[str, Any]] = Field(description=SOURCE_HELP)
    range_beats: MidiBeatRange | None = Field(
        default=None,
        description="Draw only this beat window ({start_beat, end_beat}). Omit for the whole "
        "piece; a few bars to a few dozen bars read best.",
    )
    tracks: list[str | int] | None = Field(
        default=None,
        min_length=1,
        description="Track names or 0-based indices to draw (default: every track).",
    )
    show_chords: bool = Field(
        default=True,
        description="Draw a chord strip above the roll: the score's own chords, else chords "
        "read from the drawn tracks' notes.",
    )
    width: int = _WIDTH_FIELD
    height: int = _HEIGHT_FIELD
    save: bool = _SAVE_FIELD


def bar_lines(score: Score, end: float) -> list[float] | None:
    """Beat positions of bar starts up to ``end`` from the time signatures (None if too many)."""
    sigs = score.time_signatures
    out: list[float] = []
    for k, sig in enumerate(sigs):
        stop = min(sigs[k + 1].start_beat if k + 1 < len(sigs) else math.inf, end + 1e-9)
        bar = sig.numerator * 4.0 / sig.denominator
        count = math.ceil((stop - sig.start_beat) / bar - 1e-9)
        if len(out) + count > MAX_BAR_LINES:
            return None
        out.extend(sig.start_beat + i * bar for i in range(max(count, 0)))
    return out


def _detect_chords(score: Score, picked: list[int], warnings: list[str]) -> list[render.Chord]:
    rows = sorted(
        (
            {
                "pitch": n.pitch,
                "startBeat": n.start_beat,
                "durationBeat": n.duration_beat,
                "velocity": n.velocity,
            }
            for i in picked
            if not score.tracks[i].is_drum
            for n in score.tracks[i].notes
        ),
        key=lambda r: (r["startBeat"], r["pitch"]),
    )
    if not rows:
        return []
    first = score.time_signatures[0]
    try:
        found = cantus().chord_timeline_from_notes(
            rows, ts=f"{first.numerator}/{first.denominator}"
        )
    except Exception as exc:
        if not is_library_error(exc):
            raise
        warnings.append(f"Chords could not be read from the notes ({exc}); none are drawn.")
        return []
    return [(s["symbol"], s["startBeat"], s["endBeat"]) for s in timeline_to_json(found)]


_CHORD_FROM = {"score": "from the score", "detected": "read from the notes"}


def _stem_of(source: Any) -> str:
    return Path(source).stem if isinstance(source, str) and source else "score"


def _roll(
    args: MidiVisualizeArgs, score: Score, picked: list[int]
) -> tuple[bytes, dict[str, Any], list[str]]:
    warnings: list[str] = []
    notes: list[render.Note] = [
        (n.pitch, n.start_beat, n.duration_beat, n.velocity, i)
        for i in picked
        for n in score.tracks[i].notes
    ]
    if not notes:
        raise ToolError(
            f"{MIDI_VISUALIZE}: the selected tracks have no notes. Pass a source with notes or "
            "other 'tracks'."
        )
    window = (args.range_beats.start_beat, args.range_beats.end_beat) if args.range_beats else None
    end = window[1] if window else max(n[1] + n[2] for n in notes)
    chords: list[render.Chord] | None = None
    chord_source: str | None = None
    if args.show_chords:
        if score.chords:
            chords = [(c.symbol, c.start_beat, c.end_beat) for c in score.chords]
            chord_source = "score"
        else:
            chords = _detect_chords(score, picked, warnings)
            chord_source = "detected" if chords else None
    bars = bar_lines(score, end)
    if bars is None:
        warnings.append("Too many bars to mark; the axis is in beats.")
    png, meta = _draw(
        MIDI_VISUALIZE,
        render.piano_roll,
        notes,
        title=f"piano roll  {len(picked)} track(s)  {score.key or ''}".rstrip(),
        beat_range=window,
        chords=chords or None,
        bar_lines=bars,
        track_names=[t.name for t in score.tracks],
        width=args.width,
        height=args.height,
    )
    meta["chords_source"] = chord_source
    return png, meta, warnings


async def _midi_visualize(args: MidiVisualizeArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem_of(args.source)
    score = await jobs.run_blocking(load_source, ctx.tool, args.source, ctx=ctx)
    picked = select_tracks(ctx.tool, score, args.tracks)
    await ctx.progress(0.2, "drawing piano roll")
    png, meta, warnings = await jobs.run_blocking(_roll, args, score, picked, ctx=ctx)
    files: list[dict[str, Any]] = []
    if args.save:
        files.append(_save_png(ctx.tool, ctx.stem, audio_io.output_tag(ctx.tool), png))
    b0, b1 = meta["beat_range"]
    seconds = beats_to_seconds(score.tempo, np.array([b0, b1], dtype=np.float64))
    chords = (
        f"{meta['chords_drawn']} chord(s) {_CHORD_FROM[meta['chords_source']]}"
        if meta["chords_source"]
        else "no chords"
    )
    data: dict[str, Any] = {
        "summary": (
            f"Drew a piano roll of {meta['notes_drawn']} notes in beats {b0:g}-{b1:g} "
            f"({seconds[0]:.2f}-{seconds[1]:.2f} s), pitches {meta['pitch_range'][0]}-"
            f"{meta['pitch_range'][1]}, {chords}; "
            f"{_image_note(meta)}. This is a picture: get exact notes from midi_read and "
            "harmony from theory_analyze."
        ),
        "tracks": [
            {"index": i, "name": score.tracks[i].name, "drawn": i in meta["tracks"]} for i in picked
        ],
        "beat_range_seconds": [round(float(seconds[0]), 4), round(float(seconds[1]), 4)],
        "view": meta,
    }
    if files:
        data["files"] = files
    data["warnings"] = warnings
    return ToolResult(data, image=png)


def _midi_probe(fx: Fixtures) -> dict[str, Any]:
    return {"source": str(fx.smf_two_tracks), "width": 1400, "height": 1400, "save": True}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=VISUALIZE,
            title="Draw audio as an image",
            description=(
                "Draws an audio file as a PNG you can look at: waveform, spectrogram, mel "
                "spectrogram, constant-Q (cqt), chroma, pitch curve, loudness over time, "
                "tempogram, self-similarity (song structure) or onset strength. The reply "
                "also carries the axis ranges, dB range and seconds per pixel, and 'save' "
                "keeps the PNG as a file. Use it to see what a recording looks like, spot "
                "clipping, noise, band limits, repeated sections or rhythm. Do not use it "
                "for exact numbers (audio_info, audio_analyze, audio_loudness, audio_pitch, "
                "audio_features) or for notes in a MIDI file (midi_visualize). "
                'Example: {"path": "song.wav", "kind": "spectrogram", '
                '"range": {"start": 0, "end": 30}}.'
            ),
            input_model=VisualizeArgs,
            handler=_visualize,
            read_only=True,
            truncatable=(),
            budget_probe=_visualize_probe,
        ),
        ToolDef(
            name=MIDI_VISUALIZE,
            title="Draw MIDI as a piano roll",
            description=(
                "Draws a MIDI file, score JSON or note list as a piano-roll PNG: notes as "
                "rectangles (pitch up, beats right) coloured per track and shaded by "
                "velocity, bar lines from the time signatures and an optional chord strip. "
                "The reply carries the beat and pitch ranges drawn, and 'save' keeps the PNG "
                "as a file. Use it to look at an arrangement, a generated part or an edit. "
                "Do not use it to list exact notes (midi_read), to analyse harmony "
                "(theory_analyze) or to draw audio (audio_visualize). "
                'Example: {"source": "song.mid", "range_beats": {"start_beat": 0, '
                '"end_beat": 32}, "tracks": ["bass"]}.'
            ),
            input_model=MidiVisualizeArgs,
            handler=_midi_visualize,
            read_only=True,
            truncatable=(),
            budget_probe=_midi_probe,
        ),
    ]
