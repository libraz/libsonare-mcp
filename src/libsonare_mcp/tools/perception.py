"""Seeing tools: audio_visualize and midi_visualize, both read-only.

Both return one PNG drawn by ``core.render`` plus the numbers the picture shows (axis
ranges, value range, seconds or quarter notes per pixel) so exact values come from the
numeric tools. audio_visualize analyses the mono downmix at the file's own sample rate; the
spectrogram resamples linear STFT rows onto log-spaced rows (area-weighted, in dB) so the
bass is readable, and mel rows are HTK mel as ``render`` expects. Long audio is sampled
with a larger hop so a matrix never exceeds ``MAX_FRAMES`` columns. ``save`` writes the PNG
as a new file in the output directory. midi_visualize reads notes the way midi_read does
(``Project.midi_events``; refused where this libsonare lacks it) or takes inline tracks.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import libcantus
import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, audio_write, jobs, metering, paths, render, response
from ..core.catalog import cantus
from ..core.errors import ToolError, unknown_name_sentence
from ..core.metering import METER_HOP_SEC, MOMENTARY_WINDOW_SEC, SHORT_TERM_WINDOW_SEC
from ..core.project import (
    default_meter,
    default_tempo,
    load,
    ppq_to_seconds_fn,
    project_stem,
    read_tempo,
    read_time_signatures,
    reference_kind,
)
from ..core.project_midi import (
    bar_length_ppq,
    inline_parts,
    meter_with_lead_in,
    notes,
    pickup_start_ppq,
)
from ..core.schema import (
    DRUM_CHANNEL,
    DetailArgs,
    Fixtures,
    InlineSource,
    InlineTrack,
    PpqRange,
    ToolContext,
    ToolDef,
    ToolResult,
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
MEL_HTK = True
CQT_FMIN_HZ = 32.70319566257483
CQT_BINS_PER_OCTAVE = 36
CQT_MAX_BINS = 252
SCOPE_POINTS = 200_000
SCOPE_CELLS = 256
SCOPE_FLOOR_DB = -40.0
MAX_BAR_LINES = 20000
SCOPE_HEADROOM = 1.05
SCOPE_MIN_LIMIT = 0.1

NAMING_ALLOW: dict[str, str] = {
    "width": "image width in pixels",
    "height": "image height in pixels",
    "bytes": "encoded image size; the unit list has no byte unit",
    "peak": "linear sample peak",
    "n_fft": "FFT size in samples, a count",
    "hop_samples": "hop in samples",
}

AudioKind = Literal[
    "waveform",
    "spectrogram",
    "mel",
    "cqt",
    "chroma",
    "pitch",
    "loudness",
    "tempogram",
    "selfSimilarity",
    "onsets",
    "reassigned",
    "vectorscope",
    "phaseScope",
]
SCOPE_KINDS = ("vectorscope", "phaseScope")
HEAVY_KINDS = ("cqt", "pitch", "selfSimilarity")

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
    "selfSimilarity": "audio_analyze (sections)",
    "onsets": "audio_analyze (aspect onsets)",
    "reassigned": "audio_features or audio_pitch",
    "vectorscope": "audio_diagnose (check monoCompat) or audio_loudness",
    "phaseScope": "audio_diagnose (check monoCompat) or audio_loudness",
}
_LABEL = {
    "mel": "mel spectrogram",
    "cqt": "constant-Q transform",
    "selfSimilarity": "self-similarity matrix",
    "onsets": "onset strength",
    "reassigned": "reassigned spectrogram",
    "vectorscope": "vectorscope",
    "phaseScope": "phase scope",
}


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


# --- audio_visualize ----------------------------------------------------------------


class VisualizeArgs(DetailArgs):
    path: str = Field(description="Audio file to draw.")
    kind: AudioKind = Field(
        description=(
            "What to draw: waveform (amplitude), spectrogram (log-frequency dB), mel (mel "
            "spectrogram), cqt (constant-Q, note axis), chroma (12 pitch classes), pitch "
            "(f0 curve), loudness (momentary and short-term LUFS), tempogram (tempo over "
            "time), selfSimilarity (time-by-time chroma similarity), onsets (onset "
            "strength with detected onsets marked), reassigned (spectrogram with each bin "
            "moved to its energy's true time and frequency, sharper than the plain one), "
            "vectorscope (stereo field: mid against side) and phaseScope (stereo phase: "
            "angle against radius); the two scopes need a stereo file."
        )
    )
    pcen: bool = Field(
        default=False,
        description=(
            "With kind mel: draw per-channel energy normalization (PCEN), which flattens "
            "loudness and noise differences, instead of dB."
        ),
    )
    gamma: float | None = Field(
        default=None,
        ge=0.0,
        le=1000.0,
        description=(
            "With kind cqt: bandwidth offset in Hz of a variable-Q transform, which keeps "
            "low notes from smearing in time. Omit for the plain constant-Q transform."
        ),
    )
    range: TimeRange | None = Field(
        default=None,
        description="Draw only this window ({start_sec, end_sec}, in seconds). Omit for the "
        "whole file; a window of a few seconds to a minute reads best.",
    )
    width: int = _WIDTH_FIELD
    height: int = _HEIGHT_FIELD
    save: bool = _SAVE_FIELD

    @model_validator(mode="after")
    def _kind_options(self) -> VisualizeArgs:
        if self.pcen and self.kind != "mel":
            raise ValueError(f"pcen applies to kind mel, not {self.kind}")
        if self.gamma is not None and self.kind != "cqt":
            raise ValueError(f"gamma applies to kind cqt, not {self.kind}")
        return self


def _base_hop(sr: int) -> int:
    """About 11.6 ms, a multiple of 64 samples."""
    return max(128, round(sr * 0.0116 / 64) * 64)


def _hop(n: int, sr: int, max_frames: int = MAX_FRAMES) -> int:
    return max(_base_hop(sr), math.ceil(n / max_frames))


class _View:
    """One audio window being drawn: the mono samples and the labels that go with it."""

    def __init__(
        self, buffer: audio_io.AudioBuffer, args: VisualizeArgs, name: str, warnings: list[str]
    ) -> None:
        self.buffer = buffer
        self.args = args
        self.sr = buffer.sample_rate
        self.t0 = buffer.window[0] if buffer.window else 0.0
        self.t1 = self.t0 + buffer.duration
        self.name = name
        self.warnings = warnings
        self.mono: Any = buffer.mono()

    @property
    def span(self) -> tuple[float, float]:
        return (self.t0, self.t1)

    def title(self, what: str) -> str:
        return f"{self.name}  {what}  {format_time(self.t0)}-{format_time(self.t1)}  {self.sr} Hz"

    def cached(self, function: str, params: dict[str, Any], compute: Callable[[], Any]) -> Any:
        return audio_io.cached(self.buffer, f"audio_visualize.{function}", params, compute)

    def hop(self, max_frames: int = MAX_FRAMES) -> int:
        hop = _hop(self.mono.size, self.sr, max_frames)
        if hop > 2 * N_FFT:
            self.warnings.append(
                f"The audio is long, so spectral frames of {N_FFT} samples are taken every "
                f"{hop / self.sr * 1000:.0f} ms and about {N_FFT / hop:.0%} of it is analyzed. "
                "Pass a shorter 'range' to see all of it."
            )
        return hop

    def draw(self, fn: Callable[..., tuple[bytes, dict[str, Any]]], *a: Any, **k: Any):
        return _draw(VISUALIZE, fn, *a, width=self.args.width, height=self.args.height, **k)


def _stft_db(view: _View, hop: int) -> np.ndarray:
    def compute() -> np.ndarray:
        result = libsonare.stft(view.mono, view.sr, N_FFT, hop, db=True)
        return np.asarray(result.db, dtype=np.float32)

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
    return png, meta, f"peak {meta['peak']:.3f}, {meta['n_channels']} channel(s)"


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
    meta["analysis"] = {
        "n_fft": N_FFT,
        "hop_samples": hop,
        "rows": "log-spaced from linear STFT bins",
    }
    return png, meta, f"{LOG_FMIN_HZ:g} Hz-{hi / 1000:g} kHz on a log axis"


def _mel_bands(sr: int) -> dict[str, Any]:
    """The band layout of the mel view, shared by the spectrogram and its row frequencies."""
    return {"n_mels": MEL_BINS, "fmin_hz": MEL_FMIN_HZ, "fmax_hz": sr / 2, "htk": MEL_HTK}


def mel_band_centers_hz(sr: int) -> tuple[float, ...]:
    """Center frequency of each band of the mel view at ``sr``, as the core places them."""
    bands = _mel_bands(sr)
    edges = libsonare.mel_frequencies(
        bands["n_mels"] + 2, bands["fmin_hz"], bands["fmax_hz"], bands["htk"]
    )
    return tuple(float(f) for f in edges[1:-1])


def _mel(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    hi = view.sr / 2

    pcen = view.args.pcen

    def compute() -> np.ndarray:
        res = libsonare.mel_spectrogram(
            view.mono,
            view.sr,
            N_FFT,
            hop,
            **_mel_bands(view.sr),
        )
        if pcen:
            return np.asarray(libsonare.pcen(res.power, view.sr, hop), dtype=np.float32)
        return np.asarray(res.db, dtype=np.float32)

    values = view.cached("mel", {"hop": hop, "pcen": pcen}, compute)
    centers = mel_band_centers_hz(view.sr)
    axis = render.YAxis("mel", MEL_FMIN_HZ, hi, "frequency (Hz, mel scale)", centers)
    scale: dict[str, Any] = (
        {"value_range": (0.0, max(float(values.max()), 1e-6)), "value_label": "PCEN"}
        if pcen
        else {}
    )
    png, meta = view.draw(
        render.heatmap,
        values,
        x_range=view.span,
        y_axis=axis,
        title=view.title(
            f"mel spectrogram ({MEL_BINS} bands, hop {hop}{', PCEN' if pcen else ''})"
        ),
        **scale,
    )
    meta["analysis"] = {
        "n_fft": N_FFT,
        "hop_samples": hop,
        "n_mels": MEL_BINS,
        "band_centers_hz": [response.num(f, 1) for f in centers],
        "pcen": pcen,
    }
    formula = "HTK" if MEL_HTK else "Slaney"
    return png, meta, f"{MEL_BINS} {formula} mel bands, {MEL_FMIN_HZ:g} Hz-{hi / 1000:g} kHz"


def _cqt(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    ceiling = view.sr / 2 * 0.95
    bins = min(CQT_MAX_BINS, int(CQT_BINS_PER_OCTAVE * math.log2(ceiling / CQT_FMIN_HZ)) + 1)
    if bins < CQT_BINS_PER_OCTAVE:
        raise ToolError(
            f"{VISUALIZE}: sample rate {view.sr} Hz is too low for a constant-Q view. "
            "Use kind spectrogram or mel."
        )

    gamma = view.args.gamma

    def compute() -> tuple[np.ndarray, list[float]]:
        if gamma is None:
            res = libsonare.cqt(view.mono, view.sr, hop, CQT_FMIN_HZ, bins, CQT_BINS_PER_OCTAVE)
        else:
            res = libsonare.vqt(
                view.mono,
                view.sr,
                hop,
                CQT_FMIN_HZ,
                bins,
                CQT_BINS_PER_OCTAVE,
                gamma,
            )
        mag = np.asarray(res.magnitude, dtype=np.float32)
        db = metering.grid_db(mag, power=False, top_db=render.DB_RANGE)
        return db, list(res.frequencies)

    db, freqs = view.cached("cqt", {"hop": hop, "bins": bins, "gamma": gamma}, compute)
    axis = render.YAxis("notes", float(freqs[0]), float(freqs[-1]), "pitch (log frequency)")
    png, meta = view.draw(
        render.heatmap,
        db,
        x_range=view.span,
        y_axis=axis,
        title=view.title(
            f"{'constant-Q' if gamma is None else f'variable-Q (gamma {gamma:g} Hz)'} "
            f"({CQT_BINS_PER_OCTAVE} bins/octave, hop {hop})"
        ),
    )
    meta["analysis"] = {
        "hop_samples": hop,
        "n_bins": bins,
        "bins_per_octave": CQT_BINS_PER_OCTAVE,
        "gamma_hz": gamma,
    }
    return png, meta, f"{freqs[0]:.1f}-{freqs[-1]:.0f} Hz, {bins} bins"


def _chroma_features(view: _View, hop: int) -> np.ndarray:
    def compute() -> np.ndarray:
        res = libsonare.chroma(view.mono, view.sr, N_FFT, hop)
        return np.asarray(res.features, dtype=np.float32)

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
    meta["analysis"] = {"n_fft": N_FFT, "hop_samples": hop}
    return png, meta, "12 pitch classes, C at the bottom"


def _pitch(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()

    def compute() -> tuple[np.ndarray, np.ndarray]:
        res = libsonare.pitch_pyin(view.mono, view.sr, N_FFT, hop)
        return np.asarray(res.f0, dtype=np.float64), np.asarray(res.voiced_flag, dtype=bool)

    f0, voiced = view.cached("pitch", {"hop": hop}, compute)
    ok = voiced & np.isfinite(f0) & (f0 > 0)
    if int(ok.sum()) < 2:
        raise ToolError(
            f"{VISUALIZE}: no pitched (voiced) frames were found in this window. Pick a window "
            "with a sung or played melody, or use kind chroma or spectrogram for polyphonic "
            "or noisy material."
        )
    t = view.t0 + np.arange(f0.size) * libsonare.frames_to_time(1, view.sr, hop)
    png, meta = view.draw(
        render.curves,
        t,
        {"f0 (Hz)": np.where(ok, f0, np.nan)},
        y_label="fundamental frequency",
        title=view.title(f"pitch (pYIN, hop {hop})"),
        x_range=view.span,
        y_scale="notes",
    )
    meta["analysis"] = {"hop_samples": hop, "voiced_ratio": response.num(ok.mean(), 3)}
    return png, meta, f"{float(ok.mean()):.0%} of frames pitched"


def _loudness(view: _View) -> tuple[bytes, dict[str, Any], str]:
    if view.buffer.duration < MOMENTARY_WINDOW_SEC:
        raise ToolError(
            f"{VISUALIZE}: loudness needs at least {MOMENTARY_WINDOW_SEC:g} s of audio "
            f"(received {view.buffer.duration:.2f} s). Pass a longer 'range'."
        )
    channels = view.buffer.channels

    def compute() -> tuple[np.ndarray, np.ndarray]:
        inter = audio_io.interleave(channels)
        series = libsonare.lufs_series_interleaved(inter, channels.shape[0], view.sr)
        return (
            np.asarray(series.momentary_lufs, dtype=np.float64),
            np.asarray(series.short_term_lufs, dtype=np.float64),
        )

    momentary, short = view.cached("loudness", {}, compute)
    # curves() takes one time base, so resample each series onto the momentary grid.
    grid = view.t0 + np.arange(momentary.size) * METER_HOP_SEC + MOMENTARY_WINDOW_SEC / 2
    aligned: dict[str, np.ndarray] = {}
    for label, values, window in (
        ("short-term (3 s)", short, SHORT_TERM_WINDOW_SEC),
        ("momentary (400 ms)", momentary, MOMENTARY_WINDOW_SEC),
    ):
        if values.size == 0:
            continue
        own = view.t0 + np.arange(values.size) * METER_HOP_SEC + window / 2
        vals = np.where(np.isfinite(values), values, np.nan)
        out = np.full(grid.size, np.nan)
        idx = np.round((grid - own[0]) / METER_HOP_SEC).astype(int)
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
        "n_momentary_blocks": int(momentary.size),
        "n_short_term_blocks": int(short.size),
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
        env = libsonare.onset_strength(view.mono, view.sr, N_FFT, hop, MEL_BINS)
        return np.asarray(libsonare.tempogram(env, view.sr, hop, TEMPOGRAM_WIN), dtype=np.float32)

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
    meta["analysis"] = {"hop_samples": hop, "lag_window_frames": TEMPOGRAM_WIN}
    return png, meta, f"{TEMPO_BPM[0]:g}-{TEMPO_BPM[1]:g} BPM"


def _self_similarity(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop(SIMILARITY_FRAMES)
    feats = _chroma_features(view, hop)

    def compute() -> np.ndarray:
        res = libsonare.segment_recurrence_matrix(
            feats, k=max(1, feats.shape[1] // 4), sym=True, metric="cosine", mode="affinity"
        )
        matrix = np.array(res, dtype=np.float32)
        np.fill_diagonal(matrix, 1.0)
        return matrix

    matrix = view.cached("recurrence", {"hop": hop}, compute)
    png, meta = view.draw(
        render.square_matrix,
        matrix,
        x_range=view.span,
        title=view.title(f"self-similarity of chroma (hop {hop})"),
    )
    meta["analysis"] = {"hop_samples": hop, "features": "chroma", "n_frames": int(matrix.shape[0])}
    return png, meta, f"{matrix.shape[0]} x {matrix.shape[1]} frames"


def _onsets(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()

    def compute() -> tuple[np.ndarray, np.ndarray]:
        x = view.mono
        env = libsonare.onset_strength(x, view.sr, N_FFT, hop, MEL_BINS)
        found = libsonare.detect_onsets(x, view.sr, n_fft=N_FFT, hop_length=hop)
        return np.asarray(env, dtype=np.float64), np.asarray(found, dtype=np.float64)

    env, found = view.cached("onsets", {"hop": hop}, compute)
    t = view.t0 + np.arange(env.size) * libsonare.frames_to_time(1, view.sr, hop)
    png, meta = view.draw(
        render.curves,
        t,
        {"onset strength": env},
        y_label="onset strength",
        title=view.title(f"onsets (hop {hop})"),
        x_range=view.span,
        markers=view.t0 + found,
    )
    meta["analysis"] = {"hop_samples": hop, "n_onsets": int(found.size)}
    return png, meta, f"{found.size} onsets marked"


def _reassigned(view: _View) -> tuple[bytes, dict[str, Any], str]:
    hop = view.hop()
    hi = view.sr / 2
    frames = view.mono.size // hop + 1

    def compute() -> np.ndarray:
        res = libsonare.reassigned_spectrogram(view.mono, view.sr, N_FFT, hop)
        times = np.asarray(res.times, dtype=np.float64).ravel()
        freqs = np.asarray(res.frequencies, dtype=np.float64).ravel()
        power = np.asarray(res.magnitude, dtype=np.float64).ravel() ** 2
        ok = np.isfinite(times) & np.isfinite(freqs) & (freqs >= LOG_FMIN_HZ) & (freqs <= hi)
        grid, _, _ = np.histogram2d(
            np.log2(freqs[ok] / LOG_FMIN_HZ),
            times[ok],
            bins=(LOG_ROWS, frames),
            range=((0.0, math.log2(hi / LOG_FMIN_HZ)), (0.0, view.buffer.duration)),
            weights=power[ok],
        )
        return metering.grid_db(grid, power=True, top_db=render.DB_RANGE)

    db = view.cached("reassigned", {"hop": hop}, compute)
    axis = render.YAxis("hz_log", LOG_FMIN_HZ, hi, "frequency (Hz, log scale)")
    png, meta = view.draw(
        render.heatmap,
        db,
        x_range=view.span,
        y_axis=axis,
        title=view.title(f"reassigned spectrogram (n_fft {N_FFT}, hop {hop})"),
    )
    meta["analysis"] = {"n_fft": N_FFT, "hop_samples": hop, "rows": "log-spaced frequency cells"}
    return png, meta, f"{LOG_FMIN_HZ:g} Hz-{hi / 1000:g} kHz on a log axis"


def _scope(view: _View) -> tuple[bytes, dict[str, Any], str]:
    """Vectorscope (side across, mid up) or phase scope (angle across, radius up) as a density."""
    kind = view.args.kind
    if view.buffer.n_channels != 2:
        raise ToolError(
            f"{VISUALIZE}: kind {kind} needs a stereo file, this one has "
            f"{view.buffer.n_channels} channel. Use kind waveform or spectrogram."
        )
    left, right = (audio_io.as_f32(c) for c in view.buffer.channels)
    if kind == "vectorscope":
        report = libsonare.metering_vectorscope(left, right, view.sr, SCOPE_POINTS)
        x, y = np.asarray(report.side), np.asarray(report.mid)
        limit = max(SCOPE_MIN_LIMIT, float(np.max(np.abs(np.concatenate([x, y])))) * SCOPE_HEADROOM)
        x_range, y_range = (-limit, limit), (-limit, limit)
        labels = ("side", "mid")
        detail = "mid against side"
        analysis: dict[str, Any] = {"n_points": int(x.size), "limit": response.num(limit, 4)}
    else:
        report = libsonare.metering_phase_scope(left, right, view.sr, SCOPE_POINTS)
        x, y = np.asarray(report.angle_rad), np.asarray(report.radius)
        top = max(SCOPE_MIN_LIMIT, float(report.max_radius) * SCOPE_HEADROOM)
        x_range, y_range = (-math.pi, math.pi), (0.0, top)
        labels = ("angle (rad)", "radius")
        correlation = response.stated(response.num(report.correlation, 2), "").strip()
        angle = response.stated(response.num(report.average_abs_angle_rad, 2), "rad")
        detail = f"correlation {correlation}, mean absolute angle {angle}"
        analysis = {
            "n_points": int(x.size),
            "stereo_correlation": response.num(report.correlation, 3),
            "average_abs_angle_rad": response.num(report.average_abs_angle_rad, 3),
            "max_radius": response.num(report.max_radius, 3),
        }
    counts, _, _ = np.histogram2d(y, x, bins=SCOPE_CELLS, range=(y_range, x_range))
    density = metering.grid_db(
        counts, power=True, top_db=render.DB_RANGE, ref=max(float(counts.max()), 1.0)
    )
    png, meta = view.draw(
        render.heatmap,
        density,
        x_range=x_range,
        y_axis=render.YAxis("linear", y_range[0], y_range[1], labels[1]),
        title=view.title(f"{kind} ({detail})"),
        value_range=(SCOPE_FLOOR_DB, 0.0),
        value_label="density (dB)",
        x_label=labels[0],
    )
    meta["analysis"] = analysis
    return png, meta, detail


_KINDS: dict[str, Callable[[_View], tuple[bytes, dict[str, Any], str]]] = {
    "waveform": _waveform,
    "spectrogram": _spectrogram,
    "mel": _mel,
    "cqt": _cqt,
    "chroma": _chroma,
    "pitch": _pitch,
    "loudness": _loudness,
    "tempogram": _tempogram,
    "selfSimilarity": _self_similarity,
    "onsets": _onsets,
    "reassigned": _reassigned,
    "vectorscope": _scope,
    "phaseScope": _scope,
}


def _visible_meta(meta: dict[str, Any], detail: str) -> dict[str, Any]:
    """The numbers behind the picture; 'concise' leaves out the analysis parameters."""
    if detail == "full":
        return meta
    return {k: v for k, v in meta.items() if k not in ("analysis", "matrix_shape", "plot_px")}


def _image_note(meta: dict[str, Any]) -> str:
    image = meta["image"]
    note = f"{image['width']}x{image['height']} PNG"
    if image["reduced_to_fit_size_limit"]:
        note += " (reduced to fit the size limit)"
    return note


def _pixel_note(kind: str, meta: dict[str, Any]) -> str:
    if kind in SCOPE_KINDS:
        return "density in dB below the densest cell"
    return f"{meta.get('pixel_width_sec', 0):g} s per pixel"


async def _visualize(args: VisualizeArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
    )
    audio_io.require_channels(ctx.tool, buffer)
    name = buffer.info.path.name if buffer.info.path is not None else "audio"
    ctx.stem = audio_io.stem(buffer, "audio")
    if args.kind in HEAVY_KINDS:
        audio_io.check_heavy(ctx.tool, buffer)
    if args.kind != "waveform" and buffer.duration < MIN_SECONDS:
        raise ToolError(
            f"{ctx.tool}: the window is {buffer.duration * 1000:.0f} ms long; {args.kind} needs "
            f"at least {MIN_SECONDS * 1000:.0f} ms. Pass a longer 'range' or kind waveform."
        )
    view = _View(buffer, args, name, warnings)
    await ctx.progress(0.1, f"drawing {args.kind}")
    png, meta, detail = await jobs.run_blocking(_KINDS[args.kind], view, ctx=ctx)
    await ctx.progress(0.9, "encoding")

    files: list[dict[str, Any]] = []
    if args.save:
        files.append(
            _save_png(ctx.tool, ctx.stem, audio_write.output_tag(ctx.tool, args.kind), png)
        )
    where = f"{format_time(view.t0)}-{format_time(view.t1)}"
    shown = _LABEL.get(args.kind, args.kind)
    data: dict[str, Any] = {
        "summary": (
            f"Drew the {shown} of {name} ({where}, {detail}; {_image_note(meta)}, "
            f"{_pixel_note(args.kind, meta)}). This is a picture: get exact "
            f"values from {_NEXT[args.kind]}."
        ),
        "kind": args.kind,
        "sample_rate": buffer.sample_rate,
        "window": {"start_sec": response.num(view.t0, 3), "end_sec": response.num(view.t1, 3)},
        "view": _visible_meta(meta, args.detail),
    }
    if files:
        data["files"] = files
    if view.warnings:
        data["warnings"] = view.warnings
    return ToolResult(data, image=png)


def _visualize_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.song_3min), "kind": "spectrogram", "width": 1400, "height": 1400}


# --- midi_visualize ---------------------------------------------------------------------


class MidiVisualizeArgs(DetailArgs):
    source: InlineSource = Field(
        description="A .mid/.midi file, a project file (.sonare.json) or inline tracks "
        "[{name?, is_drum?, notes: [{pitch, start_ppq, length_ppq, velocity}]}]. Track ids "
        "are the core's (1, 2, ...); inline tracks count from 1."
    )
    track: int | str | None = Field(
        default=None,
        description="Draw only this track: its id (integer from 1) or its unique name. Omit "
        "to draw every track.",
    )
    range: PpqRange | None = Field(
        default=None,
        description="Draw only this window ({start_ppq, end_ppq}, quarter notes). Omit for "
        "the whole piece; a few bars to a few dozen bars read best.",
    )
    show_chords: bool = Field(
        default=True,
        description="Draw a chord strip above the roll, read from the drawn tracks' notes.",
    )
    width: int = _WIDTH_FIELD
    height: int = _HEIGHT_FIELD
    save: bool = _SAVE_FIELD


@dataclass
class _Track:
    id: int
    name: str
    is_drum: bool
    notes: list[dict[str, Any]]


@dataclass
class _Score:
    stem: str
    tracks: list[_Track]
    tempo: list[dict[str, float]]
    meter: list[dict[str, float | int]]


def _read_score(source: str | Sequence[InlineTrack]) -> _Score:
    """Tracks, tempo map and meter of ``source``."""
    if not isinstance(source, str):
        tracks = [
            _Track(i, p.name, t.is_drum, p.notes)
            for i, (t, p) in enumerate(
                zip(source, inline_parts(MIDI_VISUALIZE, source), strict=True), start=1
            )
        ]
        return _Score("inline", tracks, default_tempo(), default_meter())
    kind, path = reference_kind(MIDI_VISUALIZE, source)
    if kind == "audio":
        raise ToolError(
            f"{MIDI_VISUALIZE}: {path.name} is an audio file; use audio_visualize. Pass a .mid "
            "file, a project file or inline tracks here."
        )
    if kind == "midi":
        project = libsonare.Project()
        project.import_smf(path.read_bytes())
        stem = path.stem
    else:
        project = load(MIDI_VISUALIZE, path).project
        stem = project_stem(path)
    midi_clips = {c.track_id for c in project.clips() if c.source_kind == "midi"}
    tracks = []
    for t in project.tracks():
        if t.kind != "midi" and t.id not in midi_clips:
            continue
        rows = notes(MIDI_VISUALIZE, project, t.id)
        drum = bool(rows) and all(n["channel"] == DRUM_CHANNEL for n in rows)
        tracks.append(_Track(t.id, t.name or f"track {t.id}", drum, [dict(n) for n in rows]))
    tempo = read_tempo(project) or default_tempo()
    meter = read_time_signatures(project) or default_meter()
    return _Score(stem, tracks, tempo, meter)


def _pick(score: _Score, ref: int | str | None) -> list[_Track]:
    if ref is None:
        return list(score.tracks)
    if isinstance(ref, int):
        hits = [t for t in score.tracks if t.id == ref]
        if not hits:
            ids = ", ".join(str(t.id) for t in score.tracks)
            raise ToolError(
                f"{MIDI_VISUALIZE}: there is no track with id {ref}. Pass one of the ids {ids}, "
                "or a track name."
            )
        return hits
    hits = [t for t in score.tracks if t.name == ref]
    if not hits:
        raise ToolError(
            f"{MIDI_VISUALIZE}: "
            + unknown_name_sentence("track", ref, [t.name for t in score.tracks])
            + " Pass a name from the file or a track id."
        )
    if len(hits) > 1:
        ids = ", ".join(str(t.id) for t in hits)
        raise ToolError(
            f"{MIDI_VISUALIZE}: the name '{ref}' matches several tracks (ids {ids}). Pass the id."
        )
    return hits


def bar_lines(meter: Sequence[Mapping[str, float | int]], end: float) -> list[float] | None:
    """PPQ positions of bar starts up to ``end`` from the time signatures (None if too many).

    The opening partial bar is marked at PPQ 0.
    """
    meter = meter_with_lead_in(meter)
    out: list[float] = []
    for k, sig in enumerate(meter):
        nxt = float(meter[k + 1]["start_ppq"]) if k + 1 < len(meter) else math.inf
        start = float(sig["start_ppq"])
        bar = bar_length_ppq(sig)
        if end < nxt:
            count = math.floor((end - start) / bar + 1e-9) + 1
        else:
            count = math.ceil((nxt - start) / bar - 1e-9)
        if len(out) + count > MAX_BAR_LINES:
            return None
        out.extend(max(0.0, start + i * bar) for i in range(count))
    return out


def _detect_chords(score: _Score, picked: list[_Track], warnings: list[str]) -> list[render.Chord]:
    rows = sorted(
        (
            {
                "pitch": n["pitch"],
                "startBeat": n["start_ppq"],
                "durationBeat": n["length_ppq"],
                "velocity": n["velocity"],
            }
            for t in picked
            if not t.is_drum
            for n in t.notes
        ),
        key=lambda r: (r["startBeat"], r["pitch"]),
    )
    if not rows:
        return []
    first = score.meter[0]
    try:
        found = cantus().chord_timeline_from_notes(
            rows, ts=f"{first['numerator']}/{first['denominator']}"
        )
    except libcantus.CantusError as exc:
        warnings.append(f"Chords could not be read from the notes ({exc}); none are drawn.")
        return []
    return [
        (libcantus.format_chord_symbol(seg["chord"]), seg["startBeat"], seg["endBeat"])
        for seg in found["timeline"].segments
    ]


def _roll(
    args: MidiVisualizeArgs, score: _Score, picked: list[_Track]
) -> tuple[bytes, dict[str, Any], list[str]]:
    warnings: list[str] = []
    drawn: list[render.Note] = [
        (n["pitch"], n["start_ppq"], n["length_ppq"], n["velocity"], t.id)
        for t in picked
        for n in t.notes
    ]
    if not drawn:
        raise ToolError(
            f"{MIDI_VISUALIZE}: the selected tracks have no notes. Pass a source with notes or "
            "another 'track'."
        )
    window = (args.range.start_ppq, args.range.end_ppq) if args.range else None
    end = window[1] if window else max(n[1] + n[2] for n in drawn)
    chords = _detect_chords(score, picked, warnings) if args.show_chords else []
    bars = bar_lines(score.meter, end)
    if bars is None:
        warnings.append("Too many bars to mark; the axis is in quarter notes.")
    png, meta = _draw(
        MIDI_VISUALIZE,
        render.piano_roll,
        drawn,
        title=f"piano roll  {len(picked)} track(s)",
        range_ppq=window,
        chords=chords or None,
        bar_lines=bars,
        first_bar=0 if pickup_start_ppq(score.meter) < 0 else 1,
        track_names={t.id: t.name for t in picked},
        width=args.width,
        height=args.height,
    )
    meta["chords_source"] = "detected" if chords else None
    return png, meta, warnings


async def _midi_visualize(args: MidiVisualizeArgs, ctx: ToolContext) -> ToolResult:
    score = await jobs.run_blocking(_read_score, args.source, ctx=ctx)
    ctx.stem = score.stem
    picked = _pick(score, args.track)
    await ctx.progress(0.2, "drawing piano roll")
    png, meta, warnings = await jobs.run_blocking(_roll, args, score, picked, ctx=ctx)
    files: list[dict[str, Any]] = []
    if args.save:
        files.append(_save_png(ctx.tool, ctx.stem, audio_write.output_tag(ctx.tool), png))
    b0, b1 = meta["range_ppq"]
    to_sec = ppq_to_seconds_fn(score.tempo)
    sec0, sec1 = round(float(to_sec(b0)), 4), round(float(to_sec(b1)), 4)
    seconds: dict[str, Any] = {"range_sec": [sec0, sec1]}
    where = f"PPQ {b0:g}-{b1:g} ({sec0:.2f}-{sec1:.2f} s)"
    chords = (
        f"{meta['n_chords_drawn']} chord(s) read from the notes"
        if meta["chords_source"]
        else "no chords"
    )
    data: dict[str, Any] = {
        "summary": (
            f"Drew a piano roll of {meta['n_notes_drawn']} notes in {where}, pitches "
            f"{meta['pitch_range'][0]}-{meta['pitch_range'][1]}, {chords}; {_image_note(meta)}. "
            "This is a picture: get exact notes from midi_read and harmony from theory_analyze."
        ),
        "tracks": [{"id": t.id, "name": t.name, "drawn": t.id in meta["tracks"]} for t in picked],
        **seconds,
        "view": _visible_meta(meta, args.detail),
    }
    if files:
        data["files"] = files
    if warnings:
        data["warnings"] = warnings
    return ToolResult(data, image=png)


def _midi_probe(fx: Fixtures) -> dict[str, Any]:
    notes_: list[dict[str, Any]] = [
        {"pitch": 36 + (i * 7) % 48, "start_ppq": i * 0.25, "length_ppq": 0.25, "velocity": 90}
        for i in range(400)
    ]
    return {
        "source": [{"name": "lead", "notes": notes_}],
        "width": 1400,
        "height": 1400,
        "save": True,
    }


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=VISUALIZE,
            title="Draw audio as an image",
            description=(
                "Draws an audio file as a PNG you can look at: waveform, spectrogram, mel "
                "spectrogram, constant-Q (cqt), chroma, pitch curve, loudness over time, "
                "tempogram, self-similarity (song structure), onset strength, a reassigned "
                "spectrogram, or the stereo field as a vectorscope or phase scope. Mel can "
                "use PCEN and cqt can be variable-Q (gamma). The reply "
                "also carries the axis ranges, dB range and seconds per pixel, and 'save' "
                "keeps the PNG as a file. Use it to see what a recording looks like, spot "
                "clipping, noise, band limits, repeated sections or rhythm. Do not use it "
                "for exact numbers (audio_info, audio_analyze, audio_loudness, audio_pitch, "
                "audio_features) or for notes in a MIDI file (midi_visualize). "
                'Example: {"path": "song.wav", "kind": "spectrogram", '
                '"range": {"start_sec": 0, "end_sec": 30}}.'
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
                "Draws a MIDI file, a project file's MIDI tracks or inline tracks as a "
                "piano-roll PNG: notes as rectangles (pitch up, quarter notes right) colored "
                "per track and shaded by velocity, bar lines from the time signatures and an "
                "optional chord strip. The reply carries the PPQ and pitch ranges drawn, and "
                "'save' keeps the PNG as a file. Use it to look at an arrangement, a "
                "generated part or an edit. Do not use it to list exact notes (midi_read), to "
                "analyze harmony (theory_analyze) or to draw audio (audio_visualize). "
                'Example: {"source": "song.mid", "range": {"start_ppq": 0, "end_ppq": 32}, '
                '"track": "bass"}.'
            ),
            input_model=MidiVisualizeArgs,
            handler=_midi_visualize,
            read_only=True,
            truncatable=(),
            budget_probe=_midi_probe,
        ),
    ]
