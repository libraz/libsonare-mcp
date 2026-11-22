"""PNG drawing for audio_visualize and midi_visualize (Pillow + numpy, no matplotlib).

Inputs are numpy arrays and plain tuples only. Every drawing function returns
``(png_bytes, meta)``; ``meta`` is a JSON-able dict of the numbers the image shows
(axis ranges, value range, units per pixel, final image size) so callers can report
them next to the image.

Images are 8-bit palette PNGs: 192 viridis-like levels for data plus a few UI colours.
The default canvas is 1200x480; each side is clamped to 1400 px and the encoded PNG is
kept at or below 400 KB by posterizing and, if still needed, shrinking the image.

Errors are ``ToolError`` with "<what is wrong>. <how to fix>"; the calling tool prepends
its own name.
"""

from __future__ import annotations

import io
import itertools
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

import numpy as np
from numpy.typing import ArrayLike, NDArray
from PIL import Image, ImageDraw, ImageFont

from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.pitch import PITCH_CLASS_NAMES, note_name

MAX_SIDE = 1400
MAX_BYTES = 400 * 1024
DEFAULT_WIDTH = 1200
DEFAULT_HEIGHT = 480
# dB a spectral display keeps below its maximum: the library's stft and mel views clip there.
DB_RANGE = 80.0
MIN_WIDTH = 240
MIN_HEIGHT = 160

# (pitch, start, length, velocity 0-127, track_index), start/length in quarter notes (PPQ).
Note = tuple[float, float, float, float, int]
# (symbol, start, end) in quarter notes (PPQ).
Chord = tuple[str, float, float]

_CTRL = np.array(
    [
        (0.0, 68, 1, 84),
        (0.125, 71, 44, 122),
        (0.25, 59, 81, 139),
        (0.375, 44, 113, 142),
        (0.5, 33, 144, 141),
        (0.625, 39, 173, 129),
        (0.75, 92, 200, 99),
        (0.875, 170, 220, 50),
        (1.0, 253, 231, 37),
    ]
)
_X256 = np.linspace(0.0, 1.0, 256)
# 256-entry viridis-like colour table, shape (256, 3) uint8.
VIRIDIS: NDArray[np.uint8] = (
    np.stack([np.interp(_X256, _CTRL[:, 0], _CTRL[:, c]) for c in (1, 2, 3)], axis=1)
    .round()
    .astype(np.uint8)
)

_LEVELS = 192
_BG, _FG, _GRID, _LANE, _WAVE = 192, 193, 194, 195, 196
_CURVES = (197, 198, 199, 200)
_MARK, _AXIS, _CHORD = 201, 202, 203
_TRACK_BASE = 208
_TRACK_RGB = (
    (31, 119, 180),
    (255, 127, 14),
    (44, 160, 44),
    (214, 39, 40),
    (148, 103, 189),
    (140, 86, 75),
    (227, 119, 194),
    (23, 190, 207),
)
_UI_RGB = {
    _BG: (255, 255, 255),
    _FG: (20, 20, 20),
    _GRID: (200, 200, 200),
    _LANE: (238, 238, 238),
    _WAVE: _TRACK_RGB[0],
    _CURVES[0]: _TRACK_RGB[0],
    _CURVES[1]: _TRACK_RGB[1],
    _CURVES[2]: _TRACK_RGB[2],
    _CURVES[3]: _TRACK_RGB[3],
    _MARK: _TRACK_RGB[3],
    _AXIS: (90, 90, 90),
    _CHORD: (255, 248, 210),
}


def _build_palette() -> list[int]:
    pal = np.zeros((256, 3), np.uint8)
    pal[:_LEVELS] = VIRIDIS[np.linspace(0, 255, _LEVELS).round().astype(int)]
    for idx, rgb in _UI_RGB.items():
        pal[idx] = rgb
    for t, rgb in enumerate(_TRACK_RGB):
        for s, mix in enumerate((0.6, 0.3, 0.0)):
            pal[_TRACK_BASE + 3 * t + s] = [round(c + (255 - c) * mix) for c in rgb]
    return pal.flatten().tolist()


_PALETTE = _build_palette()


def _track_colour(trk: int, shade: int) -> int:
    """Palette index of track ``trk`` (cycling through the track hues) at velocity ``shade``."""
    return _TRACK_BASE + 3 * (int(trk) % len(_TRACK_RGB)) + shade


_FONT = ImageFont.load_default()
_FH = 11

YKind = Literal["hz", "hz_log", "mel", "notes", "pitch_class", "linear"]
_ROUND_HZ = (20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 20000)
_TIME_STEPS = [m * 10.0**k for k in range(-3, 1) for m in (1, 2, 5)] + [
    1,
    2,
    5,
    10,
    15,
    30,
    60,
    120,
    300,
    600,
    900,
    1800,
    3600,
    7200,
]


@dataclass(frozen=True)
class YAxis:
    """Meaning of matrix rows, row 0 at the bottom edge and the last row at the top.

    ``hz`` rows are linear in Hz; ``hz_log`` and ``notes`` (note-name ticks) rows are
    evenly spaced in log Hz (CQT); ``mel`` rows sit at the center frequencies in
    ``rows_hz``, one per row, as the analysis that built the matrix reports them;
    ``linear`` is any other linear unit (BPM, seconds). ``lo`` and ``hi`` are the values
    at the bottom and top edges. ``pitch_class`` ignores them and labels each row C..B.
    """

    kind: YKind
    lo: float = 0.0
    hi: float = 1.0
    label: str = ""
    rows_hz: tuple[float, ...] = ()


# --- validation and layout helpers -------------------------------------------------


def _size(width: int, height: int) -> tuple[int, int, bool]:
    for name, v, lo in (("width", width, MIN_WIDTH), ("height", height, MIN_HEIGHT)):
        if isinstance(v, bool) or not isinstance(v, int | np.integer) or v < lo:
            raise ToolError(f"{name} {v!r} is too small. Pass an integer {name} of at least {lo}")
    w, h = min(int(width), MAX_SIDE), min(int(height), MAX_SIDE)
    return w, h, (w, h) != (width, height)


def _numeric_array(name: str, value: ArrayLike, ndim: int) -> NDArray[np.float64]:
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError):
        raise ToolError(f"{name} is not numeric. Pass a numeric array") from None
    if arr.ndim != ndim or arr.size == 0:
        raise ToolError(
            f"{name} has shape {arr.shape}, expected {ndim} non-empty dimensions. "
            "Pass a non-empty array, or a shorter range that contains data"
        )
    return arr


def _fl(v: float) -> float:
    return round(float(v), 6)


def _nice_step(span: float, target: int, candidates: Sequence[float] | None = None) -> float:
    target = max(target, 1)
    if candidates is None:
        mag = 10.0 ** math.floor(math.log10(span / target))
        candidates = [m * mag * 10**e for e in (0, 1) for m in (1, 2, 5)]
    for c in candidates:
        if span / c <= target:
            return float(c)
    return float(candidates[-1])


def _ticks(lo: float, hi: float, target: int, steps: Sequence[float] | None = None):
    step = _nice_step(hi - lo, target, steps)
    first = math.ceil(lo / step - 1e-9)
    vals = [i * step for i in range(first, math.floor(hi / step + 1e-9) + 1)]
    return vals, step


def _decimals(step: float) -> int:
    """Decimal places that resolve a tick ``step``."""
    return max(0, -math.floor(math.log10(step) + 1e-9))


def _fmt(v: float, step: float) -> str:
    return f"{v:.{_decimals(step)}f}"


def _fmt_time(v: float, step: float, as_clock: bool) -> str:
    if not as_clock:
        return _fmt(v, step)
    m, sec = divmod(v, 60.0)
    if step >= 1:
        return f"{int(m)}:{round(sec):02d}"
    dec = _decimals(step)
    return f"{int(m)}:{sec:0{3 + dec}.{dec}f}"


def _time_ticks(lo: float, hi: float, px: int) -> list[tuple[float, str]]:
    vals, step = _ticks(lo, hi, px // 70, _TIME_STEPS)
    clock = hi >= 120
    return [(v, _fmt_time(v, step, clock)) for v in vals]


def _hz_label(f: float) -> str:
    return f"{f / 1000:g}k" if f >= 1000 else f"{f:g}"


def _axis_check(axis: YAxis) -> None:
    if axis.kind == "pitch_class":
        return
    if not (math.isfinite(axis.lo) and math.isfinite(axis.hi) and axis.hi > axis.lo):
        raise ToolError(f"y axis range ({axis.lo}, {axis.hi}) is empty. Pass lo < hi, both finite")
    if axis.kind in ("hz_log", "mel", "notes") and axis.lo <= 0:
        raise ToolError(
            f"y axis lower bound {axis.lo} must be positive for kind '{axis.kind}'. "
            "Pass the lowest frequency in Hz (> 0)"
        )
    if axis.kind == "mel":
        hz = np.asarray(axis.rows_hz, dtype=np.float64)
        if hz.size == 0 or not (np.all(np.isfinite(hz)) and np.all(np.diff(hz) > 0)):
            raise ToolError(
                "y axis kind 'mel' needs rows_hz rising and finite. "
                "Pass the band center frequencies the analysis reports"
            )


def _axis_frac(axis: YAxis, v: float) -> float:
    if axis.kind in ("hz_log", "notes"):
        return math.log(v / axis.lo) / math.log(axis.hi / axis.lo)
    if axis.kind == "mel":
        rows = len(axis.rows_hz)
        return (float(np.interp(v, axis.rows_hz, np.arange(rows))) + 0.5) / rows
    return (v - axis.lo) / (axis.hi - axis.lo)


def _y_ticks(axis: YAxis, rows: int, px: int) -> list[tuple[float, str]]:
    """Ticks as (fraction from bottom, label)."""
    if axis.kind == "pitch_class":
        names = PITCH_CLASS_NAMES if rows == 12 else tuple(str(i) for i in range(rows))
        return [((i + 0.5) / rows, names[i]) for i in range(rows)]
    if axis.kind in ("hz_log", "mel"):
        lo, hi = (axis.rows_hz[0], axis.rows_hz[-1]) if axis.kind == "mel" else (axis.lo, axis.hi)
        return [(_axis_frac(axis, f), _hz_label(f)) for f in _ROUND_HZ if lo <= f <= hi]
    if axis.kind == "notes":
        lo_m = math.ceil(69 + 12 * math.log2(axis.lo / 440.0) - 1e-9)
        hi_m = math.floor(69 + 12 * math.log2(axis.hi / 440.0) + 1e-9)
        midis = [m for m in range(lo_m, hi_m + 1) if m % 12 == 0]
        if len(midis) < 2:
            midis = list(range(lo_m, hi_m + 1))[:: max(1, (hi_m - lo_m) // 8 + 1)]
        out = []
        for m in midis:
            name = note_name(m)
            out.append((_axis_frac(axis, 440.0 * 2 ** ((m - 69) / 12)), name))
        return out
    vals, step = _ticks(axis.lo, axis.hi, px // 30)
    fmt = _hz_label if axis.kind == "hz" else (lambda v: _fmt(v, step))
    return [(_axis_frac(axis, v), fmt(v)) for v in vals]


def _resample(m: NDArray[np.float32], n_out: int, axis: int) -> NDArray[np.float32]:
    """Mean-pool when shrinking, nearest-neighbour when growing, along one axis."""
    n = m.shape[axis]
    if n == n_out:
        return m
    if n < n_out:
        return m.take(np.arange(n_out) * n // n_out, axis=axis)
    edges = np.arange(n_out) * n // n_out
    counts = np.diff(np.append(edges, n)).astype(np.float32)
    sums = np.add.reduceat(m, edges, axis=axis)
    shape = [1] * m.ndim
    shape[axis] = n_out
    return (sums / counts.reshape(shape)).astype(np.float32)


class _Canvas:
    """Palette canvas: write pixels into ``arr`` first, then draw overlays via ``draw``."""

    def __init__(self, w: int, h: int) -> None:
        self.w, self.h = w, h
        self.arr = np.full((h, w), _BG, np.uint8)
        self._img: Image.Image | None = None
        self._draw: ImageDraw.ImageDraw | None = None

    @property
    def img(self) -> Image.Image:
        if self._img is None:
            self._img = Image.fromarray(self.arr)
            self._img.putpalette(_PALETTE)
            self._draw = ImageDraw.Draw(self._img)
        return self._img

    @property
    def draw(self) -> ImageDraw.ImageDraw:
        self.img  # noqa: B018 - builds the image and draw object
        assert self._draw is not None
        return self._draw

    def text(self, x: float, y: float, s: str, fill: int = _FG, align: str = "l") -> None:
        width = _FONT.getlength(s)
        x -= width if align == "r" else width / 2 if align == "c" else 0
        self.draw.text((round(x), round(y)), s, fill=fill, font=_FONT)

    def fit_text(self, x: float, y: float, s: str, room: float, fill: int = _FG) -> None:
        while s and _FONT.getlength(s) > room:
            s = s[:-2] + "~" if len(s) > 2 else ""
        if s:
            self.text(x, y, s, fill)


@dataclass(frozen=True)
class _Rect:
    x0: int
    y0: int
    x1: int  # exclusive
    y1: int  # exclusive

    @property
    def w(self) -> int:
        return self.x1 - self.x0

    @property
    def h(self) -> int:
        return self.y1 - self.y0


def _v_margins(h: int, lane: int = 0) -> tuple[int, int]:
    return 32 + lane, h - 34


def _rect(w: int, h: int, labels: Sequence[str], cbar: bool, lane: int = 0) -> _Rect:
    top, bottom = _v_margins(h, lane)
    left = 10 + int(max((_FONT.getlength(s) for s in labels), default=0)) + 6
    right = w - (76 if cbar else 14)
    if right - left < 40 or bottom - top < 40:
        raise ToolError(
            f"the plot area is too small after margins. Increase width and height (got {w}x{h})"
        )
    return _Rect(left, top, right, bottom)


def _head(cv: _Canvas, title: str, y_label: str, r: _Rect) -> None:
    cv.fit_text(r.x0, 6, title, cv.w - r.x0 - 8)
    cv.fit_text(r.x0, 19, y_label, r.w, _AXIS)


def _x_axis(
    cv: _Canvas,
    r: _Rect,
    lo: float,
    hi: float,
    ticks: Sequence[tuple[float, str]],
    label: str,
    grid: bool = False,
) -> None:
    d = cv.draw
    for v, s in ticks:
        x = r.x0 + (v - lo) / (hi - lo) * r.w
        if grid:
            d.line([(x, r.y0), (x, r.y1 - 1)], fill=_GRID)
        d.line([(x, r.y1), (x, r.y1 + 3)], fill=_AXIS)
        cv.text(x, r.y1 + 5, s, align="c")
    cv.text(r.x0 + r.w / 2, r.y1 + 18, label, _AXIS, "c")


def _y_axis(cv: _Canvas, r: _Rect, ticks: Sequence[tuple[float, str]], grid: bool = False) -> None:
    d = cv.draw
    for frac, s in ticks:
        y = r.y1 - 1 - frac * r.h
        if grid:
            d.line([(r.x0, y), (r.x1 - 1, y)], fill=_GRID)
        d.line([(r.x0 - 3, y), (r.x0, y)], fill=_AXIS)
        cv.text(r.x0 - 5, y - _FH / 2, s, align="r")


def _frame(cv: _Canvas, r: _Rect) -> None:
    cv.draw.rectangle([r.x0 - 1, r.y0 - 1, r.x1, r.y1], outline=_AXIS)


def _colorbar(
    cv: _Canvas,
    r: _Rect,
    vmin: float,
    vmax: float,
    label: str,
) -> None:
    x0 = r.x1 + 14
    ramp = np.linspace(_LEVELS - 1, 0, r.h).round().astype(np.uint8)
    cv.arr[r.y0 : r.y1, x0 : x0 + 12] = ramp[:, None]
    cv.draw.rectangle([x0 - 1, r.y0 - 1, x0 + 12, r.y1], outline=_AXIS)
    vals, step = _ticks(vmin, vmax, max(r.h // 40, 2))
    for v in vals:
        y = r.y1 - 1 - (v - vmin) / (vmax - vmin) * (r.h - 1)
        cv.draw.line([(x0 + 12, y), (x0 + 15, y)], fill=_AXIS)
        cv.text(x0 + 17, y - _FH / 2, _fmt(v, step))
    cv.text(x0, r.y0 - 14, label, _AXIS)


# Posterize steps, coarser by one level each; the first is lossless.
_POSTERIZE_STEPS = (1, 4, 16)
# (posterize step, scale) tried in order until the PNG fits.
_ATTEMPTS = [(step, 1.0) for step in _POSTERIZE_STEPS] + [
    (16, s) for s in (0.85, 0.7, 0.55, 0.4, 0.28, 0.18, 0.1)
]


def _encode(img: Image.Image) -> tuple[bytes, Image.Image]:
    """Encode as PNG at or under MAX_BYTES: posterize data levels, then shrink."""
    lut = [
        [i // step * step if i < _LEVELS else i for i in range(256)] for step in _POSTERIZE_STEPS
    ]
    data, cand = b"", img
    for step, scale in _ATTEMPTS:
        cand = img.point(lut[_POSTERIZE_STEPS.index(step)]) if step > 1 else img
        if scale < 1.0:
            size = (max(int(img.width * scale), 16), max(int(img.height * scale), 16))
            cand = cand.resize(size, Image.Resampling.NEAREST)
        buf = io.BytesIO()
        cand.save(buf, format="PNG", optimize=True)
        data = buf.getvalue()
        if len(data) <= MAX_BYTES:
            break
    return data, cand


def _finish(cv: _Canvas, meta: dict[str, Any], clamped: bool) -> tuple[bytes, dict[str, Any]]:
    data, final = _encode(cv.img)
    meta["image"] = {
        "width": final.width,
        "height": final.height,
        "bytes": len(data),
        "clamped_to_max_side": clamped,
        "reduced_to_fit_size_limit": final.size != cv.img.size,
    }
    return data, meta


# --- public drawing functions ------------------------------------------------------


def heatmap(
    matrix: ArrayLike,
    *,
    x_range: tuple[float, float],
    y_axis: YAxis,
    title: str,
    value_range: tuple[float, float] | None = None,
    value_label: str = "dB",
    x_label: str = "time (s)",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
    square: bool = False,
) -> tuple[bytes, dict[str, Any]]:
    """Draw a (rows, cols) matrix as a colour map with a colour bar.

    Columns span ``x_range`` (seconds); rows follow ``y_axis``. Without ``value_range``
    the colour scale is [max - DB_RANGE, max] clipped to the data minimum. Large matrices are
    mean-pooled to the pixel grid. ``square`` fits a square plot (similarity matrices).
    """
    m = _numeric_array("matrix", matrix, 2).astype(np.float32)
    w, h, clamped = _size(width, height)
    x0, x1 = float(x_range[0]), float(x_range[1])
    if not x1 > x0:
        raise ToolError(f"x range ({x0}, {x1}) is empty. Pass start < end")
    _axis_check(y_axis)
    if y_axis.kind == "mel" and len(y_axis.rows_hz) != m.shape[0]:
        raise ToolError(
            f"y axis has {len(y_axis.rows_hz)} rows_hz for a matrix of {m.shape[0]} rows. "
            "Pass one center frequency per row"
        )
    finite = np.isfinite(m)
    if not finite.any():
        raise ToolError("matrix has no finite values. Pass analyzed data for a non-silent range")
    if value_range is None:
        vmax = float(m[finite].max())
        vmin = max(float(m[finite].min()), vmax - DB_RANGE)
    else:
        vmin, vmax = float(value_range[0]), float(value_range[1])
    if vmax <= vmin:
        vmax = vmin + 1.0
    m = np.where(finite, m, np.float32(vmin))

    top, bottom = _v_margins(h)
    ticks = _y_ticks(y_axis, m.shape[0], bottom - top)
    r = _rect(w, h, [s for _, s in ticks], cbar=True)
    if square:
        side = min(r.w, r.h)
        r = _Rect(r.x0, r.y0, r.x0 + side, r.y0 + side)
    pooled = _resample(_resample(m, r.w, 1), r.h, 0)
    levels = (np.clip((pooled - vmin) / (vmax - vmin), 0, 1) * (_LEVELS - 1)).round()
    cv = _Canvas(w, h)
    cv.arr[r.y0 : r.y1, r.x0 : r.x1] = levels[::-1].astype(np.uint8)
    _colorbar(cv, r, vmin, vmax, value_label)
    _head(cv, title, y_axis.label, r)
    _x_axis(cv, r, x0, x1, _time_ticks(x0, x1, r.w), x_label)
    _y_axis(cv, r, ticks)
    _frame(cv, r)
    meta = {
        "x_range": [_fl(x0), _fl(x1)],
        "y_axis": {"kind": y_axis.kind, "range": [_fl(y_axis.lo), _fl(y_axis.hi)]},
        "value_range": [_fl(vmin), _fl(vmax)],
        "value_label": value_label,
        "matrix_shape": list(m.shape),
        "plot_px": [r.w, r.h],
        "pixel_width_sec": _fl((x1 - x0) / r.w),
    }
    return _finish(cv, meta, clamped)


def square_matrix(
    matrix: ArrayLike,
    *,
    x_range: tuple[float, float],
    title: str,
    value_range: tuple[float, float] = (0.0, 1.0),
    value_label: str = "similarity",
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[bytes, dict[str, Any]]:
    """Draw a time-by-time matrix (self-similarity) in a square plot, time on both axes."""
    axis = YAxis("linear", float(x_range[0]), float(x_range[1]), "time (s)")
    return heatmap(
        matrix,
        x_range=x_range,
        y_axis=axis,
        title=title,
        value_range=value_range,
        value_label=value_label,
        width=width,
        height=height,
        square=True,
    )


def waveform(
    channels: ArrayLike,
    sample_rate: float,
    start_time: float,
    *,
    title: str,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[bytes, dict[str, Any]]:
    """Draw a min/max envelope per pixel column, one lane per channel.

    ``channels`` is (n,) or (n_channels, n); the time axis starts at ``start_time``.
    """
    x = np.asarray(channels, dtype=np.float32)
    x = np.nan_to_num(
        _numeric_array("channels", x[None, :] if x.ndim == 1 else x, 2).astype(np.float32)
    )
    if not sample_rate > 0:
        raise ToolError(f"sample_rate {sample_rate} is invalid. Pass a positive rate in Hz")
    nch, n = x.shape
    w, h, clamped = _size(width, height)
    r = _rect(w, h, ["-1.0"], cbar=False)
    lane = r.h // nch
    if lane < 24:
        raise ToolError(
            f"{nch} channels do not fit in height {h}. Increase height or select fewer channels"
        )
    t0 = float(start_time)
    t1 = t0 + n / float(sample_rate)
    peak = float(np.abs(x).max())
    amp = max(1.0, peak * 1.02)
    edges = np.arange(r.w) * n // r.w
    half = (lane - 1) / 2
    cv = _Canvas(w, h)
    d = cv.draw
    _x_axis(cv, r, t0, t1, _time_ticks(t0, t1, r.w), "time (s)", grid=True)
    for c in range(nch):
        ly0 = r.y0 + c * lane
        mid = ly0 + half
        if n >= r.w:
            mn = np.minimum.reduceat(x[c], edges)
            mx = np.maximum.reduceat(x[c], edges)
        else:
            mn = mx = x[c][edges]
        d.line([(r.x0, mid), (r.x1 - 1, mid)], fill=_GRID)
        for px in range(r.w):
            ya = mid - mx[px] / amp * half
            yb = mid - mn[px] / amp * half
            d.line([(r.x0 + px, ya), (r.x0 + px, max(yb, ya + 1))], fill=_WAVE)
        for v in (1.0, 0.0, -1.0):
            y = mid - v / amp * half
            d.line([(r.x0 - 3, y), (r.x0, y)], fill=_AXIS)
            cv.text(
                r.x0 - 5, y - _FH / 2 + (4 if v > 0 else -4 if v < 0 else 0), f"{v:g}", align="r"
            )
        if nch > 1:
            cv.text(r.x1 - 4, ly0 + 2, f"ch{c + 1}", _AXIS, "r")
        if c:
            d.line([(r.x0, ly0), (r.x1 - 1, ly0)], fill=_AXIS)
    _head(cv, title, "amplitude", r)
    _frame(cv, r)
    meta = {
        "x_range": [_fl(t0), _fl(t1)],
        "amplitude_range": [_fl(-amp), _fl(amp)],
        "peak": _fl(peak),
        "n_channels": nch,
        "n_samples": n,
        "plot_px": [r.w, r.h],
        "pixel_width_sec": _fl((t1 - t0) / r.w),
    }
    return _finish(cv, meta, clamped)


def curves(
    t: ArrayLike,
    series: Mapping[str, ArrayLike],
    *,
    y_label: str,
    title: str,
    x_range: tuple[float, float] | None = None,
    y_range: tuple[float, float] | None = None,
    y_scale: Literal["linear", "log", "notes"] = "linear",
    markers: Sequence[float] | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[bytes, dict[str, Any]]:
    """Draw one or more series against time; NaN breaks a line (unvoiced frames).

    ``y_scale`` ``log`` and ``notes`` need positive values (Hz); ``notes`` labels the axis
    with note names. ``markers`` are times drawn as vertical lines (onsets).
    """
    tt = _numeric_array("t", t, 1)
    if not series:
        raise ToolError("no series given. Pass at least one named series")
    data: dict[str, NDArray[np.float64]] = {}
    for name, values in series.items():
        a = _numeric_array(f"series '{name}'", values, 1)
        if a.shape != tt.shape:
            raise ToolError(
                f"series '{name}' has {a.size} points but t has {tt.size}. Pass equal lengths"
            )
        data[name] = a
    w, h, clamped = _size(width, height)
    x0, x1 = (float(tt.min()), float(tt.max())) if x_range is None else map(float, x_range)
    if x1 <= x0:
        x1 = x0 + 1.0
    positive = y_scale != "linear"
    allv = np.concatenate(
        [a[np.isfinite(a) & (a > 0 if positive else True)] for a in data.values()]
    )
    if y_range is None:
        if allv.size == 0:
            raise ToolError(
                "series have no finite values. Pass data from a range that contains signal"
            )
        lo, hi = float(allv.min()), float(allv.max())
        if positive:
            lo, hi = lo / 1.1, hi * 1.1
        else:
            pad = (hi - lo) * 0.05 or 0.5
            lo, hi = lo - pad, hi + pad
    else:
        lo, hi = float(y_range[0]), float(y_range[1])
    kind: YKind = "linear" if y_scale == "linear" else "hz_log" if y_scale == "log" else "notes"
    axis = YAxis(kind, lo, hi, y_label)
    _axis_check(axis)

    top, bottom = _v_margins(h)
    ticks = _y_ticks(axis, 0, bottom - top)
    r = _rect(w, h, [s for _, s in ticks], cbar=False)
    cv = _Canvas(w, h)
    d = cv.draw
    _x_axis(cv, r, x0, x1, _time_ticks(x0, x1, r.w), "time (s)", grid=True)
    _y_axis(cv, r, ticks, grid=True)
    inside = (tt >= x0) & (tt <= x1)
    xs = r.x0 + (tt - x0) / (x1 - x0) * (r.w - 1)
    col = np.clip(np.round(xs - r.x0), 0, r.w - 1).astype(int)
    for i, (name, a) in enumerate(data.items()):
        ok = inside & np.isfinite(a) & (a > 0 if positive else True)
        if axis.kind == "linear":
            fy = (a - lo) / (hi - lo)
        else:
            fy = np.log(np.where(ok, a, 1.0) / lo) / math.log(hi / lo)
        py = r.y1 - 1 - fy * (r.h - 1)
        ok &= (fy >= -0.02) & (fy <= 1.02)
        colour = _CURVES[i % len(_CURVES)]
        if int(ok.sum()) > r.w:
            cnt = np.bincount(col[ok], minlength=r.w).astype(np.float64)
            sy = np.bincount(col[ok], weights=py[ok], minlength=r.w)
            have = cnt > 0
            px_, py_ = np.nonzero(have)[0] + r.x0, sy[have] / cnt[have]
            brk = np.nonzero(np.diff(np.nonzero(have)[0]) > 1)[0] + 1
        else:
            px_, py_ = xs[ok], py[ok]
            idx = np.nonzero(ok)[0]
            brk = np.nonzero(np.diff(idx) > 1)[0] + 1
        for xr, yr in zip(np.split(px_, brk), np.split(py_, brk), strict=True):
            pts = list(zip(xr.tolist(), yr.tolist(), strict=True))
            if len(pts) == 1:
                d.point(pts[0], fill=colour)
            elif pts:
                d.line(pts, fill=colour)
        cv.text(r.x1 - 6, r.y0 + 3 + i * (_FH + 1), name, colour, "r")
    drawn = 0
    if markers is not None:
        mk = np.asarray(markers, dtype=np.float64)
        mk = mk[np.isfinite(mk) & (mk >= x0) & (mk <= x1)]
        mpx = np.unique(np.round(r.x0 + (mk - x0) / (x1 - x0) * (r.w - 1)).astype(int))
        for px in mpx.tolist():
            d.line([(px, r.y0), (px, r.y1 - 1)], fill=_MARK)
        drawn = int(mk.size)
    _head(cv, title, y_label, r)
    _frame(cv, r)
    meta: dict[str, Any] = {
        "x_range": [_fl(x0), _fl(x1)],
        "y_range": [_fl(lo), _fl(hi)],
        "y_scale": y_scale,
        "series": list(data),
        "n_points": int(tt.size),
        "plot_px": [r.w, r.h],
        "pixel_width_sec": _fl((x1 - x0) / r.w),
    }
    if markers is not None:
        meta["n_markers_drawn"] = drawn
    return _finish(cv, meta, clamped)


def piano_roll(
    notes: Sequence[Note],
    *,
    title: str,
    range_ppq: tuple[float, float] | None = None,
    chords: Sequence[Chord] | None = None,
    bar_lines: Sequence[float] | None = None,
    first_bar: int = 1,
    track_names: Mapping[int, str] | None = None,
    width: int = DEFAULT_WIDTH,
    height: int = DEFAULT_HEIGHT,
) -> tuple[bytes, dict[str, Any]]:
    """Draw notes as rectangles (pitch up, quarter notes right), shaded by velocity per track.

    ``bar_lines`` are the PPQ positions of bar starts (labelled from ``first_bar``);
    without them the axis is labelled in quarter notes. ``chords`` fill a strip above the plot.
    Tracks beyond the 8 palette colours wrap around.
    """
    w, h, clamped = _size(width, height)
    if not notes:
        raise ToolError("there are no notes to draw. Pass a source or range that contains notes")
    b0, b1 = (
        (min(n[1] for n in notes), max(n[1] + n[2] for n in notes))
        if range_ppq is None
        else (float(range_ppq[0]), float(range_ppq[1]))
    )
    if not b1 > b0:
        raise ToolError(f"PPQ range ({b0}, {b1}) is empty. Pass start < end")
    vis = [n for n in notes if n[1] < b1 and n[1] + n[2] > b0]
    if not vis:
        raise ToolError(f"no notes fall in PPQ {b0:g}-{b1:g}. Pass a range that contains notes")
    pmin = int(min(n[0] for n in vis))
    pmax = int(max(n[0] for n in vis))
    pmin, pmax = pmin - 1, pmax + 1
    if pmax - pmin < 11:
        pad = 11 - (pmax - pmin)
        pmin, pmax = pmin - pad // 2, pmax + pad - pad // 2
    rows = pmax - pmin + 1
    lane = 14 if chords else 0
    labels = [note_name(p) for p in range(pmin, pmax + 1) if p % 12 == 0] or ["C-1"]
    r = _rect(w, h, labels, cbar=False, lane=lane)
    rh = r.h / rows
    px_per_beat = r.w / (b1 - b0)

    def bx(beat: float) -> float:
        return r.x0 + (beat - b0) * px_per_beat

    cv = _Canvas(w, h)
    for p in range(pmin, pmax + 1):
        if p % 12 in (1, 3, 6, 8, 10):
            ya = r.y0 + round((pmax - p) * rh)
            yb = r.y0 + round((pmax - p + 1) * rh)
            cv.arr[ya:yb, r.x0 : r.x1] = _LANE
    d = cv.draw
    for p in range(pmin, pmax + 1):
        if p % 12 == 0:
            y = r.y0 + (pmax - p + 1) * rh
            d.line([(r.x0, y), (r.x1 - 1, y)], fill=_GRID)
            cv.text(r.x0 - 5, y - rh / 2 - _FH / 2, note_name(p), align="r")
    if px_per_beat >= 8:
        for b in range(math.ceil(b0), math.floor(b1) + 1):
            d.line([(bx(b), r.y0), (bx(b), r.y1 - 1)], fill=_LANE)
    if bar_lines is not None:
        bars = [(i, float(b)) for i, b in enumerate(bar_lines) if b0 <= b <= b1]
        gap = (
            min(b - a for (_, a), (_, b) in itertools.pairwise(bars)) if len(bars) > 1 else b1 - b0
        )
        stride = max(1, math.ceil(30 / max(gap * px_per_beat, 1)))
        for i, b in bars:
            d.line([(bx(b), r.y0), (bx(b), r.y1 - 1)], fill=_GRID)
            if i % stride == 0:
                d.line([(bx(b), r.y1), (bx(b), r.y1 + 3)], fill=_AXIS)
                cv.text(bx(b), r.y1 + 5, str(first_bar + i), align="c")
        cv.text(r.x0 + r.w / 2, r.y1 + 18, "bar", _AXIS, "c")
    else:
        vals, step = _ticks(b0, b1, r.w // 60)
        _x_axis(cv, r, b0, b1, [(v, _fmt(v, step)) for v in vals], "quarter notes")
    tracks = sorted({int(n[4]) for n in vis})
    for pitch, start, dur, vel, trk in sorted(vis, key=lambda n: n[3]):
        xa = max(bx(start), r.x0)
        xb = min(bx(start + dur), r.x1)
        ya = r.y0 + (pmax - int(pitch)) * rh
        shade = 0 if vel < 43 else 1 if vel < 86 else 2
        colour = _track_colour(trk, shade)
        d.rectangle([xa, ya, max(xb - 1, xa), max(ya + rh - 1, ya)], fill=colour)
    for k, trk in enumerate(tracks):
        name = track_names.get(trk, f"track {trk}") if track_names else f"track {trk}"
        cv.text(r.x1 - 6, r.y0 + 3 + k * (_FH + 1), name, _track_colour(trk, 2), "r")
    n_chords = 0
    if chords:
        for sym, cs, ce in chords:
            if ce <= b0 or cs >= b1:
                continue
            xa, xb = max(bx(cs), r.x0), min(bx(ce), r.x1)
            d.rectangle([xa, r.y0 - lane, xb, r.y0 - 2], fill=_CHORD, outline=_AXIS)
            cv.fit_text(xa + 3, r.y0 - lane + 1, str(sym), xb - xa - 5)
            n_chords += 1
    _head(cv, title, "pitch", r)
    _frame(cv, r)
    meta = {
        "range_ppq": [_fl(b0), _fl(b1)],
        "pitch_range": [pmin, pmax],
        "n_notes_drawn": len(vis),
        "tracks": tracks,
        "n_chords_drawn": n_chords,
        "plot_px": [r.w, r.h],
        "pixel_width_ppq": _fl((b1 - b0) / r.w),
    }
    return _finish(cv, meta, clamped)
