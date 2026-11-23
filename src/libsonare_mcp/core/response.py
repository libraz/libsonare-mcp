"""Response shaping: JSON sanitizing and the character budget.

A tool returns one JSON text block. A number follows the library's wire rule: ``null`` is a
level at its infinite end (silence, -inf dB) and an absent key is a value that was not
measured. :func:`num` maps a computed value onto that rule, :data:`ABSENT` marks a key to
drop, and a raw non-finite number that bypassed :func:`num` is mapped the same way with a
warning. Numpy scalars and arrays and libsonare's record dataclasses become plain Python values
(record fields are already snake_case), and a payload over the budget is
cut down field by field in the tool's declared ``truncatable`` order, each array to the
longest prefix that fits (binary search). When the non-array part alone is over budget,
the full payload is spilled to a JSON file and the response carries the summary and
the file path only.
"""

from __future__ import annotations

import dataclasses
import json
import math
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, Literal

import numpy as np

from .errors import env_number

MAX_CHARS_ENV = "SONARE_MCP_MAX_RESPONSE_CHARS"
DEFAULT_MAX_CHARS = 20000

# Position keys a truncated list's next item may carry; the cursor repeats it as ``next_<key>``.
CURSOR_KEYS: tuple[str, ...] = ("time_sec", "start_sec", "start_ppq", "position_ppq")


class Absent:
    """The value of a key that was not measured; :func:`sanitize` drops the key."""

    def __bool__(self) -> bool:
        return False

    def __repr__(self) -> str:
        return "ABSENT"


ABSENT = Absent()

# A reported number: a float, ``None`` for a level at its infinite end, or ABSENT.
Reported = float | None | Absent


def num(value: Any, digits: int = 3) -> Reported:
    """Round a number onto the wire rule: +-inf is ``None``, missing or NaN is ABSENT."""
    if value is None or isinstance(value, Absent):
        return ABSENT
    number = float(value)
    if math.isnan(number):
        return ABSENT
    # Adding 0.0 turns the -0.0 a small negative value rounds to into 0.0.
    return round(number, digits) + 0.0 if math.isfinite(number) else None


def diff(a: Reported, b: Reported, digits: int = 2) -> Reported:
    """``a - b`` of two reported numbers: a silent side makes it silent (null), and an
    unmeasured side leaves it unmeasured."""
    if isinstance(a, Absent) or isinstance(b, Absent):
        return ABSENT
    return None if a is None or b is None else num(a - b, digits)


def page(
    items: list[Any], offset: int, limit: int, field: str, truncated: list[dict[str, Any]]
) -> list[Any]:
    """The ``offset``/``limit`` slice of ``items``.

    Records a cursor when more remain, and the total when ``offset`` is past the end.
    """
    sliced = items[offset : offset + limit]
    record: dict[str, Any] = {"field": field, "returned": len(sliced), "total": len(items)}
    if offset + len(sliced) < len(items):
        truncated.append({**record, "next_offset": offset + len(sliced)})
    elif offset > 0 and not sliced:
        truncated.append(record)
    return sliced


def max_chars() -> int:
    """The response budget in characters."""
    return int(env_number(MAX_CHARS_ENV, DEFAULT_MAX_CHARS, minimum=1, integer=True))


def sanitize(value: Any, warnings: list[str], where: str = "") -> Any:
    """Convert to JSON-native values; a non-finite number follows :func:`num` with a warning."""
    if isinstance(value, Mapping):
        out = {
            str(k): sanitize(v, warnings, f"{where}.{k}" if where else str(k))
            for k, v in value.items()
        }
        return {k: v for k, v in out.items() if not isinstance(v, Absent)}
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        fields = {f.name: getattr(value, f.name) for f in dataclasses.fields(value)}
        return sanitize(fields, warnings, where)
    if isinstance(value, np.ndarray):
        return sanitize(value.tolist(), warnings, where)
    if isinstance(value, list | tuple):
        # A list keeps its positions, so an unmeasured item stays as a null placeholder.
        return [_item(v, warnings, where) for v in value]
    if isinstance(value, np.generic):
        return sanitize(value.item(), warnings, where)
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, float) and not math.isfinite(value):
        _warn(warnings, where, value, "left out" if math.isnan(value) else "returned as null")
        return num(value)
    return value


def _item(value: Any, warnings: list[str], where: str) -> Any:
    if isinstance(value, float) and math.isnan(value):
        _warn(warnings, where, value, "returned as null")
        return None
    out = sanitize(value, warnings, where)
    return None if isinstance(out, Absent) else out


def _warn(warnings: list[str], where: str, value: float, shown: str) -> None:
    note = f"{where or 'a value'} was not finite ({value}) and is {shown}"
    if note not in warnings:
        warnings.append(note)


def dumps(data: Mapping[str, Any]) -> str:
    """Serialize a sanitized payload compactly."""
    return json.dumps(data, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _get(data: Mapping[str, Any], dotted: str) -> Any:
    node: Any = data
    for part in dotted.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return None
        node = node[part]
    return node


def _set(data: dict[str, Any], dotted: str, value: Any) -> None:
    parts = dotted.split(".")
    node = data
    for part in parts[:-1]:
        node = node[part]
    node[parts[-1]] = value


def _copy_path(data: dict[str, Any], dotted: str) -> dict[str, Any]:
    """Shallow-copy the dicts along ``dotted`` so the original payload is untouched."""
    root = dict(data)
    node = root
    for part in dotted.split(".")[:-1]:
        node[part] = dict(node[part])
        node = node[part]
    return root


def _cursor(items: Sequence[Any], returned: int, offset: int) -> dict[str, Any]:
    entry: dict[str, Any] = {"next_offset": offset + returned}
    nxt = items[returned] if returned < len(items) else None
    if isinstance(nxt, Mapping):
        for key in CURSOR_KEYS:
            if key in nxt:
                entry[f"next_{key}"] = nxt[key]
                break
    return entry


def _with_prefix(
    data: dict[str, Any], field: str, items: list[Any], n: int, offset: int
) -> dict[str, Any]:
    """``data`` with ``field`` cut to its first ``n`` items and a ``truncated`` record."""
    candidate = _copy_path(data, field)
    _set(candidate, field, items[:n])
    # A cursor page() already recorded for this field is replaced, keeping its full total.
    kept = [r for r in data.get("truncated", []) if r.get("field") != field]
    paged = next((r for r in data.get("truncated", []) if r.get("field") == field), None)
    total = paged["total"] if paged is not None else len(items)
    record: dict[str, Any] = {"field": field, "returned": n, "total": total}
    record.update(_cursor(items, n, offset))
    candidate["truncated"] = [*kept, record]
    return candidate


def fit_budget(
    data: dict[str, Any],
    truncatable: Sequence[str],
    *,
    limit: int | None = None,
    offsets: Mapping[str, int] | None = None,
    spill: Callable[[str], Path] | None = None,
) -> dict[str, Any]:
    """Return ``data`` cut down to fit ``limit`` characters (see module docstring).

    ``offsets`` gives the request offset per field so ``next_offset`` continues paging.
    ``spill`` receives the full serialized payload and returns the file it wrote.
    """
    limit = max_chars() if limit is None else limit
    if len(dumps(data)) <= limit:
        return data
    current = data
    for field in truncatable:
        items = _get(current, field)
        if not isinstance(items, list) or not items:
            continue
        offset = (offsets or {}).get(field, 0)
        lo, hi = 0, len(items)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if len(dumps(_with_prefix(current, field, items, mid, offset))) <= limit:
                lo = mid
            else:
                hi = mid - 1
        current = _with_prefix(current, field, items, lo, offset)
        if len(dumps(current)) <= limit:
            return current
    if spill is None:
        return current
    path = spill(dumps(data))
    reduced: dict[str, Any] = {
        "summary": data.get("summary", ""),
        "files": [*data.get("files", []), {"path": str(path), "kind": "json"}],
        "warnings": [
            *data.get("warnings", []),
            f"the full result exceeded the {limit}-character response budget; it is in {path}",
        ],
    }
    return reduced


Resolution = Literal["none", "coarse", "medium", "fine"]
SeriesResolution = Literal["coarse", "medium", "fine"]
POINTS_PER_SECOND: dict[str, float] = {"coarse": 0.5, "medium": 1.0, "fine": 4.0}
DEFAULT_LIMIT = 200
RESOLUTION_HELP = (
    "Time-series density: none returns summary statistics only; coarse 0.5, medium 1 and "
    "fine 4 points per second return a list of points with time_sec and the measured value."
)


def series_grid(times: np.ndarray, resolution: str) -> np.ndarray:
    """Indices into ``times`` closest to a regular grid at the resolution's rate."""
    step = 1.0 / POINTS_PER_SECOND[resolution]
    grid = np.arange(times[0], times[-1] + 1e-9, step)
    pos = np.interp(grid, times, np.arange(times.size))
    return np.clip(np.rint(pos).astype(int), 0, times.size - 1)


def series_points(
    times: np.ndarray,
    values: np.ndarray,
    resolution: str,
    offset: float,
    value_key: str,
    digits: int = 3,
) -> list[dict[str, Any]]:
    """``[{time_sec, <value_key>}]`` resampled to the resolution; ``offset`` moves the time
    onto the file timeline."""
    times = np.asarray(times, dtype=float)
    values = np.asarray(values, dtype=float)
    if times.size == 0:
        return []
    return [
        {"time_sec": round(float(times[i] + offset), 3), value_key: num(values[i], digits)}
        for i in series_grid(times, resolution)
    ]


def summary_first(data: dict[str, Any], warnings: list[str]) -> dict[str, Any]:
    """``data`` with ``summary`` first and ``warnings`` (the caller's, then its own) last."""
    merged = [*warnings, *data.pop("warnings", [])]
    out = {"summary": data.pop("summary"), **data}
    if merged:
        out["warnings"] = merged
    return out


def stated(value: Reported, unit: str) -> str:
    """A reported number for a summary sentence, worded by the same rule as the data."""
    if isinstance(value, Absent):
        return "not measured"
    return "silent" if value is None else f"{value} {unit}"


def round_to(value: float, digits: int = 3) -> float:
    return round(float(value), digits) + 0.0
