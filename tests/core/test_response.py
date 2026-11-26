from __future__ import annotations

import dataclasses
import json
import math
from pathlib import Path

import numpy as np
import pytest

from libsonare_mcp.core import response


def test_sanitize_numpy_and_non_finite() -> None:
    warnings: list[str] = []
    data = response.sanitize(
        {"a": np.float32(1.5), "b": np.arange(3), "c": {"d": float("inf")}, "p": Path("/x")},
        warnings,
    )
    assert data == {"a": 1.5, "b": [0, 1, 2], "c": {"d": None}, "p": "/x"}
    assert warnings == ["c.d was not finite (inf) and is returned as null"]


@dataclasses.dataclass(frozen=True)
class _Inner:
    gain_db: float


@dataclasses.dataclass(frozen=True)
class _Record:
    name: str
    inner: _Inner
    values: tuple[float, ...]


def test_sanitize_dataclass_records() -> None:
    warnings: list[str] = []
    data = response.sanitize({"r": _Record("x", _Inner(float("nan")), (1.0, 2.0))}, warnings)
    assert data == {"r": {"name": "x", "inner": {}, "values": [1.0, 2.0]}}
    assert warnings == ["r.inner.gain_db was not finite (nan) and is left out"]


def test_sanitize_keeps_a_list_position_as_null() -> None:
    warnings: list[str] = []
    data = response.sanitize({"v": [1.0, float("nan"), float("-inf")]}, warnings)
    assert data == {"v": [1.0, None, None]}
    assert warnings == [
        "v was not finite (nan) and is returned as null",
        "v was not finite (-inf) and is returned as null",
    ]


@pytest.mark.parametrize(
    ("a", "b", "expected"),
    [(1.0, 0.25, 0.75), (None, 1.0, None), (1.0, None, None), (response.ABSENT, None, "absent")],
)
def test_diff_keeps_the_three_states(a, b, expected) -> None:
    got = response.diff(a, b)
    assert got is response.ABSENT if expected == "absent" else got == expected


def test_under_budget_is_untouched() -> None:
    data = {"summary": "s", "rows": [1, 2, 3]}
    assert response.fit_budget(data, ("rows",), limit=1000) is data


def test_truncates_in_declared_order_to_longest_prefix() -> None:
    data = {
        "summary": "s",
        "first": [{"time_sec": i, "value": i} for i in range(20)],
        "second": list(range(1000)),
    }
    out = response.fit_budget(data, ("second", "first"), limit=1200, offsets={"first": 50})
    text = response.dumps(out)
    assert len(text) <= 1200
    assert out["first"] == data["first"]  # the first declared field was enough
    second = out["truncated"][0]
    assert second["field"] == "second" and second["total"] == 1000
    assert out["second"] == list(range(second["returned"]))
    # one more element would not fit
    bigger = dict(out, second=list(range(second["returned"] + 1)))
    assert len(response.dumps(bigger)) > 1200


def test_cursor_carries_next_offset_and_start() -> None:
    data = {"summary": "s", "series": [{"time_sec": i * 0.5, "value": i} for i in range(400)]}
    out = response.fit_budget(data, ("series",), limit=2000, offsets={"series": 10})
    record = out["truncated"][0]
    n = record["returned"]
    assert record["next_offset"] == 10 + n
    assert record["next_time_sec"] == n * 0.5


def test_dotted_field_and_original_unchanged() -> None:
    data = {"summary": "s", "tempo": {"curve": list(range(2000)), "bpm": 120}}
    out = response.fit_budget(data, ("tempo.curve",), limit=800)
    assert len(out["tempo"]["curve"]) < 2000
    assert out["tempo"]["bpm"] == 120
    assert len(data["tempo"]["curve"]) == 2000


def test_spills_when_the_rest_is_too_big(tmp_path: Path) -> None:
    data = {"summary": "big", "blob": "x" * 5000, "rows": list(range(10))}
    written: list[str] = []

    def spill(text: str) -> Path:
        written.append(text)
        path = tmp_path / "spill.json"
        path.write_text(text)
        return path

    out = response.fit_budget(data, ("rows",), limit=1000, spill=spill)
    assert out["summary"] == "big"
    assert out["files"] == [{"path": str(tmp_path / "spill.json"), "kind": "json"}]
    assert json.loads(written[0]) == data
    assert len(response.dumps(out)) <= 1000


@pytest.mark.parametrize("value", [-0.0004, -0.0, -1e-12])
def test_a_value_that_rounds_to_zero_is_reported_as_positive_zero(value: float) -> None:
    reported = response.num(value, 3)
    assert isinstance(reported, float)
    assert math.copysign(1.0, reported) == 1.0
    assert math.copysign(1.0, response.round_to(value, 3)) == 1.0
    assert json.dumps(response.diff(1.0, 1.0004, 2)) == "0.0"


def test_a_budget_cut_after_paging_leaves_one_cursor_for_the_field() -> None:
    rows = [{"time_sec": float(i), "value": "x" * 40} for i in range(1000)]
    truncated: list[dict[str, object]] = []
    sliced = response.page(rows, 100, 300, "rows", truncated)
    data = {"summary": "s", "rows": sliced, "truncated": truncated}
    out = response.fit_budget(data, ("rows",), limit=4000, offsets={"rows": 100})
    records = [r for r in out["truncated"] if r["field"] == "rows"]
    assert len(records) == 1, records
    assert records[0]["next_offset"] == 100 + len(out["rows"]) < 400
    assert records[0]["total"] == 1000
