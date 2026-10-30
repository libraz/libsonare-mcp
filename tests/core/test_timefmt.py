from __future__ import annotations

import math

import pytest
from pydantic import ValidationError

from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.timefmt import TimeRange, check_range, format_time, parse_time


@pytest.mark.parametrize(
    ("value", "seconds"),
    [
        (0, 0.0),
        (-0.0, 0.0),
        (12.5, 12.5),
        ("0:30", 30.0),
        ("1:05.250", 65.25),
        ("1:02:03", 3723.0),
        ("1:02:03.5", 3723.5),
        ("10:00", 600.0),
    ],
)
def test_accepts(value, seconds) -> None:
    got = parse_time(value)
    assert got == seconds
    assert math.copysign(1.0, got) == 1.0


@pytest.mark.parametrize(
    "value",
    [float("nan"), float("inf"), float("-inf"), -1, "abc", "1:60", "1:60:00", "90", True, None, ""],
)
def test_rejects(value) -> None:
    with pytest.raises(ValueError):
        parse_time(value)


def test_range_requires_order() -> None:
    TimeRange.model_validate_json('{"start": "0:01", "end": 2}')
    for bad in (
        '{"start": 2, "end": 2}',
        '{"start": 3, "end": 2}',
        '{"start": 0, "end": 1, "x": 1}',
    ):
        with pytest.raises(ValidationError):
            TimeRange.model_validate_json(bad)


def test_check_range_rejects_past_end_with_length() -> None:
    window = TimeRange.model_validate_json('{"start": 1, "end": 12}')
    with pytest.raises(ToolError, match=r"length 0:10\.000"):
        check_range("audio_info", window, 10.0)
    assert check_range("audio_info", None, 10.0) == (0.0, 10.0)
    ok = TimeRange.model_validate_json('{"start": 1, "end": 10}')
    assert check_range("audio_info", ok, 10.0) == (1.0, 10.0)


def test_format_time() -> None:
    assert format_time(65.25) == "1:05.250"
    assert format_time(3723.5) == "1:02:03.500"
