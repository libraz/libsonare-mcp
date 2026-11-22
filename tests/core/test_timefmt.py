from __future__ import annotations

import pytest
from pydantic import TypeAdapter, ValidationError

from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.timefmt import TimeRange, TimeValue, check_range, format_time


@pytest.mark.parametrize("value", [0, 12.5, 3600])
def test_time_value_accepts_non_negative_numbers(value) -> None:
    assert TypeAdapter(TimeValue).validate_python(value) == value


@pytest.mark.parametrize("value", [float("nan"), float("inf"), -1, "0:30", "abc"])
def test_time_value_rejects_everything_else(value) -> None:
    with pytest.raises(ValidationError):
        TypeAdapter(TimeValue).validate_python(value)


def test_range_requires_order_and_numbers() -> None:
    TimeRange.model_validate_json('{"start_sec": 1, "end_sec": 2}')
    for bad in (
        '{"start_sec": 2, "end_sec": 2}',
        '{"start_sec": 3, "end_sec": 2}',
        '{"start_sec": "0:01", "end_sec": 2}',
        '{"start_sec": 0, "end_sec": 1, "x": 1}',
        '{"start": 0, "end": 1}',
    ):
        with pytest.raises(ValidationError):
            TimeRange.model_validate_json(bad)


def test_check_range_clips_end_and_warns() -> None:
    assert check_range("audio_info", None, 10.0) == (0.0, 10.0, None)
    ok = TimeRange(start_sec=1, end_sec=10)
    assert check_range("audio_info", ok, 10.0) == (1.0, 10.0, None)
    start, end, warning = check_range("audio_info", TimeRange(start_sec=1, end_sec=12), 10.0)
    assert (start, end) == (1.0, 10.0)
    assert warning is not None and "end_sec 12" in warning and "10.000 s" in warning


def test_check_range_rejects_start_past_end() -> None:
    with pytest.raises(ToolError, match=r"start_sec 10 is not inside the audio .*10\.000 s"):
        check_range("audio_info", TimeRange(start_sec=10, end_sec=11), 10.0)


def test_format_time() -> None:
    assert format_time(65.25) == "1:05.250"
    assert format_time(3723.5) == "1:02:03.500"
