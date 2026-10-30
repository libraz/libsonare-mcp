"""Audio time values: seconds as a number or as ``m:ss`` / ``m:ss.fff`` / ``h:mm:ss[.fff]``.

Out-of-window times are rejected, never clamped: a clamped time is a silent wrong answer.
"""

from __future__ import annotations

import math
import re
from typing import Annotated

from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, WithJsonSchema, model_validator

from .errors import ToolError

_CLOCK = re.compile(r"^(?:(\d+):)?(\d+):(\d{1,2}(?:\.\d+)?)$")

TIME_HELP = "seconds as a number, or a string 'm:ss', 'm:ss.fff' or 'h:mm:ss'"


def parse_time(value: object) -> float:
    """Parse a time value into non-negative finite seconds; raise ValueError otherwise."""
    if isinstance(value, bool) or not isinstance(value, int | float | str):
        raise ValueError(f"expected {TIME_HELP}")
    if isinstance(value, int | float):
        seconds = float(value)
    else:
        match = _CLOCK.match(value.strip())
        if match is None:
            raise ValueError(f"'{value}' is not a time; expected {TIME_HELP}")
        hours, minutes, secs = match.groups()
        if float(secs) >= 60 or (hours is not None and int(minutes) >= 60):
            raise ValueError(f"'{value}' has a field out of range; expected {TIME_HELP}")
        seconds = int(hours or 0) * 3600 + int(minutes) * 60 + float(secs)
    if not math.isfinite(seconds):
        raise ValueError(f"time must be finite; expected {TIME_HELP}")
    if seconds < 0:
        raise ValueError(f"time must not be negative (received {seconds})")
    return seconds + 0.0  # normalizes -0.0 to 0.0


TimeValue = Annotated[
    float,
    BeforeValidator(parse_time),
    WithJsonSchema({"anyOf": [{"type": "number", "minimum": 0}, {"type": "string"}]}),
]


class TimeRange(BaseModel):
    """A half-open audio window ``[start, end)`` in seconds."""

    model_config = ConfigDict(extra="forbid", strict=True)

    start: TimeValue = Field(description=f"Window start, {TIME_HELP}.")
    end: TimeValue = Field(description=f"Window end, {TIME_HELP}; must be after start.")

    @model_validator(mode="after")
    def _ordered(self) -> TimeRange:
        if self.end <= self.start:
            raise ValueError(
                f"range.end ({self.end}) must be greater than range.start ({self.start})"
            )
        return self


def check_range(tool: str, window: TimeRange | None, duration: float) -> tuple[float, float]:
    """Resolve ``window`` against a file's duration; reject it if it does not fit."""
    if window is None:
        return 0.0, duration
    start, end = window.start, window.end
    if end > duration + 1e-9:
        raise ToolError(
            f"{tool}: range end {format_time(end)} is past the end of the audio "
            f"(length {format_time(duration)} = {duration:.3f} s). "
            f"Pass a range inside 0..{duration:.3f}."
        )
    return start, end


def format_time(seconds: float) -> str:
    """Format seconds as ``m:ss.fff`` (or ``h:mm:ss.fff`` past an hour)."""
    millis = round(seconds * 1000)
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs = rem / 1000
    if hours:
        return f"{hours}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes}:{secs:06.3f}"
