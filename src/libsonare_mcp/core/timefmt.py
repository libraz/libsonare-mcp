"""Audio time values: numbers of seconds, and a window ``start_sec`` / ``end_sec`` on a file.

A window that starts inside the audio but ends past it is clipped to the length and the
clip is reported as a warning; one that starts at or past the end is rejected.
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .errors import ToolError

# Slack when comparing seconds computed two ways (a window edge against a file length).
TIME_EPS = 1e-9

TimeValue = Annotated[float, Field(ge=0, allow_inf_nan=False)]


class TimeRange(BaseModel):
    """A half-open audio window ``[start_sec, end_sec)`` in seconds."""

    model_config = ConfigDict(extra="forbid", strict=True)

    start_sec: TimeValue = Field(description="Window start in seconds from the file start.")
    end_sec: TimeValue = Field(
        description="Window end in seconds; must be after start_sec. Clipped to the file length."
    )

    @model_validator(mode="after")
    def _ordered(self) -> TimeRange:
        if self.end_sec <= self.start_sec:
            raise ValueError(
                f"end_sec ({self.end_sec}) must be greater than start_sec ({self.start_sec})"
            )
        return self


def check_range(
    tool: str, window: TimeRange | None, duration: float
) -> tuple[float, float, str | None]:
    """Resolve ``window`` against a file's duration as ``(start, end, warning)``.

    ``warning`` is set when ``end_sec`` was clipped to the duration. A window starting at
    or past the end of the audio is rejected.
    """
    if window is None:
        return 0.0, duration, None
    start, end = window.start_sec, window.end_sec
    if start >= duration - TIME_EPS:
        raise ToolError(
            f"{tool}: start_sec {start:g} is not inside the audio (length {duration:.3f} s). "
            f"Pass a start_sec below {duration:.3f}."
        )
    if end > duration + TIME_EPS:
        return (
            start,
            duration,
            (
                f"end_sec {end:g} is past the end of the audio; clipped to the length "
                f"{duration:.3f} s"
            ),
        )
    return start, end, None


def format_time(seconds: float) -> str:
    """Format seconds as ``m:ss.fff`` (or ``h:mm:ss.fff`` past an hour)."""
    millis = round(seconds * 1000)
    hours, rem = divmod(millis, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs = rem / 1000
    if hours:
        return f"{hours}:{minutes:02d}:{secs:06.3f}"
    return f"{minutes}:{secs:06.3f}"
