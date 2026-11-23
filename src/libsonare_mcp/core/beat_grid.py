"""The bar and beat grid of an analysed recording, shared by every tool that names bars."""

from __future__ import annotations

import bisect
from collections.abc import Sequence
from typing import Any

import numpy as np


class BeatGrid:
    """Maps a time to a 1-based ``(bar, beat)`` using the analysis beats and downbeats.

    The grid is extended backwards (by the median beat interval, then to a bar boundary) so
    the first bar starts at or before the start of the audio, and forwards to its end.
    """

    def __init__(
        self,
        beats: Sequence[float],
        downbeats: Sequence[int],
        numerator: int,
        duration: float,
    ) -> None:
        self.valid = len(beats) >= 2
        self.beats: list[float] = []
        self.starts: list[int] = []
        if not self.valid:
            return
        numerator = max(1, numerator)
        times = [float(t) for t in beats]
        interval = float(np.median(np.diff(times)))
        if interval <= 0:
            self.valid = False
            return
        lead = 0
        while times[0] - lead * interval > 0.25 * interval:
            lead += 1
        first_down = (downbeats[0] if downbeats else 0) + lead
        lead += (-first_down) % numerator
        front = [times[0] - k * interval for k in range(lead, 0, -1)]
        tail = []
        while times[-1] + len(tail) * interval < duration:
            tail.append(times[-1] + (len(tail) + 1) * interval)
        self.beats = front + times + tail
        actual = [d + lead for d in downbeats] if downbeats else [lead]
        starts = [actual[0] - j * numerator for j in range(actual[0] // numerator, 0, -1)]
        starts += actual
        while starts[-1] + numerator < len(self.beats):
            starts.append(starts[-1] + numerator)
        self.starts = starts

    def locate(self, t: float) -> tuple[int | None, int | None]:
        """The ``(bar, beat)`` containing second ``t``, or ``(None, None)`` without a grid."""
        if not self.valid:
            return None, None
        index = max(0, bisect.bisect_right(self.beats, t) - 1)
        bar = bisect.bisect_right(self.starts, index)
        if bar == 0:
            return 1, 1
        return bar, index - self.starts[bar - 1] + 1

    def tag(self, t: float) -> dict[str, Any]:
        """``{bar, beat}`` for a slice-relative time, as a response fragment (empty without a
        grid: the position was not measured)."""
        bar, beat = self.locate(t)
        return {} if bar is None else {"bar": bar, "beat": beat}


def downbeat_indices(result: Any) -> list[int]:
    """Indices into ``result.beats`` of the beats that open a bar."""
    if not result.beats or not result.downbeats:
        return []
    times = np.array([b.time_sec for b in result.beats])
    return [int(np.argmin(np.abs(times - d.time_sec))) for d in result.downbeats]
