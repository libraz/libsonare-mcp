"""The bar and beat grid of an analysed recording, shared by every tool that names bars."""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from typing import Any

import numpy as np


def anacrusis(lead_in: float, bar_length: float) -> float:
    """The length of bar 0 when the first downbeat lies ``lead_in`` after the start.

    The bar phase is extended back from the first downbeat: every whole bar that fits before
    it is a numbered bar, the earliest being bar 1, and what remains before that, shorter
    than a bar, is the incomplete bar 0. Zero when whole bars fill the lead-in. Any unit
    (beats, quarter notes) works as long as both arguments share it.
    """
    rest = lead_in - math.floor(lead_in / bar_length + 1e-9) * bar_length
    return 0.0 if rest < 1e-9 * bar_length else rest


class BeatGrid:
    """Maps a time to ``(bar, beat)`` using the analysis beats and downbeats.

    The beats are extended backwards by the mean beat interval to the start of the audio and
    forwards to its end. Bars are numbered by ``anacrusis``: bar 0 is an incomplete bar
    before the first whole bar and exists only then; ``beat`` counts from 1, and in bar 0 it
    is the position the beat would have in a whole bar.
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
        self.numerator = 1
        self.pickup = 0
        if not self.valid:
            return
        numerator = max(1, numerator)
        self.numerator = numerator
        times = [float(t) for t in beats]
        # The mean interval, as the tempo map derives its bpm; a median of frame-quantized
        # intervals lands on one quantized value.
        interval = (times[-1] - times[0]) / (len(times) - 1)
        if interval <= 0:
            self.valid = False
            return
        lead = 0
        while times[0] - lead * interval > 0.25 * interval:
            lead += 1
        first_down = (downbeats[0] if downbeats else 0) + lead
        self.pickup = round(anacrusis(first_down, numerator))
        front = [times[0] - k * interval for k in range(lead, 0, -1)]
        tail = []
        while times[-1] + len(tail) * interval < duration:
            tail.append(times[-1] + (len(tail) + 1) * interval)
        self.beats = front + times + tail
        actual = [d + lead for d in downbeats] if downbeats else [lead]
        starts = [*range(self.pickup, actual[0], numerator), *actual]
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
            return 0, index + self.numerator - self.pickup + 1
        return bar, index - self.starts[bar - 1] + 1

    def bar_starts(self) -> list[tuple[int, float]]:
        """``(bar, start second)`` of every bar in order; bar 0, when there is one, starts at 0."""
        if not self.valid:
            return []
        rows = [(bar, self.beats[s]) for bar, s in enumerate(self.starts, start=1)]
        return [(0, 0.0), *rows] if self.pickup else rows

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
