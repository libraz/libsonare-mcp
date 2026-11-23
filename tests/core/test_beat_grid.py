"""The bar and beat grid built from analysis beats and downbeats."""

from __future__ import annotations

import pytest

from libsonare_mcp.core.beat_grid import BeatGrid, anacrusis


def test_beat_grid_extends_to_the_start() -> None:
    grid = BeatGrid([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5], [0, 4], 4, 6.0)
    assert grid.locate(0.0) == (1, 1)
    assert grid.locate(1.6) == (1, 4)
    assert grid.locate(2.0) == (2, 1)
    assert grid.locate(5.6) == (3, 4)
    assert BeatGrid([1.0], [], 4, 3.0).locate(1.0) == (None, None)


def _grid(first_beat: float, numerator: int = 4) -> BeatGrid:
    """Beats every 0.5 s from ``first_beat`` to 8 s, the first of them a detected downbeat."""
    count = round((8.0 - first_beat) / 0.5)
    beats = [first_beat + 0.5 * k for k in range(count)]
    return BeatGrid(beats, list(range(0, count, numerator)), numerator, 8.0)


def test_without_a_lead_in_the_first_downbeat_is_bar_one() -> None:
    grid = _grid(0.0)
    assert grid.locate(0.0) == (1, 1)
    assert grid.locate(2.0) == (2, 1)


def test_a_lead_in_shorter_than_a_bar_is_bar_zero() -> None:
    grid = _grid(1.0)
    assert grid.locate(0.0) == (0, 3)
    assert grid.locate(0.5) == (0, 4)
    assert grid.locate(1.0) == (1, 1)


def test_whole_bars_in_the_lead_in_count_from_one_after_the_incomplete_bar() -> None:
    grid = _grid(5.0)
    assert grid.locate(0.0) == (0, 3)
    assert grid.locate(1.0) == (1, 1)
    assert grid.locate(3.0) == (2, 1)
    assert grid.locate(5.0) == (3, 1)


def test_bar_zero_follows_the_meter() -> None:
    grid = _grid(1.0, numerator=3)
    assert grid.locate(0.0) == (0, 2)
    assert grid.locate(1.0) == (1, 1)
    grid = _grid(2.0, numerator=3)
    assert grid.locate(0.0) == (0, 3)
    assert grid.locate(0.5) == (1, 1)
    assert grid.locate(2.0) == (2, 1)


def test_anacrusis_is_the_remainder_before_the_first_whole_bar_in_any_unit() -> None:
    assert anacrusis(0.0, 4.0) == 0.0
    assert anacrusis(0.5, 3.0) == 0.5
    assert anacrusis(3.0, 3.0) == 0.0
    assert anacrusis(7.5, 3.0) == 1.5


def test_extension_steps_by_the_mean_beat_interval() -> None:
    """Frame-quantized beats alternate around the true interval; the grid steps by the mean.

    The median of such intervals is one of the two quantized values, which moves the
    extended beats away from the tempo the beats were played at.
    """
    beats = [4.969]
    for k in range(29):
        beats.append(beats[-1] + (0.5108 if k % 2 == 0 else 0.4876))
    grid = BeatGrid(beats, list(range(0, len(beats), 4)), 4, 20.0)
    step = (beats[-1] - beats[0]) / (len(beats) - 1)
    lead = len(grid.beats) - len(beats) - sum(1 for t in grid.beats if t > beats[-1])
    assert grid.beats[:lead] == pytest.approx([beats[0] - k * step for k in range(lead, 0, -1)])
    tail = [t for t in grid.beats if t > beats[-1]]
    assert tail == pytest.approx([beats[-1] + k * step for k in range(1, len(tail) + 1)])
    assert grid.beats[lead : lead + len(beats)] == beats
