"""The bar and beat grid built from analysis beats and downbeats."""

from __future__ import annotations

from libsonare_mcp.core.beat_grid import BeatGrid


def test_beat_grid_extends_to_the_start() -> None:
    grid = BeatGrid([2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5], [0, 4], 4, 6.0)
    assert grid.locate(0.0) == (1, 1)
    assert grid.locate(1.6) == (1, 4)
    assert grid.locate(2.0) == (2, 1)
    assert grid.locate(5.6) == (3, 4)
    assert BeatGrid([1.0], [], 4, 3.0).locate(1.0) == (None, None)
