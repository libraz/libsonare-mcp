"""audio_split by bars numbers bars as audio_analyze does, an incomplete opening bar as 0."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import leadsheet

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.splitting", "libsonare_mcp.tools.analysis")
SR = 22050
LENGTH_SEC = 16.0


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


class _Analysis:
    """A real analysis with its beats and downbeats replaced by a fixed 4/4 grid."""

    def __init__(self, real: Any, first_beat: float) -> None:
        self._real = real
        times = np.arange(first_beat, LENGTH_SEC, 0.5)
        self.beats = [SimpleNamespace(time_sec=float(t), strength=1.0) for t in times]
        self.downbeats = [SimpleNamespace(time_sec=float(t)) for t in times[::4]]
        self.time_signature = SimpleNamespace(numerator=4, denominator=4, confidence=0.9)

    def __getattr__(self, name: str) -> Any:
        return getattr(self._real, name)


def _audio(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, first_beat: float, hz: float) -> str:
    real = leadsheet.full_analysis
    monkeypatch.setattr(
        leadsheet, "full_analysis", lambda *a, **k: _Analysis(real(*a, **k), first_beat)
    )
    path = tmp_path / f"grid-{hz:g}.wav"
    t = np.arange(int(LENGTH_SEC * SR)) / SR
    sf.write(path, (0.3 * np.sin(2 * np.pi * hz * t)).astype(np.float32), SR)
    return str(path)


def _starts(data: dict[str, Any]) -> list[float]:
    return [row["start_sec"] for row in data["parts"]]


async def test_whole_bars_in_the_lead_in_are_bars_from_one(tmp_path, monkeypatch, call_tool):
    path = _audio(tmp_path, monkeypatch, 5.0, 330.0)
    data, result = await call_tool(
        "audio_split",
        {"path": path, "by": "bars", "every_count": 2, "from_bar": 2, "dry_run": True},
    )
    assert result.is_error is False, data
    assert _starts(data) == [0.0, 3.0, 7.0, 11.0]


async def test_from_bar_zero_names_the_incomplete_opening_bar(tmp_path, monkeypatch, call_tool):
    path = _audio(tmp_path, monkeypatch, 5.0, 340.0)
    data, result = await call_tool(
        "audio_split",
        {"path": path, "by": "bars", "every_count": 2, "from_bar": 0, "dry_run": True},
    )
    assert result.is_error is False, data
    assert _starts(data) == [0.0, 3.0, 7.0, 11.0]


async def test_from_bar_zero_is_refused_when_the_first_bar_is_whole(
    tmp_path, monkeypatch, call_tool
):
    path = _audio(tmp_path, monkeypatch, 0.0, 350.0)
    text, result = await call_tool(
        "audio_split", {"path": path, "by": "bars", "from_bar": 0, "dry_run": True}
    )
    assert result.is_error
    assert "from_bar" in text and "no bar 0" in text


async def test_split_boundaries_and_analyze_bar_tags_name_the_same_instants(
    tmp_path, monkeypatch, call_tool
):
    path = _audio(tmp_path, monkeypatch, 5.0, 360.0)
    split, result = await call_tool(
        "audio_split",
        {"path": path, "by": "bars", "every_count": 1, "from_bar": 0, "dry_run": True},
    )
    assert result.is_error is False, split
    analyzed, result = await call_tool(
        "audio_analyze", {"path": path, "aspects": ["beats"], "limit": 100}
    )
    assert result.is_error is False, analyzed
    # Part i (1-based) is bar i - 1 when counting starts at bar 0, one bar per file.
    bar_of_start = {row["start_sec"]: row["index"] - 1 for row in split["parts"]}
    downbeats = [row for row in analyzed["beats"] if row["beat"] == 1]
    assert downbeats
    for row in downbeats:
        assert bar_of_start.get(row["time_sec"]) == row["bar"], row
    assert bar_of_start[0.0] == 0
