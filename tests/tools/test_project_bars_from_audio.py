"""A project made from audio numbers its bars on the same instants audio_split cuts at."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import project

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.project", "libsonare_mcp.tools.splitting")
SR = 22050
LENGTH_SEC = 20.0
FIRST_CLICK_SEC = 5.0
BEAT_SEC = 0.5
COMPARE_UNTIL_SEC = 12.0
TOLERANCE_SEC = 0.03


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _clicks(path: Path) -> str:
    """120 BPM clicks in 4/4 from 5 s, the downbeat louder and higher: 2.5 bars of lead-in."""
    x = np.zeros(int(LENGTH_SEC * SR), dtype=np.float32)
    t = np.arange(int(0.03 * SR)) / SR
    for k, start in enumerate(np.arange(FIRST_CLICK_SEC, LENGTH_SEC, BEAT_SEC)):
        amp, hz = (0.9, 1500.0) if k % 4 == 0 else (0.35, 1000.0)
        click = (amp * np.sin(2 * np.pi * hz * t) * np.exp(-t / 0.008)).astype(np.float32)
        i = int(round(start * SR))
        x[i : i + len(click)] += click[: len(x) - i]
    sf.write(path, x, SR)
    return str(path)


def _project_bars(p) -> list[tuple[int, float]]:
    """``(bar, start second)`` of the project's bars, numbered as the tools present them.

    The core grid: bars run from ppq 0 in the first signature's meter, and the signature's
    own start opens a bar (a partial bar before it still counts). The tools number an
    incomplete opening bar 0 and otherwise count whole bars from 1.
    """
    signatures = project.read_time_signatures(p)
    assert len(signatures) == 1, signatures
    first = signatures[0]
    length = project.bar_length_ppq(first)
    start = float(first["start_ppq"])
    to_sec = project.ppq_to_seconds_fn(p)
    starts = [k * length for k in range(math.ceil(start / length - 1e-9)) if k * length < start]
    starts += [start + k * length for k in range(64)]
    offset = 0 if 0.0 < start < length else 1
    rows = [(index + offset, float(to_sec(ppq))) for index, ppq in enumerate(starts)]
    return [(bar, sec) for bar, sec in rows if sec < COMPARE_UNTIL_SEC]


@pytest.mark.needs_core
async def test_project_from_audio_and_audio_split_share_bars(tmp_path, call_tool) -> None:
    path = _clicks(tmp_path / "clicks.wav")
    created, result = await call_tool(
        "project_create", {"inputs": [{"path": path}], "analyze": ["tempo", "meter"]}
    )
    assert result.is_error is False, created
    p = project.load("test", Path(created["files"][0]["path"])).project
    split, result = await call_tool(
        "audio_split",
        {"path": path, "by": "bars", "every_count": 1, "from_bar": 0, "dry_run": True},
    )
    assert result.is_error is False, split
    audio = [
        (row["index"] - 1, row["start_sec"])
        for row in split["parts"]
        if row["start_sec"] < COMPARE_UNTIL_SEC
    ]
    made = _project_bars(p)
    assert [bar for bar, _ in made] == [bar for bar, _ in audio], (made, audio)
    for (bar, sec), (_, want) in zip(made, audio, strict=True):
        assert abs(sec - want) <= TOLERANCE_SEC, (bar, sec, want)
