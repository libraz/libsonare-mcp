"""Worker progress goes through jobs.thread_progress, so a progress delivery failure never
fails the call."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

import pytest

from libsonare_mcp.core.schema import ToolContext

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.analysis",
    "libsonare_mcp.tools.editing",
    "libsonare_mcp.tools.features",
    "libsonare_mcp.tools.project",
    "libsonare_mcp.tools.separate",
    "libsonare_mcp.tools.splitting",
    "libsonare_mcp.tools.transcribe",
    "libsonare_mcp.tools.vocal",
)

# Each call reaches one of the progress reports in a worker thread. A fresh copy of the
# input keeps the analysis cache from skipping the work that reports.
CASES: dict[str, Any] = {
    "audio_analyze": lambda src: {"path": src("song_am")},
    "audio_edit": lambda src: {"path": src("sine_440"), "ops": [{"op": "gain", "gain_db": -1}]},
    "audio_features": lambda src: {"path": src("sine_440"), "features": ["centroid"]},
    "audio_separate": lambda src: {"path": src("sine_440"), "method": "nmf"},
    "audio_split": lambda src: {"path": src("song_am"), "by": "beats"},
    "audio_transcribe": lambda src: {"path": src("sine_440"), "tempo_bpm": 120},
    "audio_vocal": lambda src: {"path": src("sine_440"), "mode": "autoTune"},
    "project_render": lambda src: {"source": src("project_song")},
}


@pytest.mark.parametrize("name", list(CASES))
async def test_a_failed_progress_delivery_does_not_fail_the_call(
    name: str, fx, tmp_path: Path, call_tool, module_server, monkeypatch
) -> None:
    calls: list[str | None] = []

    def unreachable(self: ToolContext, fraction: float, message: str | None = None) -> None:
        calls.append(message)
        raise RuntimeError("the event loop is closed")

    def src(fixture: str) -> str:
        original = Path(getattr(fx, fixture))
        copy = tmp_path / original.name
        shutil.copy(original, copy)
        return str(copy)

    monkeypatch.setattr(ToolContext, "progress_from_thread", unreachable)
    text, result = await call_tool(name, CASES[name](src), server=module_server)
    assert calls, "no progress was reported from a worker thread"
    assert result.is_error is False, text
