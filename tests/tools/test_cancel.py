"""A call canceled while its worker loop runs writes no file and says it was canceled."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from libsonare_mcp.core.schema import ToolContext

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.editing",
    "libsonare_mcp.tools.process",
    "libsonare_mcp.tools.vocal",
    "libsonare_mcp.tools.midi_edit",
)

GAIN = {"op": "gain", "gain_db": -1}
LEVEL = {"processor": "utility.gain", "params": {"levelDb": -1}}
TRANSPOSE = {"op": "transpose", "shift_semitones": 1}
LEAD = {"name": "lead", "notes": [{"pitch": 60, "start_ppq": 0, "length_ppq": 1}]}

CASES: dict[str, Any] = {
    "audio_edit": lambda fx: {"path": str(fx.sine_440), "ops": [GAIN, GAIN, GAIN]},
    "audio_process": lambda fx: {"path": str(fx.sine_440), "chain": [LEVEL, LEVEL, LEVEL]},
    "audio_vocal": lambda fx: {"path": str(fx.sine_440), "mode": "autoTune"},
    "midi_edit": lambda fx: {"source": [LEAD], "ops": [TRANSPOSE, TRANSPOSE, TRANSPOSE]},
}


@pytest.mark.parametrize("name", list(CASES))
async def test_canceled_mid_loop_writes_nothing(
    name: str, fx, call_tool, module_server, output_dir: Path, monkeypatch
) -> None:
    real = ToolContext.progress_from_thread
    seen: list[float] = []

    def cancel_on_second(self: ToolContext, fraction: float, message: str | None = None) -> None:
        seen.append(fraction)
        if len(seen) == 2:
            self.cancel_event.set()
        real(self, fraction, message)

    monkeypatch.setattr(ToolContext, "progress_from_thread", cancel_on_second)
    text, result = await call_tool(name, CASES[name](fx), server=module_server)
    assert len(seen) >= 2, seen
    assert result.is_error is True
    assert "the call was canceled; nothing was written" in text
    assert not output_dir.exists() or [p.name for p in output_dir.iterdir()] == []
