"""audio_info reports its window and DC offset in the shape the other tools use."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.loudness", "libsonare_mcp.tools.diagnose")
SR = 48000


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.fixture
def offset_tone(tmp_path: Path) -> Path:
    t = np.arange(SR * 3) / SR
    path = tmp_path / "dc.wav"
    sf.write(path, (0.3 * np.sin(2 * np.pi * 440 * t) - 0.05).astype(np.float32), SR)
    return path


async def test_info_reports_a_rounded_window_like_the_other_tools(offset_tone, call_tool) -> None:
    data, _ = await call_tool(
        "audio_info",
        {"path": str(offset_tone), "range": {"start_sec": 1.00049, "end_sec": 2.0}},
    )
    entry = data["audio"][0]
    assert entry["window"] == {"start_sec": 1.0, "end_sec": 2.0}
    assert "range" not in entry


async def test_info_and_diagnose_report_the_same_signed_dc_offset(offset_tone, call_tool) -> None:
    info, _ = await call_tool("audio_info", {"path": str(offset_tone), "detail": "full"})
    diagnosis, _ = await call_tool("audio_diagnose", {"path": str(offset_tone)})
    dc = next(i for i in diagnosis["issues"] if i["issue"] == "dc_offset")
    assert dc["metrics"]["dc_offset_ratio"] == pytest.approx(-0.05, abs=0.001)
    assert info["audio"][0]["dc_offset_ratio"] == dc["metrics"]["dc_offset_ratio"]
