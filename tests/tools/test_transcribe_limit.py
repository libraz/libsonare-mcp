"""audio_transcribe applies the heavy-input limit to the audio it actually processes."""

from __future__ import annotations

from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.transcribe",)
SR = 48000


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def test_transcribe_refuses_a_range_that_starts_beyond_the_limit(
    tmp_path: Path, call_tool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "2")
    audio = tmp_path / "tone.wav"
    tone = np.asarray(libsonare.tone(440.0, SR, 6.0, 0.0, 0.5), dtype=np.float32)
    sf.write(audio, tone, SR, subtype="FLOAT")
    text, result = await call_tool(
        "audio_transcribe",
        {
            "path": str(audio),
            "range": {"start_sec": 4.0, "end_sec": 5.0},
            "tempo_bpm": 120.0,
            "dry_run": True,
        },
    )
    assert result.is_error
    assert "range" in text and "2 s" in text
