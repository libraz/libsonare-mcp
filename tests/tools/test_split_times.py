"""audio_split by times refuses cut points that would make an empty part."""

from __future__ import annotations

from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.splitting",)
SR = 48000


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.fixture
def tone(tmp_path: Path) -> Path:
    path = tmp_path / "tone.wav"
    samples = np.asarray(libsonare.tone(440.0, SR, 3.0, 0.0, 0.5), dtype=np.float32)
    sf.write(path, samples, SR, subtype="FLOAT")
    return path


@pytest.mark.parametrize("times", [[0.00001, 1.0], [1.0, 1.000001]])
async def test_split_times_refuses_cuts_that_share_a_sample(call_tool, tone, times) -> None:
    text, result = await call_tool(
        "audio_split", {"path": str(tone), "by": "times", "times_sec": times, "dry_run": True}
    )
    assert result.is_error
    assert "times_sec" in text and "apart" in text
