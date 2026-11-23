"""audio_master on silent input states that no loudness target can apply."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.master",)
SR = 48000


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def test_master_of_silence_warns_that_the_target_cannot_apply(
    tmp_path: Path, call_tool
) -> None:
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros((SR * 3, 2), np.float32), SR, subtype="FLOAT")
    data, result = await call_tool("audio_master", {"path": str(path), "preset": "streaming"})
    assert not result.is_error
    assert data["loudness_passes"] == [None]
    warnings = " ".join(data["warnings"])
    assert "inf" not in warnings
    assert "silent" in warnings and "target_lufs" in warnings
