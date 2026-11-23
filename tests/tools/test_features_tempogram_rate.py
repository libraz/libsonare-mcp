"""audio_features tempogram covers slow tempi at high sample rates."""

from __future__ import annotations

from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.features",)


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.mark.parametrize("sample_rate", [48000, 96000])
async def test_tempogram_finds_a_slow_tempo_at_any_sample_rate(
    tmp_path: Path, call_tool, sample_rate: int
) -> None:
    beats = [i * 1.5 for i in range(20)]
    clicks = np.asarray(libsonare.clicks(beats, sample_rate, sample_rate * 30, 1000.0, 0.05))
    path = tmp_path / "slow.wav"
    sf.write(path, clicks.astype(np.float32) * 0.8, sample_rate, subtype="FLOAT")
    data, result = await call_tool("audio_features", {"path": str(path), "features": ["tempogram"]})
    assert not result.is_error
    assert data["stats"][0]["p50"] == pytest.approx(40.0, abs=2.0)
