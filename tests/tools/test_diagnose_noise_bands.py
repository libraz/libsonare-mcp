"""audio_diagnose reports one noise band per measured detector band, each on its own range."""

from __future__ import annotations

import libsonare
import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.diagnose",)
NOISE_FFT = 1024


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.mark.parametrize("sr", [8000, 44100])
async def test_noise_bands_are_the_measured_bands(tmp_path, call_tool, sr) -> None:
    """Bands too narrow for an FFT bin are left out and the rest keep their own range."""
    path = tmp_path / f"noise-{sr}.wav"
    noise = 0.01 * np.random.default_rng(sr).standard_normal(sr * 2)
    sf.write(path, noise.astype(np.float32), sr)
    data, result = await call_tool("audio_diagnose", {"path": str(path), "detail": "full"})
    assert result.is_error is False, data
    bins = libsonare.mastering_repair_noise_band_bins(sr, NOISE_FFT)
    measured = [k for k in range(len(bins) - 1) if bins[k] != bins[k + 1]]
    assert len(measured) < len(bins) - 1, "the case needs a band narrower than a bin"
    rows = data["noise_floor_bands"]
    assert [row["low_hz"] for row in rows] == [
        round(float(bins[k]) * sr / NOISE_FFT, 1) for k in measured
    ]
    assert all(row["floor_dbfs"] > -120.0 for row in rows), rows
