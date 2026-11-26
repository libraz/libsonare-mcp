"""Levels the core measures read null for digital silence and as measured for a -150 dBFS tone."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.loudness",
    "libsonare_mcp.tools.editing",
    "libsonare_mcp.tools.separate",
    "libsonare_mcp.tools.compare",
    "libsonare_mcp.tools.project",
)

SR = 48000
QUIET_DBFS = -150.0
# RMS of a sine is 3.01 dB below its peak.
QUIET_RMS_DB = QUIET_DBFS - 3.01


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _file(tmp_path: Path, signal: str) -> str:
    t = np.arange(SR * 3) / SR
    tone = (10 ** (QUIET_DBFS / 20) * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)
    samples = np.zeros_like(tone) if signal == "silence" else tone
    path = tmp_path / f"{signal}.wav"
    sf.write(path, samples, SR, subtype="FLOAT")
    return str(path)


@pytest.mark.parametrize("signal", ["silence", "quiet"])
async def test_info_peak_and_rms(call_tool, tmp_path, signal) -> None:
    out, result = await call_tool("audio_info", {"path": _file(tmp_path, signal)})
    assert result.is_error is False, out
    (data,) = out["audio"]
    if signal == "silence":
        assert (data["peak_db"], data["rms_db"]) == (None, None)
    else:
        assert data["peak_db"] == pytest.approx(QUIET_DBFS, abs=0.05)
        assert data["rms_db"] == pytest.approx(QUIET_RMS_DB, abs=0.05)


@pytest.mark.parametrize("signal", ["silence", "quiet"])
@pytest.mark.parametrize(("mode", "level"), [("peak", QUIET_DBFS), ("rms", QUIET_RMS_DB)])
async def test_normalize_measures_with_the_core_meter(
    call_tool, tmp_path, signal, mode, level
) -> None:
    args = {
        "path": _file(tmp_path, signal),
        "ops": [{"op": "normalize", "mode": mode}],
        "output": str(tmp_path / "out.wav"),
    }
    data, result = await call_tool("audio_edit", args)
    if signal == "silence":
        assert result.is_error is True
        assert "cannot measure" in str(data)
    else:
        assert result.is_error is False, data
        assert data["applied"][0]["measured_dbfs"] == pytest.approx(level, abs=0.05)


@pytest.mark.parametrize("signal", ["silence", "quiet"])
async def test_separated_part_rms(call_tool, tmp_path, signal) -> None:
    args = {"path": _file(tmp_path, signal), "output_dir": str(tmp_path / "parts")}
    data, result = await call_tool("audio_separate", args)
    assert result.is_error is False, data
    levels = [p["rms_db"] for p in data["parts"]]
    if signal == "silence":
        assert set(levels) == {None}
    else:
        assert max(levels) == pytest.approx(QUIET_RMS_DB, abs=0.1)


async def test_identical_files_leave_no_residual_level(call_tool, fx) -> None:
    path = str(fx.sine_440)
    data, result = await call_tool("audio_compare", {"paths": [path, path], "detail": "full"})
    assert result.is_error is False, data
    null = data["differences"][0]["null"]
    assert (null["residual_rms_db"], null["residual_vs_reference_db"]) == (None, None)


async def test_render_of_a_silent_project_has_no_peak(call_tool, tmp_path) -> None:
    song = tmp_path / "silent.sonare.json"
    args = {"inputs": [{"path": _file(tmp_path, "silence")}], "output": str(song)}
    data, result = await call_tool("project_create", args)
    assert result.is_error is False, data
    out = str(tmp_path / "silent.wav")
    data, result = await call_tool("project_render", {"source": str(song), "output": out})
    assert result.is_error is False, data
    assert data["peak_dbfs"] is None
