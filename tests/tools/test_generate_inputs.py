"""audio_generate input checks: heavy reference audio, tiny durations and feature matrices."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest

from libsonare_mcp.core import audio_io

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.generate",)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only audio_generate."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def test_room_ir_like_respects_the_heavy_limit(fx, call_tool, monkeypatch) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "5")
    data, result = await call_tool(
        "audio_generate", {"kind": "roomIr", "like": str(fx.progression_c), "dry_run": True}
    )
    assert result.is_error and "at most 5 s" in data


@pytest.mark.parametrize("kind", ["tone", "chirp", "noise", "silence"])
@pytest.mark.parametrize("duration", [1e-9, 1e-5])
async def test_tiny_duration_is_refused_naming_duration_sec(call_tool, kind, duration) -> None:
    data, result = await call_tool(
        "audio_generate", {"kind": kind, "duration_sec": duration, "dry_run": True}
    )
    assert result.is_error and "duration_sec" in data and "0.001" in data


async def test_tiny_duration_is_refused_for_a_click_and_a_room_ir(call_tool) -> None:
    for args in ({"kind": "click"}, {"kind": "roomIr"}):
        data, result = await call_tool(
            "audio_generate", {**args, "duration_sec": 1e-9, "dry_run": True}
        )
        assert result.is_error and "duration_sec" in data and "0.001" in data


@pytest.mark.parametrize("bad", [np.nan, np.inf])
async def test_features_matrix_must_be_finite(tmp_path: Path, call_tool, bad) -> None:
    path = tmp_path / "features.npy"
    np.save(path, np.full((65, 10), bad, dtype=np.float32))
    data, result = await call_tool(
        "audio_generate",
        {"kind": "fromFeatures", "features_path": str(path), "feature_kind": "stft"},
    )
    assert result.is_error
    assert data.startswith("audio_generate: features_path") and "finite" in data


async def test_features_file_over_the_input_size_limit_is_refused(
    tmp_path: Path, call_tool, monkeypatch
) -> None:
    monkeypatch.setattr(audio_io, "MAX_FILE_BYTES", 1000)
    path = tmp_path / "features.npy"
    np.save(path, np.zeros((65, 100), dtype=np.float32))
    data, result = await call_tool(
        "audio_generate",
        {"kind": "fromFeatures", "features_path": str(path), "feature_kind": "stft"},
    )
    assert result.is_error
    assert data.startswith("audio_generate: features_path") and "at most" in data
