"""audio_generate input checks: heavy reference audio, tiny durations and feature matrices."""

from __future__ import annotations

from typing import Any

import pytest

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
