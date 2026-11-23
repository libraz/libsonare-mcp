"""audio_analyze applies the heavy-input limit like the other full-file analyses."""

from __future__ import annotations

import pytest

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.analysis",)


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def test_analyze_refuses_input_over_the_heavy_limit(
    fx, call_tool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("SONARE_MCP_MAX_HEAVY_SECONDS", "1")
    text, result = await call_tool("audio_analyze", {"path": str(fx.sine_440)})
    assert result.is_error and "range" in text
    _, result = await call_tool(
        "audio_analyze",
        {"path": str(fx.sine_440), "range": {"start_sec": 0.0, "end_sec": 0.9}},
    )
    assert not result.is_error
