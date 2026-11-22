"""Tools that report the same level of the same file report the same number."""

from __future__ import annotations

from typing import Any

import pytest

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.loudness",
    "libsonare_mcp.tools.compare",
    "libsonare_mcp.tools.diagnose",
)


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.mark.parametrize("name", ["song_am", "sine_440"])
async def test_rms_and_crest_agree_across_tools(fx, call_tool, name) -> None:
    path = str(getattr(fx, name))
    info, _ = await call_tool("audio_info", {"path": path})
    loud, _ = await call_tool("audio_loudness", {"path": path, "detail": "full"})
    cmp, _ = await call_tool("audio_compare", {"paths": [path, path], "detail": "full"})
    diag, _ = await call_tool("audio_diagnose", {"path": path})
    (entry,) = info["audio"]
    row = cmp["inputs"][0]
    clipping = next(i for i in diag["issues"] if i["issue"] == "clipping")
    assert row["rms_db"] == entry["rms_db"]
    crest = {
        loud["loudness"]["crest_factor_db"],
        row["crest_factor_db"],
        clipping["metrics"]["crest_factor_db"],
    }
    assert len(crest) == 1, crest
    assert crest.pop() == pytest.approx(entry["peak_db"] - entry["rms_db"], abs=0.02)
