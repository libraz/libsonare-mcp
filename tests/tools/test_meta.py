"""music_capabilities and music_catalog."""

from __future__ import annotations

from typing import Any

import pytest

from libsonare_mcp.core import audio_io, catalog, paths
from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.server import build_server
from libsonare_mcp.tools import meta

pytestmark = pytest.mark.anyio


@pytest.fixture
def call_tool(call_tool):
    """``call_tool`` against a server that lists only the meta tools."""
    server = build_server(meta.tools())

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=server)

    return call


async def test_capabilities_fields(call_tool) -> None:
    data, result = await call_tool("music_capabilities")
    assert result.is_error is False, data
    assert data["summary"]
    assert data["server"]["version"]
    assert data["libsonare"]["version"] and data["libsonare"]["features"]
    assert "builtin" in data["libsonare"]["decode"]
    assert data["libcantus"]["available"] is True and data["libcantus"]["version"]
    assert {"wav", "mp3", "flac"} <= set(data["formats"]["readable"])
    assert {"wav", "mp3", "flac"} <= set(data["formats"]["writable"])
    assert "ffmpeg" in data["formats"]
    assert data["output_dir"] == str(paths.output_dir())
    limits = {item["name"]: item for item in data["limits"]}
    assert limits["max_seconds"]["env"] == audio_io.MAX_SECONDS_ENV
    assert limits["max_seconds"]["value"] == audio_io.max_seconds()
    assert {"max_heavy_seconds", "max_response_chars", "cache_mb", "max_concurrency"} <= set(limits)
    assert data["abandoned_threads"] == 0
    assert {"music_*", "audio_*", "midi_*", "theory_*"} == set(data["family_guide"])


async def test_capabilities_rejects_arguments(call_tool) -> None:
    _, result = await call_tool("music_capabilities", {"verbose": True})
    assert result.is_error


async def test_capabilities_reports_missing_libcantus(call_tool, monkeypatch) -> None:
    from libsonare_mcp.core.errors import ToolError

    def broken():
        raise ToolError("libcantus is not available (OSError: no shared library).")

    monkeypatch.setattr(catalog, "cantus", broken)
    data, result = await call_tool("music_capabilities")
    assert result.is_error is False
    assert data["libcantus"]["available"] is False
    assert "no shared library" in data["libcantus"]["error"]
    assert any("libcantus" in w for w in data["warnings"])


@pytest.mark.parametrize("kind", catalog.CATALOG_KINDS)
async def test_each_kind_returns_entries(call_tool, kind: str) -> None:
    if kind == "processor":
        data, result = await call_tool("music_catalog", {"kind": kind, "id": "eq.parametric"})
        assert result.is_error is False, data
        assert data["entry"]["params"]
        return
    data, result = await call_tool("music_catalog", {"kind": kind})
    assert result.is_error is False, data
    assert data["total"] > 0 and data["items"]
    assert data["summary"]


async def test_processor_lookup_has_descriptors(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "processor", "id": "eq.parametric"})
    entry = data["entry"]
    assert entry["id"] == "eq.parametric" and entry["usable_in_chain"] is True
    assert entry["params_total"] >= len(entry["params"]) > 0
    assert all("name" in p and "type" in p for p in entry["params"])


async def test_processors_lookup_by_id_matches_processor_kind(call_tool) -> None:
    a, _ = await call_tool("music_catalog", {"kind": "processors", "id": "eq.parametric"})
    b, _ = await call_tool("music_catalog", {"kind": "processor", "id": "eq.parametric"})
    assert a["entry"] == b["entry"]


async def test_unknown_processor_id_suggests(call_tool) -> None:
    data, result = await call_tool("music_catalog", {"kind": "processor", "id": "eq.parametrik"})
    assert result.is_error and "eq.parametric" in data


async def test_processor_without_id_is_refused(call_tool) -> None:
    data, result = await call_tool("music_catalog", {"kind": "processor"})
    assert result.is_error and "needs 'id'" in data


async def test_unknown_kind_is_rejected(call_tool) -> None:
    _, result = await call_tool("music_catalog", {"kind": "processorz"})
    assert result.is_error


async def test_unknown_preset_name_suggests(call_tool) -> None:
    name = catalog.mixing_scene_names()[0]
    data, result = await call_tool("music_catalog", {"kind": "mixing_scenes", "id": name + "x"})
    assert result.is_error and name in data


async def test_paging(call_tool) -> None:
    first, _ = await call_tool("music_catalog", {"kind": "gm_programs", "limit": 10})
    second, _ = await call_tool("music_catalog", {"kind": "gm_programs", "limit": 10, "offset": 10})
    assert first["total"] == 128 and len(first["items"]) == 10 and first["offset"] == 0
    assert second["offset"] == 10
    assert second["items"][0]["program"] == 10
    assert "offset 10" in first["summary"]


async def test_query_filters(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "gm_programs", "query": "piano"})
    assert 0 < data["total"] < 128
    assert all("piano" in i["name"].lower() for i in data["items"])


@pytest.mark.parametrize(
    "arguments",
    [{"limit": 0}, {"limit": 1001}, {"offset": -1}, {"offset": 2**31}, {"limit": 1.5}],
)
async def test_bounds_are_rejected(call_tool, arguments: dict[str, Any]) -> None:
    _, result = await call_tool("music_catalog", {"kind": "scales", **arguments})
    assert result.is_error


async def test_bounds_are_accepted(call_tool) -> None:
    data, result = await call_tool(
        "music_catalog", {"kind": "scales", "limit": 1000, "offset": 2**31 - 1}
    )
    assert result.is_error is False and data["items"] == []


@pytest.mark.parametrize("tool", meta.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    text = next(b.text for b in result.content if b.type == "text")
    assert len(text) <= 20000


async def test_catalog_probe_is_truncated_with_a_cursor(call_tool, fx) -> None:
    tool = next(t for t in meta.tools() if t.name == "music_catalog")
    data, _ = await call_tool("music_catalog", tool.budget_probe(fx))
    cut = next(t for t in data["truncated"] if t["field"] == "entry.params")
    assert cut["returned"] == len(data["entry"]["params"]) < cut["total"]
    assert cut["next_offset"] == cut["returned"]


async def test_large_listing_is_truncated_with_a_cursor(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "theory_ops", "limit": 1000})
    cut = next(t for t in data["truncated"] if t["field"] == "items")
    assert cut["returned"] == len(data["items"]) < cut["total"]
