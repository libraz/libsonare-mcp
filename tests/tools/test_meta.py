"""music_capabilities and music_catalog."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import libsonare
import pytest
from libsonare import _ffi

from libsonare_mcp.core import audio_io, audio_write, cache, catalog, jobs, paths, response
from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.tools import meta

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.meta",)


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the meta tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


async def test_server_lists_only_the_meta_tools(module_server) -> None:
    from mcp import Client

    async with Client(module_server) as client:
        listed = await client.list_tools()
    assert [t.name for t in listed.tools] == ["music_capabilities", "music_catalog"]


async def test_capabilities_fields(call_tool) -> None:
    data, result = await call_tool("music_capabilities")
    assert result.is_error is False, data
    assert data["summary"]
    assert data["server"]["version"]
    sonare = data["libsonare"]
    assert sonare["library_path"] == _ffi.resolved_library_path()
    assert sonare["abi_version"] == f"{libsonare.abi_version():#010x}"
    assert sonare["abi_version"] in data["summary"]
    assert not {"features", "abi", "system"} & set(sonare) and "write_notes" not in data["formats"]
    assert data["libcantus"]["available"] is True and data["libcantus"]["version"]
    assert {"wav", "mp3", "flac"} <= set(data["formats"]["readable"])
    assert {"wav", "mp3", "flac"} <= set(data["formats"]["writable"])
    assert "ffmpeg" in data["formats"]
    assert data["output_dir"] == str(paths.output_dir("music_capabilities"))
    limits = {item["name"]: item for item in data["limits"]}
    assert limits["max_seconds"]["env"] == audio_io.MAX_SECONDS_ENV
    assert limits["max_seconds"]["value"] == audio_io.max_seconds()
    assert {"max_heavy_seconds", "max_response_chars", "cache_mb", "max_concurrency"} <= set(limits)
    assert data["abandoned_thread_count"] == 0
    families = [entry["family"] for entry in data["family_guide"]]
    assert families == ["music", "audio", "midi", "project", "theory"]


SERVER_ENVS = sorted(
    value
    for module in (audio_io, cache, jobs, paths, response)
    for name, value in vars(module).items()
    if name.endswith("_ENV") and str(value).startswith("SONARE_MCP_")
)
DOCS = Path(__file__).resolve().parents[2] / "docs"


async def test_every_server_variable_is_reported_and_documented(call_tool) -> None:
    data, result = await call_tool("music_capabilities", {})
    assert result.is_error is False, data
    reported = {item["env"] for item in data["limits"]}
    assert set(SERVER_ENVS) <= reported
    for lang in ("en", "ja"):
        page = (DOCS / lang / "configuration.md").read_text()
        assert [env for env in SERVER_ENVS if f"`{env}`" not in page] == [], lang


async def test_capabilities_full_detail(call_tool) -> None:
    data, result = await call_tool("music_capabilities", {"detail": "full"})
    assert result.is_error is False, data
    sonare = data["libsonare"]
    assert sonare["features"]["project"] is True and "builtin" in sonare["decode"]
    assert sonare["abi"] == {
        "project": libsonare.project_abi_version(),
        "engine": libsonare.engine_abi_version(),
        "voice_changer": libsonare.voice_changer_abi_version(),
        "vocal_edit": libsonare.vocal_edit_abi_version(),
    }
    system = sonare["system"]
    assert system["cpu"]["logical_cores"] >= 1 and "memory" in system and "parallel" in system
    assert data["formats"]["write_notes"]["pcm_formats"]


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
    assert [m["form"] for m in entry["matching"]] == entry["forms"]
    for matching in entry["matching"]:
        form = matching["form"]
        assert matching["param_count"] >= len(entry["params"][form]) > 0
        assert all("name" in p and "type" in p for p in entry["params"][form])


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
    data, result = await call_tool("music_catalog", {"kind": "mixerPresets", "id": name + "x"})
    assert result.is_error and name in data


async def test_mixer_presets_name_their_strips(call_tool) -> None:
    data, result = await call_tool("music_catalog", {"kind": "mixerPresets"})
    assert result.is_error is False, data
    first = data["items"][0]
    assert first["strips"] and "master" in first["buses"]


async def test_processor_listing_carries_latency_and_tail(call_tool) -> None:
    data, result = await call_tool("music_catalog", {"kind": "processors", "limit": 1000})
    assert result.is_error is False, data
    by_id = {item["id"]: item for item in data["items"]}
    limiter = by_id["dynamics.brickwallLimiter"]
    assert limiter["latency_samples"] == 48 and limiter["tail_samples"] == 0
    assert by_id["effects.reverb.convolution"]["tail_samples"] == 72000


async def test_new_kinds_list_and_look_up(call_tool) -> None:
    amps, _ = await call_tool("music_catalog", {"kind": "ampPresets"})
    rig, _ = await call_tool("music_catalog", {"kind": "ampPresets", "id": "cleanCombo"})
    assert amps["total"] >= 1 and rig["entry"]["params"]["drive"] == 0.25
    classes, _ = await call_tool("music_catalog", {"kind": "mixSourceClasses"})
    assert {"kick", "vocal"} <= {item["name"] for item in classes["items"]}
    kits, _ = await call_tool("music_catalog", {"kind": "gsRhythmSets", "query": "room"})
    assert [item["program"] for item in kits["items"]] == [8]
    kit, _ = await call_tool("music_catalog", {"kind": "gsRhythmSets", "id": "8"})
    assert kit["entry"]["name"] == "Room"
    piano, _ = await call_tool("music_catalog", {"kind": "gmPrograms", "id": "0"})
    assert piano["entry"]["voiced_variation_banks"]


async def test_full_detail_lists_detailed_entries(call_tool) -> None:
    data, result = await call_tool(
        "music_catalog", {"kind": "voicePresets", "limit": 2, "detail": "full"}
    )
    assert result.is_error is False, data
    assert all("document" in item for item in data["items"])


async def test_theory_ops_are_python_function_names(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "theoryOps", "id": "detect_chord_best"})
    assert data["entry"]["op"] == "detect_chord_best"
    assert data["entry"]["parameters"][0] == {
        "name": "pitches",
        "kind": "positional_only",
        "required": True,
    }


async def test_paging(call_tool) -> None:
    first, _ = await call_tool("music_catalog", {"kind": "gmPrograms", "limit": 10})
    second, _ = await call_tool("music_catalog", {"kind": "gmPrograms", "limit": 10, "offset": 10})
    assert first["total"] == 128 and len(first["items"]) == 10 and first["offset"] == 0
    assert second["offset"] == 10
    assert second["items"][0]["program"] == 10
    assert "offset 10" in first["summary"]


async def test_query_filters(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "gmPrograms", "query": "piano"})
    assert 0 < data["total"] < 128
    assert all("piano" in i["name"].lower() for i in data["items"])


@pytest.mark.parametrize(
    "arguments",
    [
        {"limit": 0},
        {"limit": 1001},
        {"offset": -1},
        {"offset": 2**31},
        {"limit": 1.5},
        {"detail": "short"},
    ],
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
    cut = next(t for t in data["truncated"] if t["field"].startswith("entry.params."))
    form = cut["field"].rsplit(".", 1)[1]
    assert cut["returned"] == len(data["entry"]["params"][form]) < cut["total"]
    assert cut["next_offset"] == cut["returned"]


async def test_large_listing_is_truncated_with_a_cursor(call_tool) -> None:
    data, _ = await call_tool("music_catalog", {"kind": "theoryOps", "limit": 1000})
    cut = next(t for t in data["truncated"] if t["field"] == "items")
    assert cut["returned"] == len(data["items"]) < cut["total"]


async def test_truncated_listing_summary_does_not_claim_the_uncut_page(call_tool) -> None:
    first, _ = await call_tool("music_catalog", {"kind": "theoryOps", "limit": 1000})
    cut = next(t for t in first["truncated"] if t["field"] == "items")
    assert cut["returned"] < 264
    assert f"{cut['total']} of {cut['total']}" not in first["summary"]
    assert "next_offset" in first["summary"]
    second, _ = await call_tool(
        "music_catalog", {"kind": "theoryOps", "limit": 1000, "offset": cut["next_offset"]}
    )
    assert second["items"][0] == catalog.list_entries("theoryOps")[cut["next_offset"]]


async def test_writable_formats_follow_the_writer_format_list(call_tool, monkeypatch) -> None:
    """A format the writer gains shows up in capabilities without a second list to edit."""
    monkeypatch.setattr(audio_write, "WRITE_FORMATS", (*audio_write.WRITE_FORMATS, "caf"))
    monkeypatch.setitem(audio_write._SF_CONTAINERS, "caf", "CAF")
    monkeypatch.setattr(audio_io, "ffmpeg_path", lambda: "/usr/bin/ffmpeg")
    data, result = await call_tool("music_capabilities")
    assert result.is_error is False, data
    assert data["formats"]["writable"] == list(audio_write.WRITE_FORMATS)
