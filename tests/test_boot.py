"""The server boots, lists annotated tools, delivers images, and folds bad input into isError."""

from __future__ import annotations

import base64
import re
import sys
import types as types_module
from pathlib import Path

import pytest
from mcp import Client, types
from pydantic import Field

from libsonare_mcp import server as srv
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.schema import StrictModel, ToolContext, ToolDef, ToolResult
from libsonare_mcp.core.timefmt import TimeRange

pytestmark = pytest.mark.anyio

PNG = base64.b64decode(
    "iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg=="
)


class DummyArgs(StrictModel):
    level: int = Field(default=1, ge=0, le=10, description="A small integer.")
    window: TimeRange | None = Field(default=None, description="An optional time window.")
    fail: bool = Field(default=False, description="Raise a ToolError instead of answering.")
    crash: bool = Field(default=False, description="Raise an unexpected exception.")


async def dummy_handler(args: DummyArgs, ctx: ToolContext) -> ToolResult:
    if args.fail:
        raise ToolError("audio_info: the dummy failed on purpose. Pass fail: false.")
    if args.crash:
        raise RuntimeError("kaboom")
    await ctx.progress(0.5, "halfway")
    return ToolResult({"summary": "ok", "level": args.level, "nan": float("nan")}, image=PNG)


DUMMY = ToolDef(
    name="audio_info",
    title="Dummy",
    description="A dummy tool. It exists for the boot test. Do not use it. Example: {}.",
    input_model=DummyArgs,
    handler=dummy_handler,
    read_only=True,
    truncatable=(),
    budget_probe=lambda fx: {},
)


def test_tool_order_has_34_unique_names() -> None:
    assert len(srv.TOOL_ORDER) == 34
    assert len(set(srv.TOOL_ORDER)) == 34


ROOT = Path(__file__).resolve().parents[1]
TOOL_COUNT_PAGES = {
    "README.md": r"(\d+) tools",
    "docs/en/introduction.md": r"(\d+) tools",
    "README_ja.md": r"(\d+) 本のツール",
    "docs/ja/introduction.md": r"(\d+) 本のツール",
}


@pytest.mark.parametrize("page", sorted(TOOL_COUNT_PAGES))
def test_prose_tool_count_matches_the_server(page: str) -> None:
    counts = re.findall(TOOL_COUNT_PAGES[page], (ROOT / page).read_text(encoding="utf-8"))
    assert counts and {int(n) for n in counts} == {len(srv.TOOL_ORDER)}, page


def test_collect_rejects_unknown_tool_name(monkeypatch: pytest.MonkeyPatch) -> None:
    module = types_module.SimpleNamespace(
        tools=lambda: [ToolDef(**{**DUMMY.__dict__, "name": "audio_bogus"})]
    )
    monkeypatch.setitem(sys.modules, "bogus_tools", module)
    with pytest.raises(RuntimeError, match="not in TOOL_ORDER"):
        srv.collect_tools(["bogus_tools"])


def test_real_registry_builds() -> None:
    srv.build_server()


async def test_boot_lists_every_tool_in_order() -> None:
    async with Client(srv.build_server()) as client:
        listing = await client.list_tools()
        assert [t.name for t in listing.tools] == list(srv.TOOL_ORDER)
        assert client.instructions is not None
        for family in ("music_", "audio_", "midi_", "project_", "theory_"):
            assert family in client.instructions
    assert all(t.input_schema.get("additionalProperties") is False for t in listing.tools)


async def test_instructions_listing_and_image() -> None:
    async with Client(srv.build_server([DUMMY])) as client:
        assert client.instructions is not None
        assert "audio_play" in client.instructions
        listing = await client.list_tools()
        tool = listing.tools[0]
        assert tool.name == "audio_info"
        assert tool.title == "Dummy"
        assert tool.output_schema is None
        assert tool.annotations is not None
        assert tool.annotations.read_only_hint is True
        assert tool.annotations.open_world_hint is False
        assert tool.input_schema.get("additionalProperties") is False

        seen: list[tuple[float, float | None, str | None]] = []

        async def on_progress(progress: float, total: float | None, message: str | None) -> None:
            seen.append((progress, total, message))

        result = await client.call_tool("audio_info", {"level": 3}, progress_callback=on_progress)
        assert result.is_error is False
        kinds = [block.type for block in result.content]
        assert kinds == ["text", "image"]
        image = result.content[1]
        assert isinstance(image, types.ImageContent)
        assert base64.b64decode(image.data) == PNG
        text = result.content[0]
        assert isinstance(text, types.TextContent)
        assert '"level":3' in text.text
        assert '"nan"' not in text.text and "is left out" in text.text
        assert "not finite" in text.text
        assert seen == [(0.5, 1.0, "halfway")]


@pytest.mark.parametrize(
    ("arguments", "fragment"),
    [
        ({"levle": 2}, "did you mean 'level'"),
        ({"level": 2.5}, "level"),
        ({"level": True}, "level"),
        ({"level": 11}, "less than or equal to 10"),
        ({"window": {"start_sec": 2, "end_sec": 1}}, "must be greater than"),
        ({"window": {"start_sec": "nan", "end_sec": 1}}, "valid number"),
        ({"window": {"end_sec": 1, "start_sc": 0}}, "did you mean 'start_sec'"),
        ({"fail": True}, "failed on purpose"),
        ({"crash": True}, "internal error (RuntimeError: kaboom)"),
    ],
)
async def test_bad_calls_fold_into_is_error(arguments: dict, fragment: str, call_tool) -> None:
    parsed, result = await call_tool("audio_info", arguments, server=srv.build_server([DUMMY]))
    assert result.is_error is True
    assert fragment in parsed


async def test_unknown_tool_suggests_a_name(call_tool) -> None:
    parsed, result = await call_tool("audio_infoo", {}, server=srv.build_server([DUMMY]))
    assert result.is_error is True
    assert "audio_info" in parsed


def test_every_fixture_generator_runs(fx) -> None:
    import fixtures

    for name in fixtures.GENERATORS:
        path = getattr(fx, name)
        assert isinstance(path, Path)
        # A Standard MIDI File of a few bars is only a couple of hundred bytes.
        assert path.stat().st_size > (100 if path.suffix == ".mid" else 1000)
