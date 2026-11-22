"""Catalog, metadata and response-budget conformance of all registered tools."""

from __future__ import annotations

import re
from typing import Any

import pytest
from mcp import Client, types

from libsonare_mcp.server import TOOL_ORDER, build_server, collect_tools, input_schema

pytestmark = pytest.mark.anyio

TOOLS = collect_tools()
BY_NAME = {t.name: t for t in TOOLS}
MAX_RESPONSE_CHARS = 20000
OPEN_WORLD = {"audio_play", "audio_device"}


@pytest.fixture(scope="module")
def server() -> Any:
    return build_server()


async def _listing(server: Any) -> dict[str, types.Tool]:
    async with Client(server) as client:
        result = await client.list_tools()
    return {t.name: t for t in result.tools}


def _sentences(text: str) -> list[str]:
    return [s for s in re.split(r"(?<=[.!?])\s+", text.strip()) if s]


def _undescribed(node: Any, defs: dict[str, Any], path: str) -> list[str]:
    """Paths of properties lacking a description.

    A property passes when it has its own description, or when it is a ``$ref`` (or a
    union of ``$ref``s) whose target def has one. Properties are walked through ``$defs``,
    nested objects, array items and union variants.
    """
    missing: list[str] = []

    def described(schema: dict[str, Any]) -> bool:
        if schema.get("description"):
            return True
        refs = [schema["$ref"]] if "$ref" in schema else []
        for key in ("anyOf", "oneOf", "allOf"):
            refs += [v["$ref"] for v in schema.get(key, []) if "$ref" in v]
        return bool(refs) and all(defs[r.rsplit("/", 1)[-1]].get("description") for r in refs)

    def walk(schema: dict[str, Any], where: str) -> None:
        for name, prop in schema.get("properties", {}).items():
            if not described(prop):
                missing.append(f"{where}.{name}")
            walk(prop, f"{where}.{name}")
        for key in ("items", "additionalProperties"):
            if isinstance(schema.get(key), dict):
                walk(schema[key], f"{where}[]")
        for key in ("anyOf", "oneOf", "allOf"):
            for i, variant in enumerate(schema.get(key, [])):
                walk(variant, f"{where}|{i}")

    walk(node, path)
    return missing


async def test_tool_catalog(server) -> None:
    listing = await _listing(server)
    assert len(TOOL_ORDER) == len(set(TOOL_ORDER)) == 34
    assert list(listing) == list(TOOL_ORDER)
    assert [t.name for t in TOOLS] == list(TOOL_ORDER)
    assert all(t.output_schema is None for t in listing.values())


@pytest.mark.parametrize("name", TOOL_ORDER)
async def test_tool_metadata(name: str, server) -> None:
    tool = (await _listing(server))[name]
    tool_def = BY_NAME[name]
    assert tool.title and tool.title == tool_def.title
    ann = tool.annotations
    assert ann is not None
    if tool_def.read_only:
        assert ann.read_only_hint is True
        assert ann.open_world_hint is False
    elif name in OPEN_WORLD:
        assert ann.read_only_hint is False
        assert ann.destructive_hint is False
        assert ann.open_world_hint is True
    else:
        assert ann.read_only_hint is False
        assert ann.destructive_hint is True
        assert ann.idempotent_hint is False
        assert ann.open_world_hint is False

    description = tool.description or ""
    assert len(_sentences(description)) >= 3, f"{name}: description under 3 sentences"
    assert re.search(r"\bExamples?\b", description), f"{name}: description has no example"
    others = [n for n in TOOL_ORDER if n != name]
    assert any(n in description for n in others), f"{name}: description names no alternative tool"

    schema = tool.input_schema
    defs = schema.get("$defs", {})
    missing = _undescribed(schema, defs, "$")
    for def_name, def_schema in defs.items():
        missing += _undescribed(def_schema, defs, f"$defs.{def_name}")
    assert not missing, f"{name}: properties without description: {missing}"


def test_input_schema_has_no_root_title() -> None:
    assert all("title" not in input_schema(t) for t in TOOLS)


def test_every_time_signature_field_reads_the_same() -> None:
    seen: dict[str, set[str]] = {"numerator": set(), "denominator": set()}

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties", {})
            if {"numerator", "denominator"} <= set(props):
                for key in seen:
                    seen[key].add(repr(sorted(props[key].items())))
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for tool in TOOLS:
        walk(input_schema(tool))
    assert seen["numerator"] and all(len(shapes) == 1 for shapes in seen.values()), seen


@pytest.mark.parametrize("name", TOOL_ORDER)
async def test_response_budget(name: str, fx, call_tool, server) -> None:
    tool = BY_NAME[name]
    assert callable(tool.budget_probe), f"{name}: no budget_probe"
    arguments = tool.budget_probe(fx)
    data, result = await call_tool(name, arguments, server=server)
    assert result.is_error is False, f"{name}: {data}"
    text = next(b.text for b in result.content if isinstance(b, types.TextContent))
    assert len(text) <= MAX_RESPONSE_CHARS, f"{name}: {len(text)} chars"
