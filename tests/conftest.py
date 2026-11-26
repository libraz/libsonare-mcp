"""Shared test setup: generated inputs, an isolated output directory, and an MCP client helper.

The server is never imported here, so a test module that builds a server over its own tool
modules (``tests/tools/conftest.py``) does not depend on every other module importing.
"""

from __future__ import annotations

import json
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest
from mcp import Client, types


def pytest_addoption(parser: pytest.Parser) -> None:
    parser.addoption(
        "--only",
        action="store",
        default=None,
        help="Comma-separated case ids the per-file contract and naming tests run.",
    )


NEEDS_CORE_SUFFIX = "; delete the needs_core marker once it passes"


def pytest_collection_modifyitems(items: list[pytest.Item]) -> None:
    """Every ``needs_core`` test is a strict expected failure, so a core change that satisfies it
    turns the run red as an unexpected pass. Only a failed assertion counts as the expected
    failure, so a broken test cannot pass for a core gap. Each marker names the library
    change it waits on as ``reason``."""
    for item in items:
        marker = item.get_closest_marker("needs_core")
        if marker is None:
            continue
        reason = marker.kwargs.get("reason")
        if not reason:
            raise pytest.UsageError(f"{item.nodeid}: needs_core must name the library change")
        item.add_marker(
            pytest.mark.xfail(strict=True, raises=AssertionError, reason=reason + NEEDS_CORE_SUFFIX)
        )


class FixtureSet:
    """Generated input files, each created on first access (satisfies ``core.schema.Fixtures``)."""

    def __init__(self, directory: Path) -> None:
        self.directory = directory
        self._cache: dict[str, Path] = {}

    def generators(self) -> dict[str, Callable[[Path], Path]]:
        import fixtures

        return dict(fixtures.GENERATORS)

    def __getattr__(self, name: str) -> Path:
        if name.startswith("_"):
            raise AttributeError(name)
        if name not in self._cache:
            generators = self.generators()
            if name not in generators:
                raise AttributeError(f"no fixture generator named {name!r}")
            self._cache[name] = generators[name](self.directory)
        return self._cache[name]


@pytest.fixture(scope="session")
def fx(tmp_path_factory: pytest.TempPathFactory) -> FixtureSet:
    """The generated input files, shared across the session."""
    return FixtureSet(tmp_path_factory.mktemp("fixtures"))


@pytest.fixture(autouse=True)
def output_dir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """Every test writes into its own output directory."""
    out = tmp_path / "out"
    monkeypatch.setenv("SONARE_MCP_OUTPUT_DIR", str(out))
    return out


@pytest.fixture
def anyio_backend() -> str:
    return "asyncio"


ToolCall = Callable[..., Awaitable[tuple[Any, types.CallToolResult]]]


@pytest.fixture
def call_tool() -> ToolCall:
    """Call a tool on ``server`` over an in-memory MCP connection.

    Returns (parsed JSON or text, result).
    """

    async def call(
        name: str, arguments: dict[str, Any] | None = None, *, server: Any
    ) -> tuple[Any, types.CallToolResult]:
        async with Client(server) as client:
            result = await client.call_tool(name, arguments or {})
        text = next(b.text for b in result.content if isinstance(b, types.TextContent))
        try:
            parsed: Any = json.loads(text)
        except json.JSONDecodeError:
            parsed = text
        return parsed, result

    return call
