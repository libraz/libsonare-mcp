"""theory_lookup bounds the number of bars a generator is asked for."""

from __future__ import annotations

from typing import Any

import pytest

from libsonare_mcp.core.cantus_ops import MAX_BARS

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.theory_lookup",)
TS = {"numerator": 4, "denominator": 4}


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only theory_lookup."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.mark.parametrize(
    ("op", "args", "name", "bars"),
    [
        ("generate_rhythm", {"ts": TS, "bars": MAX_BARS + 1}, "bars", MAX_BARS + 1),
        (
            "generate_drums",
            {"opts": {"bars": 10**6, "style": "rock", "ts": TS}},
            "opts.bars",
            10**6,
        ),
    ],
)
async def test_lookup_refuses_more_bars_than_the_cap(
    call_tool, op: str, args: dict[str, Any], name: str, bars: int
) -> None:
    data, result = await call_tool("theory_lookup", {"op": op, "args": args})
    assert result.is_error is True
    assert f"theory_lookup: args.{name} is {bars}" in data
    assert f"at most {MAX_BARS}" in data


async def test_lookup_runs_a_generator_within_the_cap(call_tool) -> None:
    data, result = await call_tool(
        "theory_lookup", {"op": "generate_rhythm", "args": {"ts": TS, "bars": MAX_BARS}}
    )
    assert result.is_error is False, data
