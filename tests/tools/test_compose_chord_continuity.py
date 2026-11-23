"""midi_compose warns when the given chords overlap or leave gaps, as the theory tools do."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.compose", "libsonare_mcp.tools.theory")


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only midi_compose."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _row(symbol: str, start: float, end: float) -> dict[str, Any]:
    return {"symbol": symbol, "start_ppq": start, "end_ppq": end}


@pytest.mark.parametrize(
    ("part", "chords", "kind"),
    [
        ("voicing", [_row("C", 0, 4), _row("F", 3, 8)], "overlaps"),
        ("voicing", [_row("C", 0, 4), _row("F", 5, 8)], "leaves a gap before"),
        ("bass", [_row("C", 0, 4), _row("F", 5, 8)], "leaves a gap before"),
    ],
)
async def test_compose_warns_about_chords_that_overlap_or_leave_gaps(
    call_tool, tmp_path: Path, part: str, chords: list[dict[str, Any]], kind: str
) -> None:
    data, result = await call_tool(
        "midi_compose",
        {"part": part, "key": "C major", "chords": chords, "output": str(tmp_path / "o.mid")},
    )
    assert result.is_error is False, data
    assert any(f"chord 'C' (0-4) {kind} 'F'" in w for w in data["warnings"]), data


async def test_compose_is_silent_about_chords_that_follow_each_other(
    call_tool, tmp_path: Path
) -> None:
    data, result = await call_tool(
        "midi_compose",
        {
            "part": "bass",
            "key": "C major",
            "chords": [_row("C", 0, 4), _row("F", 4, 8)],
            "output": str(tmp_path / "o.mid"),
        },
    )
    assert result.is_error is False, data
    assert not any("chord 'C'" in w for w in data.get("warnings", [])), data
