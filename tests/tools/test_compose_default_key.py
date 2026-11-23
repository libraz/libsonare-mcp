"""midi_compose says so when it falls back to C major because no key was given."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.compose",)

MELODY = [
    {
        "name": "tune",
        "notes": [
            {"pitch": p, "start_ppq": float(i), "length_ppq": 1.0, "velocity": 90}
            for i, p in enumerate([57, 59, 60, 62, 64, 62, 60, 59])
        ],
    }
]


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only midi_compose."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


@pytest.mark.parametrize(
    "extra", [{"part": "melody"}, {"part": "counterMelody", "melody": MELODY}, {"part": "motif"}]
)
async def test_compose_warns_when_it_assumes_the_default_key(
    call_tool, tmp_path: Path, extra: dict[str, Any]
) -> None:
    data, result = await call_tool("midi_compose", {**extra, "output": str(tmp_path / "o.mid")})
    assert result.is_error is False, data
    assert any("no key was given; used C major" in w for w in data["warnings"]), data


async def test_compose_is_silent_about_the_key_when_one_is_given(call_tool, tmp_path: Path) -> None:
    data, result = await call_tool(
        "midi_compose", {"part": "melody", "key": "A minor", "output": str(tmp_path / "o.mid")}
    )
    assert result.is_error is False, data
    assert not any("key" in w for w in data.get("warnings", [])), data
