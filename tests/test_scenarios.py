"""Multi-tool chains an agent would build, driven over one in-memory MCP client each."""

from __future__ import annotations

import json
from typing import Any

import pytest
from mcp import Client, types

from libsonare_mcp.server import build_server

pytestmark = pytest.mark.anyio

CHORDS = ("Am", "F", "C", "G")
TRUE_PEAK_ROUNDING_DB = 0.01


async def _call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments)
    text = next(b.text for b in result.content if isinstance(b, types.TextContent))
    assert result.is_error is False, f"{name}: {text}"
    return json.loads(text)


def _file(data: dict[str, Any], kind: str) -> str:
    return next(f["path"] for f in data["files"] if f["kind"] == kind)


def _flagged(diagnosis: dict[str, Any]) -> set[str]:
    return {i["issue"] for i in diagnosis["issues"] if i["flagged"]}


async def test_measure_then_master_to_a_streaming_target(fx) -> None:
    song = str(fx.song_am)
    async with Client(build_server()) as client:
        info = await _call(client, "audio_info", {"path": song})
        before = await _call(client, "audio_loudness", {"path": song})
        assert info["audio"][0]["integrated_lufs"] == pytest.approx(
            before["loudness"]["integrated_lufs"], abs=0.1
        )
        mastered = await _call(
            client,
            "audio_master",
            {"path": song, "target_lufs": -14, "ceiling_dbtp": -1},
        )
        after = await _call(client, "audio_loudness", {"path": _file(mastered, "audio")})
    loud = after["loudness"]
    assert before["loudness"]["integrated_lufs"] < -18
    assert loud["integrated_lufs"] == pytest.approx(-14.0, abs=0.5)
    assert loud["true_peak_dbtp"] <= -1.0 + TRUE_PEAK_ROUNDING_DB


async def test_compose_in_the_key_of_a_song_arrange_and_render(fx) -> None:
    song = str(fx.song_am)
    chords = [
        {"symbol": symbol, "start_ppq": 4.0 * i, "end_ppq": 4.0 * (i + 1)}
        for i, symbol in enumerate(CHORDS)
    ]
    async with Client(build_server()) as client:
        analysis = await _call(client, "audio_analyze", {"path": song, "aspects": ["key"]})
        composed = await _call(
            client,
            "midi_compose",
            {"part": "bass", "context": song, "chords": chords, "bars": 4},
        )
        assert composed["key"] == analysis["key"]["name"] == "A minor"
        assert [t["name"] for t in composed["tracks"]] == ["bass"]
        project = await _call(
            client, "project_create", {"inputs": [{"path": _file(composed, "midi")}]}
        )
        assert project["project"]["n_tracks"] == 1
        rendered = await _call(client, "project_render", {"source": _file(project, "project")})
        assert rendered["duration_sec"] > 0
        heard = await _call(
            client, "audio_analyze", {"path": _file(rendered, "audio"), "aspects": ["key"]}
        )
    assert heard["key"]["name"]


async def test_diagnose_repair_and_compare_a_damaged_recording(fx) -> None:
    damaged = str(fx.damaged)
    async with Client(build_server()) as client:
        diagnosis = await _call(client, "audio_diagnose", {"path": damaged})
        repaired = await _call(client, "audio_repair", {"path": damaged, "auto": True})
        path = _file(repaired, "audio")
        rechecked = await _call(client, "audio_diagnose", {"path": path})
        compared = await _call(client, "audio_compare", {"paths": [damaged, path]})
    assert {"clicks", "crackle"} <= _flagged(diagnosis)
    assert len(_flagged(rechecked)) < len(_flagged(diagnosis))
    assert not {"clicks", "crackle"} & _flagged(rechecked)
    difference = compared["differences"][0]
    assert difference["vs"] == damaged
    assert difference["true_peak_diff_db"] < 0
