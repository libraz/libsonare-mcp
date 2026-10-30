"""Multi-tool chains an agent would build, driven over one in-memory MCP client each."""

from __future__ import annotations

import json
from typing import Any

import numpy as np
import pytest
import soundfile as sf
from mcp import Client, types

from libsonare_mcp.server import build_server

pytestmark = pytest.mark.anyio


async def _call(client: Client, name: str, arguments: dict[str, Any]) -> dict[str, Any]:
    result = await client.call_tool(name, arguments)
    text = next(b.text for b in result.content if isinstance(b, types.TextContent))
    assert result.is_error is False, f"{name}: {text}"
    return json.loads(text)


def _file(data: dict[str, Any], kind: str) -> str:
    return next(f["path"] for f in data["files"] if f["kind"] == kind)


async def test_compose_render_analyze_finds_c_major() -> None:
    async with Client(build_server()) as client:
        composed = await _call(
            client, "midi_compose", {"part": "backing", "key": "C major", "bars": 8, "seed": 1}
        )
        assert [t["name"] for t in composed["tracks"]] == ["chords", "bass", "drums"]
        rendered = await _call(client, "midi_render", {"source": _file(composed, "midi")})
        # 8 bars of 4/4 at 120 BPM is 16 s, plus the 2 s default tail.
        assert rendered["duration_seconds"] == pytest.approx(18.0, abs=0.1)
        analysis = await _call(
            client, "audio_analyze", {"path": _file(rendered, "audio"), "aspects": ["key"]}
        )
    top2 = [c["key"] for c in analysis["key_candidates"][:2]]
    assert "C major" in top2, analysis["key_candidates"]


async def test_info_analyze_master_loudness_chain(fx) -> None:
    song = str(fx.song_3min)
    async with Client(build_server()) as client:
        info = await _call(client, "audio_info", {"path": song})
        assert info["audio"][0]["duration"] == pytest.approx(180.0, abs=0.01)
        assert info["audio"][0]["channels"] == 2
        before = info["audio"][0]["lufs_integrated"]
        analysis = await _call(client, "audio_analyze", {"path": song, "aspects": ["tempo", "key"]})
        assert analysis["tempo"]["bpm"] == pytest.approx(120.0, abs=1.0)
        assert analysis["key"]["name"] == "C major"
        mastered = await _call(
            client, "audio_master", {"path": song, "target_lufs": -14, "ceiling_db": -1}
        )
        measured = await _call(
            client,
            "audio_loudness",
            {"path": mastered["files"][0]["path"], "platforms": ["spotify"]},
        )
    loud = measured["loudness"]
    assert before < -20
    assert loud["integrated_lufs"] == pytest.approx(-14.0, abs=0.5)
    assert loud["true_peak_db"] <= -1.0
    assert measured["platforms"][0]["platform"] == "spotify"
    assert measured["platforms"][0]["normalization_gain_db"] == pytest.approx(
        -14.0 - loud["integrated_lufs"], abs=0.5
    )


async def test_transcribe_then_theory_analyze(fx) -> None:
    async with Client(build_server()) as client:
        transcribed = await _call(client, "audio_transcribe", {"path": str(fx.sine_440)})
        assert transcribed["note_count"] == 1
        assert transcribed["notes"][0]["pitch"] == 69
        for source in (_file(transcribed, "midi"), _file(transcribed, "score")):
            theory = await _call(client, "theory_analyze", {"source": source})
            assert theory["key"]["name"].startswith("A"), theory["key"]
            assert theory["chords"][0]["symbol"].startswith("A")
            assert theory["roman"][0]["roman"].startswith("I")


async def test_compose_render_mix_with_generated_click() -> None:
    async with Client(build_server()) as client:
        composed = await _call(client, "midi_compose", {"part": "backing", "bars": 4, "seed": 2})
        rendered = await _call(client, "midi_render", {"source": _file(composed, "midi")})
        click = await _call(
            client,
            "audio_generate",
            {"kind": "click", "bpm": 120, "bars": 2, "sample_rate": 48000},
        )
        backing_path, click_path = _file(rendered, "audio"), _file(click, "audio")
        mixed = await _call(
            client,
            "audio_mix",
            {"tracks": [{"path": backing_path}, {"path": click_path, "gain_db": -6}]},
        )
    backing, sr = sf.read(backing_path, dtype="float32")
    mix, mix_sr = sf.read(_file(mixed, "audio"), dtype="float32")
    click_seconds = click["files"][0]["duration"]
    assert click_seconds == pytest.approx(4.0, abs=0.05)
    assert mix_sr == sr == 48000
    assert mix.shape[0] == pytest.approx(backing.shape[0], abs=2)
    head, tail = int(click_seconds * sr), int((click_seconds + 0.5) * sr)
    # The click is audible over its span and absent afterwards.
    assert np.abs(mix[:head] - backing[:head]).max() > 0.01
    assert np.abs(mix[tail:] - backing[tail : mix.shape[0]]).max() < 1e-4
