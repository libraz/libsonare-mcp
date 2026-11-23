"""audio_pitch compares notes with a reference on the file's own timeline."""

from __future__ import annotations

from pathlib import Path

import libsonare
import numpy as np
import pytest
import soundfile as sf

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.pitch",)
SR = 48000


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name, arguments=None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _varlen(value: int) -> bytes:
    out = [value & 0x7F]
    value >>= 7
    while value:
        out.append((value & 0x7F) | 0x80)
        value >>= 7
    return bytes(reversed(out))


def _smf_note(path: Path, midi: int, start_beat: int, beats: int) -> Path:
    """One note at 120 BPM (480 ticks per beat, 0.5 s per beat)."""
    ticks = 480
    body = _varlen(start_beat * ticks) + bytes([0x90, midi, 100])
    body += _varlen(beats * ticks) + bytes([0x80, midi, 0])
    body += b"\x00\xff\x2f\x00"
    path.write_bytes(
        b"MThd"
        + (6).to_bytes(4, "big")
        + b"\x00\x00\x00\x01"
        + ticks.to_bytes(2, "big")
        + b"MTrk"
        + len(body).to_bytes(4, "big")
        + body
    )
    return path


async def test_pitch_reference_matches_notes_inside_a_range(tmp_path: Path, call_tool) -> None:
    tone = np.asarray(libsonare.tone(440.0, SR, 6.0, 0.0, 0.5), dtype=np.float32)
    audio = tmp_path / "tone.wav"
    sf.write(audio, tone, SR, subtype="FLOAT")
    ref = _smf_note(tmp_path / "a4.mid", 69, start_beat=6, beats=6)  # 3 s to 6 s
    data, result = await call_tool(
        "audio_pitch",
        {
            "path": str(audio),
            "range": {"start_sec": 3.0, "end_sec": 6.0},
            "reference": {"midi": str(ref)},
        },
    )
    assert not result.is_error
    assert data["notes"][0]["start_sec"] >= 3.0
    assert data["deviation"]["n_matched"] >= 1
    assert data["notes"][0]["target"] == "A4"
