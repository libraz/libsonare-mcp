"""audio_play: the player is a fake process, so no sound is ever played."""

from __future__ import annotations

import subprocess
import threading
import time
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import soundfile as sf

from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.tools import playback

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.playback",)

SAMPLE_RATE = 48000


class FakeProcess:
    """Stands in for ``subprocess.Popen``; it runs until finished or terminated."""

    _pids = iter(range(10000, 1_000_000))

    def __init__(self, argv: list[str], **kwargs: Any) -> None:
        self.argv = argv
        self.kwargs = kwargs
        self.pid = next(self._pids)
        self.terminated = False
        self.killed = False
        self._done = threading.Event()

    def wait(self) -> int:
        self._done.wait()
        return 0

    def terminate(self) -> None:
        self.terminated = True
        self._done.set()

    def kill(self) -> None:
        self.killed = True
        self._done.set()

    def finish(self) -> None:
        """The player reaches the end of the file on its own."""
        self._done.set()


@pytest.fixture(autouse=True)
def fake_player(monkeypatch: pytest.MonkeyPatch) -> Any:
    """Every launched player is a FakeProcess and the player is always 'afplay'."""
    processes: list[FakeProcess] = []

    def popen(argv: list[str], **kwargs: Any) -> FakeProcess:
        proc = FakeProcess(argv, **kwargs)
        processes.append(proc)
        return proc

    monkeypatch.setattr(
        playback,
        "subprocess",
        SimpleNamespace(Popen=popen, DEVNULL=subprocess.DEVNULL),
    )
    monkeypatch.setattr(playback, "_find_player", lambda: ("afplay", ["afplay"]))
    yield processes
    for proc in processes:
        proc.finish()


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the playback tool."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _eventually(predicate: Callable[[], bool], timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _text(result: Any) -> str:
    return next(b.text for b in result.content if b.type == "text")


async def test_play_without_range_starts_the_player(call_tool, fx, fake_player) -> None:
    data, result = await call_tool("audio_play", {"action": "play", "path": str(fx.sine_440)})
    assert result.is_error is False, data
    (proc,) = fake_player
    assert data["pid"] == proc.pid
    assert data["player"] == "afplay"
    assert proc.argv == ["afplay", str(fx.sine_440)]
    assert proc.kwargs["stdin"] == subprocess.DEVNULL
    assert proc.kwargs["stdout"] == subprocess.DEVNULL
    assert proc.kwargs["stderr"] == subprocess.DEVNULL
    assert data["range"] is None
    assert data["duration_sec"] == pytest.approx(3.0, abs=0.05)
    assert data["summary"]


async def test_play_with_range_cuts_a_temp_wav_removed_when_playback_ends(
    call_tool, fx, fake_player
) -> None:
    window = {"start_sec": 0.5, "end_sec": 1.5}
    data, result = await call_tool(
        "audio_play", {"action": "play", "path": str(fx.sine_440), "range": window}
    )
    assert result.is_error is False, data
    (proc,) = fake_player
    clip = Path(proc.argv[-1])
    assert clip.suffix == ".wav" and clip.name.startswith("sonare-play-")
    assert clip.exists()
    info = sf.info(str(clip))
    assert info.samplerate == SAMPLE_RATE
    assert info.frames == SAMPLE_RATE
    assert data["range"] == window
    assert data["duration_sec"] == pytest.approx(1.0)
    proc.finish()
    assert _eventually(lambda: not clip.exists())


async def test_stop_terminates_only_playbacks_this_server_started(
    call_tool, fx, fake_player
) -> None:
    await call_tool("audio_play", {"action": "play", "path": str(fx.sine_440)})
    await call_tool(
        "audio_play",
        {"action": "play", "path": str(fx.clicks_120), "range": {"start_sec": 0, "end_sec": 1}},
    )
    clip = Path(fake_player[1].argv[-1])
    outsider = FakeProcess(["somebody-else"])
    data, result = await call_tool("audio_play", {"action": "stop"})
    assert result.is_error is False, data
    assert data["stopped_count"] == 2
    assert all(proc.terminated for proc in fake_player)
    assert outsider.terminated is False
    assert not clip.exists()


async def test_stop_with_nothing_running_is_not_an_error(call_tool) -> None:
    data, result = await call_tool("audio_play", {"action": "stop"})
    assert result.is_error is False, data
    assert data["stopped_count"] == 0


async def test_no_player_names_the_input_path(call_tool, fx, monkeypatch) -> None:
    monkeypatch.setattr(playback, "_find_player", lambda: None)
    _, result = await call_tool("audio_play", {"action": "play", "path": str(fx.sine_440)})
    assert result.is_error
    text = _text(result)
    assert str(fx.sine_440) in text and "Open" in text


async def test_no_player_with_range_writes_the_clip_for_the_user(
    call_tool, fx, monkeypatch, output_dir: Path
) -> None:
    monkeypatch.setattr(playback, "_find_player", lambda: None)
    _, result = await call_tool(
        "audio_play",
        {"action": "play", "path": str(fx.sine_440), "range": {"start_sec": 0, "end_sec": 1}},
    )
    assert result.is_error
    clips = list(output_dir.glob("*.play.wav"))
    assert len(clips) == 1
    assert str(clips[0]) in _text(result)


async def test_missing_path_is_rejected(call_tool, tmp_path) -> None:
    missing = tmp_path / "missing.wav"
    data, result = await call_tool("audio_play", {"action": "play", "path": str(missing)})
    assert result.is_error
    assert "no such file" in data


async def test_play_without_path_is_rejected(call_tool, fake_player) -> None:
    data, result = await call_tool("audio_play", {"action": "play"})
    assert result.is_error
    assert "path" in str(data)
    assert fake_player == []


async def test_stop_rejects_play_arguments(call_tool, fx) -> None:
    _, result = await call_tool("audio_play", {"action": "stop", "path": str(fx.sine_440)})
    assert result.is_error


async def test_range_end_past_the_file_is_clipped_with_a_warning(
    call_tool, fx, fake_player
) -> None:
    data, result = await call_tool(
        "audio_play",
        {"action": "play", "path": str(fx.sine_440), "range": {"start_sec": 1, "end_sec": 999}},
    )
    assert result.is_error is False, data
    assert data["range"] == {"start_sec": 1, "end_sec": pytest.approx(3.0, abs=0.05)}
    assert data["duration_sec"] == pytest.approx(2.0, abs=0.05)
    assert any("clipped" in w for w in data["warnings"])
    (proc,) = fake_player
    assert sf.info(proc.argv[-1]).duration == pytest.approx(2.0, abs=0.05)


async def test_range_start_past_the_file_is_rejected(call_tool, fx, fake_player) -> None:
    data, result = await call_tool(
        "audio_play",
        {"action": "play", "path": str(fx.sine_440), "range": {"start_sec": 99, "end_sec": 100}},
    )
    assert result.is_error
    assert "start_sec" in data
    assert fake_player == []


async def test_range_with_a_clock_string_is_rejected(call_tool, fx, fake_player) -> None:
    _, result = await call_tool(
        "audio_play",
        {"action": "play", "path": str(fx.sine_440), "range": {"start_sec": "0:30", "end_sec": 40}},
    )
    assert result.is_error
    assert fake_player == []


async def test_full_detail_adds_the_player_command(call_tool, fx, fake_player) -> None:
    data, result = await call_tool(
        "audio_play", {"action": "play", "path": str(fx.sine_440), "detail": "full"}
    )
    assert result.is_error is False, data
    assert data["command"] == ["afplay", str(fx.sine_440)]
    concise, _ = await call_tool("audio_play", {"action": "play", "path": str(fx.sine_440)})
    assert "command" not in concise


@pytest.mark.parametrize("tool", playback.tools(), ids=lambda t: t.name)
async def test_budget_probe_stays_inside_the_budget(call_tool, fx, tool: ToolDef) -> None:
    data, result = await call_tool(tool.name, tool.budget_probe(fx))
    assert result.is_error is False, data
    assert len(_text(result)) <= 20000
