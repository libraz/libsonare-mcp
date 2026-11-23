"""audio_play (the player is a fake process, so no sound is ever played) and audio_device."""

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

from libsonare_mcp.core.catalog import MAX_CHAIN_STEPS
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


async def test_play_refuses_a_file_that_is_not_audio(call_tool, fake_player, tmp_path) -> None:
    bogus = tmp_path / "notes.wav"
    bogus.write_text("this is not audio")
    data, result = await call_tool("audio_play", {"action": "play", "path": str(bogus)})
    assert result.is_error
    assert "audio_play" in data and "notes.wav" in data
    assert fake_player == []


async def test_play_reports_the_duration_to_the_millisecond(
    call_tool, fake_player, tmp_path
) -> None:
    odd = tmp_path / "odd.wav"
    sf.write(str(odd), [0.0] * 54443, 44100)
    data, result = await call_tool("audio_play", {"action": "play", "path": str(odd)})
    assert result.is_error is False, data
    assert data["duration_sec"] == 1.235
    window = {"start_sec": 0.0, "end_sec": 0.123456}
    data, _ = await call_tool("audio_play", {"action": "play", "path": str(odd), "range": window})
    assert data["duration_sec"] == 0.123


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


# --- audio_device -----------------------------------------------------------------------

MAX_SECONDS = playback.MAX_DEVICE_SECONDS


@pytest.fixture
def no_backend(monkeypatch: pytest.MonkeyPatch) -> None:
    """A libsonare without any device entry, whatever is installed."""
    monkeypatch.setattr(playback, "_has", lambda dotted: False)


async def _refused(call_tool, arguments: dict[str, Any]) -> str:
    _, result = await call_tool("audio_device", arguments)
    assert result.is_error
    return _text(result)


@pytest.mark.parametrize(
    ("arguments", "entry"),
    [
        ({"op": "listDevices"}, "LiveSession.audio_devices"),
        ({"op": "record", "duration_sec": 2}, "LiveSession"),
        ({"op": "captureMidi", "duration_sec": 2}, "LiveSession"),
        (
            {"op": "liveThrough", "duration_sec": 2, "voice_change": {"preset": "brightIdol"}},
            "LiveSession",
        ),
    ],
)
async def test_each_op_refuses_naming_the_missing_entry(
    call_tool, no_backend, arguments, entry
) -> None:
    text = await _refused(call_tool, arguments)
    assert text.startswith("audio_device: ")
    assert f"needs libsonare {entry}," in text
    assert "Update libsonare." in text


async def test_live_through_names_the_device_list_when_the_session_exists(
    call_tool, monkeypatch
) -> None:
    monkeypatch.setattr(playback, "_has", lambda dotted: dotted == "LiveSession")
    text = await _refused(
        call_tool,
        {"op": "liveThrough", "duration_sec": 2, "chain": [{"processor": "eq.parametric"}]},
    )
    assert "needs libsonare LiveSession.audio_devices," in text


async def test_present_entries_do_not_run_silently(call_tool, monkeypatch) -> None:
    monkeypatch.setattr(playback, "_has", lambda dotted: True)
    text = await _refused(call_tool, {"op": "listDevices"})
    assert "does not drive them yet" in text


@pytest.mark.parametrize("op", ["record", "captureMidi"])
@pytest.mark.parametrize("duration", [0, -1, MAX_SECONDS + 1])
async def test_duration_is_bounded(call_tool, no_backend, op, duration) -> None:
    text = await _refused(call_tool, {"op": op, "duration_sec": duration})
    assert "duration_sec" in text and "needs libsonare" not in text


async def test_duration_maximum_is_accepted(call_tool, no_backend) -> None:
    text = await _refused(call_tool, {"op": "record", "duration_sec": MAX_SECONDS})
    assert "needs libsonare LiveSession," in text


@pytest.mark.parametrize("op", ["record", "captureMidi"])
async def test_duration_is_required(call_tool, no_backend, op) -> None:
    text = await _refused(call_tool, {"op": op})
    assert "needs 'duration_sec'" in text


async def test_list_devices_takes_no_other_arguments(call_tool, no_backend) -> None:
    text = await _refused(call_tool, {"op": "listDevices", "duration_sec": 1})
    assert "duration_sec do not apply to op 'listDevices'" in text


async def test_record_rejects_live_through_fields(call_tool, no_backend) -> None:
    text = await _refused(call_tool, {"op": "record", "duration_sec": 1, "output_device_index": 0})
    assert "output_device_index do not apply to op 'record'" in text


@pytest.mark.parametrize(
    "extra",
    [{}, {"chain": [{"processor": "eq.parametric"}], "voice_change": {"preset": "brightIdol"}}],
)
async def test_live_through_needs_exactly_one_processing(call_tool, no_backend, extra) -> None:
    text = await _refused(call_tool, {"op": "liveThrough", "duration_sec": 1, **extra})
    assert "exactly one of 'chain' and 'voice_change'" in text


@pytest.mark.parametrize(
    ("voice_change", "expected"),
    [
        ({}, "exactly one of 'preset' and 'config'"),
        ({"preset": "brightIdol", "config": {}}, "exactly one of 'preset' and 'config'"),
        ({"preset": "nope"}, "unknown voice preset 'nope'"),
    ],
)
async def test_live_through_voice_change_is_checked_before_the_backend(
    call_tool, no_backend, voice_change, expected
) -> None:
    text = await _refused(
        call_tool, {"op": "liveThrough", "duration_sec": 1, "voice_change": voice_change}
    )
    assert expected in text and "needs libsonare" not in text


async def test_live_through_chain_has_audio_process_step_limit(call_tool, no_backend) -> None:
    step = {"processor": "eq.parametric"}
    chain = [step] * (MAX_CHAIN_STEPS + 1)
    text = await _refused(call_tool, {"op": "liveThrough", "duration_sec": 1, "chain": chain})
    assert f"at most {MAX_CHAIN_STEPS} items" in text and "needs libsonare" not in text


async def test_live_through_write_options_need_an_output(call_tool, no_backend) -> None:
    text = await _refused(
        call_tool,
        {
            "op": "liveThrough",
            "duration_sec": 1,
            "voice_change": {"preset": "brightIdol"},
            "format": "flac",
        },
    )
    assert "need 'output'" in text


async def test_record_output_that_exists_is_refused_before_the_backend(
    call_tool, no_backend, tmp_path: Path
) -> None:
    target = tmp_path / "take.wav"
    target.write_bytes(b"x")
    text = await _refused(call_tool, {"op": "record", "duration_sec": 1, "output": str(target)})
    assert "already exists" in text and "needs libsonare" not in text
    assert target.read_bytes() == b"x"


async def test_record_output_extension_must_be_an_audio_format(
    call_tool, no_backend, tmp_path: Path
) -> None:
    text = await _refused(
        call_tool, {"op": "record", "duration_sec": 1, "output": str(tmp_path / "take.xyz")}
    )
    assert "cannot tell the format" in text


async def test_capture_midi_output_must_be_mid(call_tool, no_backend, tmp_path: Path) -> None:
    text = await _refused(
        call_tool, {"op": "captureMidi", "duration_sec": 1, "output": str(tmp_path / "a.wav")}
    )
    assert "must end in .mid" in text


async def test_capture_midi_output_that_exists_is_refused(
    call_tool, no_backend, tmp_path: Path
) -> None:
    target = tmp_path / "keys.mid"
    target.write_bytes(b"x")
    text = await _refused(
        call_tool, {"op": "captureMidi", "duration_sec": 1, "output": str(target)}
    )
    assert "already exists" in text


async def test_refusal_leaves_no_file_behind(call_tool, no_backend, tmp_path: Path) -> None:
    target = tmp_path / "new.wav"
    await _refused(call_tool, {"op": "record", "duration_sec": 1, "output": str(target)})
    assert not target.exists()


async def test_record_dry_run_plans_the_file_without_a_device(
    call_tool, no_backend, tmp_path: Path
) -> None:
    target = tmp_path / "take.flac"
    data, result = await call_tool(
        "audio_device",
        {"op": "record", "duration_sec": 3, "output": str(target), "dry_run": True},
    )
    assert result.is_error is False, data
    assert data["op"] == "record"
    assert data["files"][0]["path"] == str(target)
    assert not target.exists()


async def test_capture_midi_dry_run_plans_the_file_without_a_device(
    call_tool, no_backend, tmp_path: Path
) -> None:
    target = tmp_path / "take.mid"
    data, result = await call_tool(
        "audio_device",
        {"op": "captureMidi", "duration_sec": 3, "output": str(target), "dry_run": True},
    )
    assert result.is_error is False, data
    assert data["files"] == [{"path": str(target), "kind": "midi", "format": "mid"}]
    assert str(target) in data["summary"]
    assert not target.exists()


async def test_live_through_dry_run_checks_the_chain(call_tool, no_backend, tmp_path: Path) -> None:
    text = await _refused(
        call_tool,
        {
            "op": "liveThrough",
            "duration_sec": 1,
            "chain": [{"processor": "no.such.processor"}],
            "output": str(tmp_path / "live.wav"),
            "dry_run": True,
        },
    )
    assert "chain[0]" in text and "no.such.processor" in text


async def test_dry_run_does_not_apply_to_list_devices(call_tool, no_backend) -> None:
    text = await _refused(call_tool, {"op": "listDevices", "dry_run": True})
    assert "dry_run do not apply" in text
