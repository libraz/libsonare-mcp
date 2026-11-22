"""audio_play: start or stop playback on the machine running the server, for the human listener.

Playback is fire-and-forget: ``play`` starts the player process and returns its pid at
once. A ``range`` is cut to a temporary WAV that is deleted when the player exits or is
stopped. Only processes this module started are tracked and stopped; a server restart
orphans earlier players, and they are then out of reach. The agent cannot hear the output.
"""

from __future__ import annotations

import atexit
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, cast

import soundfile as sf
from pydantic import Field, model_validator

from ..core import audio_io, jobs, paths
from ..core.errors import ToolError
from ..core.schema import DetailArgs, Fixtures, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange

TOOL = "audio_play"
STOP_TIMEOUT = 2.0

NAMING_ALLOW: dict[str, str] = {
    "pid": "an operating-system process id, not a quantity",
}


class PlayArgs(DetailArgs):
    """Arguments of audio_play."""

    action: Literal["play", "stop"] = Field(
        description="'play' starts the file in the background; 'stop' ends the playbacks this "
        "server started (and only those)."
    )
    path: str | None = Field(
        default=None,
        description="For 'play': the audio file to play (wav, flac, mp3, ogg, aiff, ...).",
    )
    range: TimeRange | None = Field(
        default=None,
        description="For 'play': play only this window {start_sec, end_sec} of the file. An "
        "end_sec past the end is clipped (reported in warnings). It is cut to a temporary WAV "
        "first, which is deleted when playback ends.",
    )

    @model_validator(mode="after")
    def _arguments(self) -> PlayArgs:
        if self.action == "play" and self.path is None:
            raise ValueError("action 'play' needs 'path'")
        if self.action == "stop" and (self.path is not None or self.range is not None):
            raise ValueError("'path' and 'range' apply only to action 'play'")
        return self


@dataclass
class _Playback:
    """One player process this server started, and the temporary clip it reads, if any."""

    proc: Any
    clip: Path | None
    finished: threading.Event


_LOCK = threading.Lock()
_PLAYBACKS: dict[int, _Playback] = {}


def _find_player() -> tuple[str, list[str]] | None:
    """The first available player and its argument prefix; the file path is appended."""
    if sys.platform == "darwin":
        candidates = [("afplay", ["afplay"])]
    else:
        candidates = [
            ("ffplay", ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet"]),
            ("aplay", ["aplay"]),
        ]
    for name, argv in candidates:
        if shutil.which(name):
            return name, argv
    return None


def _live() -> list[_Playback]:
    with _LOCK:
        return [entry for entry in _PLAYBACKS.values() if not entry.finished.is_set()]


def _unlink(path: Path | None) -> None:
    if path is not None:
        path.unlink(missing_ok=True)


def _watch(key: int, entry: _Playback) -> None:
    """Sole waiter of the process: forget it and delete its clip when it exits."""
    entry.proc.wait()
    with _LOCK:
        _PLAYBACKS.pop(key, None)
    _unlink(entry.clip)
    entry.finished.set()


def _write_wav(buffer: audio_io.AudioBuffer, target: Path) -> None:
    sf.write(str(target), buffer.channels.T, buffer.sample_rate, subtype="PCM_16")


def _file_seconds(path: Path) -> float | None:
    """Length of a file soundfile can read; ``None`` for formats it cannot (m4a, ...)."""
    try:
        return float(sf.info(str(path)).duration)
    except sf.LibsndfileError:
        return None


def _clip_to_temp(
    path: Path, window: TimeRange, warnings: list[str]
) -> tuple[Path, audio_io.AudioBuffer]:
    """Cut ``window`` into a temporary WAV; the file is removed again if the cut fails."""
    buffer = audio_io.load_range(TOOL, str(path), window, warnings)
    fd, name = tempfile.mkstemp(prefix="sonare-play-", suffix=".wav")
    os.close(fd)
    target = Path(name)
    try:
        _write_wav(buffer, target)
    except BaseException:
        _unlink(target)
        raise
    return target, buffer


def _clip_to_output(path: Path, window: TimeRange) -> Path:
    """Cut ``window`` into an auto-named WAV in the output directory, for a user to open."""
    buffer = audio_io.load_range(TOOL, str(path), window, [])
    target = paths.reserve_name(path.stem, "play", "wav")
    _write_wav(buffer, target)
    return target


def _start(player: str, argv: list[str], target: Path, clip: Path | None) -> _Playback:
    """Launch the player without blocking; the clip, if any, is removed when it exits."""
    try:
        proc = subprocess.Popen(
            [*argv, str(target)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    except OSError as exc:
        _unlink(clip)
        raise ToolError(
            f"{TOOL}: could not start {player} ({exc}). Open {target} in a player yourself."
        ) from exc
    entry = _Playback(proc=proc, clip=clip, finished=threading.Event())
    with _LOCK:
        _PLAYBACKS[proc.pid] = entry
    threading.Thread(target=_watch, args=(proc.pid, entry), daemon=True).start()
    return entry


def _stop_playbacks() -> int:
    """Terminate every live playback this server started; returns how many were running."""
    live = _live()
    for entry in live:
        entry.proc.terminate()
    for entry in live:
        if not entry.finished.wait(STOP_TIMEOUT):
            entry.proc.kill()
            entry.finished.wait(STOP_TIMEOUT)
    return len(live)


def _shutdown() -> None:
    """``atexit`` hook: kill players still running so they do not outlive the server."""
    for entry in _live():
        entry.proc.kill()
        entry.finished.wait(STOP_TIMEOUT)
    with _LOCK:
        leftovers = list(_PLAYBACKS.values())
    for entry in leftovers:
        _unlink(entry.clip)


atexit.register(_shutdown)


async def _play(args: PlayArgs, ctx: ToolContext) -> ToolResult:
    path = paths.resolve_input(TOOL, cast(str, args.path))
    ctx.stem = path.stem
    found = _find_player()
    if found is None:
        if args.range is None:
            where = path
        else:
            where = await jobs.run_blocking(_clip_to_output, path, args.range, ctx=ctx)
        raise ToolError(
            f"{TOOL}: no audio player found (afplay on macOS; ffplay or aplay elsewhere). "
            f"Open {where} in a player yourself."
        )
    player, argv = found
    warnings: list[str] = []
    if args.range is None:
        target, clip = path, None
        duration = _file_seconds(path)
        window = None
    else:
        clip, buffer = await jobs.run_blocking(_clip_to_temp, path, args.range, warnings, ctx=ctx)
        target = clip
        duration = buffer.duration
        start, end = cast(tuple[float, float], buffer.window)
        window = {"start_sec": start, "end_sec": end}
    pid = _start(player, argv, target, clip).proc.pid
    data: dict[str, Any] = {
        "summary": f"Playing {path.name} with {player} (pid {pid}) in the background; "
        "action 'stop' ends it.",
        "pid": pid,
        "player": player,
        "path": str(path),
        "range": window,
        "duration_sec": duration,
        "warnings": warnings,
    }
    if args.detail == "full":
        data["command"] = [*argv, str(target)]
    return ToolResult(data)


async def _stop(ctx: ToolContext) -> ToolResult:
    stopped = await jobs.run_blocking(_stop_playbacks, ctx=ctx)
    if stopped == 0:
        summary = "No playback started by this server is running; nothing was stopped."
    else:
        summary = f"Stopped {stopped} playback(s) started by this server."
    return ToolResult({"summary": summary, "stopped_count": stopped, "warnings": []})


async def _handle(args: PlayArgs, ctx: ToolContext) -> ToolResult:
    if args.action == "stop":
        return await _stop(ctx)
    return await _play(args, ctx)


def _probe(fx: Fixtures) -> dict[str, Any]:
    return {"action": "stop"}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=TOOL,
            title="Play audio for the human listener",
            description=(
                "Plays an audio file, or one window of it given as range, on the speakers of "
                "the machine running this server, so the human user can listen; the agent "
                "cannot hear it. Playback starts in the background and the call returns at "
                "once with the process id; action 'stop' ends the playbacks this server "
                "started and nothing else. Use it when the user asks to play, hear, listen to "
                "or audition a file or a section, such as 'play the chorus'. Not for "
                "measurements (use audio_analyze, audio_loudness or audio_visualize, which "
                "return numbers and images). Players started before a server restart can no "
                "longer be stopped by this tool. Example: "
                '{"action": "play", "path": "song.wav", "range": {"start_sec": 30, '
                '"end_sec": 60}}.'
            ),
            input_model=PlayArgs,
            handler=_handle,
            read_only=False,
            truncatable=(),
            budget_probe=_probe,
        ),
    ]
