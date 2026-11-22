"""audio_play: start or stop playback on the machine running the server, for the human listener.

Playback is fire-and-forget: ``play`` starts the player process and returns its pid at
once. A ``range`` is cut to a temporary WAV that is deleted when the player exits or is
stopped. Only processes this module started are tracked and stopped; a server restart
orphans earlier players, and they are then out of reach. The agent cannot hear the output.

audio_device: bounded device calls (list, record, capture MIDI, live-through). Every call
returns when its duration is over; no handle outlives it. The backend is checked at call time
and the call is refused with ``not_supported`` while this libsonare lacks it.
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

import libsonare
import soundfile as sf
from pydantic import Field, model_validator

from ..core import audio_io, jobs, paths
from ..core.audio_io import DEFAULT_SAMPLE_RATE
from ..core.catalog import (
    MAX_CHAIN_STEPS,
    ChainStep,
    VoiceChangerChoice,
    check_voice_changer,
)
from ..core.errors import ToolError, not_supported
from ..core.schema import DetailArgs, Fixtures, ToolContext, ToolDef, ToolResult
from ..core.timefmt import TimeRange

TOOL = "audio_play"
DEVICE_TOOL = "audio_device"
STOP_TIMEOUT = 2.0
MAX_DEVICE_SECONDS = 600.0

NAMING_ALLOW: dict[str, str] = {
    "pid": "an operating-system process id, not a quantity",
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
}

DeviceOp = Literal["listDevices", "record", "captureMidi", "liveThrough"]
DEVICE_WRITE_FIELDS = (
    "output",
    "format",
    "bit_depth",
    "quality",
    "sample_rate",
    "overwrite",
    "dry_run",
)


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


class LiveVoiceChange(VoiceChangerChoice):
    """The voice changer of op 'liveThrough'."""

    @model_validator(mode="after")
    def _one(self) -> LiveVoiceChange:
        if (self.preset is None) == (self.config is None):
            raise ValueError("voice_change needs exactly one of 'preset' and 'config'")
        return self


class DeviceArgs(audio_io.AudioWriteArgs, DetailArgs):
    """Arguments of audio_device."""

    op: DeviceOp = Field(
        description="'listDevices' lists audio inputs, audio outputs and MIDI inputs; 'record' "
        "records an audio input to a new file; 'captureMidi' records a MIDI input to a new "
        ".mid; 'liveThrough' runs an input through a processing config to an output for "
        "duration_sec, optionally also writing a file."
    )
    duration_sec: float | None = Field(
        default=None,
        gt=0,
        le=MAX_DEVICE_SECONDS,
        description=f"For record, captureMidi and liveThrough (required): how long to run, in "
        f"seconds, at most {MAX_DEVICE_SECONDS:g}. The call returns when it is over.",
    )
    input_device_index: int | None = Field(
        default=None,
        ge=0,
        description="For record and liveThrough: audio input device index from listDevices. "
        "Omit for the system default input.",
    )
    output_device_index: int | None = Field(
        default=None,
        ge=0,
        description="For liveThrough: audio output device index from listDevices. Omit for the "
        "system default output.",
    )
    midi_input_index: int | None = Field(
        default=None,
        ge=0,
        description="For captureMidi: MIDI input index from listDevices. Omit for the first "
        "MIDI input.",
    )
    chain: list[ChainStep] | None = Field(
        default=None,
        min_length=1,
        max_length=MAX_CHAIN_STEPS,
        description="For liveThrough: insert chain applied to the input, same steps as "
        "audio_process. Give this or voice_change.",
    )
    voice_change: LiveVoiceChange | None = Field(
        default=None,
        description="For liveThrough: the voice changer to run, a preset or a whole document "
        "as in audio_vocal's voice_change. Give this or chain.",
    )

    @model_validator(mode="after")
    def _arguments(self) -> DeviceArgs:
        op = self.op
        given = self.model_fields_set - {"op", "detail"}
        allowed: dict[str, set[str]] = {
            "listDevices": set(),
            "captureMidi": {"duration_sec", "midi_input_index", "output", "overwrite"},
            "record": {"duration_sec", "input_device_index", *DEVICE_WRITE_FIELDS},
            "liveThrough": {
                "duration_sec",
                "input_device_index",
                "output_device_index",
                "chain",
                "voice_change",
                *DEVICE_WRITE_FIELDS,
            },
        }
        extra = sorted(given - allowed[op])
        if extra:
            raise ValueError(f"{', '.join(extra)} do not apply to op '{op}'")
        if op != "listDevices" and self.duration_sec is None:
            raise ValueError(f"op '{op}' needs 'duration_sec' (at most {MAX_DEVICE_SECONDS:g})")
        if op == "liveThrough":
            if (self.chain is None) == (self.voice_change is None):
                raise ValueError("op 'liveThrough' needs exactly one of 'chain' and 'voice_change'")
            loose = sorted(given & set(DEVICE_WRITE_FIELDS) - {"output", "sample_rate"})
            if self.output is None and loose:
                raise ValueError(f"{', '.join(loose)} need 'output' (the file to also write)")
        mid_name = op == "captureMidi" and self.output is not None
        if mid_name and Path(cast(str, self.output)).suffix.lower() not in (".mid", ".midi"):
            raise ValueError(f"output '{self.output}' must end in .mid; change the extension")
        return self


def _has(dotted: str) -> bool:
    target: Any = libsonare
    for part in dotted.split("."):
        target = getattr(target, part, None)
        if target is None:
            return False
    return True


# Python entries each op needs, in the order they are checked.
_DEVICE_ENTRIES: dict[str, tuple[tuple[str, ...], str]] = {
    "listDevices": (
        ("LiveSession.audio_inputs", "LiveSession.audio_outputs", "LiveSession.midi_inputs"),
        "listing audio and MIDI devices",
    ),
    "record": (("AudioInputStream", "LiveSession.audio_inputs"), "recording an audio input"),
    "captureMidi": (("LiveSession.midi_inputs", "LiveSession.open"), "capturing MIDI input"),
    "liveThrough": (
        ("AudioInputStream", "LiveSession.audio_outputs", "LiveSession.open"),
        "live-through processing",
    ),
}


def _check_output(args: DeviceArgs) -> dict[str, Any] | None:
    """Validate the output path now, so a bad one fails before any device is touched.

    Returns the planned audio file entry when there is one.
    """
    if args.op == "captureMidi":
        paths.resolve_output(
            DEVICE_TOOL,
            args.output,
            stem="capture",
            tag="midi",
            ext="mid",
            overwrite=args.overwrite,
            reserve=False,
        )
    elif args.op == "record" or (args.op == "liveThrough" and args.output is not None):
        rate = args.sample_rate or DEFAULT_SAMPLE_RATE
        return audio_io.plan_audio_output(
            DEVICE_TOOL,
            args,
            sample_rate=rate,
            channels=1,
            frames=round(cast(float, args.duration_sec) * rate),
            source=None,
            stem="capture",
            tag=audio_io.output_tag(DEVICE_TOOL, "record"),
        )
    return None


async def _device(args: DeviceArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = "capture"
    plan = _check_output(args)
    if args.voice_change is not None:
        check_voice_changer(DEVICE_TOOL, args.voice_change)
    if args.dry_run:
        return ToolResult(
            {
                "summary": f"Dry run: {args.op} for {args.duration_sec:g} s would write "
                f"{plan['path'] if plan else 'no file'}; no device was opened.",
                "op": args.op,
                "duration_sec": args.duration_sec,
                "files": [plan] if plan else [],
                "warnings": plan["warnings"] if plan else [],
            }
        )
    entries, what = _DEVICE_ENTRIES[args.op]
    for entry in entries:
        if not _has(entry):
            raise not_supported(DEVICE_TOOL, what, entry)
    raise ToolError(
        f"{DEVICE_TOOL}: libsonare provides the device entries, but this server does not drive "
        "them yet. Update libsonare-mcp."
    )


def _device_probe(fx: Fixtures) -> dict[str, Any]:
    return {"op": "record", "duration_sec": 1, "dry_run": True}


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
        ToolDef(
            name=DEVICE_TOOL,
            title="List audio devices, record, capture MIDI or run live-through",
            description=(
                "Works with the audio and MIDI hardware of the machine running this server. "
                "Every call is bounded: record, captureMidi and liveThrough need duration_sec "
                f"(at most {MAX_DEVICE_SECONDS:g} seconds) and return when it has passed; "
                "there is no start or stop. listDevices lists audio inputs, audio outputs and "
                "MIDI inputs. record writes an audio input to a new file; captureMidi writes "
                "a MIDI input to a new .mid; liveThrough sends an input through a chain or a "
                "voice changer to an output, optionally also writing a file. Results "
                "name the device used (explicit or default) and give a level summary. Use it "
                "when the user asks to record, capture a keyboard or hear live processing. "
                "Not for playing a file (audio_play) or offline processing (audio_process). "
                "Refused with an explanation while libsonare has no device backend; dry_run shows "
                "the planned file without touching a device. Example: "
                '{"op": "record", "duration_sec": 10}.'
            ),
            input_model=DeviceArgs,
            handler=_device,
            read_only=False,
            truncatable=(),
            budget_probe=_device_probe,
        ),
    ]
