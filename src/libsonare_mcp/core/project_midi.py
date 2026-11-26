"""MIDI events in a Project: UMP decoding, inline tracks to a Project or Standard MIDI File, notes.

A leaf below ``project``: it imports no other project module, so ``project`` can read events
through ``decode`` and ``is_note`` and the render path can size a bar with ``bar_end_ppq``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import libsonare

from ._tempo_map import core_tempo
from .errors import ToolError
from .schema import DRUM_CHANNEL, MAX_NOTES, InlineTrack

DEFAULT_BAR = {"start_ppq": 0.0, "numerator": 4, "denominator": 4}
TICKS_PER_QUARTER = 480

# UMP message types and channel-voice status nibbles read by the note reader.
UMP_MIDI1 = 0x2
UMP_MIDI2 = 0x4
_NOTE_OFF = 0x8
_NOTE_ON = 0x9
PROGRAM = 0xC


def bar_length_ppq(signature: Mapping[str, float | int]) -> float:
    """The length of one bar of the signature, in quarter notes."""
    return 4.0 * float(signature["numerator"]) / float(signature["denominator"])


def pickup_start_ppq(signatures: Sequence[Mapping[str, float | int]]) -> float:
    """The nominal start of bar 0, or zero if the opening bar is complete."""
    if not signatures:
        return 0.0
    first = signatures[0]
    bar = bar_length_ppq(first)
    remainder = float(first["start_ppq"]) % bar
    return remainder - bar if remainder else 0.0


def meter_with_lead_in(
    signatures: Sequence[Mapping[str, float | int]],
) -> Sequence[Mapping[str, float | int]]:
    """Extend the first signature's bar grid back to the start of the piece."""
    if not signatures or float(signatures[0]["start_ppq"]) <= 0:
        return signatures
    return [{**signatures[0], "start_ppq": pickup_start_ppq(signatures)}, *signatures]


def bar_end_ppq(signatures: Sequence[Mapping[str, float | int]], ppq: float) -> float:
    """The end of the bar containing ``ppq`` on a time-signature map (4/4 when empty)."""
    ordered = sorted(signatures, key=lambda s: float(s["start_ppq"])) or [DEFAULT_BAR]
    segments = meter_with_lead_in(ordered) if ppq < float(ordered[0]["start_ppq"]) else ordered
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if last or ppq <= float(segments[index + 1]["start_ppq"]):
            start = float(segment["start_ppq"])
            bar = bar_length_ppq(segment)
            bars = max(1, math.ceil((ppq - start) / bar - 1e-9))
            return start + bars * bar
    raise AssertionError("unreachable: the last segment always returns")


def decode(event: libsonare.ProjectMidiEvent) -> tuple[int, int, int, int, int]:
    """``(message type, status nibble, channel, data1, 7-bit data2)`` of a UMP event."""
    word = event.word0
    kind = (word >> 28) & 0xF
    data2 = word & 0x7F if kind == UMP_MIDI1 else (event.word1 >> 25) & 0x7F
    return kind, (word >> 20) & 0xF, (word >> 16) & 0xF, (word >> 8) & 0x7F, data2


def is_note(event: libsonare.ProjectMidiEvent) -> bool:
    kind, status, *_ = decode(event)
    return kind in (UMP_MIDI1, UMP_MIDI2) and status in (_NOTE_ON, _NOTE_OFF)


# --- inline tracks to a Project ----------------------------------------------------------


@dataclass
class MidiPart:
    """One track's notes on one channel; a note row may carry its own ``channel``."""

    name: str
    channel: int
    program: int | None
    notes: list[dict[str, Any]]


def inline_parts(tool: str, tracks: Sequence[InlineTrack]) -> list[MidiPart]:
    """Parts of inline tracks: free channels assigned, notes sorted, rows carry ``channel``."""
    if sum(len(t.notes) for t in tracks) > MAX_NOTES:
        raise ToolError(
            f"{tool}: the inline tracks hold more than {MAX_NOTES} notes. Pass a .mid file or a "
            "project file."
        )
    used = {t.channel for t in tracks if t.channel is not None}
    parts: list[MidiPart] = []
    for index, track in enumerate(tracks, start=1):
        if track.is_drum:
            channel = DRUM_CHANNEL
        elif track.channel is not None:
            channel = track.channel
        else:
            channel = next((c for c in range(16) if c != DRUM_CHANNEL and c not in used), None)
            if channel is None:
                raise ToolError(
                    f"{tool}: at most 15 pitched tracks without a channel. "
                    "Give channels explicitly."
                )
            used.add(channel)
        rows = [
            {
                "pitch": n.pitch,
                "start_ppq": n.start_ppq,
                "length_ppq": n.length_ppq,
                "velocity": n.velocity,
                "channel": channel,
            }
            for n in sorted(track.notes, key=lambda n: (n.start_ppq, n.pitch))
        ]
        parts.append(MidiPart(track.name or f"track {index}", channel, track.program, rows))
    return parts


def _tick(ppq: float) -> int:
    return round(ppq * TICKS_PER_QUARTER)


def build_midi_project(
    parts: Sequence[MidiPart],
    tempo: Sequence[Mapping[str, float]],
    meter: Sequence[Mapping[str, float | int]],
) -> libsonare.Project:
    """A Project with the tempo map, the time signatures and one MIDI clip per part.

    A part's ``program`` (when set) is written as a program change at the start; each note
    plays on its own ``channel`` or, without one, the part's.
    """
    scratch = libsonare.Project()
    scratch.set_tempo_segments(core_tempo(tempo))
    scratch.set_time_signatures([dict(m) for m in meter])
    for part in parts:
        marked: list[tuple[int, int, libsonare.ProjectMidiEvent]] = []
        if part.program is not None:
            marked.append((0, 0, libsonare.midi_program(0.0, 0, part.channel, part.program)))
        last = 0
        for n in part.notes:
            on = _tick(n["start_ppq"])
            off = max(on + 1, _tick(n["start_ppq"] + n["length_ppq"]))
            last = max(last, off)
            channel, pitch = int(n.get("channel", part.channel)), int(n["pitch"])
            note_on = libsonare.midi_note_on(
                on / TICKS_PER_QUARTER, 0, channel, pitch, int(n["velocity"])
            )
            note_off = libsonare.midi_note_off(off / TICKS_PER_QUARTER, 0, channel, pitch)
            marked.append((on, 2, note_on))
            marked.append((off, 1, note_off))
        marked.sort(key=lambda m: (m[0], m[1]))
        made = scratch.add_midi_clip(0.0, (last + 1) / TICKS_PER_QUARTER)
        scratch.rename_track(made.track_id, part.name)
        scratch.set_midi_events(made.clip_id, [m[2] for m in marked])
    return scratch


def smf_bytes(
    parts: Sequence[MidiPart],
    tempo: Sequence[Mapping[str, float]],
    meter: Sequence[Mapping[str, float | int]],
) -> bytes:
    """A Standard MIDI File of ``parts`` (see :func:`build_midi_project`)."""
    return build_midi_project(parts, tempo, meter).export_smf()


def _midi_clips(project: libsonare.Project, track_id: int) -> list[libsonare.ProjectClip]:
    return [c for c in project.clips() if c.track_id == track_id and c.source_kind == "midi"]


def notes(tool: str, project: libsonare.Project, track_id: int) -> list[dict[str, Any]]:
    """The notes of a track's MIDI clips on the project timeline, sorted by start.

    Each note is ``{clip, channel, pitch, start_ppq, length_ppq, velocity}``.
    """
    read_events = project.midi_events
    out: list[dict[str, Any]] = []
    for clip in _midi_clips(project, track_id):
        sounding: dict[tuple[int, int], list[tuple[float, int]]] = {}
        origin = clip.start_ppq - clip.source_offset_ppq
        for event in sorted(read_events(clip.id), key=lambda e: e.ppq):
            if not is_note(event):
                continue
            _, status, channel, pitch, velocity = decode(event)
            key = (channel, pitch)
            if status == _NOTE_ON and velocity > 0:
                sounding.setdefault(key, []).append((event.ppq, velocity))
            elif sounding.get(key):
                start, on_velocity = sounding[key].pop(0)
                out.append(
                    {
                        "clip": clip.id,
                        "channel": channel,
                        "pitch": pitch,
                        "start_ppq": origin + start,
                        "length_ppq": event.ppq - start,
                        "velocity": on_velocity,
                    }
                )
    return sorted(out, key=lambda n: (n["start_ppq"], n["pitch"]))


def replace_notes(
    tool: str, project: libsonare.Project, track_id: int, new_notes: Sequence[Mapping[str, Any]]
) -> int:
    """Replace the notes of a track's single MIDI clip; return that clip's id.

    ``new_notes`` are ``{pitch, start_ppq, length_ppq, velocity[, channel]}`` on the project
    timeline. Other events (programs, controllers) are kept. A track without a MIDI clip
    gets one from PPQ 0; the clip grows to the end of the bar holding the last note.
    """
    read_events = project.midi_events
    clips = _midi_clips(project, track_id)
    if len(clips) > 1:
        raise ToolError(
            f"{tool}: track {track_id} has {len(clips)} MIDI clips. Edit a track with one "
            "MIDI clip, or remove the extra clips first."
        )
    last = max((float(n["start_ppq"]) + float(n["length_ppq"]) for n in new_notes), default=0.0)
    if clips:
        clip = clips[0]
        kept = [e for e in read_events(clip.id) if not is_note(e)]
        start, end = clip.start_ppq, clip.start_ppq + clip.length_ppq
        origin = clip.start_ppq - clip.source_offset_ppq
    else:
        kept, start, end, origin = [], 0.0, 0.0, 0.0
    if any(float(n["start_ppq"]) < start for n in new_notes):
        raise ToolError(
            f"{tool}: a note starts before the clip on track {track_id} (start_ppq {start}). "
            "Move the clip earlier first, or start the notes later."
        )
    if last > end or not clips:
        end = bar_end_ppq(project.time_signatures(), max(last, start))
    if not clips:
        clip_id = project.add_clip(track_id, start, end - start, is_midi=True)
    else:
        clip_id = clips[0].id
        if end > clips[0].start_ppq + clips[0].length_ppq:
            project.trim_clip(clip_id, start, end - start)
    events = list(kept)
    for note in new_notes:
        channel = int(note.get("channel", 0))
        on = float(note["start_ppq"]) - origin
        pitch = int(note["pitch"])
        events.append(libsonare.midi_note_on(on, 0, channel, pitch, int(note["velocity"])))
        events.append(libsonare.midi_note_off(on + float(note["length_ppq"]), 0, channel, pitch))
    project.set_midi_events(clip_id, sorted(events, key=lambda e: e.ppq))
    return clip_id
