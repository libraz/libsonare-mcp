"""The single owner of the project file (``<name>.sonare.json``) and of its in-memory Project.

The file is the core's ``Project.to_json_bytes()``; audio is referenced by absolute path and
its sha256, never stored. Public API:

- ``reference_kind(tool, raw) -> (kind, path)``: classify a music reference by name.
- ``load(tool, path, *, full=False) -> LoadedProject``: loose (JSON only) or full (also the
  audio of every source a clip references, hash-checked; vocal-edit projects refused).
- ``save(tool, loaded, *, output=None, overwrite=False) -> Path``: atomic write, refused when
  the file changed since it was loaded.
- ``new_project(sample_rate)``, ``add_track``-side helpers ``add_midi_track``,
  ``add_audio_clip``, ``add_midi_clip_from_smf``, ``import_smf_tracks``.
- ``inline_parts``, ``build_midi_project``, ``smf_bytes``: inline tracks (or any parts) to a
  Project / Standard MIDI File with a tempo map and meter.
- ``set_tempo_segments_keep_audio``, ``read_tempo``, ``read_time_signatures``.
- ``bounce(tool, loaded, *, sample_rate=None, instruments=None, options=None) -> ndarray``:
  render-time bindings by destination, GM fallback bank on every other MIDI destination;
  ``require_bounce_keyword`` refuses an option this libsonare's ``Project.bounce`` lacks.
- ``sample_bank``, ``set_clip_source``, ``ppq_to_seconds_fn``, ``seconds_to_ppq_fn``.
- ``write_scene``, ``read_scene``, ``suggest_mix``: the mixer scene document.
- ``summary``, ``notes``, ``replace_notes``, ``file_sha256``, ``missing_entry_warning``,
  ``as_record``.

Features whose libsonare entry this libsonare lacks raise ``errors.not_supported`` naming
the entry; nothing is approximated. Tempo segments use ``start_ppq``, ``tempo_bpm`` and an
optional ``end_tempo_bpm`` on this side and are converted to the core's keys here only.
"""

from __future__ import annotations

import hashlib
import inspect
import json
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np

from . import audio_io, cache, paths
from ._tempo_map import core_tempo, ppq_to_seconds_fn, seconds_to_ppq_fn
from .errors import INTERNAL_FIX, ToolError, not_supported
from .schema import DRUM_CHANNEL, MAX_NOTES, InlineTrack

PROJECT_SUFFIX = ".sonare.json"
MIDI_SUFFIXES = (".mid", ".midi")
DEFAULT_BAR = {"start_ppq": 0.0, "numerator": 4, "denominator": 4}
DEFAULT_TEMPO_BPM = 120.0
TICKS_PER_QUARTER = 480
# The SoundFont player reports a release tail of tens of seconds; a render ends this long
# after the last clip instead, until the core reports a tail that matches the audible release.
SF2_TAIL_SEC = 3.0

RefKind = Literal["audio", "midi", "project"]

# UMP message types and channel-voice status nibbles read by the note reader.
_UMP_MIDI1 = 0x2
_UMP_MIDI2 = 0x4
_NOTE_OFF = 0x8
_NOTE_ON = 0x9
_PROGRAM = 0xC

_FADE_FIELDS = ("fade_in_length_ppq", "fade_out_length_ppq", "fade_in_curve", "fade_out_curve")


@dataclass(frozen=True)
class LoadedProject:
    """A Project with the file it came from; ``full`` means every referenced source has PCM.

    ``path`` and ``mtime_ns`` are ``None`` for a project not read from a file.
    """

    project: libsonare.Project
    path: Path | None
    mtime_ns: int | None
    warnings: tuple[str, ...] = ()
    full: bool = False


def is_project_name(path: Path) -> bool:
    """Whether ``path`` names a project file (lowercase ``.sonare.json``)."""
    return path.name.endswith(PROJECT_SUFFIX)


def reference_kind(tool: str, raw: str) -> tuple[RefKind, Path]:
    """Resolve an input path and classify it as audio, SMF or project by its name."""
    path = paths.resolve_input(tool, raw)
    if is_project_name(path):
        return "project", path
    suffix = path.suffix.lower()
    if suffix in MIDI_SUFFIXES:
        return "midi", path
    if suffix == ".json":
        raise ToolError(
            f"{tool}: {path} is a .json file but not a music reference. Pass an audio file, "
            f"a .mid/.midi file or a project file ending in lowercase {PROJECT_SUFFIX}."
        )
    return "audio", path


def file_sha256(path: Path) -> str:
    """The hex sha256 of a file's bytes, cached by file identity."""

    def compute() -> str:
        with path.open("rb") as handle:
            return hashlib.file_digest(handle, "sha256").hexdigest()

    return cache.analysis_cache().get_or_compute(
        cache.file_key(path), "sha256", None, None, compute
    )


def missing_entry_warning(what: str, entry: str) -> str:
    """The warning for a part omitted because this libsonare lacks ``entry``."""
    return f"{what} omitted: needs libsonare {entry}, which this libsonare does not provide"


def _entry(tool: str, owner: Any, name: str, what: str) -> Callable[..., Any]:
    """``owner.<name>``, or the not-supported refusal naming ``Project.<name>``."""
    fn = getattr(owner, name, None)
    if fn is None:
        raise not_supported(tool, what, f"Project.{name}")
    return fn


def _has_field(record: type, name: str) -> bool:
    return is_dataclass(record) and any(f.name == name for f in fields(record))


def as_record(value: Any) -> dict[str, Any]:
    """A core reader's record (dataclass or mapping) as a plain dict."""
    if is_dataclass(value) and not isinstance(value, type):
        return {f.name: getattr(value, f.name) for f in fields(value)}
    return dict(cast(Mapping[str, Any], value))


# --- load / save -------------------------------------------------------------------------


def load(tool: str, path: str | Path, *, full: bool = False) -> LoadedProject:
    """Read a project file; with ``full``, also give every referenced source its audio.

    The loose load only deserializes (diagnostics become ``warnings``). The full load then
    decodes the unresolved sources some clip references, checks each against its stored
    sha256 and refuses projects that carry vocal edits. Orphan sources stay unresolved.
    """
    resolved = paths.resolve_input(tool, str(path))
    if not is_project_name(resolved):
        raise ToolError(
            f"{tool}: {resolved} is not a project file. Project files end in lowercase "
            f"{PROJECT_SUFFIX}; create one with project_create."
        )
    mtime_ns = os.stat(resolved).st_mtime_ns
    try:
        result = libsonare.Project.from_json_with_diagnostics(resolved.read_bytes())
    except libsonare.SonareError as exc:
        raise ToolError(
            f"{tool}: {resolved.name} is not a readable project file, or was written by a newer "
            f"libsonare ({exc}). Pass a file made by project_create or project_edit, or update "
            "libsonare."
        ) from exc
    warnings = (result.diagnostics.strip(),) if result.diagnostics.strip() else ()
    loaded = LoadedProject(result.project, resolved, mtime_ns, warnings)
    if not full:
        return loaded
    if result.project.vocal_edit_dependencies():
        raise ToolError(
            f"{tool}: {resolved} contains vocal edits, which this server does not handle. "
            "Render the vocal with audio_vocal into its own file and use that file instead."
        )
    _resolve_sources(tool, result.project)
    return LoadedProject(result.project, resolved, mtime_ns, warnings, full=True)


def _source_path(tool: str, source: libsonare.ProjectSource) -> Path:
    return paths.expand(tool, source.name_or_uri)


def _referenced_audio_sources(project: libsonare.Project) -> set[int]:
    """Ids of the audio sources some clip plays."""
    return {c.source_id for c in project.clips() if c.source_kind == "audio"}


def _resolve_sources(tool: str, project: libsonare.Project) -> None:
    referenced = _referenced_audio_sources(project)
    for source in project.unresolved_audio_sources():
        if source.id not in referenced:
            continue
        path = _source_path(tool, source)
        if not path.is_file():
            raise ToolError(
                f"{tool}: source {source.id} ({path}) is missing. Point it at the file with "
                "project_edit relinkSource, or remove the clips that use it."
            )
        if source.content_hash is not None and file_sha256(path) != source.content_hash:
            raise ToolError(
                f"{tool}: source {source.id} ({path}) changed since it was added. Accept the "
                "new content with project_edit relinkSource on the same path."
            )
        buffer = audio_io.load_audio(tool, str(path))
        project.set_source_audio(
            source.id,
            audio_io.interleave(buffer.channels),
            buffer.n_channels,
            buffer.sample_rate,
        )


def _check_unchanged(tool: str, path: Path, mtime_ns: int | None) -> None:
    try:
        current: int | None = os.stat(path).st_mtime_ns
    except FileNotFoundError:
        current = None
    if current != mtime_ns:
        raise ToolError(
            f"{tool}: {path} changed after this call read it; another call wrote it first. "
            "Read the project again and repeat the edit."
        )


def save(
    tool: str, loaded: LoadedProject, *, output: str | None = None, overwrite: bool = False
) -> Path:
    """Write the project in place, or to ``output`` (which must end in ``.sonare.json``).

    The write goes through a temporary file and ``os.replace``. Writing over the file it was
    loaded from is refused when that file's ``mtime_ns`` changed since the load; another
    existing ``output`` needs ``overwrite``.
    """
    if output is None:
        if loaded.path is None:
            raise ToolError(f"{tool}: the project has no file yet. Pass an 'output' path.")
        dest = loaded.path
    else:
        dest = paths.expand(tool, output)
        if not is_project_name(dest):
            raise ToolError(
                f"{tool}: output {dest} does not end in {PROJECT_SUFFIX}. Name project files "
                f"<name>{PROJECT_SUFFIX} (lowercase)."
            )
        if dest.is_dir():
            raise ToolError(f"{tool}: output {dest} is a directory; pass a file path.")
    in_place = loaded.path is not None and os.path.realpath(dest) == os.path.realpath(loaded.path)
    if not in_place and dest.exists() and not overwrite:
        raise ToolError(
            f"{tool}: output {dest} already exists. Pass overwrite: true to replace it, or "
            "choose another 'output'."
        )
    data = loaded.project.to_json_bytes()

    def writer(tmp: Path) -> None:
        tmp.write_bytes(data)
        if in_place:
            _check_unchanged(tool, dest, loaded.mtime_ns)

    dest.parent.mkdir(parents=True, exist_ok=True)
    return paths.atomic_write(tool, paths.OutputPath(dest, reserved=False), writer)


# --- building ----------------------------------------------------------------------------


def new_project(sample_rate: int) -> LoadedProject:
    """An empty project at ``sample_rate`` Hz, not yet backed by a file."""
    project = libsonare.Project()
    project.set_sample_rate(sample_rate)
    return LoadedProject(project, None, None, full=True)


def add_midi_track(project: libsonare.Project, name: str | None = None) -> int:
    """Add a MIDI track routed to its own destination (its id), so programs never mix."""
    track = project.add_track("midi", name=name)
    project.set_track_midi_destination(track, track)
    return track


def _clip(project: libsonare.Project, clip_id: int) -> libsonare.ProjectClip:
    return next(c for c in project.clips() if c.id == clip_id)


def _remaining_seconds(
    buffer: audio_io.AudioBuffer,
    to_sec: Callable[[float], float],
    start_sec: float,
    start_ppq: float,
    source_offset_ppq: float,
) -> float:
    """Seconds of ``buffer`` left from the source offset of a clip starting at ``start_ppq``."""
    offset_sec = float(to_sec(start_ppq + source_offset_ppq)) - start_sec
    return buffer.duration - offset_sec


def add_audio_clip(
    tool: str,
    project: libsonare.Project,
    track_id: int,
    path: str,
    start_ppq: float,
    *,
    source_offset_ppq: float = 0.0,
    length_ppq: float | None = None,
    gain: float = 1.0,
) -> int:
    """Add a clip playing an audio file; return the clip id.

    The source keeps the file's absolute path and sha256 and gets its PCM, so the project
    renders without a reload. Omitting ``length_ppq`` plays the rest of the file.
    """
    resolved = paths.resolve_input(tool, path)
    buffer = audio_io.load_audio(tool, str(resolved))
    if length_ppq is None:
        to_sec, to_ppq = ppq_to_seconds_fn(project), seconds_to_ppq_fn(project)
        start_sec = float(to_sec(start_ppq))
        remaining = _remaining_seconds(buffer, to_sec, start_sec, start_ppq, source_offset_ppq)
        if remaining <= 0:
            raise ToolError(
                f"{tool}: source_offset_ppq starts past the end of {resolved.name} "
                f"({buffer.duration:.3f} s). Pass a smaller source_offset_ppq."
            )
        length_ppq = float(to_ppq(start_sec + remaining)) - start_ppq
    clip = project.add_clip(
        track_id,
        start_ppq,
        length_ppq,
        source_offset_ppq=source_offset_ppq,
        gain=gain,
        audio=audio_io.interleave(buffer.channels),
        audio_channels=buffer.n_channels,
        audio_sample_rate=buffer.sample_rate,
        source_uri=str(resolved),
    )
    project.set_audio_source_metadata(
        _clip(project, clip).source_id,
        content_hash=file_sha256(resolved),
        external_stem_role=None,
    )
    return clip


def set_clip_source(tool: str, project: libsonare.Project, clip_id: int, path: str) -> int:
    """Point an audio clip at another file; return the new source id.

    The source keeps the file's absolute path and sha256 and gets its PCM; the clip's length
    follows the new file from the clip's current source offset.
    """
    add_source = _entry(tool, project, "add_audio_source", "setClipSource")
    to_sec, to_ppq = ppq_to_seconds_fn(project), seconds_to_ppq_fn(project)
    clip = _clip(project, clip_id)
    resolved = paths.resolve_input(tool, path)
    buffer = audio_io.load_audio(tool, str(resolved))
    start_sec = to_sec(clip.start_ppq)
    remaining = _remaining_seconds(
        buffer, to_sec, start_sec, clip.start_ppq, clip.source_offset_ppq
    )
    if remaining <= 0:
        raise ToolError(
            f"{tool}: the clip's source offset is past the end of {resolved.name} "
            f"({buffer.duration:.3f} s). Trim the clip first, or pass a longer file."
        )
    source = int(add_source(str(resolved)))
    project.set_audio_source_metadata(
        source, content_hash=file_sha256(resolved), external_stem_role=None
    )
    project.set_source_audio(
        source,
        audio_io.interleave(buffer.channels),
        buffer.n_channels,
        buffer.sample_rate,
    )
    project.set_clip_source(clip.id, source)
    project.trim_clip(
        clip.id, clip.start_ppq, float(to_ppq(start_sec + remaining)) - clip.start_ppq
    )
    return source


def import_smf_tracks(tool: str, project: libsonare.Project, smf_path: str) -> list[int]:
    """Import every track of a .mid file; return the new track ids.

    Each new MIDI track gets its own destination. A project that already has a tempo map
    or time signatures keeps them; an empty one takes the file's.
    """
    data = paths.resolve_input(tool, smf_path).read_bytes()
    before = {t.id for t in project.tracks()}
    tempo = project.tempo_segments()
    meter = project.time_signatures()
    project.import_smf(data)
    if tempo:
        project.set_tempo_segments(tempo)
    if meter:
        project.set_time_signatures(meter)
    created = [t for t in project.tracks() if t.id not in before]
    for track in created:
        if track.kind == "midi":
            project.set_track_midi_destination(track.id, track.id)
    return [t.id for t in created]


def _bar_end_ppq(signatures: Sequence[Mapping[str, float | int]], ppq: float) -> float:
    """The end of the bar containing ``ppq`` on a time-signature map (4/4 when empty)."""
    segments = sorted(signatures, key=lambda s: float(s["start_ppq"])) or [DEFAULT_BAR]
    for index, segment in enumerate(segments):
        last = index == len(segments) - 1
        if last or ppq <= float(segments[index + 1]["start_ppq"]):
            start = float(segment["start_ppq"])
            bar = 4.0 * float(segment["numerator"]) / float(segment["denominator"])
            bars = max(1, math.ceil((ppq - start) / bar - 1e-9))
            return start + bars * bar
    raise AssertionError("unreachable: the last segment always returns")


def _decode(event: libsonare.ProjectMidiEvent) -> tuple[int, int, int, int, int]:
    """``(message type, status nibble, channel, data1, 7-bit data2)`` of a UMP event."""
    word = event.word0
    kind = (word >> 28) & 0xF
    data2 = word & 0x7F if kind == _UMP_MIDI1 else (event.word1 >> 25) & 0x7F
    return kind, (word >> 20) & 0xF, (word >> 16) & 0xF, (word >> 8) & 0x7F, data2


def _is_note(event: libsonare.ProjectMidiEvent) -> bool:
    kind, status, *_ = _decode(event)
    return kind in (_UMP_MIDI1, _UMP_MIDI2) and status in (_NOTE_ON, _NOTE_OFF)


def add_midi_clip_from_smf(
    tool: str,
    project: libsonare.Project,
    track_id: int,
    smf_path: str,
    start_ppq: float = 0.0,
    smf_track: int | None = None,
) -> int:
    """Place a .mid file (one of its tracks, or all merged) as one MIDI clip; return its id.

    The clip runs to the end of the bar containing the last event.
    """
    scratch = libsonare.Project()
    read_events = _entry(tool, scratch, "midi_events", "placing a .mid file as a clip")
    resolved = paths.resolve_input(tool, smf_path)
    scratch.import_smf(resolved.read_bytes())
    tracks = scratch.tracks()
    clips = [c for c in scratch.clips() if c.source_kind == "midi"]
    if smf_track is not None:
        if not 0 <= smf_track < len(tracks):
            raise ToolError(
                f"{tool}: {resolved.name} has {len(tracks)} track(s); smf_track {smf_track} "
                f"does not exist. Pass 0..{len(tracks) - 1}, or omit it to merge all tracks."
            )
        clips = [c for c in clips if c.track_id == tracks[smf_track].id]
    events = [
        libsonare.ProjectMidiEvent(c.start_ppq + e.ppq - c.source_offset_ppq, e.word0, e.word1)
        for c in clips
        for e in read_events(c.id)
    ]
    if not any(_is_note(e) for e in events):
        raise ToolError(f"{tool}: {resolved.name} has no notes to place. Pass another file.")
    end = _bar_end_ppq(project.time_signatures(), start_ppq + max(e.ppq for e in events))
    clip = project.add_clip(track_id, start_ppq, end - start_ppq, is_midi=True)
    project.set_midi_events(clip, sorted(events, key=lambda e: e.ppq))
    return clip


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
            channel = next(c for c in range(16) if c != DRUM_CHANNEL and c not in used)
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
            marked.append(
                (0, 0, libsonare.Project.midi_program(0.0, 0, part.channel, part.program))
            )
        last = 0
        for n in part.notes:
            on = _tick(n["start_ppq"])
            off = max(on + 1, _tick(n["start_ppq"] + n["length_ppq"]))
            last = max(last, off)
            channel, pitch = int(n.get("channel", part.channel)), int(n["pitch"])
            note_on = libsonare.Project.midi_note_on(
                on / TICKS_PER_QUARTER, 0, channel, pitch, int(n["velocity"])
            )
            note_off = libsonare.Project.midi_note_off(off / TICKS_PER_QUARTER, 0, channel, pitch)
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


# --- tempo -------------------------------------------------------------------------------


def read_tempo(project: libsonare.Project) -> list[dict[str, float]]:
    """The tempo map as ``{start_ppq, tempo_bpm[, end_tempo_bpm]}`` records."""
    out: list[dict[str, float]] = []
    for segment in project.tempo_segments():
        row = {"start_ppq": segment["start_ppq"], "tempo_bpm": segment["bpm"]}
        if segment.get("end_bpm", 0.0) > 0:
            row["end_tempo_bpm"] = segment["end_bpm"]
        out.append(row)
    return out


def default_tempo() -> list[dict[str, float]]:
    """A fresh one-segment tempo map at :data:`DEFAULT_TEMPO_BPM`, for a piece with none."""
    return [{"start_ppq": 0.0, "tempo_bpm": DEFAULT_TEMPO_BPM}]


def default_meter() -> list[dict[str, float | int]]:
    """A fresh one-entry 4/4 time-signature map, for a piece with none."""
    return [dict(DEFAULT_BAR)]


def read_time_signatures(project: libsonare.Project) -> list[dict[str, float | int]]:
    """The time-signature map as ``{start_ppq, numerator, denominator}`` records."""
    return [dict(s) for s in project.time_signatures()]


def set_tempo_segments_keep_audio(
    tool: str, project: libsonare.Project, segments: Sequence[Mapping[str, float]]
) -> list[str]:
    """Replace the tempo map; audio clips keep their start and length in seconds.

    ``segments`` are ``{start_ppq, tempo_bpm[, end_tempo_bpm]}``. MIDI clips keep their PPQ.
    Returns one warning per audio clip that moved.
    """
    core = core_tempo(segments)
    audio = [c for c in project.clips() if c.source_kind == "audio"]
    if not audio:
        project.set_tempo_segments(core)
        return []
    to_sec = ppq_to_seconds_fn(project)
    spans = {c.id: (to_sec(c.start_ppq), to_sec(c.start_ppq + c.length_ppq)) for c in audio}
    project.set_tempo_segments(core)
    to_ppq = seconds_to_ppq_fn(project)
    warnings: list[str] = []
    for clip in audio:
        start_sec, end_sec = spans[clip.id]
        start = float(to_ppq(start_sec))
        length = float(to_ppq(end_sec)) - start
        if math.isclose(start, clip.start_ppq) and math.isclose(length, clip.length_ppq):
            continue
        project.move_clip(clip.id, start)
        project.trim_clip(clip.id, start, length)
        warnings.append(
            f"audio clip {clip.id} moved to start_ppq {start:.4f}, length_ppq {length:.4f} "
            f"to stay at {start_sec:.3f} s"
        )
    return warnings


# --- rendering ---------------------------------------------------------------------------


def _midi_destinations(project: libsonare.Project) -> list[int]:
    with_midi = {c.track_id for c in project.clips() if c.source_kind == "midi"}
    return sorted(
        {t.midi_destination_id for t in project.tracks() if t.kind == "midi" or t.id in with_midi}
    )


def _persisted_destinations(project: libsonare.Project) -> set[int]:
    reader = getattr(project, "destination_instruments", None)
    return set() if reader is None else {int(dst) for dst, _ in reader()}


def _diagnostics(project: libsonare.Project) -> str:
    result = project.last_bounce_compile_result()
    if result is None or not result.diagnostics:
        return "no diagnostics"
    return "; ".join(
        f"{d.severity} {d.code}"
        + (f" (id {d.target_id})" if d.target_id else "")
        + f": {d.message}"
        for d in result.diagnostics
    )


_BINDING_KEYWORDS: tuple[tuple[type, str], ...] = (
    (libsonare.Sf2InstrumentConfig, "sf2_instruments"),
    (libsonare.BuiltinSynthConfig, "builtin_instruments"),
)


def require_bounce_keyword(tool: str, what: str, keyword: str) -> None:
    """Refuse ``what`` when this libsonare's ``Project.bounce`` has no ``keyword``."""
    if keyword not in inspect.signature(libsonare.Project.bounce).parameters:
        raise not_supported(tool, what, f"Project.bounce({keyword}=...)")


def _bounded_frames(
    project: libsonare.Project, sample_rate: int | None, count_in_bars: int | None
) -> int:
    """Frames up to the last clip end, any count-in and :data:`SF2_TAIL_SEC`."""
    to_sec = ppq_to_seconds_fn(project)
    end_ppq = max((c.start_ppq + c.length_ppq for c in project.clips()), default=0.0)
    count_in = 0.0
    if count_in_bars:
        count_in = to_sec(_bar_end_ppq(project.time_signatures(), 0.0) * count_in_bars)
    rate = sample_rate or round(project.sample_rate)
    return max(1, math.ceil((count_in + to_sec(end_ppq) + SF2_TAIL_SEC) * rate))


def _render(
    tool: str,
    project: libsonare.Project,
    sample_rate: int | None,
    instruments: Mapping[int, Any] | None = None,
    options: Mapping[str, Any] | None = None,
) -> np.ndarray:
    referenced = _referenced_audio_sources(project)
    for source in project.unresolved_audio_sources():
        if source.id in referenced:
            raise ToolError(
                f"{tool}: source {source.id} ({source.name_or_uri}) has no audio loaded. "
                f"{INTERNAL_FIX}"
            )
    given = dict(instruments or {})
    persisted = _persisted_destinations(project)
    for dst in _midi_destinations(project):
        if dst not in persisted and dst not in given:
            given[dst] = libsonare.Sf2InstrumentConfig()
    bindings: dict[str, list[tuple[int, Any]]] = {}
    for dst, config in sorted(given.items()):
        keyword = next(
            (k for kind, k in _BINDING_KEYWORDS if isinstance(config, kind)), "synth_instruments"
        )
        bindings.setdefault(keyword, []).append((dst, config))
    opts = dict(options or {})
    if "sf2_instruments" in bindings and "total_frames" not in opts:
        opts["total_frames"] = _bounded_frames(project, sample_rate, opts.get("count_in_bars"))
    try:
        audio = project.bounce(**bindings, sample_rate=sample_rate, **opts)
    except libsonare.SonareError as exc:
        if exc.code is not libsonare.ErrorCode.INVALID_STATE:
            raise
        raise ToolError(
            f"{tool}: the project could not be compiled for rendering ({_diagnostics(project)}). "
            "Fix or remove the clips, tracks or sources the diagnostics name."
        ) from exc
    return np.asarray(audio)


def bounce(
    tool: str,
    loaded: LoadedProject,
    *,
    sample_rate: int | None = None,
    instruments: Mapping[int, Any] | None = None,
    options: Mapping[str, Any] | None = None,
) -> np.ndarray:
    """Render a fully loaded project to ``(frames, channels)`` float32.

    ``instruments`` binds a destination to an ``Sf2InstrumentConfig``, a
    ``BuiltinSynthConfig``, a ``SynthPatch`` or a synth preset name for this render only.
    Every other MIDI destination without a persisted instrument plays through the
    SoundFont-less GM fallback bank, voiced by its clips' programs. ``options`` are further
    ``Project.bounce`` keywords, checked first with :func:`require_bounce_keyword`. A project
    without clips is refused.
    """
    if not loaded.full:
        raise ToolError(f"{tool}: the project was loaded without its audio. {INTERNAL_FIX}")
    if not loaded.project.clips():
        raise ToolError(
            f"{tool}: the project has no clips, so there is nothing to render. Add clips with "
            "project_edit (addAudioClip or addMidiClip) first."
        )
    return _render(tool, loaded.project, sample_rate, instruments, options)


def sample_bank(tool: str, zones: Sequence[Mapping[str, Any]]) -> libsonare.SampleBank:
    """A one-set SampleBank of audio files, one zone per file (the mono downmix is played).

    Each zone is ``{path, root_key, key_lo, key_hi, vel_lo, vel_hi, tune_cents, gain,
    loop_mode, loop_start, loop_end}``; loop points are in samples of the file. The caller
    closes the bank.
    """
    bank = libsonare.SampleBank()
    for zone in zones:
        buffer = audio_io.load_audio(tool, str(paths.resolve_input(tool, str(zone["path"]))))
        index = bank.add_sample(
            np.ascontiguousarray(buffer.mono(), dtype=np.float32),
            root_key=int(zone["root_key"]),
            source_rate=float(buffer.sample_rate),
            loop_start=int(zone["loop_start"]),
            loop_end=int(zone["loop_end"]),
            loop_mode=zone["loop_mode"],
        )
        bank.add_zone(
            0,
            sample_index=index,
            key_lo=int(zone["key_lo"]),
            key_hi=int(zone["key_hi"]),
            vel_lo=int(zone["vel_lo"]),
            vel_hi=int(zone["vel_hi"]),
            tune_cents=float(zone["tune_cents"]),
            gain=float(zone["gain"]),
        )
    return bank


# --- mixer scene -------------------------------------------------------------------------


def write_scene(tool: str, project: libsonare.Project, scene: Mapping[str, Any]) -> list[str]:
    """Check a mixer scene document with the core's scene parser, then store it.

    Returns the parser's warnings. A document the parser refuses is not stored.
    """
    text = json.dumps(scene)
    try:
        with libsonare.Mixer.from_json(text, sample_rate=round(project.sample_rate)) as mixer:
            warnings = [str(w) for w in mixer.scene_warnings()]
    except libsonare.SonareError as exc:
        raise ToolError(
            f"{tool}: libsonare refused the mixer scene ({exc}). Fix the scene field it names."
        ) from exc
    project.set_mixer_scene_json(text)
    return warnings


def read_scene(tool: str, project: libsonare.Project, what: str) -> dict[str, Any]:
    """The project's current mixer scene document, or the refusal naming the reader."""
    reader = _entry(tool, project, "mixer_scene", what)
    return dict(reader())


def suggest_mix(
    tool: str, loaded: LoadedProject, target_track_lufs: float = -18.0
) -> tuple[libsonare.MixAssistantResult, list[str]]:
    """Render each track alone, ask the mixing assistant for a scene, store it and route to it.

    Track ``<id>`` is offered to the assistant as strip ``track<id>``; every rendered track
    is routed to its strip. Tracks without clips are left out. Returns the assistant's result
    and the scene parser's warnings.
    """
    if not loaded.full:
        raise ToolError(f"{tool}: the project was loaded without its audio. {INTERNAL_FIX}")
    project = loaded.project
    with_clips = {c.track_id for c in project.clips()}
    tracks = [t for t in project.tracks() if t.id in with_clips]
    if not tracks:
        raise ToolError(
            f"{tool}: the project has no clips, so there is nothing to mix. Add clips first."
        )
    scratch = libsonare.Project.from_json(project.to_json_bytes())
    _resolve_sources(tool, scratch)
    sample_rate = round(project.sample_rate)
    inputs: list[libsonare.MixAssistantTrack] = []
    for track in tracks:
        for other in tracks:
            scratch.set_track_solo(other.id, other.id == track.id)
        scratch.set_track_mute(track.id, False)
        audio = _render(tool, scratch, sample_rate)
        inputs.append(
            libsonare.MixAssistantTrack(
                id=f"track{track.id}",
                channels=[np.ascontiguousarray(audio[:, ch]) for ch in range(audio.shape[1])],
                name=track.name,
                sample_rate=sample_rate,
            )
        )
    tempo = project.tempo_segments()
    result = libsonare.mixing_assistant_suggest(
        inputs,
        sample_rate=sample_rate,
        target_track_lufs=target_track_lufs,
        tempo_bpm=tempo[0]["bpm"] if tempo else None,
    )
    warnings = write_scene(tool, project, result.scene)
    for track in tracks:
        project.set_track_route(track.id, channel_strip_ref=f"track{track.id}")
    return result, warnings


# --- reading -----------------------------------------------------------------------------


def _gain_db(gain: float) -> float | None:
    return 20.0 * math.log10(gain) if gain > 0 else None


def _program(
    read_events: Callable[[int], Sequence[libsonare.ProjectMidiEvent]], clip_ids: Sequence[int]
) -> int | None:
    for clip_id in clip_ids:
        for event in read_events(clip_id):
            kind, status, _, data1, _ = _decode(event)
            if status == _PROGRAM and kind == _UMP_MIDI1:
                return data1
            if status == _PROGRAM and kind == _UMP_MIDI2:
                return (event.word1 >> 24) & 0x7F
    return None


def summary(project: libsonare.Project) -> dict[str, Any]:
    """Tracks, clips, sources, tempo, time signatures and markers for ``project_read``.

    Positions are ``*_ppq`` with ``*_sec`` twins on the tempo map. Parts that need a reader
    this libsonare lacks are omitted and named in ``warnings``.
    """
    warnings: list[str] = []
    sec = ppq_to_seconds_fn(project)
    clips = project.clips()
    midi_clips: dict[int, list[int]] = {}
    for clip in clips:
        if clip.source_kind == "midi":
            midi_clips.setdefault(clip.track_id, []).append(clip.id)
    read_events = getattr(project, "midi_events", None)
    if read_events is None and midi_clips:
        warnings.append(missing_entry_warning("instrument program", "Project.midi_events"))
    has_route = _has_field(libsonare.ProjectTrack, "channel_strip_ref")
    if not has_route:
        warnings.append(missing_entry_warning("track route", "ProjectTrack.channel_strip_ref"))
    has_fade = _has_field(libsonare.ProjectClip, "fade_in_length_ppq")
    if not has_fade:
        warnings.append(missing_entry_warning("clip fades", "ProjectClip.fade_in_length_ppq"))

    tracks: list[dict[str, Any]] = []
    for track in project.tracks():
        row: dict[str, Any] = {
            "id": track.id,
            "kind": track.kind,
            "name": track.name,
            "gain_db": _gain_db(track.gain),
            "pan": track.pan,
            "mute": track.mute,
            "solo": track.solo,
        }
        if track.kind == "midi" or track.id in midi_clips:
            row["destination"] = track.midi_destination_id
            instrument: dict[str, Any] = {"kind": "gmDefault"}
            if read_events is not None:
                instrument["program"] = _program(read_events, midi_clips.get(track.id, []))
            row["instrument"] = instrument
        if has_route:
            row["route"] = {
                "channel_strip_ref": getattr(track, "channel_strip_ref", None),
                "output_target": getattr(track, "output_target", None),
            }
        tracks.append(row)

    clip_rows: list[dict[str, Any]] = []
    for clip in clips:
        row = {
            "id": clip.id,
            "track": clip.track_id,
            "kind": clip.source_kind,
            "source": clip.source_id,
            "start_ppq": clip.start_ppq,
            "length_ppq": clip.length_ppq,
            "source_offset_ppq": clip.source_offset_ppq,
            "gain_db": _gain_db(clip.gain),
            "loop_mode": clip.loop_mode,
            "loop_length_ppq": clip.loop_length_ppq,
        }
        start = sec(clip.start_ppq)
        row["start_sec"] = start
        row["length_sec"] = sec(clip.start_ppq + clip.length_ppq) - start
        row["source_offset_sec"] = sec(clip.start_ppq + clip.source_offset_ppq) - start
        if has_fade:
            for name in _FADE_FIELDS:
                row[name] = getattr(clip, name, None)
        clip_rows.append(row)

    referenced = {c.source_id for c in clips}
    unresolved = {s.id for s in project.unresolved_audio_sources()}
    sources: list[dict[str, Any]] = []
    for source in project.sources():
        resolved: bool = source.id not in unresolved
        hash_match: bool | None = None
        if source.kind == "audio" and source.name_or_uri:
            path = Path(source.name_or_uri)
            exists = path.is_absolute() and path.is_file()
            resolved = resolved or exists
            if exists and source.content_hash is not None:
                hash_match = file_sha256(path) == source.content_hash
        sources.append(
            {
                "id": source.id,
                "kind": source.kind,
                "uri": source.name_or_uri,
                "resolved": resolved,
                "hash_match": hash_match,
                "orphan": source.id not in referenced,
            }
        )

    markers: list[dict[str, Any]] = []
    for marker in project.markers():
        row = {
            "id": marker.id,
            "position_ppq": marker.ppq,
            "name": marker.name,
            "kind": marker.kind,
        }
        if marker.kind == "keySignature":
            row["key_fifths"] = marker.key_fifths
            row["key_minor"] = marker.key_minor
        row["position_sec"] = sec(marker.ppq)
        markers.append(row)

    tempo: list[dict[str, Any]] = [dict(r) for r in read_tempo(project)]
    meter: list[dict[str, Any]] = [dict(r) for r in read_time_signatures(project)]
    for row in [*tempo, *meter]:
        row["start_sec"] = sec(float(row["start_ppq"]))

    out: dict[str, Any] = {
        "sample_rate_hz": project.sample_rate,
        "tracks": tracks,
        "clips": clip_rows,
        "sources": sources,
        "tempo": tempo,
        "time_signatures": meter,
        "markers": markers,
    }
    readers = (
        ("keys", "key_annotations", "key annotations"),
        ("chords", "chord_annotations", "chord annotations"),
        ("sections", "section_annotations", "section annotations"),
        ("automation", "automation_lanes", "automation lanes"),
    )
    for key, entry, what in readers:
        reader = getattr(project, entry, None)
        if reader is None:
            warnings.append(missing_entry_warning(what, f"Project.{entry}"))
        else:
            out[key] = [as_record(r) for r in reader()]
    scene = getattr(project, "mixer_scene", None)
    if scene is None:
        warnings.append(missing_entry_warning("mixer scene", "Project.mixer_scene"))
    else:
        out["scene"] = scene()
    out["warnings"] = warnings
    return out


def _midi_clips(project: libsonare.Project, track_id: int) -> list[libsonare.ProjectClip]:
    return [c for c in project.clips() if c.track_id == track_id and c.source_kind == "midi"]


def notes(tool: str, project: libsonare.Project, track_id: int) -> list[dict[str, Any]]:
    """The notes of a track's MIDI clips on the project timeline, sorted by start.

    Each note is ``{clip, channel, pitch, start_ppq, length_ppq, velocity}``.
    """
    read_events = _entry(tool, project, "midi_events", "reading notes")
    out: list[dict[str, Any]] = []
    for clip in _midi_clips(project, track_id):
        sounding: dict[tuple[int, int], list[tuple[float, int]]] = {}
        origin = clip.start_ppq - clip.source_offset_ppq
        for event in sorted(read_events(clip.id), key=lambda e: e.ppq):
            if not _is_note(event):
                continue
            _, status, channel, pitch, velocity = _decode(event)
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
    read_events = _entry(tool, project, "midi_events", "replacing notes")
    clips = _midi_clips(project, track_id)
    if len(clips) > 1:
        raise ToolError(
            f"{tool}: track {track_id} has {len(clips)} MIDI clips. Edit a track with one "
            "MIDI clip, or remove the extra clips first."
        )
    last = max((float(n["start_ppq"]) + float(n["length_ppq"]) for n in new_notes), default=0.0)
    if clips:
        clip = clips[0]
        kept = [e for e in read_events(clip.id) if not _is_note(e)]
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
        end = _bar_end_ppq(project.time_signatures(), max(last, start))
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
        events.append(libsonare.Project.midi_note_on(on, 0, channel, pitch, int(note["velocity"])))
        events.append(
            libsonare.Project.midi_note_off(on + float(note["length_ppq"]), 0, channel, pitch)
        )
    project.set_midi_events(clip_id, sorted(events, key=lambda e: e.ppq))
    return clip_id
