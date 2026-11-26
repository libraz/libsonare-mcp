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
- ``project_midi``: ``inline_parts``, ``build_midi_project``, ``smf_bytes`` (inline tracks to a
  Project / Standard MIDI File) and ``notes``, ``replace_notes``.
- ``set_tempo_segments_keep_audio``, ``read_tempo``, ``read_time_signatures``.
- ``bounce(tool, loaded, *, instruments=None, options=None) -> ProjectBounceResult``:
  render-time bindings by destination, GM fallback bank on every other MIDI destination.
- ``sample_bank``, ``set_clip_source``, ``ppq_to_seconds_fn``, ``seconds_to_ppq_fn``.
- ``write_scene``, ``read_scene``, ``suggest_mix``: the mixer scene document.
- ``summary``, ``file_sha256``, ``missing_entries_warning``, ``as_record``.

Project operations call the Project API directly. Clip fade and loop fields are guarded
where those fields are used. Tempo segments use ``start_ppq``, ``tempo_bpm`` and an
optional ``end_tempo_bpm`` on this side and are converted to the core's keys here only.
"""

from __future__ import annotations

import hashlib
import math
import os
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypedDict, cast

import libsonare
import numpy as np

from . import audio_io, cache, paths
from ._tempo_map import core_tempo, ppq_to_seconds_fn, seconds_to_ppq_fn
from .errors import INTERNAL_FIX, ToolError, library_message
from .project_midi import (
    DEFAULT_BAR,
    PROGRAM,
    UMP_MIDI1,
    UMP_MIDI2,
    bar_end_ppq,
    decode,
    is_note,
)

PROJECT_SUFFIX = ".sonare.json"
MIDI_SUFFIXES = (".mid", ".midi")
DEFAULT_TEMPO_BPM = 120.0
MAX_TEMPO_BPM = 1000.0
# The largest quarter-note position or length a libsonare Project entry accepts.
MAX_PPQ = 1e12
# The SoundFont player reports a release tail of tens of seconds; a render ends this long
# after the last clip instead, until the core reports a tail that matches the audible release.
SF2_TAIL_SEC = 3.0

RefKind = Literal["audio", "midi", "project"]

# Clip row keys, each beside the ProjectClip field it reads.
_FADE_FIELDS = (
    ("fade_in_length_ppq", "fade_in_ppq"),
    ("fade_out_length_ppq", "fade_out_ppq"),
    ("fade_in_curve", "fade_in_curve"),
    ("fade_out_curve", "fade_out_curve"),
)


RenderInstrument = (
    libsonare.SynthPatch
    | libsonare.BuiltinSynthConfig
    | libsonare.Sf2InstrumentConfig
    | libsonare.ProjectSf2InstrumentBinding
)


class BounceOptions(TypedDict, total=False):
    """Typed Project.bounce options used by project rendering."""

    count_in_bars: int
    metronome: libsonare.EngineMetronomeConfig
    controller_profiles: list[libsonare.ProjectControllerProfileBinding]
    articulations: list[libsonare.ProjectArticulationBinding]
    num_channels: int
    total_frames: int


# Schema bound for tool validation; Project.set_tempo_segments owns runtime refusal.
MIN_PROJECT_TEMPO_BPM = 1e-6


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


def missing_entries_warning(missing: Sequence[tuple[str, str]]) -> list[str]:
    """One warning naming every ``(part, libsonare entry)`` omitted for a missing entry."""
    if not missing:
        return []
    parts = ", ".join(f"{what} (needs {entry})" for what, entry in missing)
    return [f"omitted because this libsonare does not provide their reader: {parts}"]


def project_stem(path: Path) -> str:
    name = path.name
    if name.endswith(PROJECT_SUFFIX):
        return name[: -len(PROJECT_SUFFIX)] or "project"
    return path.stem


def project_file(path: Path | str) -> dict[str, Any]:
    return {"path": str(path), "kind": "project", "format": PROJECT_SUFFIX[1:]}


def concise_summary(summary: dict[str, Any]) -> dict[str, Any]:
    """The project summary without the parts a concise response leaves to project_read."""
    out = {k: v for k, v in summary.items() if k not in ("scene", "warnings")}
    for key in ("tracks", "clips", "sources", "markers"):
        out[f"n_{key}"] = len(summary.get(key, []))
    return out


def check_output_name(tool: str, output: str | None) -> None:
    if output is not None and not is_project_name(paths.expand(tool, output)):
        raise ToolError(
            f"{tool}: output {output} does not end in {PROJECT_SUFFIX}. Name project "
            f"files <name>{PROJECT_SUFFIX} (lowercase)."
        )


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
            library_message(
                f"{tool}: {resolved.name} is not a readable project file, or was written by a "
                "newer libsonare",
                exc,
                fix="Pass a file made by project_create or project_edit, or update libsonare.",
            )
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
    _resolve_sound_fonts(tool, result.project)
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
        project.set_source_audio(source.id, buffer.channels, buffer.sample_rate)


def _resolve_sound_fonts(tool: str, project: libsonare.Project) -> None:
    """Load available persisted SoundFonts and leave missing files unresolved."""
    for uri in project.unresolved_sound_font_uris():
        path = paths.expand(tool, uri)
        if not path.is_file():
            continue
        try:
            contents = path.read_bytes()
        except OSError:
            continue
        if not contents:
            continue
        try:
            project.load_sound_font(contents, uri=uri)
        except libsonare.SonareError as exc:
            if exc.code not in (
                libsonare.ErrorCode.INVALID_FORMAT,
                libsonare.ErrorCode.NOT_SUPPORTED,
            ):
                raise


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


def save_target(
    tool: str, loaded: LoadedProject, output: str | None, overwrite: bool
) -> tuple[Path, bool]:
    """The file ``save`` would write and whether that is the loaded file, refused as ``save``
    refuses it; a dry run calls this to report the same refusal without writing."""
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
    return dest, in_place


def save(
    tool: str, loaded: LoadedProject, *, output: str | None = None, overwrite: bool = False
) -> Path:
    """Write the project in place, or to ``output`` (which must end in ``.sonare.json``).

    The write goes through a temporary file and ``os.replace``. Writing over the file it was
    loaded from is refused when that file's ``mtime_ns`` changed since the load; another
    existing ``output`` needs ``overwrite``.
    """
    dest, in_place = save_target(tool, loaded, output, overwrite)
    data = loaded.project.to_json_bytes()

    def writer(tmp: Path) -> None:
        tmp.write_bytes(data)
        if in_place:
            _check_unchanged(tool, dest, loaded.mtime_ns)

    dest.parent.mkdir(parents=True, exist_ok=True)
    target = paths.OutputPath(dest, reserved=False, replace=in_place or overwrite)
    return paths.atomic_write(tool, target, writer)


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
    add_source = project.add_audio_source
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
        buffer.channels,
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
    read_events = scratch.midi_events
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
        libsonare.ProjectMidiEvent(
            c.start_ppq + e.ppq - c.source_offset_ppq, e.word0, e.word1, e.sysex
        )
        for c in clips
        for e in read_events(c.id)
    ]
    if not any(is_note(e) for e in events):
        raise ToolError(f"{tool}: {resolved.name} has no notes to place. Pass another file.")
    end = bar_end_ppq(project.time_signatures(), start_ppq + max(e.ppq for e in events))
    clip = project.add_clip(track_id, start_ppq, end - start_ppq, is_midi=True)
    project.set_midi_events(clip, sorted(events, key=lambda e: e.ppq))
    return clip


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


def _persisted_instruments(
    project: libsonare.Project,
) -> dict[int, libsonare.ProjectDestinationInstrument]:
    return {
        int(instrument.destination_id): instrument
        for instrument in project.destination_instruments()
    }


def render_frames(project: libsonare.Project, count_in_bars: int | None) -> int:
    """Frames of a render: up to the last clip end, any count-in and :data:`SF2_TAIL_SEC`."""
    to_sec = ppq_to_seconds_fn(project)
    rate = round(project.sample_rate)
    count_in = project.count_in_frames(count_in_bars or 0)
    end_frames = math.ceil((to_sec(project.end_ppq()) + SF2_TAIL_SEC) * rate)
    return max(1, count_in + end_frames)


RENDER_CHANNELS = 2
RENDER_FIX = "Shorten the project, or render it at a lower sample rate"


def _render(
    tool: str,
    project: libsonare.Project,
    instruments: Mapping[int, RenderInstrument] | None = None,
    options: BounceOptions | None = None,
) -> libsonare.ProjectBounceResult:
    referenced = _referenced_audio_sources(project)
    for source in project.unresolved_audio_sources():
        if source.id in referenced:
            raise ToolError(
                f"{tool}: source {source.id} ({source.name_or_uri}) has no audio loaded. "
                f"{INTERNAL_FIX}"
            )
    given = dict(instruments or {})
    persisted = _persisted_instruments(project)
    for dst in _midi_destinations(project):
        if dst not in persisted and dst not in given:
            given[dst] = libsonare.Sf2InstrumentConfig()
    synth_bindings: list[libsonare.ProjectInstrumentBinding[libsonare.SynthPatch]] = []
    builtin_bindings: list[libsonare.ProjectInstrumentBinding[libsonare.BuiltinSynthConfig]] = []
    sf2_bindings: list[libsonare.ProjectSf2InstrumentBinding] = []
    for dst, config in sorted(given.items()):
        if isinstance(config, libsonare.ProjectSf2InstrumentBinding):
            sf2_bindings.append(config)
        elif isinstance(config, libsonare.Sf2InstrumentConfig):
            sf2_bindings.append(
                libsonare.ProjectSf2InstrumentBinding(instrument=config, destination_id=dst)
            )
        elif isinstance(config, libsonare.BuiltinSynthConfig):
            builtin_bindings.append(
                libsonare.ProjectInstrumentBinding(instrument=config, destination_id=dst)
            )
        else:
            synth_bindings.append(
                libsonare.ProjectInstrumentBinding(instrument=config, destination_id=dst)
            )
    opts: BounceOptions = {}
    if options is not None:
        opts.update(options)
    frames = render_frames(project, opts.get("count_in_bars"))
    audio_io.check_output_size(tool, "the render", frames, RENDER_CHANNELS, RENDER_FIX)
    persisted_sf2 = any(
        instrument.kind == "sf2" and dst not in (instruments or {})
        for dst, instrument in persisted.items()
    )
    if (sf2_bindings or persisted_sf2) and "total_frames" not in opts:
        opts["total_frames"] = frames
    channel_count = opts.setdefault("num_channels", RENDER_CHANNELS)
    try:
        result = project.bounce(
            synth_instruments=synth_bindings or None,
            builtin_instruments=builtin_bindings or None,
            sf2_instruments=sf2_bindings or None,
            **opts,
        )
    except libsonare.SonareError as exc:
        if exc.reason == "unresolvedSoundFont":
            raise ToolError(
                library_message(
                    tool,
                    exc,
                    fix="Restore the file or assign an available SoundFont before rendering.",
                )
            ) from exc
        if exc.code is not libsonare.ErrorCode.INVALID_STATE:
            raise
        raise ToolError(
            library_message(
                f"{tool}: the project could not be compiled for rendering",
                exc,
                fix="Check the clips, tracks and sources, then retry the render.",
            )
        ) from exc
    assert result.channels.shape[0] == channel_count
    return result


def bounce(
    tool: str,
    loaded: LoadedProject,
    *,
    instruments: Mapping[int, RenderInstrument] | None = None,
    options: BounceOptions | None = None,
) -> libsonare.ProjectBounceResult:
    """Render a fully loaded project to planar float32 audio.

    ``instruments`` maps destinations to project instrument binding records or typed
    configurations for this render only. Every other MIDI destination without a persisted
    instrument plays through the SoundFont-less GM fallback bank, voiced by its clips'
    programs. ``options`` are further ``Project.bounce`` keywords.
    A project without clips is refused.
    """
    if not loaded.full:
        raise ToolError(f"{tool}: the project was loaded without its audio. {INTERNAL_FIX}")
    if not loaded.project.clips():
        raise ToolError(
            f"{tool}: the project has no clips, so there is nothing to render. Add clips with "
            "project_edit (addAudioClip or addMidiClip) first."
        )
    return _render(tool, loaded.project, instruments, options)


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


def write_scene(
    tool: str, project: libsonare.Project, scene: libsonare.MixSceneDocument
) -> list[str]:
    """Check a mixer scene document with the core's scene parser, then store it.

    Returns the parser's warnings. A document the parser refuses is not stored.
    """
    document: libsonare.MixSceneDocument = dict(scene)
    try:
        with libsonare.Mixer(sample_rate=round(project.sample_rate), scene=document) as mixer:
            warnings = [str(w) for w in mixer.scene_warnings()]
        project.set_mixer_scene(document)
    except libsonare.SonareError as exc:
        raise ToolError(
            library_message(f"{tool}: mixer scene", exc, fix="Fix the scene field it names.")
        ) from exc
    return warnings


def read_scene(project: libsonare.Project) -> dict[str, Any] | None:
    """The project's current mixer scene document."""
    scene = project.mixer_scene()
    return None if scene is None else dict(scene)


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
    tempo = project.tempo_segments()
    tempo_bpm = tempo[0]["bpm"] if tempo else None
    scratch = libsonare.Project.from_json(project.to_json_bytes())
    _resolve_sources(tool, scratch)
    _resolve_sound_fonts(tool, scratch)
    sample_rate = round(project.sample_rate)
    inputs: list[libsonare.MixAssistantTrack] = []
    for track in tracks:
        for other in tracks:
            scratch.set_track_solo(other.id, other.id == track.id)
        scratch.set_track_mute(track.id, False)
        audio = _render(tool, scratch)
        inputs.append(
            libsonare.MixAssistantTrack(
                id=f"track{track.id}",
                channels=[
                    np.ascontiguousarray(audio.channels[ch])
                    for ch in range(audio.channels.shape[0])
                ],
                name=track.name,
                sample_rate=audio.sample_rate,
            )
        )
    result = libsonare.mixing_assistant_suggest(
        inputs,
        sample_rate=sample_rate,
        target_track_lufs=target_track_lufs,
        tempo_bpm=tempo_bpm,
    )
    warnings = write_scene(tool, project, result.scene)
    for track in tracks:
        project.set_track_route(
            track.id,
            channel_strip_ref=f"track{track.id}",
            output_target=track.output_target or None,
        )
    return result, warnings


# --- reading -----------------------------------------------------------------------------


def _gain_db(gain: float) -> float | None:
    """A linear gain in dB; ``None`` for 0, the -inf end."""
    return audio_io.amplitude_db(gain) if gain > 0 else None


def _program(
    read_events: Callable[[int], Sequence[libsonare.ProjectMidiEvent]], clip_ids: Sequence[int]
) -> int | None:
    for clip_id in clip_ids:
        for event in read_events(clip_id):
            kind, status, _, data1, _ = decode(event)
            if status == PROGRAM and kind == UMP_MIDI1:
                return data1
            if status == PROGRAM and kind == UMP_MIDI2:
                return (event.word1 >> 24) & 0x7F
    return None


def summary(project: libsonare.Project) -> dict[str, Any]:
    """Tracks, clips, sources, tempo, time signatures and markers for ``project_read``.

    Positions are ``*_ppq`` with ``*_sec`` twins on the tempo map. Clip fade fields are included
    when ProjectClip exposes them; otherwise the warning names them.
    """
    missing: list[tuple[str, str]] = []
    sec = ppq_to_seconds_fn(project)
    clips = project.clips()
    midi_clips: dict[int, list[int]] = {}
    for clip in clips:
        if clip.source_kind == "midi":
            midi_clips.setdefault(clip.track_id, []).append(clip.id)
    read_events = project.midi_events
    bound_instruments = _persisted_instruments(project)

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
            bound = bound_instruments.get(track.midi_destination_id)
            if bound is not None and (bound.kind != "sf2" or bound.sound_font_uri is not None):
                instrument["kind"] = bound.kind
            program = bound.program if bound is not None else None
            if program is not None:
                instrument["program"] = program
            else:
                instrument["program"] = _program(read_events, midi_clips.get(track.id, []))
            row["instrument"] = instrument
        row["route"] = {
            "channel_strip_ref": track.channel_strip_ref,
            "output_target": track.output_target,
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
        for key, field in _FADE_FIELDS:
            row[key] = getattr(clip, field)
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
    out["keys"] = [as_record(r) for r in project.key_annotations()]
    out["chords"] = [as_record(r) for r in project.chord_annotations()]
    out["sections"] = [as_record(r) for r in project.section_annotations()]
    out["automation"] = [as_record(r) for r in project.automation_lanes()]
    out["scene"] = project.mixer_scene()
    out["warnings"] = missing_entries_warning(missing)
    return out
