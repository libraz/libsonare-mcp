"""Acceptance list of the libsonare entries and behaviour the server needs from the core.

One case is one entry (or record field, or behaviour) with the Python shape the server
calls it with. A case fails until the installed libsonare provides it; the server
features that depend on a case refuse with a "needs libsonare ..." error until then.
"""

from __future__ import annotations

import dataclasses
import inspect
import math
import sys
import typing
from collections.abc import Callable
from typing import Any

import libsonare
import numpy as np
import pytest

pytestmark = pytest.mark.needs_core


class ExpectedProject:
    """The expected ``libsonare.Project`` entries; only the parameters are compared."""

    def set_destination_instrument(self, destination_id, config):
        """``set_destination_instrument(destination_id: int, config) -> None``.

        Persists an instrument binding for one MIDI destination in the project: a
        NativeSynth preset, an SF2 (SoundFont URI with bank/program) or a builtin patch. An
        argument-less ``bounce()`` renders the destination through it.
        """

    def destination_instruments(self):
        """``destination_instruments() -> list[(destination_id, config)]``: the bindings."""

    def set_mixer_scene(self, scene):
        """``set_mixer_scene(scene: MixSceneDocument) -> None``, shaped like ``Mixer(scene=)``."""

    def mixer_scene(self):
        """``mixer_scene() -> MixSceneDocument``: the scene ``set_mixer_scene`` stored."""

    def relink_source(self, source_id, source_uri):
        """``relink_source(source_id: int, source_uri: str) -> None``: repoint a source."""

    def add_audio_source(self, source_uri):
        """``add_audio_source(source_uri: str) -> int``: a new source id, no clip created."""

    def key_annotations(self):
        """``key_annotations() -> list[record]``: what ``annotate_keys`` stored."""

    def chord_annotations(self):
        """``chord_annotations() -> list[record]``: what ``annotate_chords`` stored."""

    def midi_events(self, clip_id):
        """``midi_events(clip_id: int) -> list[ProjectMidiEvent]``, notes included."""

    def automation_lanes(self):
        """``automation_lanes() -> list[record]``: every lane with its target and points."""

    def annotate_sections(self, segments):
        """``annotate_sections(segments: Sequence[Mapping]) -> None``: the section writer."""

    def section_annotations(self):
        """``section_annotations() -> list[record]``: the JSON's ``annotation.sections``."""

    def ppq_to_seconds(self, ppq):
        """``ppq_to_seconds(ppq: float) -> float`` through the tempo map, ramps included."""

    def seconds_to_ppq(self, sec):
        """``seconds_to_ppq(sec: float) -> float``, the inverse of ``ppq_to_seconds``."""

    def position_at_ppq(self, ppq):
        """``position_at_ppq(ppq: float) -> ProjectPosition`` on the effective grid."""

    def bar_start_ppq(self, bar_index):
        """``bar_start_ppq(bar_index: int) -> float``: where a bar (counted from 0) starts."""

    def end_ppq(self):
        """``end_ppq() -> float``: the end of the furthest clip that sounds, 0 without one."""


ENTRIES: list[tuple[str, Callable[..., Any]]] = [
    ("set_destination_instrument", ExpectedProject.set_destination_instrument),
    ("destination_instruments", ExpectedProject.destination_instruments),
    ("set_mixer_scene", ExpectedProject.set_mixer_scene),
    ("mixer_scene", ExpectedProject.mixer_scene),
    ("relink_source", ExpectedProject.relink_source),
    ("add_audio_source", ExpectedProject.add_audio_source),
    ("key_annotations", ExpectedProject.key_annotations),
    ("chord_annotations", ExpectedProject.chord_annotations),
    ("midi_events", ExpectedProject.midi_events),
    ("automation_lanes", ExpectedProject.automation_lanes),
    ("annotate_sections", ExpectedProject.annotate_sections),
    ("section_annotations", ExpectedProject.section_annotations),
    ("ppq_to_seconds", ExpectedProject.ppq_to_seconds),
    ("seconds_to_ppq", ExpectedProject.seconds_to_ppq),
    ("position_at_ppq", ExpectedProject.position_at_ppq),
    ("bar_start_ppq", ExpectedProject.bar_start_ppq),
    ("end_ppq", ExpectedProject.end_ppq),
]

# (case id, record, fields the record must carry)
RECORD_FIELDS: list[tuple[str, type, tuple[str, ...]]] = [
    ("track_route", libsonare.ProjectTrack, ("channel_strip_ref", "output_target")),
    (
        "clip_fade",
        libsonare.ProjectClip,
        ("fade_in_length_ppq", "fade_out_length_ppq", "fade_in_curve", "fade_out_curve"),
    ),
    ("clip_loop_crossfade", libsonare.ProjectClip, ("loop_crossfade_ppq",)),
]


def _shape(function: Callable[..., Any]) -> list[tuple[str, Any, Any]]:
    return [(p.name, p.kind, p.default) for p in inspect.signature(function).parameters.values()]


@pytest.mark.parametrize(("case", "expected"), ENTRIES, ids=[case for case, _ in ENTRIES])
def test_project_entry(case: str, expected: Callable[..., Any]) -> None:
    actual = getattr(libsonare.Project, expected.__name__, None)
    want = f"Project.{expected.__name__}{inspect.signature(expected)}"
    assert actual is not None, f"libsonare does not provide {want}"
    assert _shape(actual) == _shape(expected), f"{want} expected, found {inspect.signature(actual)}"


@pytest.mark.parametrize(
    ("case", "record", "fields"), RECORD_FIELDS, ids=[case for case, *_ in RECORD_FIELDS]
)
def test_record_fields(case: str, record: type, fields: tuple[str, ...]) -> None:
    """The ``tracks()`` / ``clips()`` records carry the route, fade and loop crossfade."""
    have = {f.name for f in dataclasses.fields(record)}
    missing = [f for f in fields if f not in have]
    assert not missing, f"libsonare {record.__name__} has no field(s) {missing}"


SR = 44100
CLICK_SECONDS = 24.0
FIRST_CLICK_SEC = 0.13
MAX_MEDIAN_DEVIATION_SEC = 0.030


def _clicks(first_sec: float) -> tuple[np.ndarray, np.ndarray]:
    y = np.zeros(int(SR * CLICK_SECONDS), dtype=np.float32)
    n = int(0.01 * SR)
    burst = (np.sin(2 * np.pi * 1000 * np.arange(n) / SR) * np.hanning(n)).astype(np.float32)
    grid = np.arange(first_sec, CLICK_SECONDS - 0.05, 0.5)
    for t in grid:
        i = round(t * SR)
        y[i : i + n] += burst
    return y, grid


def _onsets(x: np.ndarray) -> np.ndarray:
    env = np.abs(x)
    threshold = 0.1 * env.max()
    rising = np.flatnonzero((env[1:] >= threshold) & (env[:-1] < threshold))
    out: list[float] = []
    last = -SR
    for i in rising:
        if i - last > 0.4 * SR:
            out.append(i / SR)
            last = i
    return np.array(out)


def _meter_beats(project: Any, count: int) -> list[float]:
    """The first ``count`` beats of the meter grid at or after PPQ 0, counted back from bar 1."""
    start = project.bar_start_ppq(1)
    meter = project.position_at_ppq(start).time_signature
    step = 4.0 / meter.denominator
    first = start - meter.numerator * step
    beats = [first + k * step for k in range(count + meter.numerator)]
    return [b for b in beats if b >= 0][:count]


@pytest.mark.parametrize("case", ["auto_tempo_beat_phase"])
def test_auto_tempo_puts_the_meter_grid_on_the_beats(case: str) -> None:
    """``auto_tempo`` installs a map whose meter-grid beats land on the true beats.

    120 BPM clicks starting at 0.13 s; notes on every beat of the meter grid (bar start
    plus whole beats), bounced through the GM fallback bank, must sound within 30 ms
    (median) of the true clicks.
    """
    audio, grid = _clicks(FIRST_CLICK_SEC)
    project = libsonare.Project()
    project.set_sample_rate(SR)
    project.auto_tempo(audio, SR, apply_time_signatures=True)
    track = project.add_track("midi", name="probe")
    project.set_track_midi_destination(track, track)
    clip = project.add_clip(track, 0.0, 49.0, is_midi=True)
    events = []
    for beat in _meter_beats(project, 48):
        events.append(libsonare.Project.midi_note_on(beat, 0, 0, 60, 100))
        events.append(libsonare.Project.midi_note_off(beat + 0.25, 0, 0, 60))
    project.set_midi_events(clip, events)
    rendered: Any = project.bounce(sf2_instruments=[(track, libsonare.Sf2InstrumentConfig())])
    onsets = _onsets(np.asarray(rendered.channels).mean(axis=0))
    deviations = [np.min(np.abs(grid - t)) for t in onsets if t < CLICK_SECONDS - 1]
    median = float(np.median(deviations))
    assert median <= MAX_MEDIAN_DEVIATION_SEC, (
        f"meter-grid notes sound {1000 * median:.1f} ms (median) off the clicks; the map "
        f"auto_tempo installed is {project.tempo_segments()} with {project.time_signatures()}"
    )


@pytest.mark.parametrize("case", ["sonare_error_entry_reason"])
def test_sonare_error_names_its_entry_and_reason(case: str) -> None:
    """``SonareError.entry: str`` (the ``__sonare_entry__`` name) and ``.reason: str | None``."""
    with pytest.raises(libsonare.SonareError) as caught:
        libsonare.Project.from_json(b"{")
    assert getattr(caught.value, "entry", None) == "Project.from_json"
    assert getattr(caught.value, "reason", None) == "malformed_json"


@pytest.mark.parametrize("case", ["missing_bpm_is_value_error"])
def test_missing_record_key_is_a_value_error(case: str) -> None:
    """``set_tempo_segments([{"start_ppq": 0}])`` raises SonareValueError, not KeyError."""
    project = libsonare.Project()
    try:
        project.set_tempo_segments([{"start_ppq": 0.0}])
    except KeyError as exc:
        pytest.fail(f"set_tempo_segments raised KeyError({exc}) for a segment without bpm")
    except libsonare.SonareValueError:
        return
    pytest.fail("set_tempo_segments accepted a segment without bpm")


# --- devices, recording, offline metronome, automation targets, controllers, tags -----------


class ExpectedLiveSession:
    """The expected ``libsonare.LiveSession``: devices chosen by uid, streaming one engine."""

    def __init__(
        self,
        engine,
        *,
        audio_output=None,
        audio_input=None,
        midi_input=None,
        sample_rate=None,
        block_size=None,
        destination_id=None,
    ):
        """``LiveSession(engine, *, audio_output=None, audio_input=None, midi_input=None, ...)``.

        Opens each device given (``'default'`` or a listed record, read by uid; ``None`` leaves
        it closed) and streams the engine. An audio input without an output is input-only
        mode: the engine's capture, configured with ``source="input"`` and armed, records it.
        """

    @staticmethod
    def audio_devices():
        """``LiveSession.audio_devices() -> list[LiveAudioDevice]``: inputs and outputs."""

    @staticmethod
    def midi_sources():
        """``LiveSession.midi_sources() -> list[LiveMidiDevice]``: every MIDI input source."""

    def status(self):
        """``status() -> record``: running state and the device frame counters."""

    def captured_midi(self):
        """``captured_midi() -> list``: the MIDI input since the previous call (a drain)."""

    def close(self):
        """``close() -> None``: stops streaming and releases every device; idempotent."""


class ExpectedEngine:
    def midi_cc_bindings(self):
        """``RealtimeEngine.midi_cc_bindings() -> list[MidiCcBinding]``, in no set order."""


def encode_audio(data, sample_rate, format, *, tags=None, bit_depth=None, quality=None):
    """``encode_audio(data, sample_rate, format, *, tags=None, bit_depth=None, quality=None)``.

    Returns the encoded file as bytes; ``tags`` is a mapping of title, artist, album and
    similar text fields written into the container.
    """


class ExpectedBounceQuery:
    def count_in_frames(self, count_in_bars, *, sample_rate=None):
        """``Project.count_in_frames(count_in_bars, *, sample_rate=None) -> int``.

        The length in frames of the count-in ``Project.bounce(count_in_bars=...)`` prepends,
        at the project rate unless ``sample_rate`` is given.
        """


def automation_target_kind_names():
    """``automation_target_kind_names() -> list[ProjectAutomationTargetKind]``, in order."""


def mastering_analyze_pair_stereo(
    analysis,
    source_left,
    source_right,
    reference_left,
    reference_right,
    sample_rate,
    params=None,
    *,
    reference_sample_rate=None,
):
    """``mastering_analyze_pair_stereo(analysis, source_left, source_right, ...)``.

    The stereo sibling of ``mastering_analyze_pair``: the same analyses and result records,
    measured on both channels of each file.
    """


# (case id, dotted name under ``libsonare``, expected entry)
DOTTED_ENTRIES: list[tuple[str, str, Callable[..., Any]]] = [
    ("live_session", "LiveSession.__init__", ExpectedLiveSession.__init__),
    ("audio_devices", "LiveSession.audio_devices", ExpectedLiveSession.audio_devices),
    ("midi_sources", "LiveSession.midi_sources", ExpectedLiveSession.midi_sources),
    ("live_status", "LiveSession.status", ExpectedLiveSession.status),
    ("live_captured_midi", "LiveSession.captured_midi", ExpectedLiveSession.captured_midi),
    ("live_close", "LiveSession.close", ExpectedLiveSession.close),
    ("midi_cc_bindings", "RealtimeEngine.midi_cc_bindings", ExpectedEngine.midi_cc_bindings),
    ("encode_audio_tags", "encode_audio", encode_audio),
    ("bounce_count_in_frames", "Project.count_in_frames", ExpectedBounceQuery.count_in_frames),
    (
        "automation_target_kind_names",
        "automation_target_kind_names",
        automation_target_kind_names,
    ),
    (
        "mastering_analyze_pair_stereo",
        "mastering_analyze_pair_stereo",
        mastering_analyze_pair_stereo,
    ),
]

# (case id, dotted name, keyword parameters with their defaults)
KEYWORD_PARAMETERS: list[tuple[str, str, tuple[tuple[str, Any], ...]]] = [
    ("bounce_metronome", "Project.bounce", (("metronome", None), ("count_in_bars", 0))),
    (
        "bounce_controllers",
        "Project.bounce",
        (("controller_profiles", None), ("articulations", None)),
    ),
]

# (case id, record, fields it must carry)
DOTTED_RECORD_FIELDS: list[tuple[str, str, tuple[str, ...]]] = [
    ("decoded_tags", "DecodedChannels", ("tags",)),
    (
        "audio_device",
        "LiveAudioDevice",
        (
            "uid",
            "name",
            "input_channels",
            "output_channels",
            "is_default_input",
            "is_default_output",
            "nominal_sample_rate",
        ),
    ),
    ("midi_device", "LiveMidiDevice", ("uid", "name")),
    ("capture_dropped_frames", "EngineCaptureStatus", ("dropped_frames",)),
    ("cc_binding_consume", "MidiCcBinding", ("consume",)),
    ("bounce_result", "ProjectBounceResult", ("channels", "sample_rate")),
    ("auto_tempo_result", "ProjectAutoTempoResult", ("bpm", "bpm_confidence", "time_signature")),
    (
        "project_position",
        "ProjectPosition",
        ("bpm", "time_signature", "bar_start_ppq", "bar_index", "beat", "beat_fraction"),
    ),
    ("beat_accents", "BeatObservations", ("accent", "has_attack", "subdivision_accent")),
    ("repair_stage_changes", "RepairStageReports", ("changes",)),
    ("repair_stage_change", "RepairStageChange", ("changed_samples", "change_level_db")),
    ("processor_description", "MasteringProcessorCatalogEntry", ("description",)),
    ("report_loudness_gain", "MasteringReport", ("loudness_gain_db",)),
    ("chain_loudness_gain", "MasteringChainResult", ("loudness_gain_db",)),
    ("stereo_chain_loudness_gain", "MasteringChainStereoResult", ("loudness_gain_db",)),
]

AUTOMATION_TARGET_KINDS = (
    "opaque",
    "trackFaderDb",
    "trackPan",
    "trackWidth",
    "trackSendDb",
    "trackInsertParam",
)


def _resolve(dotted: str) -> Any:
    target: Any = libsonare
    for part in dotted.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    return target


@pytest.mark.parametrize(
    ("case", "dotted", "expected"), DOTTED_ENTRIES, ids=[case for case, *_ in DOTTED_ENTRIES]
)
def test_dotted_entry(case: str, dotted: str, expected: Callable[..., Any]) -> None:
    actual = _resolve(dotted)
    want = f"{dotted}{inspect.signature(expected)}"
    assert actual is not None, f"libsonare does not provide {want}"
    assert _shape(actual) == _shape(expected), f"{want} expected, found {inspect.signature(actual)}"


@pytest.mark.parametrize(
    ("case", "dotted", "parameters"),
    KEYWORD_PARAMETERS,
    ids=[case for case, *_ in KEYWORD_PARAMETERS],
)
def test_keyword_parameters(
    case: str, dotted: str, parameters: tuple[tuple[str, Any], ...]
) -> None:
    """``Project.bounce`` takes the metronome, count-in and controller inputs as keywords."""
    actual = _resolve(dotted)
    assert actual is not None, f"libsonare does not provide {dotted}"
    have = inspect.signature(actual).parameters
    problems = []
    for name, default in parameters:
        if name not in have:
            problems.append(f"no parameter {name!r}")
        elif have[name].kind is not inspect.Parameter.KEYWORD_ONLY:
            problems.append(f"{name!r} is not keyword-only")
        elif have[name].default != default:
            problems.append(f"{name!r} defaults to {have[name].default!r}, expected {default!r}")
    assert not problems, f"{dotted}{inspect.signature(actual)}: {problems}"


@pytest.mark.parametrize(
    ("case", "record", "fields"),
    DOTTED_RECORD_FIELDS,
    ids=[case for case, *_ in DOTTED_RECORD_FIELDS],
)
def test_dotted_record_fields(case: str, record: str, fields: tuple[str, ...]) -> None:
    """The records the server reads carry the fields it reads."""
    cls = _resolve(record)
    assert cls is not None, f"libsonare does not provide {record}"
    have = {f.name for f in dataclasses.fields(cls)}
    missing = [f for f in fields if f not in have]
    assert not missing, f"libsonare {record} has no field(s) {missing}"


@pytest.mark.parametrize("case", ["session_input_overrun"])
def test_session_status_counts_lost_input_frames(case: str) -> None:
    """``LiveSession.status()`` returns a record with ``input_overrun_frames``."""
    status = _resolve("LiveSession.status")
    assert status is not None, "libsonare does not provide LiveSession.status"
    module = sys.modules[status.__module__]
    record = typing.get_type_hints(status, globalns=vars(module))["return"]
    have = {f.name for f in dataclasses.fields(record)}
    assert "input_overrun_frames" in have, f"{record.__name__} has only {sorted(have)}"


@pytest.mark.parametrize("case", ["encode_capabilities"])
def test_capabilities_list_the_encode_formats(case: str) -> None:
    """``capabilities().encode`` names the built-in and the ffmpeg-backed encode formats."""
    encode = getattr(libsonare.capabilities(), "encode", None)
    assert encode is not None, "libsonare capabilities() has no encode"
    formats = [*encode.builtin, *encode.ffmpeg]
    assert formats and all(isinstance(f, str) for f in formats), encode


# Formats a build may leave out; the refusal case uses the first one this build lacks.
OPTIONAL_ENCODE_FORMATS = ("mp3", "ogg", "opus", "aac", "flac", "wav")


@pytest.mark.parametrize("case", ["encode_refuses_missing_format"])
def test_encode_refuses_a_format_the_build_lacks(case: str) -> None:
    """``encode_audio`` raises NOT_SUPPORTED naming a format ``capabilities().encode`` lacks."""
    encode: Any = getattr(libsonare.capabilities(), "encode", None)
    assert encode is not None, "libsonare capabilities() has no encode"
    built = {*encode.builtin, *encode.ffmpeg}
    lacking = [f for f in OPTIONAL_ENCODE_FORMATS if f not in built]
    if not lacking:
        pytest.skip("this build encodes every optional format")
    core: Any = libsonare
    with pytest.raises(libsonare.SonareError) as caught:
        core.encode_audio(np.zeros((1, 64), dtype=np.float32), 44100, lacking[0])
    assert caught.value.code is libsonare.ErrorCode.NOT_SUPPORTED
    assert lacking[0] in str(caught.value)


@pytest.mark.parametrize("case", ["automation_target_kinds"])
def test_automation_target_kind_names(case: str) -> None:
    """``automation_target_kind_names()`` lists send-level, width and insert-parameter kinds."""
    core: Any = libsonare
    names = getattr(core, "automation_target_kind_names", None)
    assert names is not None, "libsonare does not provide automation_target_kind_names()"
    kinds = list(names())
    missing = [k for k in AUTOMATION_TARGET_KINDS if k not in kinds]
    assert not missing, f"automation_target_kind_names() lacks {missing}; it is {kinds}"
    assert set(typing.get_args(libsonare.ProjectAutomationTargetKind)) == set(kinds)


# --- auto tempo, the effective grid, the meter, repair, mastering ---------------------------


@pytest.mark.parametrize("case", ["auto_tempo_result"])
def test_auto_tempo_reports_the_analysis_tempo_confidence_and_meter(case: str) -> None:
    """``auto_tempo`` returns the bpm it installed, its confidence and the analysis meter."""
    audio, _ = _clicks(FIRST_CLICK_SEC)
    project = libsonare.Project()
    project.set_sample_rate(SR)
    result: Any = project.auto_tempo(audio, SR)
    assert hasattr(result, "bpm_confidence"), f"auto_tempo returned {result!r}"
    assert result.bpm == pytest.approx(120.0, abs=1.0)
    assert 0.0 <= result.bpm_confidence <= 1.0
    meter = libsonare.analyze(audio, SR).time_signature
    got = result.time_signature
    assert (got.numerator, got.denominator) == (meter.numerator, meter.denominator)
    assert got.confidence == pytest.approx(meter.confidence, abs=1e-6)


@pytest.mark.parametrize("case", ["effective_grid"])
def test_position_reads_the_effective_grid(case: str) -> None:
    """An empty project reads 120 BPM in 4/4; bars count from 0, beats from 1."""
    project: Any = libsonare.Project()
    start = project.position_at_ppq(0.0)
    assert start.bpm == pytest.approx(120.0)
    meter = start.time_signature
    assert (meter.start_ppq, meter.numerator, meter.denominator) == (0.0, 4, 4)
    assert (start.bar_index, start.beat, start.beat_fraction) == (0, 1, 0.0)
    later = project.position_at_ppq(5.5)
    assert (later.bar_start_ppq, later.bar_index, later.beat) == (4.0, 1, 2)
    assert later.beat_fraction == pytest.approx(0.5)
    assert project.bar_start_ppq(1) == 4.0


@pytest.mark.parametrize("case", ["project_end"])
def test_end_ppq_is_the_end_of_the_last_clip(case: str) -> None:
    """``end_ppq()`` is 0 without clips and the furthest clip end with them."""
    project: Any = libsonare.Project()
    assert project.end_ppq() == 0.0
    track = project.add_track("midi", name="probe")
    project.add_clip(track, 2.0, 6.0, is_midi=True)
    assert project.end_ppq() == 8.0


@pytest.mark.parametrize("case", ["count_in_frames"])
def test_count_in_frames_is_whole_bars(case: str) -> None:
    """Two bars of count-in at the default 120 BPM in 4/4 last 4 s at the project rate."""
    project: Any = libsonare.Project()
    project.set_sample_rate(SR)
    assert project.count_in_frames(2) == 4 * SR


@pytest.mark.parametrize("case", ["meter_from_observations"])
def test_estimate_meter_reads_the_analysis_observations(case: str) -> None:
    """``estimate_meter(result.beat_observations)`` gives back the analysis meter."""
    first = next(iter(inspect.signature(libsonare.estimate_meter).parameters))
    assert first == "observations", f"estimate_meter{inspect.signature(libsonare.estimate_meter)}"
    audio, _ = _clicks(FIRST_CLICK_SEC)
    result = libsonare.analyze(audio, SR)
    core: Any = libsonare
    got = core.estimate_meter(result.beat_observations).time_signature
    want = result.time_signature
    assert (got.numerator, got.denominator) == (want.numerator, want.denominator)
    assert got.confidence == pytest.approx(want.confidence, abs=1e-6)


@pytest.mark.parametrize("case", ["pair_stereo_lufs"])
def test_stereo_pair_loudness_is_the_file_loudness(case: str) -> None:
    """The stereo pair analysis reads the same integrated LUFS as the file's meter."""
    rng = np.random.default_rng(0)
    left = (0.1 * rng.standard_normal(SR * 4)).astype(np.float32)
    right = (0.03 * rng.standard_normal(SR * 4)).astype(np.float32)
    core: Any = libsonare
    result = core.mastering_analyze_pair_stereo(
        "match.referenceLoudness", left, right, left, right, SR
    )
    interleaved = np.stack([left, right], axis=1).reshape(-1)
    file_lufs = libsonare.lufs_interleaved(interleaved, 2, SR).integrated_lufs
    assert result.source_lufs == pytest.approx(file_lufs, abs=0.01)


@pytest.mark.parametrize("case", ["repair_changes"])
def test_repair_stages_report_their_changes_per_channel(case: str) -> None:
    """Every repair stage entry carries one change record per channel."""
    t = np.arange(SR) / SR
    tone = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    result = libsonare.mastering_repair_apply(
        np.stack([tone, tone]), SR, stages=[libsonare.DeclickStage()]
    )
    for entry in result.reports:
        changes: Any = getattr(entry, "changes", None)
        assert changes is not None and len(changes) == 2, entry
        for change in changes:
            if change.changed_samples == 0:
                assert change.change_level_db == -math.inf


@pytest.mark.parametrize("case", ["processor_descriptions"])
def test_every_processor_has_a_description(case: str) -> None:
    """Each processor in the capability catalog describes itself in one sentence."""
    blank = [
        p.id
        for p in libsonare.capability_catalog().processors
        if not str(getattr(p, "description", "")).strip()
    ]
    assert not blank, f"processors without a description: {blank}"


@pytest.mark.parametrize("case", ["loudness_gain_measured"])
def test_loudness_gain_is_none_only_when_not_measured(case: str) -> None:
    """The chain's loudness gain is a number on a tone and None on silence."""
    t = np.arange(SR * 3) / SR
    tone = (0.1 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    played: Any = libsonare.master_audio(tone, SR)
    assert isinstance(played.loudness_gain_db, float) and math.isfinite(played.loudness_gain_db)
    assert played.report.loudness_gain_db == played.loudness_gain_db
    silent: Any = libsonare.master_audio(np.zeros(SR * 3, dtype=np.float32), SR)
    assert silent.loudness_gain_db is None and silent.report.loudness_gain_db is None


# --- no measurable level -------------------------------------------------------------------

LEVEL_METERS = ("metering_peak_db", "metering_true_peak_dbtp", "metering_rms_db")


@pytest.mark.parametrize("meter", LEVEL_METERS)
@pytest.mark.parametrize("case", ["silence_is_minus_inf"])
def test_level_meters_report_minus_inf_for_silence(case: str, meter: str) -> None:
    """Digital silence reads -inf, and quieter tones read lower all the way down."""
    sr = 48000
    t = np.arange(sr) / sr
    measure = getattr(libsonare, meter)
    assert measure(np.zeros(sr, dtype=np.float32), sr) == -np.inf
    levels = [
        measure((10 ** (db / 20) * np.sin(2 * np.pi * 1000 * t)).astype(np.float32), sr)
        for db in (-150.0, -200.0, -300.0)
    ]
    assert levels[0] > levels[1] > levels[2] > -np.inf, f"{meter} at -150/-200/-300: {levels}"


# --- istft and the SoundFont release tail -----------------------------------------------------

ISTFT_FFT = 1024
ISTFT_HOP = 256
MAX_ISTFT_ERROR = 1e-4


@pytest.mark.parametrize("case", ["istft_round_trip"])
def test_istft_inverts_stft(case: str) -> None:
    """``istft(stft(x, sr, n_fft, hop))`` returns ``x`` with the STFT's own phase.

    ``StftResult`` keeps the phase and ``libsonare.istft(result) -> np.ndarray`` resynthesises
    it, so a mask applied to the magnitude needs no Griffin-Lim estimate.
    """
    rate = 22050
    t = np.arange(rate) / rate
    x = (0.5 * np.sin(2 * np.pi * 440 * t) + 0.2 * np.sin(2 * np.pi * 1210 * t)).astype(np.float32)
    istft = getattr(libsonare, "istft", None)
    assert istft is not None, "libsonare does not provide istft(result: StftResult) -> ndarray"
    result = libsonare.stft(x, rate, n_fft=ISTFT_FFT, hop_length=ISTFT_HOP)
    y = np.asarray(istft(result), dtype=np.float32)
    inner = slice(ISTFT_FFT, len(x) - ISTFT_FFT)
    error = float(np.max(np.abs(y[: len(x)][inner] - x[inner])))
    assert error <= MAX_ISTFT_ERROR, f"istft(stft(x)) differs from x by up to {error:.2e}"


GM_FALLBACK_PROGRAM = 33
TAIL_NOTE = 45
SILENCE_DBFS = -60.0
MAX_TAIL_OVERHANG_SEC = 0.5


@pytest.mark.parametrize("case", ["sf2_bounce_tail"])
def test_sf2_bounce_ends_with_the_audible_release(case: str) -> None:
    """A GM-fallback bounce without ``total_frames`` ends where the release falls silent.

    One bass note (program 33, A2, 0.5 s) in a 2 s clip: the bounce length must stay within
    0.5 s of the last sample above -60 dBFS, not a fixed release tail of tens of seconds.
    """
    project = libsonare.Project()
    project.set_sample_rate(SR)
    project.set_tempo_segments([{"start_ppq": 0.0, "bpm": 120.0}])
    track = project.add_track("midi", name="bass")
    project.set_track_midi_destination(track, track)
    clip = project.add_clip(track, 0.0, 4.0, is_midi=True)
    project.set_midi_events(
        clip,
        [
            libsonare.Project.midi_note_on(0.0, 0, 0, TAIL_NOTE, 100),
            libsonare.Project.midi_note_off(1.0, 0, 0, TAIL_NOTE),
        ],
    )
    project.set_program(clip, GM_FALLBACK_PROGRAM, channel=0)
    rendered = np.asarray(
        project.bounce(sf2_instruments=[(track, libsonare.Sf2InstrumentConfig())])
    )
    loud = np.flatnonzero(np.abs(rendered).max(axis=1) > 10 ** (SILENCE_DBFS / 20))
    audible_end = (loud[-1] + 1) / SR if loud.size else 0.0
    length = rendered.shape[0] / SR
    assert length - audible_end <= MAX_TAIL_OVERHANG_SEC, (
        f"the bounce runs {length:.2f} s but the release is silent after {audible_end:.2f} s"
    )
