"""Acceptance list of the libsonare entries and behaviour the server needs from the core.

One case is one entry (or record field, or behaviour) with the Python shape the server
calls it with. A case stays red until the installed libsonare provides it; the server
features that depend on a case refuse with a "needs libsonare ..." error until then.
"""

from __future__ import annotations

import dataclasses
import inspect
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


ENTRIES: list[tuple[str, Callable[..., Any]]] = [
    ("c1_set_destination_instrument", ExpectedProject.set_destination_instrument),
    ("c1_destination_instruments", ExpectedProject.destination_instruments),
    ("c2_set_mixer_scene", ExpectedProject.set_mixer_scene),
    ("c2_mixer_scene", ExpectedProject.mixer_scene),
    ("c3_relink_source", ExpectedProject.relink_source),
    ("c4_add_audio_source", ExpectedProject.add_audio_source),
    ("c5_key_annotations", ExpectedProject.key_annotations),
    ("c5_chord_annotations", ExpectedProject.chord_annotations),
    ("c5_midi_events", ExpectedProject.midi_events),
    ("c5_automation_lanes", ExpectedProject.automation_lanes),
    ("c5_annotate_sections", ExpectedProject.annotate_sections),
    ("c5_section_annotations", ExpectedProject.section_annotations),
    ("c6_ppq_to_seconds", ExpectedProject.ppq_to_seconds),
    ("c6_seconds_to_ppq", ExpectedProject.seconds_to_ppq),
]

# (case id, record, fields the record must carry)
RECORD_FIELDS: list[tuple[str, type, tuple[str, ...]]] = [
    ("c5_track_route", libsonare.ProjectTrack, ("channel_strip_ref", "output_target")),
    (
        "c5_clip_fade",
        libsonare.ProjectClip,
        ("fade_in_length_ppq", "fade_out_length_ppq", "fade_in_curve", "fade_out_curve"),
    ),
    ("c5_clip_loop_crossfade", libsonare.ProjectClip, ("loop_crossfade_ppq",)),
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


@pytest.mark.parametrize("case", ["c7_auto_tempo"])
def test_auto_tempo_puts_the_first_beat_on_an_integer_ppq(case: str) -> None:
    """``auto_tempo`` installs a map whose integer PPQs land on the detected beats.

    120 BPM clicks starting at 0.13 s; notes on every integer PPQ, bounced through the
    GM fallback bank, must sound within 30 ms (median) of the true clicks.
    """
    audio, grid = _clicks(FIRST_CLICK_SEC)
    project = libsonare.Project()
    project.set_sample_rate(SR)
    project.auto_tempo(audio, SR)
    track = project.add_track("midi", name="probe")
    project.set_track_midi_destination(track, track)
    clip = project.add_clip(track, 0.0, 48.0, is_midi=True)
    events = []
    for k in range(48):
        events.append(libsonare.Project.midi_note_on(float(k), 0, 0, 60, 100))
        events.append(libsonare.Project.midi_note_off(k + 0.25, 0, 0, 60))
    project.set_midi_events(clip, events)
    rendered = np.asarray(
        project.bounce(sf2_instruments=[(track, libsonare.Sf2InstrumentConfig())])
    )
    onsets = _onsets(rendered.mean(axis=1))
    deviations = [np.min(np.abs(grid - t)) for t in onsets if t < CLICK_SECONDS - 1]
    median = float(np.median(deviations))
    assert median <= MAX_MEDIAN_DEVIATION_SEC, (
        f"integer-PPQ notes sound {1000 * median:.1f} ms (median) off the clicks; the map "
        f"auto_tempo installed is {project.tempo_segments()}"
    )


@pytest.mark.parametrize("case", ["c8_sonare_error_entry_reason"])
def test_sonare_error_names_its_entry_and_reason(case: str) -> None:
    """``SonareError.entry: str`` (the ``__sonare_entry__`` name) and ``.reason: str | None``."""
    with pytest.raises(libsonare.SonareError) as caught:
        libsonare.Project.from_json(b"{")
    assert getattr(caught.value, "entry", None) == "Project.from_json"
    assert getattr(caught.value, "reason", None) == "malformed_json"


@pytest.mark.parametrize("case", ["c9_set_tempo_segments"])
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


# --- second batch: devices, offline metronome, automation targets, controllers, tags -----------


class ExpectedLiveSession:
    """The expected ``libsonare.LiveSession``: output devices and MIDI input, bound to an engine."""

    @staticmethod
    def audio_outputs():
        """``LiveSession.audio_outputs() -> list[record]``: every audio output, name included."""

    @staticmethod
    def midi_inputs():
        """``LiveSession.midi_inputs() -> list[record]``: every MIDI input source, name included."""

    @staticmethod
    def audio_inputs():
        """``LiveSession.audio_inputs() -> list[record]``: every audio input device."""

    def open(
        self,
        engine,
        *,
        audio_output_index=None,
        midi_input_index=None,
        sample_rate=None,
        block_size=128,
        destination_id=0,
    ):
        """``open(engine, *, audio_output_index, midi_input_index, ...) -> None``.

        Starts streaming the engine to the chosen output (``None`` is the system default) and
        routes the chosen MIDI input to ``destination_id``. Raises ``SonareError`` when a
        device is missing or refuses the format.
        """

    def close(self):
        """``close() -> None``: stops streaming and releases both devices."""


def audio_input_stream(device_index=None, *, sample_rate=None, channels=1, block_size=128):
    """``AudioInputStream(device_index=None, *, sample_rate=None, channels=1, block_size=128)``.

    Opens an audio input device (``None`` is the system default) for blocking reads.
    """


class ExpectedAudioInputStream:
    def read(self, frames):
        """``read(frames: int) -> np.ndarray`` shaped ``(frames, channels)``; blocks until full."""

    def close(self):
        """``close() -> None``: stops capture and releases the device."""


def encode_audio(data, sample_rate, format, *, tags=None, bit_depth=None, quality=None):
    """``encode_audio(data, sample_rate, format, *, tags=None, bit_depth=None, quality=None)``.

    Returns the encoded file as bytes; ``tags`` is a mapping of title, artist, album and
    similar text fields written into the container.
    """


# (case id, dotted name under ``libsonare``, expected entry)
ENTRIES_BATCH2: list[tuple[str, str, Callable[..., Any]]] = [
    ("c11_audio_outputs", "LiveSession.audio_outputs", ExpectedLiveSession.audio_outputs),
    ("c11_midi_inputs", "LiveSession.midi_inputs", ExpectedLiveSession.midi_inputs),
    ("c11_live_open", "LiveSession.open", ExpectedLiveSession.open),
    ("c11_live_close", "LiveSession.close", ExpectedLiveSession.close),
    ("c12_audio_inputs", "LiveSession.audio_inputs", ExpectedLiveSession.audio_inputs),
    ("c12_input_stream_open", "AudioInputStream", audio_input_stream),
    ("c12_input_stream_read", "AudioInputStream.read", ExpectedAudioInputStream.read),
    ("c12_input_stream_close", "AudioInputStream.close", ExpectedAudioInputStream.close),
    ("c16_encode_audio", "encode_audio", encode_audio),
]

# (case id, dotted name, keyword parameters with their defaults)
PARAMETERS_BATCH2: list[tuple[str, str, tuple[tuple[str, Any], ...]]] = [
    ("c13_bounce_metronome", "Project.bounce", (("metronome", None), ("count_in_bars", 0))),
    (
        "c15_bounce_controllers",
        "Project.bounce",
        (("controller_profiles", None), ("articulations", None)),
    ),
]

# (case id, record, fields it must carry)
RECORD_FIELDS_BATCH2: list[tuple[str, str, tuple[str, ...]]] = [
    ("c16_decoded_tags", "DecodedChannels", ("tags",)),
]

AUTOMATION_TARGET_KINDS = ("sendDb", "width", "insertParam")


def _resolve(dotted: str) -> Any:
    target: Any = libsonare
    for part in dotted.split("."):
        target = getattr(target, part, None)
        if target is None:
            return None
    return target


@pytest.mark.parametrize(
    ("case", "dotted", "expected"), ENTRIES_BATCH2, ids=[case for case, *_ in ENTRIES_BATCH2]
)
def test_second_batch_entry(case: str, dotted: str, expected: Callable[..., Any]) -> None:
    actual = _resolve(dotted)
    want = f"{dotted}{inspect.signature(expected)}"
    assert actual is not None, f"libsonare does not provide {want}"
    assert _shape(actual) == _shape(expected), f"{want} expected, found {inspect.signature(actual)}"


@pytest.mark.parametrize(
    ("case", "dotted", "parameters"),
    PARAMETERS_BATCH2,
    ids=[case for case, *_ in PARAMETERS_BATCH2],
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
    RECORD_FIELDS_BATCH2,
    ids=[case for case, *_ in RECORD_FIELDS_BATCH2],
)
def test_second_batch_record_fields(case: str, record: str, fields: tuple[str, ...]) -> None:
    """``decode_channels`` returns the container's text tags."""
    cls = _resolve(record)
    assert cls is not None, f"libsonare does not provide {record}"
    have = {f.name for f in dataclasses.fields(cls)}
    missing = [f for f in fields if f not in have]
    assert not missing, f"libsonare {record} has no field(s) {missing}"


@pytest.mark.parametrize("case", ["c14_automation_target_kinds"])
def test_automation_lane_target_kinds(case: str) -> None:
    """``add_automation_lane`` accepts send-level, width and insert-parameter targets."""
    import typing

    kinds = typing.get_args(libsonare.ProjectAutomationTargetKind)
    missing = [k for k in AUTOMATION_TARGET_KINDS if k not in kinds]
    assert not missing, f"ProjectAutomationTargetKind lacks {missing}; it is {kinds}"


# --- istft and the SoundFont release tail -----------------------------------------------------

ISTFT_FFT = 1024
ISTFT_HOP = 256
MAX_ISTFT_ERROR = 1e-4


@pytest.mark.parametrize("case", ["c17_istft_round_trip"])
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


@pytest.mark.parametrize("case", ["c18_sf2_bounce_tail"])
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
