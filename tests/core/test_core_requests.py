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
