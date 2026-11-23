"""The libcantus functions theory_lookup may call, and the ones it may not.

A public function is a name in ``libcantus.__all__`` whose value is a plain function.
Every public function is either exposed or listed in ``EXCLUDED`` with the reason it
cannot be called through JSON arguments (a validation helper, a handle, a model instance
or callback, or library introspection). The classification is data, so a function added
to libcantus fails the coverage test until it is placed on one side.
"""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import libcantus

MAX_BARS = 128
"""The most bars a generator is asked for in one call."""

_ASSERT = "validation helper; it checks a value and returns nothing useful"
_HANDLE = "creates or takes a handle, which cannot cross a JSON call"
_MODEL = "takes or returns a libcantus model instance (hybrid or handle), which is not JSON"
_INTERNAL = "library introspection; music_capabilities and music_catalog report it"

EXCLUDED: dict[str, str] = {
    **{
        name: _ASSERT
        for name in (
            "assert_chord_timeline",
            "assert_composition_plan",
            "assert_degree",
            "assert_finite_number",
            "assert_finite_semitones",
            "assert_generation_budget",
            "assert_integer",
            "assert_key_variant",
            "assert_meter_map",
            "assert_midi_pitch",
            "assert_mode_mask",
            "assert_note_event",
            "assert_note_events",
            "assert_one_of",
            "assert_positive_int",
            "assert_range",
            "assert_reference_profile",
            "assert_time_signature",
            "assert_vocabulary",
        )
    },
    **{
        name: _HANDLE
        for name in (
            "create_arrangement_session",
            "create_note_event_index",
            "create_positional_rng",
            "create_rng",
        )
    },
    **{
        name: _MODEL
        for name in (
            "chord_timeline_from_chords",
            "deform",
            "detect_cadences",
            "develop_motif",
            "include_at",
            "ornament_by",
            "phrases_from_timeline",
            "pick_vocabulary",
            "plan_timeline",
            "reduce_progression",
            "resolve_context",
            "spell_line",
            "syncopate",
        )
    },
    **{
        name: _INTERNAL
        for name in (
            "algorithm_version",
            "is_libcantus_error",
            "list_ops",
            "resolve_algorithm_version",
            "version",
        )
    },
}


@functools.cache
def public_functions() -> dict[str, Callable[..., Any]]:
    """Every public libcantus function by name; callers must not mutate it."""
    found: dict[str, Callable[..., Any]] = {}
    for name in libcantus.__all__:
        value = getattr(libcantus, name)
        if inspect.isfunction(value):
            found[name] = value
    return found


def exposed_ops() -> dict[str, inspect.Signature]:
    """The callable ops (public functions minus ``EXCLUDED``) with their signatures."""
    return {
        name: inspect.signature(fn)
        for name, fn in public_functions().items()
        if name not in EXCLUDED
    }


def describe(name: str) -> dict[str, Any]:
    """``{op, parameters: [{name, kind, required}], summary}`` of one exposed op."""
    fn = public_functions()[name]
    parameters = [
        {
            "name": p.name,
            "kind": p.kind.name.lower(),
            "required": p.default is inspect.Parameter.empty,
        }
        for p in inspect.signature(fn).parameters.values()
    ]
    doc = inspect.getdoc(fn) or ""
    return {"op": name, "parameters": parameters, "summary": doc.splitlines()[0] if doc else ""}


_VARIANT_MODES = {
    "major": "major",
    "natural": "minor",
    "harmonic": "harmonic minor",
    "melodic": "melodic minor",
}


@functools.cache
def _scale_labels() -> dict[int, str]:
    """Mode mask to a readable scale name (first NAMED_SCALES entry per mask wins)."""
    labels: dict[int, str] = {}
    for name in libcantus.NAMED_SCALES:
        labels.setdefault(libcantus.scale_by_name(name, 0)["modeMask12"], name)
    return labels


def key_label(resolved: Mapping[str, Any]) -> str:
    """A key name such as 'C major', 'A minor' or 'D dorian' from resolved key data."""
    mode = _VARIANT_MODES.get(resolved["variant"]) or _scale_labels().get(
        resolved["scale"]["modeMask12"], "modal"
    )
    return f"{libcantus.format_note(resolved['tonic'])} {mode}"


def chord_symbol(chord: Mapping[str, Any]) -> str:
    """The symbol of a libcantus chord, such as 'Am7'."""
    return str(libcantus.format_chord_symbol(chord))


def chord_span(chord: Mapping[str, Any], start_beat: float) -> dict[str, Any]:
    """A libcantus ChordSpan of ``chord`` starting at ``start_beat`` (spans carry no end)."""
    span = {"startBeat": start_beat, "rootPc": chord["rootPc"], "quality": chord["quality"]}
    if chord.get("bassPc") is not None:
        span["bassPc"] = chord["bassPc"]
    return span


def note_event(row: Mapping[str, Any], *, velocity: bool = True) -> dict[str, Any]:
    """A libcantus NoteEvent from a ``{pitch, start_ppq, length_ppq, velocity}`` row."""
    event = {
        "pitch": row["pitch"],
        "startBeat": row["start_ppq"],
        "durationBeat": row["length_ppq"],
    }
    if velocity:
        event["velocity"] = row["velocity"]
    return event


def sorted_events(events: Iterable[dict[str, Any]]) -> list[dict[str, Any]]:
    """NoteEvents ordered by start, then pitch."""
    return sorted(events, key=lambda e: (e["startBeat"], e["pitch"]))
