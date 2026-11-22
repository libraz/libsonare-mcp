"""The libcantus functions theory_lookup may call, and the ones it may not.

A public function is a name in ``libcantus.__all__`` whose value is a plain function.
Every public function is either exposed or listed in ``EXCLUDED`` with the reason it
cannot be called through JSON arguments (a validation helper, a handle, a model instance
or callback, or library introspection). The classification is data, so a function added
to libcantus fails the coverage test until it is placed on one side.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable
from typing import Any

import libcantus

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


def public_functions() -> dict[str, Callable[..., Any]]:
    """Every public libcantus function by name."""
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
