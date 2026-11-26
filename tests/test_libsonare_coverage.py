"""Every public libsonare name is reachable through a tool, an alias, a component, or a stated
exclusion.

``libsonare_coverage.json`` maps each public name (functions, classes, class methods,
records, enums and constants exported by ``libsonare``) to exactly one of:

- ``{"tool", "param", "value"?}``: the tool's input schema has ``param`` (and, when given,
  ``value`` among that parameter's enum / const values). An op is ``param="op"``.
- ``{"alias_of": name}``: another entry of the same capability (an array form, an ``Audio``
  method, a record the entry takes or returns); the target must itself be mapped.
- ``{"component_of": name}``: an internal building block of an operation the server exposes
  (a filterbank, a framing or unit helper, a parameter type the tool does not expose); no user
  task asks for it alone. Following ``alias_of`` / ``component_of`` must end at a tool entry.
- ``{"used_by": module}``: consumed inside the server rather than named by an argument (the
  error model, decoding, a measurement that only appears in a response); the module's source
  must reference the name.
- ``{"excluded": reason, "why": text}``: only the reasons in ``EXCLUSION_REASONS``.

Each failure class is its own case and lists the names, so a red run reads as a work list.
"""

from __future__ import annotations

import inspect
import json
from pathlib import Path
from typing import Any

import libsonare
import pytest

COVERAGE_PATH = Path(__file__).with_name("libsonare_coverage.json")

EXCLUSION_REASONS: dict[str, str] = {
    "unboundedSession": "a live, unbounded interaction that no single tool call can hold",
    "hostCallback": "a hook the host supplies; the server runs each call to completion",
    "engineCounter": "telemetry of a running engine",
    "handleLifecycle": "manages a native handle or live session state rather than doing work",
    "noCoreCapability": "the core only approximates it; the why names the approximation",
    "numericHelper": "a closed-form numeric conversion or lookup with no audio input or output",
    "offlineMidiTransform": "a bounded raw-event transform with no raw MIDI tool",
    "rawMidiEventConstructor": "builds one raw MIDI event of a kind no tool accepts",
}

FORMS = ("tool", "alias_of", "component_of", "used_by", "excluded")
OFFLINE_MIDI_TRANSFORMS = frozenset(
    {"midi_route_events", "midi_cc_learn", "midi_param_to_cc", "MidiRouteResult"}
)
RAW_MIDI_EVENT_CONSTRUCTORS = frozenset(
    {
        "midi_bank_program",
        "midi_cc",
        "midi_channel_pressure",
        "midi_pitch_bend",
        "midi_poly_pressure",
        "midi2_assignable_controller",
        "midi2_assignable_per_note_controller",
        "midi2_cc",
        "midi2_channel_pressure",
        "midi2_note_off",
        "midi2_note_on",
        "midi2_per_note_management",
        "midi2_per_note_pitch_bend",
        "midi2_pitch_bend",
        "midi2_poly_pressure",
        "midi2_program",
        "midi2_registered_controller",
        "midi2_registered_per_note_controller",
        "midi2_relative_assignable_controller",
        "midi2_relative_registered_controller",
    }
)

# Tools that are part of the surface but whose module may not exist yet.
PENDING_TOOLS = frozenset({"audio_device"})

# Project inherits most of its public methods from focused mixins. Keep the
# cross-cutting methods covered by the server visible to the surface check.
PROJECT_METHODS = frozenset(
    {
        "add_automation_lane",
        "analyze_tempo",
        "annotate_chords",
        "annotate_keys",
        "annotate_sections",
        "auto_tempo",
        "automation_lanes",
        "bounce",
        "clear_sound_font",
        "count_in_frames",
        "destination_instruments",
        "edit_automation_lane",
        "end_ppq",
        "key_annotations",
        "load_sound_font",
        "midi_events",
        "mixer_scene",
        "position_at_ppq",
        "remove_automation_lane",
        "section_annotations",
        "set_destination_instrument",
        "set_midi_events",
        "set_program",
        "set_mixer_scene",
        "set_source_audio",
        "set_track_route",
        "sound_font_manifest",
        "sound_font_preset_count",
        "time_signatures",
        "unresolved_sound_font_uris",
    }
)

REALTIME_ENGINE_METHODS = frozenset({"clear_midi_cc_bindings", "midi_cc_bindings"})


def public_surface() -> dict[str, str]:
    """Name -> kind for every public function, class, class method, record, enum and constant."""
    pub: dict[str, str] = {}
    names = getattr(libsonare, "__all__", None) or [
        n for n in dir(libsonare) if not n.startswith("_")
    ]
    for name in names:
        obj = getattr(libsonare, name, None)
        if obj is None:
            continue
        if inspect.isclass(obj):
            if not getattr(obj, "__module__", "").startswith("libsonare"):
                continue
            if hasattr(obj, "__members__"):
                pub[name] = "enum"
            elif hasattr(obj, "__dataclass_fields__"):
                pub[name] = "record"
            else:
                pub[name] = "class"
                for member, value in vars(obj).items():
                    if member.startswith("_"):
                        continue
                    if callable(value) or isinstance(value, (property, staticmethod, classmethod)):
                        pub[f"{name}.{member}"] = "method"
                selected = (
                    PROJECT_METHODS
                    if name == "Project"
                    else REALTIME_ENGINE_METHODS
                    if name == "RealtimeEngine"
                    else ()
                )
                for member in selected:
                    value = getattr(obj, member, None)
                    if callable(value) or isinstance(value, property):
                        pub[f"{name}.{member}"] = "method"
        elif callable(obj):
            pub[name] = "function"
        elif inspect.ismodule(obj):
            for member in dir(obj):
                if member.startswith("_"):
                    continue
                value = getattr(obj, member)
                if callable(value) and getattr(value, "__module__", "").startswith("libsonare"):
                    pub[f"{name}.{member}"] = "function"
        else:
            pub[name] = "constant"
    return pub


def load_coverage() -> dict[str, dict[str, Any]]:
    return json.loads(COVERAGE_PATH.read_text(encoding="utf-8"))


def _resolve(node: Any, defs: dict[str, Any], depth: int = 0) -> Any:
    while isinstance(node, dict) and "$ref" in node and depth < 16:
        node = defs.get(node["$ref"].rsplit("/", 1)[-1], {})
        depth += 1
    return node


def _values(node: Any, defs: dict[str, Any], depth: int = 0) -> set[Any]:
    """Enum / const values of a property schema, through refs, unions and array items."""
    out: set[Any] = set()
    node = _resolve(node, defs)
    if not isinstance(node, dict) or depth > 8:
        return out
    if "const" in node:
        out.add(node["const"])
    out.update(node.get("enum", ()))
    for key in ("anyOf", "oneOf", "allOf"):
        for sub in node.get(key, ()):
            out |= _values(sub, defs, depth + 1)
    if "items" in node:
        out |= _values(node["items"], defs, depth + 1)
    return out


def schema_params(schema: dict[str, Any]) -> dict[str, set[Any]]:
    """Every property name anywhere in the schema -> the enum / const values it can take."""
    defs = schema.get("$defs", {})
    found: dict[str, set[Any]] = {}

    def walk(node: Any, depth: int = 0) -> None:
        if depth > 24:
            return
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                for name, sub in props.items():
                    found.setdefault(name, set()).update(_values(sub, defs))
            for value in node.values():
                walk(value, depth + 1)
        elif isinstance(node, list):
            for item in node:
                walk(item, depth + 1)

    walk(schema)
    return found


@pytest.fixture(scope="module")
def coverage() -> dict[str, dict[str, Any]]:
    return load_coverage()


@pytest.fixture(scope="module")
def surface() -> dict[str, str]:
    return public_surface()


@pytest.fixture(scope="module")
def schemas() -> dict[str, dict[str, set[Any]]]:
    """Tool name -> parameter names and values from the server's tool schemas."""
    from libsonare_mcp import server

    return {tool.name: schema_params(server.input_schema(tool)) for tool in server.collect_tools()}


def _tool_entries(coverage: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    return {name: e for name, e in coverage.items() if "tool" in e}


def test_every_public_name_is_mapped(coverage, surface):
    unmapped = sorted(set(surface) - set(coverage))
    assert not unmapped, f"{len(unmapped)} public libsonare names have no entry: {unmapped}"


def test_no_stale_names(coverage, surface):
    stale = sorted(set(coverage) - set(surface))
    assert not stale, f"{len(stale)} entries name something libsonare no longer exports: {stale}"


def test_entries_have_one_valid_form(coverage):
    bad: list[str] = []
    for name, entry in coverage.items():
        forms = [k for k in FORMS if k in entry]
        extra = set(entry) - {*FORMS, "param", "value", "why"}
        if len(forms) != 1 or extra:
            bad.append(f"{name}: needs exactly one of {'/'.join(FORMS)}, no extras")
        elif "tool" in entry and not entry.get("param"):
            bad.append(f"{name}: a tool entry needs a param")
        elif "excluded" in entry and not str(entry.get("why", "")).strip():
            bad.append(f"{name}: an exclusion needs a why")
    assert not bad, f"{len(bad)} malformed entries: {bad}"


def test_exclusion_reasons_are_closed(coverage):
    bad = sorted(
        f"{name}: {e['excluded']!r}"
        for name, e in coverage.items()
        if "excluded" in e and e["excluded"] not in EXCLUSION_REASONS
    )
    assert not bad, f"reason must be one of {sorted(EXCLUSION_REASONS)}: {bad}"


def test_no_capability_excluded_for_effort(coverage):
    """The model-based exclusion carries the fixed explanation, nothing else does."""
    wrong = sorted(
        name
        for name, e in coverage.items()
        if e.get("excluded") == "noCoreCapability"
        and "NMF (decompose_stems)" not in e.get("why", "")
    )
    assert not wrong, f"noCoreCapability must explain the NMF approximation: {wrong}"


def test_tools_are_known(coverage):
    from libsonare_mcp.server import TOOL_ORDER

    known = set(TOOL_ORDER) | PENDING_TOOLS
    unknown = sorted(
        f"{name} -> {e['tool']}"
        for name, e in _tool_entries(coverage).items()
        if e["tool"] not in known
    )
    assert not unknown, f"entries point at tools that are not registered: {unknown}"


def test_offline_midi_transform_exclusions_are_scoped(coverage):
    actual = {
        name for name, entry in coverage.items() if entry.get("excluded") == "offlineMidiTransform"
    }
    assert actual == OFFLINE_MIDI_TRANSFORMS


def test_raw_midi_event_constructor_exclusions_are_scoped(coverage):
    actual = {
        name
        for name, entry in coverage.items()
        if entry.get("excluded") == "rawMidiEventConstructor"
    }
    assert actual == RAW_MIDI_EVENT_CONSTRUCTORS


def test_aliases_resolve_to_mapped_names(coverage):
    bad: list[str] = []
    for name, entry in coverage.items():
        if "alias_of" not in entry:
            continue
        seen = {name}
        target = entry["alias_of"]
        while True:
            if target not in coverage:
                bad.append(f"{name} -> {target} (not mapped)")
                break
            if target in seen:
                bad.append(f"{name} -> {target} (cycle)")
                break
            seen.add(target)
            nxt = coverage[target]
            if "alias_of" not in nxt:
                break
            target = nxt["alias_of"]
    assert not bad, f"{len(bad)} aliases do not end at a mapped entry: {sorted(bad)}"


def test_components_belong_to_a_tool_operation(coverage):
    bad: list[str] = []
    for name, entry in coverage.items():
        if "component_of" not in entry:
            continue
        seen = {name}
        target = entry["component_of"]
        while True:
            nxt = coverage.get(target)
            if nxt is None or target in seen:
                bad.append(f"{name} -> {target} ({'cycle' if nxt else 'not mapped'})")
                break
            if "tool" in nxt:
                break
            link = nxt.get("alias_of") or nxt.get("component_of")
            if link is None:
                bad.append(f"{name} -> {target} (not covered by a tool)")
                break
            seen.add(target)
            target = link
    assert not bad, f"{len(bad)} components do not end at a tool entry: {sorted(bad)}"


def test_used_by_modules_reference_the_name(coverage):
    import ast
    import importlib

    bad: list[str] = []
    for name, entry in sorted(coverage.items()):
        if "used_by" not in entry:
            continue
        module = importlib.import_module(entry["used_by"])
        tree = ast.parse(Path(inspect.getfile(module)).read_text())
        seen = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)}
        seen |= {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        seen |= {a.name for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) for a in n.names}
        if name.rsplit(".", 1)[-1] not in seen:
            bad.append(f"{name}: not referenced in {entry['used_by']}")
    assert not bad, f"{len(bad)} used_by entries are not used there: {bad}"


def _tools_in_matrix() -> list[str]:
    return sorted({e["tool"] for e in _tool_entries(load_coverage()).values()})


@pytest.mark.parametrize("tool", _tools_in_matrix())
def test_tool_schema_carries_mapped_params(tool, coverage, schemas):
    """Each mapped (param, value) is in the tool's schema; red names what a tool must still add."""
    entries = {n: e for n, e in _tool_entries(coverage).items() if e["tool"] == tool}
    if tool not in schemas:
        pytest.fail(f"{tool} has no input schema yet; it must serve: {sorted(entries)}")
    params = schemas[tool]
    missing: list[str] = []
    for name, entry in sorted(entries.items()):
        param, value = entry["param"], entry.get("value")
        if param not in params:
            missing.append(f"{name}: no param {param!r}")
        elif value is not None and value not in params[param]:
            missing.append(f"{name}: {param!r} lacks value {value!r}")
    assert not missing, f"{tool} is missing {len(missing)} mapped entries: {missing}"
