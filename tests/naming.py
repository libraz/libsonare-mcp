"""The naming rules every tool's input schema and response keys follow.

- N1: property names and response keys are snake_case.
- N2: a numeric property or response key ends in a unit suffix, or is a listed unit-less
  name: the global list below, a numeric keyword of an installed libsonare entry, or the
  tool module's ``NAMING_ALLOW``. A bare unit (``ppq``, ``bpm``, ``db``) is never a name.
- N4: closed-set string tokens (``enum``/``const``) are lowerCamel.
- N5: no ``-1`` or ``''`` default; a ``0`` default needs ``minimum <= 0`` and a description
  that does not call 0 "unset", "auto", "default" or "not given".
- N6: times are numbers; no schema mentions or patterns an ``m:ss`` string.

Library data passed through unchanged is exempt: ``theory_lookup``'s ``op`` values from N4,
and the response subtrees in ``OPAQUE_SUBTREES`` from N1/N2. Each checker returns violation
strings, empty when the input conforms.
"""

from __future__ import annotations

import inspect
import re
from collections.abc import Iterable, Mapping
from functools import cache
from typing import Any

import libsonare

UNIT_SUFFIXES = (
    "_sec",
    "_ms",
    "_hz",
    "_db",
    "_dbfs",
    "_dbtp",
    "_lufs",
    "_lu",
    "_cents",
    "_semitones",
    "_ppq",
    "_bpm",
    "_samples",
    "_frames",
    "_m",
)
BARE_UNITS = frozenset(s[1:] for s in UNIT_SUFFIXES)
UNITLESS = frozenset(
    {
        "limit",
        "offset",
        "seed",
        "pitch",
        "velocity",
        "program",
        "channel",
        "pan",
        "numerator",
        "denominator",
        "track",
        "clip",
        "source",
        "lane",
        "op",
        "op_index",
        "part",
        "id",
    }
)
UNITLESS_PREFIXES = ("n_",)
UNITLESS_SUFFIXES = ("_count", "_ratio", "_index", "_pc", "_msb", "_lsb")
# Keys core.response adds to every paged or truncated list.
RESPONSE_PAGING = frozenset({"total", "returned", "next_offset"})

LOOKUP_TOOL = "theory_lookup"
# (tool, response key path) whose subtree is a library's own data with its own key style.
OPAQUE_SUBTREES = frozenset(
    {
        (LOOKUP_TOOL, ("result",)),
        ("music_catalog", ("entry", "document")),
    }
)

_SNAKE = re.compile(r"^[a-z][a-z0-9]*(_[a-z0-9]+)*$")
_LOWER_CAMEL = re.compile(r"^[a-z][a-zA-Z0-9]*$")
_NUMERIC_ANNOTATION = re.compile(r"\b(int|float)\b")
_UNSET_WORDS = re.compile(r"\b(unset|auto|default|not given)\b", re.IGNORECASE)
# "default 0" states the value; only a 0 described as unset/auto/default is a sentinel.
_STATED_ZERO_DEFAULT = re.compile(r"\bdefaults?(\s+is|\s+to|:)?\s+0(\.0+)?\b", re.IGNORECASE)
_CLOCK_TEXT = re.compile(r"\b(h:)?m{1,2}:ss\b", re.IGNORECASE)
_NUMERIC_TYPES = frozenset({"number", "integer"})


def _signatures() -> Iterable[inspect.Signature]:
    seen: set[int] = set()
    namespaces: list[Any] = [libsonare]
    namespaces += [
        v
        for k, v in vars(libsonare).items()
        if inspect.ismodule(v) and not k.startswith("_") and v.__name__.startswith("libsonare")
    ]
    for namespace in namespaces:
        for name, value in vars(namespace).items():
            if name.startswith("_") or id(value) in seen:
                continue
            seen.add(id(value))
            members: list[Any] = [value]
            if inspect.isclass(value):
                members += [
                    getattr(value, m)
                    for m, raw in vars(value).items()
                    if not m.startswith("_") and callable(getattr(raw, "__func__", raw))
                ]
            for member in members:
                if not callable(member):
                    continue
                try:
                    yield inspect.signature(member)
                except (TypeError, ValueError):
                    continue


@cache
def core_keywords() -> frozenset[str]:
    """Numeric (or unannotated) keyword names of the installed libsonare entries."""
    names: set[str] = set()
    for signature in _signatures():
        for param in signature.parameters.values():
            if param.kind in (param.VAR_POSITIONAL, param.VAR_KEYWORD, param.POSITIONAL_ONLY):
                continue
            annotation = param.annotation
            if annotation is param.empty or _NUMERIC_ANNOTATION.search(str(annotation)):
                names.add(param.name)
    return frozenset(names - BARE_UNITS - {"self", "cls"})


def _unit_name_problem(name: str, allow: Mapping[str, str], *, response: bool) -> str | None:
    """Why ``name`` is not an N2-conforming numeric name, or None when it is."""
    if name in BARE_UNITS:
        return f"N2 bare unit name {name!r}; prefix the quantity it measures, as in 'position_ppq'"
    if any(name.endswith(s) and len(name) > len(s) for s in UNIT_SUFFIXES):
        return None
    if (
        name in UNITLESS
        or name.startswith(UNITLESS_PREFIXES)
        or name.endswith(UNITLESS_SUFFIXES)
        or name in allow
        or name in core_keywords()
        or (response and name in RESPONSE_PAGING)
    ):
        return None
    return (
        f"N2 numeric {name!r} has no unit suffix ({', '.join(UNIT_SUFFIXES)}) and is not "
        "allowlisted; rename it or add it to the module's NAMING_ALLOW with a reason"
    )


def _deref(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> Mapping[str, Any]:
    ref = schema.get("$ref")
    if not isinstance(ref, str):
        return schema
    target = defs.get(ref.rsplit("/", 1)[-1], {})
    return {**target, **{k: v for k, v in schema.items() if k != "$ref"}}


def _variants(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> list[Mapping[str, Any]]:
    """``schema`` and, recursively, each of its anyOf/oneOf/allOf variants, dereferenced."""
    out = [_deref(schema, defs)]
    for key in ("anyOf", "oneOf", "allOf"):
        for variant in out[0].get(key, []):
            out += _variants(variant, defs)
    return out


def _types(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> set[str]:
    types: set[str] = set()
    for variant in _variants(schema, defs):
        declared = variant.get("type")
        if isinstance(declared, str):
            types.add(declared)
        elif isinstance(declared, list):
            types.update(t for t in declared if isinstance(t, str))
    return types


def _tokens(schema: Mapping[str, Any], defs: Mapping[str, Any]) -> list[Any]:
    tokens: list[Any] = []
    for variant in _variants(schema, defs):
        tokens += list(variant.get("enum", []))
        if "const" in variant:
            tokens.append(variant["const"])
    return tokens


def _is_number(value: Any) -> bool:
    return isinstance(value, int | float) and not isinstance(value, bool)


def _property_problems(
    tool: str, name: str, prop: Mapping[str, Any], defs: Mapping[str, Any], allow: Mapping[str, str]
) -> list[str]:
    problems: list[str] = []
    if not _SNAKE.match(name):
        problems.append(f"N1 property {name!r} is not snake_case")
    if _types(prop, defs) & _NUMERIC_TYPES:
        problem = _unit_name_problem(name, allow, response=False)
        if problem:
            problems.append(problem)
    if not (tool == LOOKUP_TOOL and name == "op"):
        for token in _tokens(prop, defs):
            if isinstance(token, str) and not _LOWER_CAMEL.match(token):
                problems.append(f"N4 property {name!r} token {token!r} is not lowerCamel")
    resolved = _deref(prop, defs)
    if "default" in resolved:
        default = resolved["default"]
        if default == "" or (_is_number(default) and default == -1):
            problems.append(f"N5 property {name!r} defaults to {default!r}; omit it or use null")
        elif _is_number(default) and default == 0:
            minima = [v["minimum"] for v in _variants(prop, defs) if _is_number(v.get("minimum"))]
            if not minima or min(minima) > 0:
                problems.append(f"N5 property {name!r} defaults to 0 without a minimum <= 0")
            description = _STATED_ZERO_DEFAULT.sub("", str(resolved.get("description", "")))
            if _UNSET_WORDS.search(description):
                problems.append(
                    f"N5 property {name!r} defaults to 0 but its description calls that "
                    "unset/auto/default; make the property optional (null) instead"
                )
    for variant in _variants(prop, defs):
        text = f"{variant.get('description', '')} {variant.get('pattern', '')}"
        if _CLOCK_TEXT.search(text):
            problems.append(f"N6 property {name!r} mentions an 'm:ss' time string")
            break
    return problems


def check_input_schema(
    tool: str, schema: Mapping[str, Any], allow: Mapping[str, str] | None = None
) -> list[str]:
    """N1, N2, N4, N5 and N6 violations of one tool's input JSON schema."""
    allow = allow or {}
    defs: Mapping[str, Any] = schema.get("$defs", {})
    problems: dict[str, None] = {}
    visited: set[str] = set()

    def walk(node: Mapping[str, Any], where: str) -> None:
        ref = node.get("$ref")
        if isinstance(ref, str):
            if ref in visited:
                return
            visited.add(ref)
        node = _deref(node, defs)
        for name, prop in node.get("properties", {}).items():
            for problem in _property_problems(tool, name, prop, defs, allow):
                problems[f"{tool}: {where}.{name}: {problem}"] = None
            walk(prop, f"{where}.{name}")
        for key in ("items", "additionalProperties"):
            if isinstance(node.get(key), dict):
                walk(node[key], f"{where}[]")
        for key in ("anyOf", "oneOf", "allOf"):
            for variant in node.get(key, []):
                walk(variant, where)

    walk(schema, "$")
    return list(problems)


def check_response(tool: str, data: Any, allow: Mapping[str, str] | None = None) -> list[str]:
    """N1 and N2 violations of the keys of one parsed tool response."""
    allow = allow or {}
    problems: dict[str, None] = {}

    def walk(value: Any, where: str, keys: tuple[str, ...]) -> None:
        if isinstance(value, list):
            for item in value:
                walk(item, f"{where}[]", keys)
            return
        if not isinstance(value, dict):
            return
        for key, item in value.items():
            if (tool, (*keys, key)) in OPAQUE_SUBTREES:
                continue
            if not isinstance(key, str) or not _SNAKE.match(key):
                problems[f"{tool}: response {where}.{key}: N1 key is not snake_case"] = None
            elif _is_number(item):
                problem = _unit_name_problem(key, allow, response=True)
                if problem:
                    problems[f"{tool}: response {where}.{key}: {problem}"] = None
            walk(item, f"{where}.{key}", (*keys, str(key)))

    walk(data, "$", ())
    return list(problems)
