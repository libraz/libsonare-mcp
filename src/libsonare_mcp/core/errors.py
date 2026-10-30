"""Tool-level errors and the translation of every failure into a fix-it message.

Every failure a tool call can hit ends up as one string of the form
``<tool>: <what is wrong> (<values>). <how to fix it>`` and is returned as an
``isError`` result, never as a JSON-RPC error. Library exceptions are matched by
attribute rather than by import so a missing native library cannot break this module.
"""

from __future__ import annotations

import difflib
import json
from collections.abc import Iterable, Mapping
from typing import Any

from pydantic import ValidationError


class ToolError(Exception):
    """A failure whose message already says what is wrong and how to fix it."""


def suggest(name: str, candidates: Iterable[str], n: int = 3) -> list[str]:
    """Return up to ``n`` candidate names close to ``name``."""
    return difflib.get_close_matches(name, sorted(set(candidates)), n=n, cutoff=0.5)


def unknown_name_message(kind: str, name: str, candidates: Iterable[str]) -> str:
    """Message for an unknown key or identifier, with the closest valid names."""
    pool = sorted(set(candidates))
    close = suggest(name, pool)
    if close:
        return f"unknown {kind} '{name}'; did you mean {', '.join(repr(c) for c in close)}?"
    shown = ", ".join(pool[:20]) + (", ..." if len(pool) > 20 else "")
    return f"unknown {kind} '{name}'; valid names: {shown}"


def schema_property_names(schema: Mapping[str, Any]) -> set[str]:
    """Collect every property name declared anywhere in a JSON schema."""
    names: set[str] = set()

    def walk(node: Any) -> None:
        if isinstance(node, dict):
            props = node.get("properties")
            if isinstance(props, dict):
                names.update(props)
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    walk(schema)
    return names


def _loc(loc: tuple[Any, ...]) -> str:
    return ".".join(str(part) for part in loc) or "(arguments)"


def _short(value: Any) -> str:
    try:
        text = json.dumps(value, ensure_ascii=False, allow_nan=True)
    except (TypeError, ValueError):
        text = repr(value)
    return text if len(text) <= 80 else text[:77] + "..."


def validation_message(tool: str, err: ValidationError, known: Iterable[str]) -> str:
    """Translate a pydantic validation failure into the fix-it message format."""
    known = set(known)
    parts: list[str] = []
    for item in err.errors(include_url=False):
        loc = tuple(item.get("loc", ()))
        kind = item.get("type", "")
        if kind == "extra_forbidden" and loc:
            parts.append(f"{_loc(loc)}: " + unknown_name_message("argument", str(loc[-1]), known))
        elif kind == "missing":
            parts.append(f"{_loc(loc)}: required argument is missing")
        else:
            msg = item.get("msg", "invalid value")
            parts.append(f"{_loc(loc)}: {msg} (received: {_short(item.get('input'))})")
    detail = "; ".join(parts[:8])
    if len(parts) > 8:
        detail += f"; and {len(parts) - 8} more"
    return f"{tool}: invalid arguments: {detail}. Fix the listed arguments and call again."


_SONARE_HINTS = {
    "FileNotFound": "the file does not exist; check the path",
    "InvalidFormat": "the file is not in a readable audio format",
    "DecodeFailed": "the file could not be decoded; it may be empty or corrupt",
    "OutOfMemory": "the input is too large; pass a shorter 'range'",
    "NotSupported": "this libsonare build does not include the feature",
    "Cancelled": "the operation was cancelled",
    "EncodeFailed": "encoding the output failed; try another output format",
    "AbiMismatch": "libsonare's native library does not match its Python package; reinstall it",
}

_CANTUS_HINTS = {
    "INVALID_INPUT": "an input was rejected by libcantus",
    "NO_SOLUTION": "the request is valid but has no solution",
    "BUDGET_EXCEEDED": "the request exceeds the generation budget; shorten the input",
}


def library_message(tool: str, exc: BaseException, args: Mapping[str, Any] | None = None) -> str:
    """Translate a libsonare or libcantus exception into the fix-it message format."""
    received = f" Arguments received: {_short(dict(args))}." if args else ""
    code_name = getattr(exc, "code_name", None)
    if isinstance(code_name, str):
        if code_name == "InvalidParameter":
            return (
                f"{tool}: libsonare rejected a parameter ({exc}).{received} "
                "Check the values against music_catalog and the tool description."
            )
        hint = _SONARE_HINTS.get(code_name, "libsonare reported an error")
        return f"{tool}: {hint} ({code_name}: {exc}).{received}"
    code = getattr(exc, "code", None)
    name = getattr(code, "name", None)
    if isinstance(name, str) and type(exc).__module__.startswith("libcantus"):
        hint = _CANTUS_HINTS.get(name, "libcantus reported an error")
        at = getattr(exc, "at", None)
        where = f" at index {at}" if at is not None else ""
        return f"{tool}: {hint}{where}: {exc}.{received}"
    return f"{tool}: internal error ({type(exc).__name__}: {exc}).{received}"


def is_library_error(exc: BaseException) -> bool:
    """Whether ``exc`` comes from libsonare or libcantus."""
    module = type(exc).__module__
    return module.startswith("libsonare") or module.startswith("libcantus")
