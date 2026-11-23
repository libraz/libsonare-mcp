"""Tool-level errors and the translation of every failure into a fix-it message.

Every failure a tool call can hit ends up as one string of the form
``<tool>: <what is wrong>. <how to fix it>`` and is returned as an ``isError``
result, never as a JSON-RPC error. Library exceptions are classified by type and error
code only; the library's own message is carried through verbatim and never parsed.
"""

from __future__ import annotations

import difflib
import json
import math
import os
import re
import shutil
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import libcantus
import libsonare
from pydantic import ValidationError


class ToolError(Exception):
    """A failure whose message already says what is wrong and how to fix it."""


def env_number(
    name: str,
    default: float,
    *,
    minimum: float,
    integer: bool = False,
    open_bound: bool = False,
) -> float:
    """Read a finite number from environment variable ``name`` (``default`` when unset).

    The value must be at least ``minimum`` (above it when ``open_bound``) and, with
    ``integer``, a whole number; anything else raises a ``ToolError`` naming the variable.
    """
    raw = os.environ.get(name)
    if raw is None:
        return default
    kind = "a whole number" if integer else "a number"
    bound = f"{'above' if open_bound else 'at least'} {minimum:g}"
    fix = f"Set {name} to {kind} {bound}, or unset it."
    try:
        value = float(raw)
    except ValueError:
        raise ToolError(f"{name}: {raw!r} is not {kind}. {fix}") from None
    below = value <= minimum if open_bound else value < minimum
    if not math.isfinite(value) or below or (integer and not value.is_integer()):
        raise ToolError(f"{name}: {raw!r} is not {kind} {bound}. {fix}")
    return value


# A name's words: split at '_', '.', '-' and lowerCamel humps.
_WORD_BREAK = re.compile(r"[_.\-]|(?<=[a-z0-9])(?=[A-Z])")
# Beyond this many names sharing the first word, the family is too broad to list.
MAX_RELATED = 16


def suggest(name: str, candidates: Iterable[str], n: int = 3) -> list[str]:
    """Return up to ``n`` candidate names close to ``name``."""
    return difflib.get_close_matches(name, sorted(set(candidates)), n=n, cutoff=0.5)


def _first_word(name: str) -> str:
    return _WORD_BREAK.split(name, maxsplit=1)[0].lower()


def unknown_name_message(kind: str, name: str, candidates: Iterable[str]) -> str:
    """Message for an unknown key or identifier, with the closest valid names.

    Names that start with the same word follow the close matches, since spelling alone
    misses a synonym (``chord_notes`` is ``chord_pitch_classes``).
    """
    pool = sorted(set(candidates))
    close = suggest(name, pool)
    head = _first_word(name)
    related = [c for c in pool if c not in close and len(head) >= 3 and _first_word(c) == head]
    if len(related) > MAX_RELATED:
        related = []
    text = f"unknown {kind} '{name}'"
    if close:
        text += f"; did you mean {', '.join(repr(c) for c in close)}?"
    if related:
        lead = " Other names" if close else "; names"
        text += f"{lead} starting with '{head}': {', '.join(repr(c) for c in related)}"
    if not close and not related:
        shown = ", ".join(pool[:20]) + (f" and {len(pool) - 20} more" if len(pool) > 20 else "")
        text += f"; valid names: {shown}"
    return text


def unknown_name_sentence(kind: str, name: str, candidates: Iterable[str]) -> str:
    """``unknown_name_message`` as a finished sentence."""
    text = unknown_name_message(kind, name, candidates)
    return text if text.endswith("?") else text + "."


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


INTERNAL_FIX = "Retrying this call will not help; report the arguments and this message."
_ARGUMENT_FIX = "Change the argument it names"
_MAX_ARGUMENTS_CHARS = 400


def _invalid_format_fix() -> str:
    if shutil.which("ffmpeg") is None:
        return "Install ffmpeg to read more formats, or convert the file to WAV or FLAC."
    return "Re-export the file as WAV or FLAC; ffmpeg is available but did not read it either."


# What went wrong and how to fix it, for every libsonare error code.
_SONARE_HINTS: dict[libsonare.ErrorCode, tuple[str, str | Callable[[], str]]] = {
    libsonare.ErrorCode.OK: ("libsonare reported a failure without an error code", INTERNAL_FIX),
    libsonare.ErrorCode.FILE_NOT_FOUND: (
        "libsonare could not find the file",
        "Check that the path exists and is readable.",
    ),
    libsonare.ErrorCode.INVALID_FORMAT: (
        "libsonare does not read this file format",
        _invalid_format_fix,
    ),
    libsonare.ErrorCode.DECODE_FAILED: (
        "libsonare could not decode the file",
        "The file is corrupt or empty; re-export it from its source.",
    ),
    libsonare.ErrorCode.INVALID_PARAMETER: (
        "libsonare refused a value",
        f"{_ARGUMENT_FIX}; if it names none of this tool's arguments, it was computed "
        "from the arguments received.",
    ),
    libsonare.ErrorCode.OUT_OF_MEMORY: (
        "libsonare ran out of memory",
        "Use a shorter range (start_sec / end_sec) or fewer tracks.",
    ),
    libsonare.ErrorCode.NOT_SUPPORTED: (
        "this libsonare build does not provide the feature",
        "Call music_capabilities to see what this build offers.",
    ),
    libsonare.ErrorCode.INVALID_STATE: (
        "libsonare refused the call in its current state",
        INTERNAL_FIX,
    ),
    libsonare.ErrorCode.CANCELLED: (
        "the operation was canceled",
        "Call again if the result is still needed.",
    ),
    libsonare.ErrorCode.ENCODE_FAILED: (
        "libsonare could not encode the output",
        "Choose another output format, such as wav or flac.",
    ),
    libsonare.ErrorCode.ABI_MISMATCH: (
        "libsonare's native library does not match its Python package",
        "Reinstall libsonare so both come from the same release.",
    ),
    libsonare.ErrorCode.STALE_RESULT: (
        "libsonare returned a result that is no longer valid",
        INTERNAL_FIX,
    ),
    libsonare.ErrorCode.UNKNOWN: ("libsonare reported an unknown error", INTERNAL_FIX),
}

# What went wrong and how to fix it, for every libcantus error code.
_CANTUS_HINTS: dict[libcantus.ErrorCode, tuple[str, str]] = {
    libcantus.ErrorCode.INVALID_INPUT: (
        "libcantus rejected an input",
        f"{_ARGUMENT_FIX}.",
    ),
    libcantus.ErrorCode.NO_SOLUTION: (
        "the request is valid but libcantus found no solution",
        "Relax the constraints or change the input, then call again.",
    ),
    libcantus.ErrorCode.BUDGET_EXCEEDED: (
        "the request exceeds libcantus's generation budget",
        "Shorten the input or ask for less.",
    ),
    libcantus.ErrorCode.HOST_TYPE_ERROR: (
        "libcantus received an argument of the wrong type",
        "Pass the types the operation's signature lists.",
    ),
    libcantus.ErrorCode.UNKNOWN_OP: (
        "libcantus does not know the requested operation",
        "Check the operation name against theory_lookup.",
    ),
    libcantus.ErrorCode.BAD_REQUEST: (
        "libcantus could not read the request",
        "Check the arguments against the operation's signature.",
    ),
    libcantus.ErrorCode.CALLBACK_FAILED: ("a callback passed to libcantus failed", INTERNAL_FIX),
    libcantus.ErrorCode.RELEASED_HANDLE: ("libcantus was given a released handle", INTERNAL_FIX),
    libcantus.ErrorCode.INTERNAL: ("libcantus failed internally", INTERNAL_FIX),
}


def _compact(args: Mapping[str, Any] | None) -> str:
    text = json.dumps(dict(args or {}), ensure_ascii=False, separators=(",", ":"), default=str)
    return text if len(text) <= _MAX_ARGUMENTS_CHARS else text[: _MAX_ARGUMENTS_CHARS - 3] + "..."


def _sentence(text: str) -> str:
    return text.strip().rstrip(".")


def _from_libsonare_frame(exc: BaseException) -> bool:
    """Whether the innermost frame of ``exc``'s traceback is code of the libsonare package."""
    tb = exc.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    module = tb.tb_frame.f_globals.get("__name__", "")
    return isinstance(module, str) and (module == "libsonare" or module.startswith("libsonare."))


def _refused_value(
    tool: str,
    exc: BaseException,
    args: Mapping[str, Any] | None,
    conversions: Mapping[str, str] | None,
    fix: str | None,
) -> str:
    text = f"{tool}: libsonare refused a value: {_sentence(str(exc))}. "
    if fix is None:
        text += (
            f"{_ARGUMENT_FIX}; if it names none of this tool's arguments, it was computed from: "
            f"{_compact(args)}."
        )
    else:
        text += f"{_sentence(fix)}." + (f" Arguments: {_compact(args)}." if args else "")
    if conversions:
        pairs = ", ".join(f"{ours}\u2192{core}" for ours, core in conversions.items())
        text += f"\nConverted arguments: {pairs}"
    return text


def library_message(
    tool: str,
    exc: BaseException,
    args: Mapping[str, Any] | None = None,
    conversions: Mapping[str, str] | None = None,
    fix: str | None = None,
) -> str:
    """Translate a libsonare or libcantus exception into the fix-it message format.

    ``tool`` opens the message: the tool name, or the tool and the part of the call that
    failed. ``conversions`` maps this tool's arguments to the core keyword they are
    converted into (for example ``tempo_bpm`` to ``bpm``); it is listed on argument errors.
    ``fix`` replaces the advice chosen by error code, for a site that knows what the caller
    can change.
    """
    if isinstance(exc, libsonare.SonareValueError) or (
        isinstance(exc, TypeError) and _from_libsonare_frame(exc)
    ):
        return _refused_value(tool, exc, args, conversions, fix)
    if isinstance(exc, libsonare.SonareError):
        if exc.code is libsonare.ErrorCode.INVALID_PARAMETER:
            return _refused_value(tool, exc, args, conversions, fix)
        what, advice = _SONARE_HINTS.get(exc.code, _SONARE_HINTS[libsonare.ErrorCode.UNKNOWN])
        advice = advice() if callable(advice) else advice
        return f"{tool}: {what}: {_sentence(str(exc))}. {fix or advice}"
    if isinstance(exc, libcantus.CantusError):
        what, advice = _CANTUS_HINTS.get(exc.code, _CANTUS_HINTS[libcantus.ErrorCode.INTERNAL])
        at = getattr(exc, "at", None)
        where = f" at index {at}" if isinstance(at, int) else ""
        return f"{tool}: {what}{where}: {_sentence(str(exc))}. {fix or advice}"
    return f"{tool}: internal error ({type(exc).__name__}: {_sentence(str(exc))}). {INTERNAL_FIX}"


def is_library_error(exc: BaseException) -> bool:
    """Whether ``exc`` is a libsonare or libcantus failure, decided by type alone."""
    if isinstance(exc, libsonare.SonareError | libcantus.CantusError):
        return True
    return isinstance(exc, TypeError) and _from_libsonare_frame(exc)


def canceled(tool: str) -> ToolError:
    """The error a canceled call's abandoned work stops with."""
    return ToolError(
        f"{tool}: the call was canceled; nothing was written. Call it again to run it."
    )


def not_supported(tool: str, what: str, entry: str) -> ToolError:
    """The error for a feature whose libsonare entry point this libsonare does not have."""
    return ToolError(
        f"{tool}: {what} needs libsonare {entry}, which this libsonare does not provide. "
        "Update libsonare."
    )
