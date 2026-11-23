"""The theory_lookup tool over libcantus.

``theory_lookup`` calls one function of ``core.cantus_ops.exposed_ops`` with named arguments
and returns the library's result verbatim under ``result``. An omitted optional positional
argument is libcantus ``UNSET``; an explicit null is passed as null.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Iterable, Mapping
from typing import Any

import libcantus
from pydantic import Field

from ..core import cantus_ops, catalog, jobs
from ..core.errors import ToolError, suggest
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)

LOOKUP = "theory_lookup"


# --- theory_lookup ----------------------------------------------------------------------


class LookupArgs(DetailArgs):
    """Arguments of theory_lookup."""

    op: str = Field(
        min_length=1,
        max_length=100,
        description="libcantus function name, e.g. 'parse_chord_symbol' or "
        "'transpose_chord_symbol'; list them with music_catalog kind 'theoryOps'.",
    )
    args: dict[str, Any] = Field(
        default_factory=dict,
        description="Arguments by parameter name, as music_catalog kind 'theoryOps' lists "
        "them. An omitted optional parameter takes the library's own default; null is passed "
        f"as null. A variadic parameter takes a JSON array. A 'bars' value is at most "
        f"{cantus_ops.MAX_BARS}.",
    )


def _signature_text(op: str, signature: inspect.Signature) -> str:
    names = []
    for p in signature.parameters.values():
        if p.kind is p.VAR_POSITIONAL:
            names.append(f"{p.name}[]")
        else:
            names.append(p.name + ("" if p.default is p.empty else "?"))
    return f"{op}({', '.join(names)})"


def _did_you_mean(name: str, candidates: Iterable[str]) -> str:
    close = suggest(name, candidates)
    return f" (did you mean {', '.join(repr(c) for c in close)}?)" if close else ""


def _bad_args(tool: str, op: str, signature: inspect.Signature, what: str) -> ToolError:
    return ToolError(
        f"{tool}: {what}. Pass the arguments of {_signature_text(op, signature)} by name "
        "('?' marks an optional one)."
    )


def bind_arguments(
    tool: str, op: str, signature: inspect.Signature, given: Mapping[str, Any]
) -> tuple[list[Any], dict[str, Any]]:
    """Positional and keyword arguments of ``op`` from arguments given by name.

    An omitted optional positional parameter followed by a given one is sent as
    ``libcantus.UNSET``; trailing omitted ones are left out, and null stays null.
    """
    params = signature.parameters
    unknown = [k for k in given if k not in params]
    if unknown:
        hints = [f"{k!r}" + _did_you_mean(k, params) for k in unknown]
        raise _bad_args(tool, op, signature, f"{op} has no parameter {', '.join(hints)}")
    positional: list[Any] = []
    keywords: dict[str, Any] = {}
    gap = 0
    missing: list[str] = []
    for p in params.values():
        if p.kind is p.VAR_POSITIONAL:
            if p.name in given:
                values = given[p.name]
                if not isinstance(values, list):
                    raise _bad_args(tool, op, signature, f"{p.name} must be a JSON array")
                positional += [libcantus.UNSET] * gap + values
                gap = 0
        elif p.kind is p.KEYWORD_ONLY:
            if p.name in given:
                keywords[p.name] = given[p.name]
            elif p.default is p.empty:
                missing.append(p.name)
        elif p.name in given:
            positional += [libcantus.UNSET] * gap + [given[p.name]]
            gap = 0
        elif p.default is p.empty:
            missing.append(p.name)
        else:
            gap += 1
    if missing:
        raise _bad_args(tool, op, signature, f"{op} needs {', '.join(missing)}")
    try:
        signature.bind(*positional, **keywords)
    except TypeError as exc:
        raise _bad_args(tool, op, signature, f"the arguments do not fit {op}: {exc}") from exc
    return positional, keywords


def _resolve_op(tool: str, op: str) -> tuple[Callable[..., Any], inspect.Signature]:
    if op in cantus_ops.EXCLUDED:
        raise ToolError(
            f"{tool}: op '{op}' cannot be called through theory_lookup: "
            f"{cantus_ops.EXCLUDED[op]}. Use theory_analyze or theory_check for the analyses "
            "that need it."
        )
    exposed = cantus_ops.exposed_ops()
    catalog.require_name(tool, "op", op, list(exposed))
    return cantus_ops.public_functions()[op], exposed[op]


def _result_summary(op: str, result: Any) -> str:
    if result is None:
        return f"{op} returned null (undetermined)."
    if isinstance(result, list):
        return f"{op} returned a list of {len(result)} item(s)."
    if isinstance(result, dict):
        return f"{op} returned an object with {len(result)} field(s)."
    return f"{op} returned {result!r}."[:200]


def _check_bars(tool: str, given: Mapping[str, Any]) -> None:
    """Refuse a ``bars`` value above the cap, as an argument or inside an options object."""
    for name, value in given.items():
        found = {name: value} if name == "bars" else {}
        if isinstance(value, Mapping) and "bars" in value:
            found = {f"{name}.bars": value["bars"]}
        for path, bars in found.items():
            if isinstance(bars, int | float) and bars > cantus_ops.MAX_BARS:
                raise ToolError(
                    f"{tool}: args.{path} is {bars}. Ask for at most {cantus_ops.MAX_BARS} bars."
                )


async def _lookup(args: LookupArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = "theory"
    fn, signature = _resolve_op(ctx.tool, args.op)
    _check_bars(ctx.tool, args.args)
    positional, keywords = bind_arguments(ctx.tool, args.op, signature, args.args)
    result = await jobs.run_blocking(lambda: fn(*positional, **keywords), ctx=ctx)
    data: dict[str, Any] = {
        "summary": _result_summary(args.op, result),
        "op": args.op,
        "result": result,
    }
    if args.detail == "full":
        data["signature"] = cantus_ops.describe(args.op)["parameters"]
    return ToolResult(data)


def _lookup_probe(fx: Fixtures) -> dict[str, Any]:
    return {"op": "progressions", "args": {}}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=LOOKUP,
            title="Call a libcantus theory function",
            description=(
                "Calls one libcantus music-theory function by its Python name with arguments "
                "by parameter name and returns the library's result unchanged under 'result' "
                "(libcantus's own camelCase keys). Covers chord and key parsing and spelling, "
                "scales, intervals, Roman numerals, chord scales, substitutions, key "
                "relations, transposition, note, MIDI and frequency conversion, instrument "
                "ranges, tempo and duration math, and generators that take plain data. List "
                "the functions and their parameters with music_catalog kind 'theoryOps'. "
                "Functions that need handles, callbacks or model instances are refused; use "
                "theory_analyze, theory_check or midi_compose for those. Example: "
                '{"op": "transpose_chord_symbol", "args": {"text": "Am7", "semitones": 2}}.'
            ),
            input_model=LookupArgs,
            handler=_lookup,
            read_only=True,
            truncatable=("result",),
            budget_probe=_lookup_probe,
        ),
    ]
