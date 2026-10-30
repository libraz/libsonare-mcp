"""The MCP server: tool registry, listing, validation and error folding.

Tools are listed in ``TOOL_ORDER``. Every call is validated against the tool's strict
pydantic model, run, budgeted, and returned as one JSON text block plus an optional PNG.
Every failure, including unexpected exceptions, becomes an ``isError`` result with a
message that says how to fix the call; nothing escapes as a JSON-RPC error.
"""

from __future__ import annotations

import base64
import json
import logging
import sys
from collections.abc import Iterable, Sequence
from typing import Any

import anyio
from mcp import types
from mcp.server.lowlevel import Server
from mcp.server.stdio import stdio_server
from pydantic import ValidationError

from . import __version__
from .core import paths, response
from .core.errors import (
    ToolError,
    is_library_error,
    library_message,
    schema_property_names,
    unknown_name_message,
    validation_message,
)
from .core.schema import ToolContext, ToolDef
from .tools import (
    analysis,
    compose,
    diagnostics,
    dsp,
    editing,
    meta,
    midi,
    perception,
    playback,
    theory,
    vocal,
)

log = logging.getLogger("libsonare_mcp")

SERVER_NAME = "libsonare-mcp"

TOOL_ORDER: tuple[str, ...] = (
    "music_capabilities",
    "music_catalog",
    "audio_info",
    "audio_analyze",
    "audio_loudness",
    "audio_pitch",
    "audio_features",
    "audio_compare",
    "audio_diagnose",
    "audio_acoustics",
    "audio_visualize",
    "midi_visualize",
    "audio_edit",
    "audio_split",
    "audio_generate",
    "audio_process",
    "audio_master",
    "audio_repair",
    "audio_mix",
    "audio_separate",
    "audio_vocal",
    "audio_transcribe",
    "audio_play",
    "midi_read",
    "midi_write",
    "midi_edit",
    "midi_render",
    "theory_analyze",
    "theory_lookup",
    "theory_check",
    "midi_compose",
    "theory_call",
)

TOOL_MODULES = (
    meta,
    analysis,
    diagnostics,
    perception,
    editing,
    dsp,
    vocal,
    playback,
    midi,
    theory,
    compose,
)

# Tools whose effect leaves the filesystem (audio_play drives the speakers).
OPEN_WORLD_TOOLS = frozenset({"audio_play"})

INSTRUCTIONS = """\
libsonare-mcp measures, edits, generates and explains music: audio files (analysis, \
loudness, DSP, mastering, repair, mixing, transcription) and symbolic music (MIDI files, \
score JSON, music theory, generation).

Tool families: music_* (capabilities and catalogs), audio_* (audio files), midi_* (MIDI \
files, score JSON, generation), theory_* (theory lookup, analysis and checks).

Start with audio_info or audio_analyze for an audio file and midi_read for a MIDI file. \
Before audio_process, audio_master or audio_repair, look up processor, preset and \
parameter names with music_catalog.

Time units: audio times are seconds (a number, or 'm:ss' / 'm:ss.fff' / 'h:mm:ss') in \
arguments named range, start, end, times. Symbolic music times are quarter-note beats in \
arguments named with _beat / _beats (range_beats, start_beat). Times outside a file are \
rejected, never clamped.

Files: tools take file paths and write new files. Outputs go to $SONARE_MCP_OUTPUT_DIR, \
else ./sonare-out/ under the server's working directory, else ~/Music/libsonare-mcp/. \
Existing files are never replaced unless overwrite: true. Every writing tool accepts \
dry_run: true to report what it would do without writing.

You cannot hear audio. Judge it from the numbers and images these tools return \
(audio_visualize, midi_visualize), and let the user listen with audio_play or by \
opening the output path. Estimates (tempo, key, chords, meter) come with confidence \
and alternatives; report the uncertainty instead of picking silently.
"""


def collect_tools(modules: Iterable[Any] = TOOL_MODULES) -> list[ToolDef]:
    """Gather each module's ``tools()`` and order them by ``TOOL_ORDER``."""
    found: dict[str, ToolDef] = {}
    for module in modules:
        for tool in module.tools():
            if tool.name not in TOOL_ORDER:
                raise RuntimeError(
                    f"tool {tool.name!r} from {module.__name__} is not in TOOL_ORDER"
                )
            if tool.name in found:
                raise RuntimeError(f"tool {tool.name!r} is defined twice")
            found[tool.name] = tool
    return [found[name] for name in TOOL_ORDER if name in found]


def annotations_for(tool: ToolDef) -> types.ToolAnnotations:
    """Derive MCP annotations from ``read_only`` (and the open-world exception list)."""
    if tool.read_only:
        return types.ToolAnnotations(title=tool.title, read_only_hint=True, open_world_hint=False)
    if tool.name in OPEN_WORLD_TOOLS:
        return types.ToolAnnotations(
            title=tool.title,
            read_only_hint=False,
            destructive_hint=False,
            idempotent_hint=False,
            open_world_hint=True,
        )
    return types.ToolAnnotations(
        title=tool.title,
        read_only_hint=False,
        destructive_hint=True,
        idempotent_hint=False,
        open_world_hint=False,
    )


def input_schema(tool: ToolDef) -> dict[str, Any]:
    """The JSON schema advertised for ``tool``'s arguments."""
    schema = tool.input_model.model_json_schema()
    schema.pop("title", None)
    return schema


def _error(text: str) -> types.CallToolResult:
    return types.CallToolResult(content=[types.TextContent(type="text", text=text)], is_error=True)


def _spill_writer(tool: ToolDef, ctx: ToolContext):
    def spill(text: str):
        path = paths.reserve_name(ctx.stem or tool.name, tool.name.split("_", 1)[-1], "json")
        path.write_text(text, encoding="utf-8")
        return path

    return spill


def _surrogate_at(value: Any, where: str) -> str | None:
    """Path of the first string (key or value) holding an unpaired surrogate, if any."""
    if isinstance(value, str):
        try:
            value.encode("utf-8")
        except UnicodeEncodeError:
            return where
        return None
    if isinstance(value, dict):
        for key, item in value.items():
            here = f"{where}.{key}" if where else str(key)
            found = _surrogate_at(str(key), here) or _surrogate_at(item, here)
            if found is not None:
                return found
    elif isinstance(value, list):
        for index, item in enumerate(value):
            found = _surrogate_at(item, f"{where}.{index}" if where else str(index))
            if found is not None:
                return found
    return None


async def run_tool(
    tool: ToolDef, arguments: dict[str, Any], ctx: ToolContext
) -> types.CallToolResult:
    """Validate, run and budget one call; fold every failure into an ``isError`` result."""
    try:
        bad = _surrogate_at(arguments, "")
        if bad is not None:
            return _error(
                f"{tool.name}: invalid arguments: {bad or '(arguments)'} contains an unpaired "
                "surrogate character, which is not valid text. Pass valid UTF-8 text."
            )
        try:
            # JSON-mode strict validation: ints are accepted for floats and lists for
            # tuples, but bools, numeric strings and fractional ints are refused.
            parsed = tool.input_model.model_validate_json(json.dumps(arguments, allow_nan=True))
        except ValidationError as exc:
            return _error(
                validation_message(tool.name, exc, schema_property_names(input_schema(tool)))
            )
        try:
            result = await tool.handler(parsed, ctx)
        finally:
            ctx.cancel_event.set()
        warnings = list(result.data.get("warnings", []))
        data = response.sanitize(result.data, warnings)
        data["warnings"] = warnings
        # files / warnings / truncated appear only when they have entries.
        for key in ("files", "warnings", "truncated"):
            if not data.get(key, True):
                del data[key]
        offsets = {name: getattr(parsed, "offset", 0) or 0 for name in tool.truncatable}
        data = response.fit_budget(
            data, tool.truncatable, offsets=offsets, spill=_spill_writer(tool, ctx)
        )
        content: list[types.ContentBlock] = [
            types.TextContent(type="text", text=response.dumps(data))
        ]
        if result.image is not None:
            content.append(
                types.ImageContent(
                    type="image",
                    data=base64.b64encode(result.image).decode("ascii"),
                    mime_type="image/png",
                )
            )
        return types.CallToolResult(content=content, is_error=False)
    except ToolError as exc:
        return _error(str(exc))
    except Exception as exc:
        if is_library_error(exc):
            return _error(library_message(tool.name, exc, arguments))
        log.exception("unexpected failure in %s", tool.name)
        return _error(
            f"{tool.name}: internal error ({type(exc).__name__}: {exc}). "
            "This is a server defect; retrying with the same arguments will fail the same way."
        )


def build_server(tool_defs: Sequence[ToolDef] | None = None) -> Server[Any]:
    """Build the low-level MCP server over ``tool_defs`` (default: every registered tool)."""
    defs = list(collect_tools() if tool_defs is None else tool_defs)
    by_name = {t.name: t for t in defs}
    listing = [
        types.Tool(
            name=t.name,
            title=t.title,
            description=t.description,
            input_schema=input_schema(t),
            annotations=annotations_for(t),
        )
        for t in defs
    ]

    async def on_list_tools(
        ctx: Any, params: types.PaginatedRequestParams | None
    ) -> types.ListToolsResult:
        return types.ListToolsResult(tools=listing)

    async def on_call_tool(ctx: Any, params: types.CallToolRequestParams) -> types.CallToolResult:
        tool = by_name.get(params.name)
        if tool is None:
            return _error(unknown_name_message("tool", params.name, by_name) + ".")

        async def progress(value: float, total: float | None, message: str | None) -> None:
            await ctx.session.report_progress(value, total, message)

        tool_ctx = ToolContext(tool=tool.name, _progress=progress)
        return await run_tool(tool, dict(params.arguments or {}), tool_ctx)

    return Server(
        SERVER_NAME,
        version=__version__,
        instructions=INSTRUCTIONS,
        on_list_tools=on_list_tools,
        on_call_tool=on_call_tool,
    )


async def serve_stdio() -> None:
    """Serve over stdin/stdout until the client disconnects."""
    server = build_server()
    async with stdio_server() as (read_stream, write_stream):
        await server.run(read_stream, write_stream, server.create_initialization_options())


def main() -> None:
    """Run the stdio server; logs go to stderr."""
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)
    anyio.run(serve_stdio)
