"""The MCP server: tool registry, listing, validation and error folding.

Tools are listed in ``TOOL_ORDER``. Every call is validated against the tool's strict
pydantic model, run, budgeted, and returned as one JSON text block plus an optional PNG.
Every failure, including unexpected exceptions, becomes an ``isError`` result with a
message that says how to fix the call; nothing escapes as a JSON-RPC error.
"""

from __future__ import annotations

import base64
import importlib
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
from .core import audio_io, paths, response
from .core.errors import (
    ToolError,
    is_library_error,
    library_message,
    schema_property_names,
    unknown_name_sentence,
    validation_message,
)
from .core.schema import ToolContext, ToolDef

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
    "audio_separate",
    "audio_vocal",
    "audio_transcribe",
    "audio_play",
    "audio_device",
    "midi_read",
    "midi_write",
    "midi_edit",
    "project_create",
    "project_read",
    "project_edit",
    "project_render",
    "theory_analyze",
    "theory_lookup",
    "theory_check",
    "midi_compose",
)

# Dotted names of the tool modules; each is imported only when ``collect_tools`` needs it.
TOOL_MODULES: tuple[str, ...] = (
    "libsonare_mcp.tools.meta",
    "libsonare_mcp.tools.analysis",
    "libsonare_mcp.tools.loudness",
    "libsonare_mcp.tools.pitch",
    "libsonare_mcp.tools.features",
    "libsonare_mcp.tools.compare",
    "libsonare_mcp.tools.diagnose",
    "libsonare_mcp.tools.room",
    "libsonare_mcp.tools.perception",
    "libsonare_mcp.tools.editing",
    "libsonare_mcp.tools.splitting",
    "libsonare_mcp.tools.generate",
    "libsonare_mcp.tools.process",
    "libsonare_mcp.tools.master",
    "libsonare_mcp.tools.repair",
    "libsonare_mcp.tools.separate",
    "libsonare_mcp.tools.vocal",
    "libsonare_mcp.tools.transcribe",
    "libsonare_mcp.tools.playback",
    "libsonare_mcp.tools.midi",
    "libsonare_mcp.tools.midi_edit",
    "libsonare_mcp.tools.project",
    "libsonare_mcp.tools.project_edit",
    "libsonare_mcp.tools.theory",
    "libsonare_mcp.tools.theory_check",
    "libsonare_mcp.tools.theory_lookup",
    "libsonare_mcp.tools.compose",
)

# Tools whose effect leaves the filesystem (audio_play and audio_device drive the audio hardware).
OPEN_WORLD_TOOLS = frozenset({"audio_play", "audio_device"})

INSTRUCTIONS = """\
libsonare-mcp measures, edits, generates, arranges and explains music: audio files, MIDI \
files, project files and music theory.

Tool families: music_* (capabilities and name catalogs), audio_* (measure and change one \
audio file), midi_* (write, edit, compose and read notes), project_* (arrange tracks and \
clips, mix, and render a song), theory_* (analysis, checks and lookups).

Every song is passed by path: an audio file, a .mid/.midi file, or a project file whose name \
ends in .sonare.json. Start with audio_info or audio_analyze for audio, midi_read for MIDI \
and project_read for a project. Look up processor, preset and parameter names with \
music_catalog before audio_process, audio_master or audio_repair.

Units are in the argument name: _sec for audio time (start_sec, end_sec; numbers only), \
_ppq for musical positions in quarter notes (start_ppq, length_ppq), _db, _hz, _bpm and so \
on. Times outside a file are rejected or cut to its length with a warning. A level at its \
infinite end (-inf dB: digital silence, an empty band, a fold that cancels out) is null; a \
value that was not measured (input too short, a measure that does not apply) is left out.

Files: new outputs go to $SONARE_MCP_OUTPUT_DIR, else ./sonare-out/, else \
~/Music/libsonare-mcp/, and existing files are replaced only with overwrite: true. \
project_edit (and midi_edit on a project) update the project file in place and keep no \
undo history: use dry_run: true to preview, or output to write a new project and keep the \
old one. To process one MIDI part as audio: project_render it with that track soloed, \
audio_process the result, add it back with project_edit addAudioClip, and mute the MIDI \
track.

You cannot hear audio. Judge it from the numbers and images these tools return \
(audio_visualize, midi_visualize), and let the user listen with audio_play or by opening \
the output path. Estimates (tempo, key, chords, meter) come with confidence and \
alternatives; report the uncertainty instead of picking silently.
"""


def collect_tools(modules: Iterable[str] | None = None) -> list[ToolDef]:
    """Import the named tool modules, gather their ``tools()`` and order them by ``TOOL_ORDER``.

    With every module (the default) the tools must be exactly ``TOOL_ORDER``; a subset of
    modules may cover only part of it.
    """
    names = TOOL_MODULES if modules is None else tuple(modules)
    found: dict[str, ToolDef] = {}
    for dotted in names:
        module = importlib.import_module(dotted)
        for tool in module.tools():
            if tool.name not in TOOL_ORDER:
                raise RuntimeError(f"tool {tool.name!r} from {dotted} is not in TOOL_ORDER")
            if tool.name in found:
                raise RuntimeError(f"tool {tool.name!r} is defined twice")
            found[tool.name] = tool
    if set(names) >= set(TOOL_MODULES):
        missing = [name for name in TOOL_ORDER if name not in found]
        if missing:
            raise RuntimeError(f"tools in TOOL_ORDER that no module defines: {missing}")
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
        path = paths.reserve_name(
            tool.name, ctx.stem or tool.name, audio_io.tool_short_name(tool.name), "json"
        )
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
        offsets = dict.fromkeys(result.paged, getattr(parsed, "offset", 0))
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


def build_server(
    tool_defs: Sequence[ToolDef] | None = None, *, modules: Iterable[str] | None = None
) -> Server[Any]:
    """Build the low-level MCP server over ``tool_defs``.

    Without ``tool_defs`` the tools come from ``collect_tools(modules)``: every registered
    tool, or only those of the named modules.
    """
    defs = list(collect_tools(modules) if tool_defs is None else tool_defs)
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
            return _error(unknown_name_sentence("tool", params.name, by_name))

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
