"""music_capabilities and music_catalog.

``music_capabilities`` reports the server and library versions (libsonare by its loaded
shared library and ABI), readable and writable formats, the output directory, the limits
with their environment variables, and the tool family guide; a libcantus that cannot
load is reported with its cause instead of failing the call. ``music_catalog`` is a thin
surface over ``core.catalog`` (listing, paging, lookup by id).
"""

from __future__ import annotations

import dataclasses
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

import libsonare
import soundfile
from libsonare import _ffi
from pydantic import Field

from .. import __version__
from ..core import audio_io, audio_write, cache, catalog, jobs, paths, response
from ..core.errors import ToolError
from ..core.schema import (
    MAX_LIMIT,
    MAX_OFFSET,
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)

NAMING_ALLOW: dict[str, str] = {
    "value": "a limit's value; its unit is part of the limit's name and meaning",
    "default": "a parameter descriptor's default, in the unit its 'unit' field names",
    "min": "a parameter descriptor's lower bound, in the unit its 'unit' field names",
    "max": "a parameter descriptor's upper bound, in the unit its 'unit' field names",
    "typical": "a parameter descriptor's display range, in the unit its 'unit' field names",
    "lowest_pitch": "a MIDI note number, like pitch",
    "highest_pitch": "a MIDI note number, like pitch",
    "tuning": "open-string MIDI note numbers, like pitch",
    "degrees": "scale degrees of a progression (1-7), an ordinal with no unit",
    "voice_changer": "ABI version number, like abi.project and abi.engine",
    "vocal_edit": "ABI version number, like abi.project and abi.engine",
    "logical_cores": "host core count as libsonare.system_info reports it",
    "physical_cores": "host core count as libsonare.system_info reports it",
    "total_gb": "host memory in gigabytes as libsonare.system_info reports it",
    "available_gb": "host memory in gigabytes as libsonare.system_info reports it",
    "workers": "parallel worker count as libsonare.system_info reports it",
}

_FAMILIES: dict[str, str] = {
    "music": "capabilities, and catalogs of processor, preset, scale and style names",
    "audio": (
        "audio files: audio_info / audio_analyze / audio_loudness / audio_pitch / "
        "audio_features / audio_compare / audio_diagnose / audio_acoustics to measure, "
        "audio_edit / audio_split / audio_process / audio_master / audio_repair / "
        "audio_separate / audio_vocal to change, audio_generate to make, audio_transcribe "
        "to turn audio into a .mid, audio_visualize / audio_play to look and listen, "
        "audio_device to list devices and record, capture MIDI or process live for a set time"
    ),
    "midi": "notes in .mid files and projects: midi_read, midi_write, midi_edit, "
    "midi_compose, midi_visualize",
    "project": "songs as .sonare.json projects: project_create, project_read, "
    "project_edit (tracks, clips, mix, tempo, annotations) and project_render to audio",
    "theory": "music theory: theory_analyze, theory_check, theory_lookup",
}
FAMILY_GUIDE: tuple[dict[str, str], ...] = tuple(
    {"family": family, "summary": summary} for family, summary in _FAMILIES.items()
)


def _version(package: str) -> str | None:
    try:
        return version(package)
    except PackageNotFoundError:
        return None


def _cantus_status() -> dict[str, Any]:
    try:
        module = catalog.cantus()
    except ToolError as exc:
        return {"available": False, "version": _version("libcantus"), "error": str(exc)}
    return {
        "available": True,
        "version": _version("libcantus"),
        "library_version": module.version(),
    }


def _formats() -> dict[str, Any]:
    ffmpeg = audio_io.ffmpeg_path()
    containers = soundfile.available_formats()
    readable = sorted({"wav", "mp3"} | {k.lower() for k in containers})
    ogg_subtypes = soundfile.available_subtypes("OGG") if "OGG" in containers else {}
    available = {
        "wav": True,
        "mp3": True,
        "flac": "FLAC" in containers,
        "aiff": "AIFF" in containers,
        "ogg": "VORBIS" in ogg_subtypes,
        "opus": "OPUS" in ogg_subtypes,
        "m4a": ffmpeg is not None,
    }
    writable = [fmt for fmt in audio_write.WRITE_FORMATS if available.get(fmt)]
    return {
        "ffmpeg": ffmpeg,
        "readable": readable,
        "readable_via_ffmpeg": "any format ffmpeg decodes" if ffmpeg else None,
        "writable": writable,
        "write_notes": {
            "pcm_formats": sorted(audio_write.PCM_FORMATS),
            "quality_formats": sorted(audio_write.QUALITY_FORMATS),
            "m4a": "AAC through ffmpeg" if ffmpeg else "unavailable: ffmpeg is not on PATH",
        },
    }


def _limits(output_dir: Path) -> list[dict[str, Any]]:
    return [
        {
            "name": "max_seconds",
            "value": audio_io.max_seconds(),
            "env": audio_io.MAX_SECONDS_ENV,
            "meaning": "longest input accepted, in seconds",
        },
        {
            "name": "max_heavy_seconds",
            "value": audio_io.max_heavy_seconds(),
            "env": audio_io.MAX_HEAVY_SECONDS_ENV,
            "meaning": "longest input heavy analyses accept, in seconds",
        },
        {
            "name": "max_output_samples",
            "value": audio_io.max_output_samples(),
            "env": audio_io.MAX_OUTPUT_SAMPLES_ENV,
            "meaning": "largest buffer a tool produces, in samples (frames x channels)",
        },
        {
            "name": "max_file_bytes",
            "value": audio_io.MAX_FILE_BYTES,
            "env": None,
            "meaning": "largest input file, in bytes (fixed)",
        },
        {
            "name": "max_response_chars",
            "value": response.max_chars(),
            "env": response.MAX_CHARS_ENV,
            "meaning": "response size before long lists are cut with a cursor",
        },
        {
            "name": "cache_mb",
            "value": cache.cache_budget_bytes() / (1024 * 1024),
            "env": cache.CACHE_MB_ENV,
            "meaning": "decoded-audio cache size, in MB",
        },
        {
            "name": "max_concurrency",
            "value": jobs.max_concurrency(),
            "env": jobs.MAX_CONCURRENCY_ENV,
            "meaning": "heavy calls running at once",
        },
        {
            "name": "ffmpeg_timeout",
            "value": audio_io.ffmpeg_timeout(),
            "env": audio_io.FFMPEG_TIMEOUT_ENV,
            "meaning": "seconds an ffmpeg conversion may take",
        },
        {
            "name": "output_dir",
            "value": str(output_dir),
            "env": paths.OUTPUT_DIR_ENV,
            "meaning": "where auto-named outputs are written",
        },
    ]


# --- music_capabilities -------------------------------------------------------------------


class CapabilitiesInput(DetailArgs):
    """music_capabilities takes only ``detail``."""


def _libsonare_status(full: bool) -> dict[str, Any]:
    caps = libsonare.capabilities()
    status: dict[str, Any] = {
        "library_version": caps.version,
        "library_path": _ffi.resolved_library_path(),
        "abi_version": f"{libsonare.abi_version():#010x}",
        "platform": caps.platform,
    }
    if full:
        status["abi"] = {
            **dataclasses.asdict(caps.abi),
            "voice_changer": libsonare.voice_changer_abi_version(),
            "vocal_edit": libsonare.vocal_edit_abi_version(),
        }
        status["system"] = libsonare.system_info()
        status["simd"] = caps.simd
        status["features"] = dataclasses.asdict(caps.features)
        status["decode"] = dataclasses.asdict(caps.decode)
    return status


async def _capabilities(args: CapabilitiesInput, ctx: ToolContext) -> ToolResult:
    full = args.detail == "full"
    sonare = _libsonare_status(full)
    cantus = _cantus_status()
    abandoned = jobs.abandoned_threads()
    formats = _formats()
    if not full:
        formats.pop("write_notes")
    warnings: list[str] = []
    if not cantus["available"]:
        warnings.append(
            f"libcantus is unavailable; theory_* and midi_compose will fail. {cantus['error']}"
        )
    if abandoned:
        warnings.append(f"{abandoned} canceled worker thread(s) are still running and hold a slot.")
    output_dir = paths.output_dir()
    data: dict[str, Any] = {
        "summary": (
            f"libsonare-mcp {__version__} with libsonare {sonare['library_version']} "
            f"(ABI {sonare['abi_version']}) and libcantus "
            f"{cantus['version'] or 'unknown'} "
            f"({'ready' if cantus['available'] else 'libcantus not loaded'}); "
            f"ffmpeg {'found' if formats['ffmpeg'] else 'not found'}; "
            f"outputs go to {output_dir}."
        ),
        "server": {"version": __version__},
        "libsonare": sonare,
        "libcantus": cantus,
        "formats": formats,
        "output_dir": str(output_dir),
        "limits": _limits(output_dir),
        "abandoned_thread_count": abandoned,
        "family_guide": list(FAMILY_GUIDE),
    }
    if warnings:
        data["warnings"] = warnings
    return ToolResult(data)


# --- music_catalog ------------------------------------------------------------------------


class CatalogInput(DetailArgs):
    """Arguments of music_catalog."""

    kind: catalog.CatalogKind = Field(
        description=(
            "What to list: processors (audio_process / audio_master chain steps, each with its "
            "latency and tail in samples), processor (one processor's parameters by form; "
            "needs id), masteringPresets, masteringPlatforms, ampPresets (amp-sim rigs for "
            "saturation.ampSim), mixerPresets (mixer scenes with their strip ids, for "
            "project_edit setMixerScene and setTrackRoute), mixSourceClasses (what "
            "project_edit suggestMix can call a track), synthPresets, synthEngine, "
            "gsRhythmSets (GS drum kits by program), voicePresets, gmPrograms, gmDrums, "
            "progressionStyles, drumStyles, bassStyles, instruments, scales, chordQualities "
            "or theoryOps (the libcantus functions theory_lookup calls)."
        )
    )
    id: str | None = Field(
        default=None,
        description=(
            "Return the full entry with this id or name (for processor: every parameter "
            "of each form it has, realtime and offline, with range, unit, default and "
            "choices); an unknown id gets close suggestions."
        ),
    )
    query: str | None = Field(
        default=None,
        description=(
            "Case-insensitive substring filter over the entries' text. A processor listing "
            "also matches parameter names and lists them as matching_params ('width' finds "
            "the imagers); with an id, it filters that processor's parameters."
        ),
    )
    offset: int = Field(
        default=0, ge=0, le=MAX_OFFSET, description="Entries to skip (paging; default 0)."
    )
    limit: int = Field(
        default=50,
        ge=1,
        le=MAX_LIMIT,
        description="Maximum entries to return (1-1000, default 50).",
    )


async def _catalog(args: CatalogInput, ctx: ToolContext) -> ToolResult:
    payload = catalog.catalog_list(
        "music_catalog",
        args.kind,
        ident=args.id,
        query=args.query,
        offset=args.offset,
        limit=args.limit,
        full=args.detail == "full",
    )
    if args.id is not None:
        entry = payload["entry"]
        what = f"{args.kind} '{args.id}'"
        if "matching" in entry:
            counts = ", ".join(f"{m['param_count']} {m['form']}" for m in entry["matching"])
            what += f" with matching parameter(s) by form: {counts}"
        summary = f"Entry for {what}."
    else:
        total, shown = payload["total"], len(payload["items"])
        summary = f"{shown} of {total} {args.kind} entries (offset {args.offset})."
        if args.offset + shown < total:
            summary += f" Call again with offset {args.offset + shown} for more."
    paged = catalog.PROCESSOR_PARAM_FIELDS if args.id is not None else ("items",)
    return ToolResult({"summary": summary, **payload}, paged=paged)


def _catalog_probe(fx: Fixtures) -> dict[str, Any]:
    # The processor with the most parameters is the largest single entry the catalog has.
    largest = max(catalog.list_entries("processors"), key=lambda p: p["param_count"])
    return {"kind": "processor", "id": largest["id"], "limit": MAX_LIMIT}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="music_capabilities",
            title="Server capabilities and limits",
            description=(
                "Reports what this server can do right now: the versions of the server, "
                "libsonare (its shared library path and ABI) and libcantus, which audio "
                "formats can be read and written "
                "(and whether ffmpeg is present), the output directory, the size and time "
                "limits with the environment variables that change them, canceled jobs "
                "still running, and a short guide to which tool family does what. Use it "
                "first when a file will not open, an output format is refused, a result "
                "looks cut off, or you need to know where files are written. Not for "
                "names of processors, presets or scales (use music_catalog). detail 'full' "
                "adds the build features, decoders, every ABI version and the host's CPU "
                "cores, memory and parallel workers (check it before a heavy job). "
                "Example: {}."
            ),
            input_model=CapabilitiesInput,
            handler=_capabilities,
            read_only=True,
            truncatable=(),
            budget_probe=lambda fx: {},
        ),
        ToolDef(
            name="music_catalog",
            title="Catalog of processors, presets, scales and styles",
            description=(
                "Lists the names other tools accept: audio processors and their parameters, "
                "mastering presets and delivery platforms, amp rigs, mixer scene presets, "
                "mix source classes, synth and voice presets, General MIDI programs and "
                "drums, GS drum kits, progression, drum and bass styles, instruments, "
                "scales, chord qualities and the libcantus functions "
                "theory_lookup calls, with paging and a text filter. Use it to find the "
                "exact processor id or preset name before audio_process, audio_master, "
                "audio_repair or project_edit, or kind 'processor' with an id to get every "
                "parameter's range, unit and default for building a chain. detail 'full' "
                "lists every entry in its detailed form. Not for looking up one chord or "
                "scale's notes (use theory_lookup). Example: "
                '{"kind": "processor", "id": "eq.parametric"}.'
            ),
            input_model=CatalogInput,
            handler=_catalog,
            read_only=True,
            truncatable=("items", *catalog.PROCESSOR_PARAM_FIELDS),
            budget_probe=_catalog_probe,
        ),
    ]
