"""Catalogs of names the tools accept, and validation of processor chains against them.

Everything comes from the loaded libraries at first use (libsonare's capability catalog,
preset and scene lists, GM names; libcantus constants and its callable functions), so a
name added in a library shows up without a change here. libcantus is imported lazily so
a missing libcantus shared library only fails the calls that need it.

Processor parameters are validated against the catalog's ``min`` / ``max``; a ``None``
bound is not checked, and ``ui_min`` / ``ui_max`` are suggestions only (``typical``). A
``nyquist``-relative maximum is the lower of ``max`` and half the sample rate. Pair
processors (``match.*``) need a reference signal and are refused in chains.
"""

from __future__ import annotations

import dataclasses
import functools
import json
from collections.abc import Callable, Mapping, Sequence
from types import ModuleType
from typing import Any, Literal, TypedDict, cast, get_args

import libsonare
from pydantic import Field

from .errors import ToolError, unknown_name_sentence
from .schema import StrictModel

CatalogKind = Literal[
    "processors",
    "processor",
    "masteringPresets",
    "masteringPlatforms",
    "ampPresets",
    "mixerPresets",
    "mixSourceClasses",
    "synthPresets",
    "synthEngine",
    "gsRhythmSets",
    "voicePresets",
    "gmPrograms",
    "gmDrums",
    "progressionStyles",
    "drumStyles",
    "bassStyles",
    "instruments",
    "scales",
    "chordQualities",
    "theoryOps",
]
CATALOG_KINDS: tuple[str, ...] = get_args(CatalogKind)

# libcantus generateDrums styles (its GROOVE_STYLES table, which it does not export).
DRUM_STYLES: tuple[str, ...] = (
    "standard",
    "funk",
    "shuffle",
    "bossa",
    "trap",
    "halftime",
    "breakbeat",
    "house",
    "synthpop",
)

# Instrument names theory_check accepts (lowerCamel tokens), mapped to libcantus profile constants.
PLAYABILITY_PROFILES: dict[str, str] = {
    "bass4": "BASS_4_STRING",
    "bass5": "BASS_5_STRING",
    "guitar": "GUITAR_STANDARD",
    "guitarDropD": "GUITAR_DROP_D",
    "drums": "DRUM_KIT",
}


# --- library access -----------------------------------------------------------------------


@functools.cache
def _cantus_module() -> ModuleType:
    import libcantus

    libcantus.version()
    return libcantus


def cantus() -> ModuleType:
    """The libcantus module, loaded on first use; ``ToolError`` if it cannot load."""
    try:
        return _cantus_module()
    except Exception as exc:
        raise ToolError(
            f"libcantus is not available ({type(exc).__name__}: {exc}). Reinstall it "
            "(pip install --force-reinstall libcantus) and restart the server."
        ) from exc


# Count of values a MIDI program, bank or note number takes (0..127).
MIDI_VALUES = 128


@functools.cache
def _sonare_catalog() -> libsonare.CapabilityCatalog:
    return libsonare.capability_catalog()


@functools.cache
def _processors() -> dict[str, dict[str, Any]]:
    return {p.id: dataclasses.asdict(p) for p in _sonare_catalog().processors}


@functools.cache
def _synth_engine_modes() -> tuple[str, ...]:
    return tuple(libsonare.synth_enum_tables()["engine_modes"])


def _preset_names(kind: str) -> list[str]:
    return [p.name for p in _sonare_catalog().mastering_presets if p.kind == kind]


def mastering_preset_names() -> list[str]:
    """Mastering preset names (``audio_master`` ``preset``)."""
    return _preset_names("mastering")


def restoration_preset_names() -> list[str]:
    """Restoration preset names (``audio_repair`` ``preset``)."""
    return _preset_names("restoration")


def mastering_platform_names() -> list[str]:
    """Delivery targets the mastering assistant accepts."""
    return list(libsonare.mastering_platform_names())


def mixing_scene_names() -> list[str]:
    """Mixing scene preset names."""
    return list(libsonare.mixing_scene_preset_names())


def synth_preset_names() -> list[str]:
    """Synth preset names a project track can play."""
    return list(libsonare.synth_preset_names())


def voice_preset_names() -> list[str]:
    """Voice changer preset names."""
    return list(libsonare.realtime_voice_changer_preset_names())


def require_name(subject: str, kind: str, name: str, valid: Sequence[str]) -> str:
    """Return ``name`` if it is in ``valid``; otherwise a ``ToolError`` with suggestions.

    ``subject`` opens the message: the tool name, or the tool and the op it is in
    (``"midi_edit: ops[2] (foldToRange)"``).
    """
    if name in valid:
        return name
    raise ToolError(
        f"{subject}: {unknown_name_sentence(kind, name, valid)} "
        "List the valid names with music_catalog."
    )


def instrument_profile(tool: str, name: str) -> dict[str, Any]:
    """The libcantus instrument profile for a theory_check instrument name."""
    require_name(tool, "instrument", name, list(PLAYABILITY_PROFILES))
    return dict(getattr(cantus(), PLAYABILITY_PROFILES[name]))


# --- processor chains ---------------------------------------------------------------------

ParamValue = bool | int | float | str


MAX_CHAIN_STEPS = 64


class ChainStep(StrictModel):
    """One processor in a chain."""

    processor: str = Field(
        description="Processor id from music_catalog kind 'processors', e.g. 'eq.parametric'."
    )
    params: dict[str, ParamValue] = Field(
        default_factory=dict,
        description=(
            "Parameter values by name (music_catalog kind 'processor' with this id lists "
            "them by form). Enum parameters take a choice name or its number; omitted ones "
            "keep their defaults."
        ),
    )


class VoiceChangerChoice(StrictModel):
    """A voice changer chosen by preset name or given as a whole document."""

    preset: str | None = Field(
        default=None,
        description="A voice changer preset name (music_catalog kind 'voicePresets'). Excludes "
        "config.",
    )
    config: dict[str, Any] | None = Field(
        default=None,
        description=(
            "A whole voice changer document: retune, formant, eq, gate, compressor, de-esser, "
            "reverb, harmony, vocoder, character and pitch correction. Start from a preset's "
            "'document' (music_catalog kind 'voicePresets' with an id) and change fields. "
            "Excludes preset."
        ),
    )


def check_voice_changer(tool: str, choice: VoiceChangerChoice) -> None:
    """Refuse an unknown preset name or a config that is not a voice changer document."""
    if choice.preset is not None:
        require_name(tool, "voice preset", choice.preset, voice_preset_names())
    if choice.config is not None:
        verdict = libsonare.validate_realtime_voice_changer_preset_json(json.dumps(choice.config))
        if not verdict["ok"]:
            raise ToolError(
                f"{tool}: voice_change.config is not a voice changer document: "
                f"{verdict['error']}. Start from a preset's document (music_catalog kind "
                "'voicePresets' with an id)."
            )


class ChainEntry(TypedDict):
    """A validated chain step, ready for ``mastering_apply_processor(_stereo)``."""

    processor: str
    params: dict[str, Any]
    kind: str
    stereo_only: bool
    channel_policy: str


def _bounds(desc: Mapping[str, Any], sample_rate: int | None) -> tuple[Any, Any]:
    low, high = desc.get("min"), desc.get("max")
    if desc.get("max_relative_to") == "nyquist" and sample_rate:
        nyquist = sample_rate / 2
        high = nyquist if high is None else min(high, nyquist)
    return low, high


def range_text(desc: Mapping[str, Any], sample_rate: int | None = None) -> str:
    """Human-readable validation range of a parameter descriptor."""
    low, high = _bounds(desc, sample_rate)
    if low is None and high is None:
        return "any finite number"
    left = "-inf" if low is None else f"{low:g}"
    right = "+inf" if high is None else f"{high:g}"
    lb = "(" if low is None or desc.get("min_exclusive") else "["
    rb = ")" if high is None or desc.get("max_exclusive") else "]"
    return f"{lb}{left}, {right}{rb}"


def _check_param(
    where: str, desc: Mapping[str, Any], value: Any, sample_rate: int | None
) -> float | int | bool:
    kind = desc.get("type")
    name = desc["name"]
    if kind in ("string", "array"):
        raise ToolError(
            f"{where}: parameter '{name}' ({kind}) cannot be set in a processor chain. "
            "Leave it out."
        )
    if kind == "boolean":
        if not isinstance(value, bool):
            raise ToolError(f"{where}: '{name}' takes true or false (received {value!r}).")
        return value
    if kind == "enum":
        choices = desc.get("choices") or []
        by_name = {c["name"]: c["value"] for c in choices}
        if isinstance(value, str):
            if value not in by_name:
                unknown = unknown_name_sentence(f"{name} choice", value, by_name)
                raise ToolError(f"{where}: {unknown}")
            return int(by_name[value])
        if isinstance(value, int) and not isinstance(value, bool) and value in by_name.values():
            return int(value)
        raise ToolError(
            f"{where}: '{name}' takes one of {', '.join(by_name)} (received {value!r})."
        )
    if isinstance(value, bool) or not isinstance(value, int | float):
        raise ToolError(f"{where}: '{name}' takes a number (received {value!r}).")
    low, high = _bounds(desc, sample_rate)
    below = low is not None and (value <= low if desc.get("min_exclusive") else value < low)
    above = high is not None and (value >= high if desc.get("max_exclusive") else value > high)
    if below or above:
        raise ToolError(
            f"{where}: '{name}' = {value:g} is out of range (allowed: "
            f"{range_text(desc, sample_rate)}). Pass a value inside the range."
        )
    return value


ProcessorForm = Literal["realtime", "offline"]
# A processor entry's per-form parameter lists, the fields music_catalog pages and cuts.
PROCESSOR_PARAM_FIELDS = tuple(f"entry.params.{form}" for form in get_args(ProcessorForm))
# The way out of a chain refused for the form it runs, by that form.
_FORM_FIX: dict[str, str] = {
    "offline": "Drop {token}, or use project_edit inserts, which run the realtime form",
    "realtime": "Drop {token}, or drop the automation so the chain runs the offline form",
}


def form_params(info: Mapping[str, Any], form: ProcessorForm) -> dict[str, dict[str, Any]]:
    """Parameter descriptors of one processor form by name; no offline set means the shared one."""
    descs = (
        info["offline_params"] if form == "offline" and info["offline_params"] else info["params"]
    )
    return {d["name"]: d for d in descs}


def _choice_names(desc: Mapping[str, Any], value: Any) -> set[str]:
    choices = desc.get("choices") or []
    return {
        c["name"]
        for c in choices
        if value in (c["name"], c["value"]) and not isinstance(value, bool)
    }


def _other_form_token(
    key: str,
    value: Any,
    descs: Mapping[str, Mapping[str, Any]],
    others: Sequence[Mapping[str, Mapping[str, Any]]],
) -> str | None:
    """How a key or enum choice that only another form of the processor has is named, if so."""
    for other in others:
        if key not in other:
            continue
        if key not in descs:
            return f"'{key}'"
        if descs[key].get("type") == "enum" and not _choice_names(descs[key], value):
            names = _choice_names(other[key], value)
            if names:
                return f"'{key}' choice '{next(iter(names))}'"
    return None


def validate_chain(
    tool: str,
    chain: Sequence[ChainStep | Mapping[str, Any]],
    *,
    form: ProcessorForm,
    sample_rate: int | None = None,
) -> list[ChainEntry]:
    """Check processor names and parameters; return normalized entries in chain order.

    Parameters are those of the processor ``form`` the call runs. A processor without that
    form, or a key or enum choice only the other form has, is refused by name. Unknown
    processors and parameter names are rejected with close names; numbers are checked
    against the catalog ``min`` / ``max`` (a ``nyquist``-relative maximum only when
    ``sample_rate`` is given, the catalog ``max`` otherwise); enum names become their
    numbers. An empty chain is valid.
    """
    processors = _processors()
    out: list[ChainEntry] = []
    for index, raw in enumerate(chain):
        step = raw if isinstance(raw, ChainStep) else ChainStep.model_validate(raw)
        where = f"{tool}: chain[{index}]"
        info = processors.get(step.processor)
        if info is None:
            raise ToolError(
                f"{where}: {unknown_name_sentence('processor', step.processor, processors)} "
                "List processors with music_catalog kind 'processors'."
            )
        if info["kind"] == "pair":
            raise ToolError(
                f"{where}: '{step.processor}' compares against a reference recording and cannot "
                "run in a chain. Use audio_master with 'reference' to match another track."
            )
        runs = f"this call runs the {form} form"
        if form not in info["forms"]:
            raise ToolError(
                f"{where}: '{step.processor}' has no {form} form and {runs}. "
                f"{_FORM_FIX[form].format(token='that processor')}."
            )
        descs = form_params(info, form)
        others = [form_params(info, f) for f in info["forms"] if f != form]
        params: dict[str, float | int | bool] = {}
        for key, value in step.params.items():
            token = _other_form_token(key, value, descs, others)
            if token is not None:
                other = "offline" if form == "realtime" else "realtime"
                raise ToolError(
                    f"{where} ({step.processor}): {token} is {other}-only and {runs}. "
                    f"{_FORM_FIX[form].format(token='it')}."
                )
            if key not in descs:
                what = f"parameter of {step.processor}"
                raise ToolError(
                    f"{where} ({step.processor}): "
                    f"{unknown_name_sentence(what, key, descs)} "
                    f"List them with music_catalog kind 'processor' id '{step.processor}'."
                )
            params[key] = _check_param(
                f"{where} ({step.processor})", descs[key], value, sample_rate
            )
        out.append(
            ChainEntry(
                processor=step.processor,
                params=params,
                kind=info["kind"],
                stereo_only=bool(info["stereo_only"]),
                channel_policy=str(info["channel_policy"]),
            )
        )
    return out


# --- catalog listing ----------------------------------------------------------------------


def _compact_param(desc: Mapping[str, Any]) -> dict[str, Any]:
    entry: dict[str, Any] = {"name": desc["name"], "type": desc["type"]}
    for key in ("default", "unit", "min", "max"):
        if desc.get(key) is not None:
            entry[key] = desc[key]
    if desc.get("min_exclusive"):
        entry["min_exclusive"] = True
    if desc.get("max_exclusive"):
        entry["max_exclusive"] = True
    if desc.get("max_relative_to"):
        cap = f", at most {desc['max']:g}" if desc.get("max") is not None else ""
        entry["max"] = f"{desc['max_relative_to']} (half the sample rate{cap})"
    if desc.get("choices"):
        entry["choices"] = [c["name"] for c in desc["choices"]]
    if desc.get("ui_min") is not None and desc.get("ui_max") is not None:
        entry["typical"] = [desc["ui_min"], desc["ui_max"]]
    if desc["type"] in ("string", "array"):
        entry["settable"] = False
    return entry


def _processor_summary(p: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": p["id"],
        "category": p["category"],
        "kind": p["kind"],
        "stereo_only": p["stereo_only"],
        "param_count": len(p["params"]),
        **{k: p[k] for k in ("latency_samples", "tail_samples") if p.get(k) is not None},
    }


def _processor_detail(pid: str) -> dict[str, Any]:
    p = _processors()[pid]
    return {
        **_processor_summary(p),
        "channel_policy": p["channel_policy"],
        "usable_in_chain": p["kind"] != "pair",
        "forms": list(p["forms"]),
        "params": {
            form: [_compact_param(d) for d in form_params(p, form).values()] for form in p["forms"]
        },
    }


def _mask_offsets(mask: int) -> list[int]:
    return [i for i in range(12) if mask >> i & 1]


def _scales() -> list[dict[str, Any]]:
    lc = cantus()
    aliases: dict[str, list[str]] = {}
    for alias, target in dict(lc.SCALE_ALIASES).items():
        aliases.setdefault(target, []).append(alias)
    items = []
    for family, table in (("named", lc.NAMED_SCALES), ("world", lc.WORLD_SCALES)):
        for name, mask in dict(table).items():
            entry = {
                "name": name,
                "family": family,
                "intervals_semitones": _mask_offsets(int(mask)),
            }
            if name in aliases:
                entry["aliases"] = sorted(aliases[name])
            items.append(entry)
    return items


def _instruments() -> list[dict[str, Any]]:
    lc = cantus()
    items: list[dict[str, Any]] = []
    for name, const in PLAYABILITY_PROFILES.items():
        profile = dict(getattr(lc, const))
        entry: dict[str, Any] = {
            "name": name,
            "kind": "playability",
            "profile": profile.get("name"),
        }
        span = dict(lc.instrument_range(profile))
        entry["lowest_pitch"], entry["highest_pitch"] = span["low"], span["high"]
        if "tuning" in profile:
            entry["tuning"] = list(profile["tuning"])
        items.append(entry)
    for name, interval in dict(lc.TRANSPOSING_INSTRUMENTS).items():
        items.append(
            {"name": name, "kind": "transposing", "written_to_sounding_semitones": interval}
        )
    return items


def _progression_styles() -> list[dict[str, Any]]:
    by_style: dict[str, list[str]] = {}
    for prog in cantus().progressions():
        for style in prog["styles"]:
            by_style.setdefault(style, []).append(prog["id"])
    return [{"name": s, "progressions": ids} for s, ids in sorted(by_style.items())]


def _voice_presets() -> list[dict[str, Any]]:
    items = []
    for name in voice_preset_names():
        doc = json.loads(libsonare.realtime_voice_changer_preset_json(name))
        items.append({"name": name, "title": doc.get("name"), "category": doc.get("category")})
    return items


def _mixer_presets() -> list[dict[str, Any]]:
    items = []
    for name in mixing_scene_names():
        scene = libsonare.mixing_scene_preset(name)
        items.append(
            {
                "name": name,
                "strips": [strip["id"] for strip in scene["strips"]],
                "buses": [bus["id"] for bus in scene["buses"]],
            }
        )
    return items


def _amp_presets() -> list[dict[str, Any]]:
    return [{"index": e.index, "name": e.name} for e in libsonare.mastering_amp_preset_catalog()]


def _gs_rhythm_sets() -> list[dict[str, Any]]:
    items = []
    for program in range(MIDI_VALUES):
        name = libsonare.synth_gs_drum_kit_name(program)
        if name is not None:
            voiced = libsonare.synth_gs_drum_kit_is_voiced_apart(program)
            items.append({"program": program, "name": name, "voiced_apart_from_standard": voiced})
    return items


def _gs_voiced_banks(program: int) -> list[int]:
    """GS variation banks of melodic ``program`` that sound apart from its capital tone."""
    return [
        bank
        for bank in range(1, MIDI_VALUES)
        if libsonare.synth_gs_variation_is_voiced_apart(bank, program)
    ]


def _theory_ops() -> list[dict[str, Any]]:
    cantus()
    from . import cantus_ops

    return [cantus_ops.describe(name) for name in cantus_ops.exposed_ops()]


def _gm_programs() -> list[dict[str, Any]]:
    return [{"program": n, "name": libsonare.gm_instrument_name(n)} for n in range(MIDI_VALUES)]


def _gm_drums() -> list[dict[str, Any]]:
    names = ((n, libsonare.gm_drum_name(n)) for n in range(MIDI_VALUES))
    return [{"pitch": n, "name": name} for n, name in names if name]


_LISTERS: dict[str, Callable[[], list[dict[str, Any]]]] = {
    "processors": lambda: [_processor_summary(p) for p in _processors().values()],
    "masteringPresets": lambda: [
        dataclasses.asdict(p) for p in _sonare_catalog().mastering_presets
    ],
    "masteringPlatforms": lambda: [{"name": n} for n in mastering_platform_names()],
    "ampPresets": _amp_presets,
    "mixerPresets": _mixer_presets,
    "mixSourceClasses": lambda: [
        {"name": n} for n in libsonare.mixing_assistant_source_class_names()
    ],
    "synthPresets": lambda: [
        {"name": n, "engine_mode": libsonare.synth_preset_patch(n).engine_mode}
        for n in synth_preset_names()
    ],
    "synthEngine": lambda: [{"name": m} for m in _synth_engine_modes()],
    "gsRhythmSets": _gs_rhythm_sets,
    "voicePresets": _voice_presets,
    "gmPrograms": _gm_programs,
    "gmDrums": _gm_drums,
    "progressionStyles": _progression_styles,
    "drumStyles": lambda: [{"name": s} for s in DRUM_STYLES],
    "bassStyles": lambda: [{"name": s} for s in cantus().BASS_STYLES],
    "instruments": _instruments,
    "scales": _scales,
    "chordQualities": lambda: [
        {"name": q, "intervals_semitones": list(cantus().make_chord(0, q)["intervals"])}
        for q in cantus().chord_qualities()
    ],
    "theoryOps": _theory_ops,
}

_ID_FIELDS = {
    "processors": "id",
    "processor": "id",
    "gmPrograms": "program",
    "gmDrums": "pitch",
    "gsRhythmSets": "program",
    "theoryOps": "op",
}


def list_entries(kind: str) -> list[dict[str, Any]]:
    """Every summary entry of a catalog kind (``processor`` lists like ``processors``)."""
    lister = _LISTERS.get("processors" if kind == "processor" else kind)
    if lister is None:
        unknown = unknown_name_sentence("catalog kind", kind, CATALOG_KINDS)
        raise ToolError(f"music_catalog: {unknown}")
    return lister()


def _detail(kind: str, entry: dict[str, Any]) -> dict[str, Any]:
    """The full entry; a library document is returned as-is under ``document``."""
    name = str(entry.get("name", ""))
    if kind in ("processors", "processor"):
        return _processor_detail(entry["id"])
    if kind == "masteringPresets":
        return {**entry, "document": dict(libsonare.mastering_preset_params(name))}
    if kind == "ampPresets":
        rig = libsonare.mastering_amp_preset_catalog()[entry["index"]]
        return {**entry, "params": dict(rig.params)}
    if kind == "gmPrograms":
        return {**entry, "voiced_variation_banks": _gs_voiced_banks(entry["program"])}
    if kind == "mixerPresets":
        return {**entry, "document": dict(libsonare.mixing_scene_preset(name))}
    if kind == "synthPresets":
        patch = dataclasses.asdict(libsonare.synth_preset_patch(name))
        return {**entry, "document": json.loads(json.dumps(patch, default=str))}
    if kind == "synthEngine":
        params = libsonare.synth_engine_param_info(cast(Any, name))
        return {**entry, "params": [dataclasses.asdict(p) for p in params]}
    if kind == "voicePresets":
        document = json.loads(libsonare.realtime_voice_changer_preset_json(name))
        return {**entry, "document": document}
    if kind == "progressionStyles":
        return {**entry, "progressions": list(cantus().progressions_by_style(name))}
    return entry


def lookup(tool: str, kind: str, ident: str) -> dict[str, Any]:
    """The detailed entry for ``ident`` within ``kind``; ``ToolError`` with suggestions."""
    field = _ID_FIELDS.get(kind, "name")
    entries = list_entries(kind)
    by_id = {str(e[field]): e for e in entries}
    if ident not in by_id:
        by_name = {str(e.get("name")): e for e in entries if e.get("name")}
        if ident in by_name:
            return _detail(kind, by_name[ident])
        raise ToolError(
            f"{tool}: {unknown_name_sentence(f'{kind} id', ident, by_id)} "
            f"Call music_catalog with kind '{kind}' and no id to list them."
        )
    return _detail(kind, by_id[ident])


def _matches(entry: Mapping[str, Any], needle: str) -> bool:
    return any(isinstance(v, str) and needle in v.lower() for v in entry.values()) or any(
        needle == str(v) for v in entry.values() if isinstance(v, int)
    )


def _filtered(kind: str, entry: dict[str, Any], needle: str) -> dict[str, Any] | None:
    """The entry if it matches ``needle``; a processor also matches on its parameter names."""
    if not needle:
        return entry
    params: list[str] = []
    if kind == "processors":
        names = {d["name"] for d in _processors()[entry["id"]]["params"]}
        params = sorted(n for n in names if needle in n.lower())
    if params:
        return {**entry, "matching_params": params}
    return entry if _matches(entry, needle) else None


def catalog_list(
    tool: str,
    kind: str,
    *,
    ident: str | None = None,
    query: str | None = None,
    offset: int = 0,
    limit: int = 50,
    full: bool = False,
) -> dict[str, Any]:
    """The ``music_catalog`` payload: a filtered, paged listing, or one entry by ``ident``.

    ``query`` is a case-insensitive substring over an entry's text fields; a processor also
    matches on its parameter names, listed under ``matching_params``. With ``ident``,
    each form's list in a processor's ``params`` is filtered by ``query`` and paged by
    ``offset`` / ``limit``.
    ``full`` lists each paged item as its detailed entry.
    """
    needle = (query or "").strip().lower()
    if kind == "processor" and ident is None:
        raise ToolError(
            f"{tool}: kind 'processor' needs 'id' (a processor id such as 'eq.parametric'). "
            "Use kind 'processors' to list them."
        )
    if ident is not None:
        entry = lookup(tool, kind, ident)
        if kind in ("processor", "processors"):
            matching = {
                form: [p for p in params if not needle or _matches(p, needle)]
                for form, params in entry["params"].items()
            }
            entry = {
                **entry,
                "params": {f: ps[offset : offset + limit] for f, ps in matching.items()},
            }
            entry["matching"] = [{"form": f, "param_count": len(ps)} for f, ps in matching.items()]
        return {"kind": kind, "id": ident, "entry": entry}
    items = [m for e in list_entries(kind) if (m := _filtered(kind, e, needle)) is not None]
    page = items[offset : offset + limit]
    if full:
        page = [_detail(kind, e) for e in page]
    return {"kind": kind, "total": len(items), "offset": offset, "items": page}
