"""The one derivation of tempo, meter, key, chords and sections from a music reference.

``derive_leadsheet(tool, path, components, *, tempo_candidate=0) -> Leadsheet`` serves every
tool that reads musical context from a file, so a tempo is derived one way only.

- Audio: the tempo map is what ``Project.auto_tempo`` installs on a scratch Project (its
  candidates from ``Project.analyze_tempo``); key from ``detect_key_candidates``, chords from
  ``detect_chords``, meter and sections from ``analyze``. Segments carry ``*_sec`` and, when
  this libsonare converts seconds to PPQ, ``*_ppq`` too.
- SMF: tempo map and meter from a scratch ``Project.import_smf``.
- Project: tempo map and meter from the project; annotations through the project's readers.

``confidence`` holds only what the core rates: ``tempo``, ``key`` and ``chords`` (mean).
Results are cached by file identity, components, candidate and libsonare build.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal, cast

import libsonare
import numpy as np

from . import audio_io, cache, project
from .errors import ToolError

Component = Literal["tempo", "meter", "key", "chords", "sections"]
COMPONENTS: tuple[Component, ...] = ("tempo", "meter", "key", "chords", "sections")
KEY_CANDIDATES = 3


@dataclass(frozen=True)
class Leadsheet:
    """What a reference says about its music; empty for components not asked for.

    Cached instances are shared: callers must not mutate the records.
    """

    kind: project.RefKind
    path: Path
    tempo_segments: tuple[dict[str, float], ...] = ()
    tempo_candidates: tuple[dict[str, Any], ...] = ()
    time_signatures: tuple[dict[str, float | int], ...] = ()
    key_segments: tuple[dict[str, Any], ...] = ()
    key_candidates: tuple[dict[str, Any], ...] = ()
    chord_segments: tuple[dict[str, Any], ...] = ()
    section_segments: tuple[dict[str, Any], ...] = ()
    confidence: Mapping[str, float] = field(default_factory=dict)
    first_beat_sec: float | None = None
    warnings: tuple[str, ...] = ()


def derive_leadsheet(
    tool: str, path: str, components: Collection[Component], *, tempo_candidate: int = 0
) -> Leadsheet:
    """Derive ``components`` from an audio file, a .mid file or a project file.

    ``tempo_candidate`` picks the audio tempo candidate (0 primary, 1 half, 2 double).
    """
    kind, resolved = project.reference_kind(tool, path)
    wanted: tuple[Component, ...] = tuple(c for c in COMPONENTS if c in components)
    args = {"components": list(wanted), "tempo_candidate": tempo_candidate}

    def compute() -> Leadsheet:
        if kind == "audio":
            return _from_audio(tool, resolved, wanted, tempo_candidate)
        if kind == "midi":
            return _from_smf(resolved, wanted)
        return _from_project(tool, resolved, wanted)

    return cache.analysis_cache().get_or_compute(
        cache.file_key(resolved), "leadsheet", args, None, compute
    )


def _tempo_rows(candidates: list[dict[str, object]]) -> tuple[dict[str, Any], ...]:
    rows = cast(list[dict[str, Any]], candidates)
    return tuple(
        {"label": c["label"], "tempo_bpm": float(c["bpm"]), "confidence": float(c["confidence"])}
        for c in rows
    )


def _timed(
    rows: list[dict[str, Any]], to_ppq: Callable[[float], float] | None
) -> tuple[dict[str, Any], ...]:
    if to_ppq is not None:
        for row in rows:
            row["start_ppq"] = float(to_ppq(row["start_sec"]))
            row["end_ppq"] = float(to_ppq(row["end_sec"]))
    return tuple(rows)


def _from_audio(
    tool: str, path: Path, wanted: tuple[Component, ...], tempo_candidate: int
) -> Leadsheet:
    buffer = audio_io.load_audio(tool, str(path))
    mono, sr = buffer.mono(), buffer.sample_rate
    scratch = libsonare.Project()
    scratch.set_sample_rate(sr)
    out: dict[str, Any] = {}
    confidence: dict[str, float] = {}
    warnings: list[str] = []
    if "tempo" in wanted:
        candidates = scratch.analyze_tempo(mono, sr)
        if not 0 <= tempo_candidate < len(candidates):
            raise ToolError(
                f"{tool}: tempo derivation found {len(candidates)} candidate(s) in {path.name}, "
                f"so tempo_candidate {tempo_candidate} does not exist. Pass a smaller "
                "tempo_candidate, or give the tempo explicitly with tempo_bpm."
            )
        scratch.auto_tempo(mono, sr, candidate_index=tempo_candidate)
        rows = _tempo_rows(candidates)
        out["tempo_candidates"] = rows
        out["tempo_segments"] = tuple(project.read_tempo(scratch))
        confidence["tempo"] = rows[tempo_candidate]["confidence"]
        beats = libsonare.detect_beats(mono, sr)
        out["first_beat_sec"] = float(beats[0]) if len(beats) else None
    to_ppq = getattr(scratch, "seconds_to_ppq", None) if "tempo" in wanted else None
    if "tempo" in wanted and to_ppq is None and {"key", "chords", "sections"} & set(wanted):
        warnings.append(
            project.missing_entry_warning("*_ppq segment positions", "Project.seconds_to_ppq")
        )
    if "meter" in wanted or "sections" in wanted:
        analysis = libsonare.analyze(mono, sr)
        if "meter" in wanted:
            meter = analysis.time_signature
            out["time_signatures"] = (
                {"start_ppq": 0.0, "numerator": meter.numerator, "denominator": meter.denominator},
            )
        if "sections" in wanted:
            sections = [
                {"start_sec": s.start_sec, "end_sec": s.end_sec, "label": s.name, "type": s.type}
                for s in analysis.sections
            ]
            out["section_segments"] = _timed(sections, to_ppq)
    if "key" in wanted:
        ranked = libsonare.detect_key_candidates(mono, sr)
        keys = [
            {
                "tonic": str(c.key.root),
                "tonic_pc": int(c.key.root),
                "mode": c.key.mode,
                "confidence": c.key.confidence,
            }
            for c in ranked[:KEY_CANDIDATES]
        ]
        out["key_candidates"] = tuple(keys)
        if keys:
            segment = {"start_sec": 0.0, "end_sec": buffer.duration, **keys[0]}
            out["key_segments"] = _timed([segment], to_ppq)
            confidence["key"] = keys[0]["confidence"]
    if "chords" in wanted:
        chords = libsonare.detect_chords(mono, sr).chords
        rows = [
            {
                "start_sec": c.start_sec,
                "end_sec": c.end_sec,
                "symbol": c.name,
                "root_pc": int(c.root),
                "quality": c.quality,
                "confidence": c.confidence,
            }
            for c in chords
        ]
        out["chord_segments"] = _timed(rows, to_ppq)
        if rows:
            confidence["chords"] = float(np.mean([c.confidence for c in chords]))
    return Leadsheet("audio", path, confidence=confidence, warnings=tuple(warnings), **out)


def _maps(source: libsonare.Project, wanted: tuple[Component, ...]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if "tempo" in wanted:
        out["tempo_segments"] = tuple(project.read_tempo(source))
    if "meter" in wanted:
        out["time_signatures"] = tuple(project.read_time_signatures(source))
    return out


def _from_smf(path: Path, wanted: tuple[Component, ...]) -> Leadsheet:
    scratch = libsonare.Project()
    scratch.import_smf(path.read_bytes())
    warnings = tuple(
        f"{c} is not derived from a .mid file; pass it explicitly"
        for c in ("key", "chords", "sections")
        if c in wanted
    )
    return Leadsheet("midi", path, warnings=warnings, **_maps(scratch, wanted))


_ANNOTATION_READERS: tuple[tuple[Component, str, str], ...] = (
    ("key", "key_segments", "key_annotations"),
    ("chords", "chord_segments", "chord_annotations"),
    ("sections", "section_segments", "section_annotations"),
)


def _from_project(tool: str, path: Path, wanted: tuple[Component, ...]) -> Leadsheet:
    loaded = project.load(tool, path)
    out = _maps(loaded.project, wanted)
    warnings = list(loaded.warnings)
    for component, name, entry in _ANNOTATION_READERS:
        if component not in wanted:
            continue
        reader = getattr(loaded.project, entry, None)
        if reader is None:
            warnings.append(
                project.missing_entry_warning(f"{component} annotations", f"Project.{entry}")
            )
        else:
            out[name] = tuple(project.as_record(r) for r in reader())
    return Leadsheet("project", path, warnings=tuple(warnings), **out)
