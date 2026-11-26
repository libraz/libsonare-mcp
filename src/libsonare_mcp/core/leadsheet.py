"""The one derivation of tempo, meter, key, chords and sections from a music reference.

``derive_leadsheet(tool, path, components, *, tempo_candidate=0) -> Leadsheet`` serves every
tool that reads musical context from a file, so a tempo is derived one way only.

- Audio: the tempo map is what ``Project.auto_tempo`` installs on a scratch Project (its
  candidates from ``Project.analyze_tempo``); with meter wanted it installs the meter too, whose
  ``start_ppq`` carries the downbeat's phase, and without it the map opens with a lead-in that
  puts the detected beats on integer PPQs. The key is the full ``analyze`` result's, ranked
  first, ahead of the ``detect_key_candidates`` chroma ranking; chords come from
  ``detect_chords``, sections (and the meter when tempo is not derived) from ``analyze``.
  ``tempo_candidates``, ``full_analysis`` and ``ranked_keys`` are the shared calls, so
  ``audio_analyze`` reports the same tempo and key. Segments carry ``*_sec`` and, when this
  libsonare converts seconds to PPQ, ``*_ppq`` too.
- SMF: tempo map and meter from a scratch ``Project.import_smf``.
- Project: tempo map and meter from the project; annotations through the project's readers.

``confidence`` holds only what the core rates: ``tempo``, ``key`` and ``chords`` (mean).
Results are cached by file identity, components, candidate and libsonare build.
"""

from __future__ import annotations

from collections.abc import Callable, Collection, Iterable, Mapping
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

# libsonare reports a stretch without a chord as quality "unknown" (named "N.C.").
NO_CHORD = "unknown"
# Decimals kept on a position derived from audio: a ten-thousandth of a quarter, under a tick.
PPQ_DIGITS = 4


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


def tempo_candidates(mono: np.ndarray, sample_rate: int) -> tuple[dict[str, Any], ...]:
    """Tempo candidates (primary, half, double) of ``Project.analyze_tempo``, best first."""
    scratch = libsonare.Project()
    scratch.set_sample_rate(sample_rate)
    rows = cast(list[dict[str, Any]], scratch.analyze_tempo(mono, sample_rate))
    return tuple(
        {"label": c["label"], "tempo_bpm": float(c["bpm"]), "confidence": float(c["confidence"])}
        for c in rows
    )


def full_analysis(
    mono: np.ndarray,
    sample_rate: int,
    *,
    use_triads_only: bool = True,
    detect_chord_inversions: bool = False,
    compute_tempo_curve: bool = False,
) -> libsonare.AnalysisResult:
    """The one ``analyze`` call whose key, meter, sections and beats every tool reports."""
    return libsonare.analyze(
        cast(Any, mono),
        sample_rate,
        use_triads_only=use_triads_only,
        detect_chord_inversions=detect_chord_inversions,
        compute_tempo_curve=compute_tempo_curve,
    )


def ranked_keys(
    mono: np.ndarray,
    sample_rate: int,
    analysis: libsonare.AnalysisResult,
    *,
    profile: libsonare.KeyProfile | None = None,
    genre_hint: libsonare.GenreHint | None = None,
) -> tuple[dict[str, Any], ...]:
    """Key candidates, best first.

    The full analysis weights the bass, which settles relative major/minor pairs the plain
    chroma ranking gets wrong, so its key leads and the chroma ranking supplies the rest.
    An explicit ``profile`` or ``genre_hint`` asks for the chroma ranking itself.
    """
    found = libsonare.detect_key_candidates(
        cast(Any, mono), sample_rate, profile=profile, genre_hint=genre_hint
    )
    rows = [
        {
            "tonic": str(c.key.root),
            "tonic_pc": int(c.key.root),
            "mode": c.key.mode,
            "confidence": c.key.confidence,
            "correlation": c.correlation,
        }
        for c in found
    ]
    if profile is not None or genre_hint is not None:
        return tuple(rows)
    top = analysis.key
    lead = next(
        (r for r in rows if r["tonic_pc"] == int(top.root) and r["mode"] == top.mode),
        {"correlation": None},
    )
    head = {
        **lead,
        "tonic": str(top.root),
        "tonic_pc": int(top.root),
        "mode": top.mode,
        "confidence": top.confidence,
    }
    rest = [r for r in rows if r is not lead]
    return (head, *rest)


def _audio_ppq(rows: Iterable[dict[str, Any]]) -> tuple[dict[str, Any], ...]:
    """Rows read off the scratch Project of an audio file, positions to ``PPQ_DIGITS``."""
    return tuple(
        {k: round(float(v), PPQ_DIGITS) if k.endswith("_ppq") else v for k, v in r.items()}
        for r in rows
    )


def _timed(
    rows: list[dict[str, Any]], to_ppq: Callable[[float], float] | None
) -> tuple[dict[str, Any], ...]:
    if to_ppq is not None:
        for row in rows:
            row["start_ppq"] = float(to_ppq(row["start_sec"]))
            row["end_ppq"] = float(to_ppq(row["end_sec"]))
    return _audio_ppq(rows)


def _from_audio(
    tool: str, path: Path, wanted: tuple[Component, ...], tempo_candidate: int
) -> Leadsheet:
    buffer = audio_io.load_audio(tool, str(path))
    mono, sr = buffer.mono(), buffer.sample_rate
    scratch = libsonare.Project()
    scratch.set_sample_rate(sr)
    with_tempo = "tempo" in wanted
    with_meter = "meter" in wanted
    needs_analysis = "sections" in wanted or "key" in wanted or (with_meter and not with_tempo)
    analysis = full_analysis(mono, sr) if needs_analysis else None
    out: dict[str, Any] = {}
    confidence: dict[str, float] = {}
    if with_tempo:
        tempo_rows = tempo_candidates(mono, sr)
        if not 0 <= tempo_candidate < len(tempo_rows):
            raise ToolError(
                f"{tool}: tempo derivation found {len(tempo_rows)} candidate(s) in {path.name}, "
                f"so tempo_candidate {tempo_candidate} does not exist. Pass a smaller "
                "tempo_candidate, or give the tempo explicitly with tempo_bpm."
            )
        scratch.auto_tempo(
            mono,
            sr,
            candidate_index=tempo_candidate,
            apply_time_signatures=with_meter,
        )
        out["tempo_candidates"] = tempo_rows
        out["tempo_segments"] = _audio_ppq(project.read_tempo(scratch))
        confidence["tempo"] = tempo_rows[tempo_candidate]["confidence"]
        beats = libsonare.detect_beats(mono, sr)
        out["first_beat_sec"] = float(beats[0]) if len(beats) else None
    to_ppq = project.seconds_to_ppq_fn(scratch) if with_tempo else None
    if with_meter:
        if with_tempo:
            out["time_signatures"] = _audio_ppq(project.read_time_signatures(scratch))
        else:
            assert analysis is not None
            meter = analysis.time_signature
            out["time_signatures"] = (
                {"start_ppq": 0.0, "numerator": meter.numerator, "denominator": meter.denominator},
            )
    if analysis is not None and "sections" in wanted:
        sections = [
            {"start_sec": s.start_sec, "end_sec": s.end_sec, "label": s.name, "type": s.type}
            for s in analysis.sections
        ]
        out["section_segments"] = _timed(sections, to_ppq)
    if "key" in wanted:
        keys = list(
            ranked_keys(mono, sr, cast(libsonare.AnalysisResult, analysis))[:KEY_CANDIDATES]
        )
        out["key_candidates"] = tuple(keys)
        if keys:
            top = {k: v for k, v in keys[0].items() if k != "correlation"}
            segment = {"start_sec": 0.0, "end_sec": buffer.duration, **top}
            out["key_segments"] = _timed([segment], to_ppq)
            confidence["key"] = keys[0]["confidence"]
    if "chords" in wanted:
        chords = [c for c in libsonare.detect_chords(mono, sr).chords if c.quality != NO_CHORD]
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
    return Leadsheet("audio", path, confidence=confidence, **out)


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


def _from_project(tool: str, path: Path, wanted: tuple[Component, ...]) -> Leadsheet:
    loaded = project.load(tool, path)
    source = loaded.project
    out = _maps(source, wanted)
    if "key" in wanted:
        out["key_segments"] = tuple(project.as_record(r) for r in source.key_annotations())
    if "chords" in wanted:
        out["chord_segments"] = tuple(project.as_record(r) for r in source.chord_annotations())
    if "sections" in wanted:
        out["section_segments"] = tuple(project.as_record(r) for r in source.section_annotations())
    return Leadsheet("project", path, warnings=loaded.warnings, **out)
