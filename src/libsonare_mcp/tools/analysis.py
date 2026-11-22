"""Music analysis of one audio file: tempo, key, chords, structure, melody and more.

audio_analyze is read-only and uses the mono downmix at the file's own sample rate. Times in
results are seconds on the file's own timeline, even when a `range` was analysed; bar and beat
numbers count from the start of the analysed range. Heavy results are cached by file identity
in ``core.cache.analysis_cache``.

Bar/beat positions come from the analysis beat grid, extended backwards to the start of the
audio and forwards to its end, so every time maps to a bar and beat; a grid with fewer than
two beats yields ``null`` instead.
"""

from __future__ import annotations

import bisect
import math
from collections.abc import Sequence
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, field_validator

from ..core import audio_io, jobs, leadsheet
from ..core.errors import ToolError
from ..core.response import (
    DEFAULT_LIMIT,
    RESOLUTION_HELP,
    Resolution,
    num,
    page,
    series_points,
    summary_first,
)
from ..core.schema import (
    MAX_OFFSET,
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange, format_time

NAMING_ALLOW: dict[str, str] = {
    "bar": "1-based bar number, a position index",
    "beat": "1-based beat number inside the bar, a position index",
    "confidence": "estimator score in [0, 1]",
    "correlation": "correlation coefficient in [-1, 1]",
    "strength": "raw onset-envelope value, scale depends on the material",
    "energy_level": "relative section energy in [0, 1]",
    "pitch_range_octaves": "span of the melody in octaves; the unit list has no octave unit",
    "pitch_stability": "score in [0, 1]",
    "brightness": "timbre score in [0, 1]",
    "warmth": "timbre score in [0, 1]",
    "density": "timbre score in [0, 1]",
    "roughness": "timbre score in [0, 1]",
    "complexity": "timbre score in [0, 1]",
    "crest_factor": "peak-to-RMS amplitude ratio",
    "syncopation": "score in [0, 1]",
    "pattern_regularity": "score in [0, 1]",
    "tempo_stability": "score in [0, 1]",
}


LOW_CONFIDENCE = 0.5


def _pick(obj: Any, names: Sequence[str], digits: int = 3) -> dict[str, Any]:
    """Selected numeric/text attributes of a library result object."""
    out: dict[str, Any] = {}
    for name in names:
        value = getattr(obj, name, None)
        out[name] = (
            num(value, digits)
            if isinstance(value, float) and not isinstance(value, bool)
            else value
        )
    return out


class BeatGrid:
    """Maps a time to a 1-based ``(bar, beat)`` using the analysis beats and downbeats.

    The grid is extended backwards (by the median beat interval, then to a bar boundary) so
    the first bar starts at or before the start of the audio, and forwards to its end.
    """

    def __init__(
        self,
        beats: Sequence[float],
        downbeats: Sequence[int],
        numerator: int,
        duration: float,
    ) -> None:
        self.valid = len(beats) >= 2
        self.beats: list[float] = []
        self.starts: list[int] = []
        if not self.valid:
            return
        numerator = max(1, numerator)
        times = [float(t) for t in beats]
        interval = float(np.median(np.diff(times)))
        if interval <= 0:
            self.valid = False
            return
        lead = 0
        while times[0] - lead * interval > 0.25 * interval:
            lead += 1
        first_down = (downbeats[0] if downbeats else 0) + lead
        lead += (-first_down) % numerator
        front = [times[0] - k * interval for k in range(lead, 0, -1)]
        tail = []
        while times[-1] + len(tail) * interval < duration:
            tail.append(times[-1] + (len(tail) + 1) * interval)
        self.beats = front + times + tail
        actual = [d + lead for d in downbeats] if downbeats else [lead]
        starts = [actual[0] - j * numerator for j in range(actual[0] // numerator, 0, -1)]
        starts += actual
        while starts[-1] + numerator < len(self.beats):
            starts.append(starts[-1] + numerator)
        self.starts = starts

    def locate(self, t: float) -> tuple[int | None, int | None]:
        """The ``(bar, beat)`` containing second ``t``, or ``(None, None)`` without a grid."""
        if not self.valid:
            return None, None
        index = max(0, bisect.bisect_right(self.beats, t) - 1)
        bar = bisect.bisect_right(self.starts, index)
        if bar == 0:
            return 1, 1
        return bar, index - self.starts[bar - 1] + 1

    def tag(self, t: float) -> dict[str, Any]:
        """``{bar, beat}`` for a slice-relative time, as a response fragment."""
        bar, beat = self.locate(t)
        return {"bar": bar, "beat": beat}


Aspect = Literal[
    "tempo",
    "beats",
    "onsets",
    "meter",
    "key",
    "chords",
    "sections",
    "melody",
    "tuning",
    "timbre",
    "dynamics",
    "rhythm",
    "hits",
]
ASPECTS: tuple[str, ...] = tuple(Aspect.__args__)  # type: ignore[attr-defined]
DEFAULT_ASPECTS: list[Aspect] = ["tempo", "meter", "key", "chords", "sections"]
PagedList = Literal["beats", "onsets", "chords", "tempoCurve", "hits"]


class AnalyzeArgs(DetailArgs):
    path: str = Field(description="Audio file to analyze (wav, mp3, flac, ogg, opus, aiff, m4a).")
    aspects: list[Aspect] = Field(
        default_factory=lambda: list(DEFAULT_ASPECTS),
        min_length=1,
        description=(
            "What to report: tempo, beats, onsets, meter, key, chords, sections, melody, "
            "tuning, timbre, dynamics, rhythm, hits (percussive events with strength). "
            "Defaults to tempo, meter, key, chords, sections."
        ),
    )
    n_key_candidates: int = Field(
        default=3, ge=1, le=24, description="How many ranked key candidates to return (1-24)."
    )
    chords_seventh: bool = Field(
        default=False,
        description="Name seventh/extended chords (Cmaj7, G9); false reduces chords to triads.",
    )
    detect_chord_inversions: bool = Field(
        default=False, description="Detect inversions and write slash chords (C/E)."
    )
    chords_chroma_method: libsonare.ChordChromaMethod | None = Field(
        default=None,
        description=(
            "Chroma the chord detector reads: stft, nnls or cqt. Giving this or "
            "chords_min_duration_sec runs the standalone chord detector instead of the full "
            "analysis (its default is cqt); omit both for the analysis chords."
        ),
    )
    chords_min_duration_sec: float | None = Field(
        default=None,
        gt=0.0,
        le=30.0,
        description="Shortest chord kept, in seconds (standalone detector; its default is 0.3).",
    )
    chords_functions: bool = Field(
        default=False,
        description=(
            "Add each chord's roman numeral and harmonic function (tonic, subdominant, "
            "dominant, ...) relative to the reported key."
        ),
    )
    key_profile: libsonare.KeyProfile | None = Field(
        default=None,
        description=(
            "Key-profile table for the key estimate: krumhanslSchmuckler, temperley, shaath, "
            "faraldoEdmt, faraldoEdma, faraldoEdmm or bellmanBudge. Giving it or genre_hint "
            "ranks the keys by chroma alone; omit both for the full analysis key."
        ),
    )
    genre_hint: libsonare.GenreHint | None = Field(
        default=None,
        description=(
            "Genre prior for the key estimate: auto, edm, electronic, dance, pop, classical or "
            "jazz. See key_profile for how it changes the ranking."
        ),
    )
    compute_tempo_curve: bool = Field(
        default=False,
        description="Also return the local tempo at every beat, for material whose tempo moves.",
    )
    paged_list: PagedList | None = Field(
        default=None,
        alias="list",
        description=(
            "Which list 'offset' pages through: beats, onsets, chords, tempoCurve or hits. Omit it "
            "when only one of these lists is requested; the other lists start at their first "
            "item and obey 'limit'."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First item to return of the list chosen by 'list'; past the end returns "
        "an empty list and its total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=1000,
        description=(
            "Maximum items per paged list (beats, onsets, chords, tempoCurve, hits), 1-1000."
        ),
    )
    resolution: Resolution = Field(
        default="none",
        description=RESOLUTION_HELP + " With the melody aspect it returns melody_contour.",
    )
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP)

    @field_validator("aspects")
    @classmethod
    def _unique(cls, value: list[str]) -> list[str]:
        if len(set(value)) != len(value):
            raise ValueError("aspects must not repeat")
        return value


def _list_field(name: PagedList) -> str:
    """The response field a 'list' name pages."""
    return "tempo_curve" if name == "tempoCurve" else name


def _paged_names(args: AnalyzeArgs) -> list[PagedList]:
    """The lists this request returns that ``offset`` and ``limit`` page."""
    names: list[PagedList] = [n for n in ("beats", "onsets", "chords", "hits") if n in args.aspects]
    if "tempo" in args.aspects and args.compute_tempo_curve:
        names.append("tempoCurve")
    return names


def _check_paging(args: AnalyzeArgs) -> None:
    names = _paged_names(args)
    if args.paged_list is not None and args.paged_list not in names:
        raise ToolError(
            f"audio_analyze: list {args.paged_list!r} is not part of this request "
            f"(returned lists: {', '.join(names) or 'none'}). Request its aspect or name "
            "another list."
        )
    if args.paged_list is None and args.offset > 0 and len(names) != 1:
        raise ToolError(
            f"audio_analyze: offset {args.offset} needs 'list' when "
            f"{'no' if not names else 'several'} paged lists are returned "
            f"({', '.join(names) or 'none'}). Name the list to page through."
        )


def _run_analysis(buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext) -> Any:
    key = {
        "seventh": args.chords_seventh,
        "inversions": args.detect_chord_inversions,
        "curve": args.compute_tempo_curve,
    }

    def compute() -> Any:
        report = jobs.thread_progress(ctx)
        report(0.2, "analyzing")
        return leadsheet.full_analysis(
            buffer.mono(),
            buffer.sample_rate,
            use_triads_only=not args.chords_seventh,
            detect_chord_inversions=args.detect_chord_inversions,
            compute_tempo_curve=args.compute_tempo_curve,
        )

    return audio_io.cached(buffer, "analyze", key, compute)


def _key_name(row: dict[str, Any]) -> str:
    return f"{row['tonic']} {row['mode']}"


def _chord_source(buffer: audio_io.AudioBuffer, args: AnalyzeArgs, result: Any) -> list[Any]:
    """The analysis chords, or the standalone detector's when a chord option asks for it."""
    options = {
        "chroma_method": args.chords_chroma_method,
        "min_duration_sec": args.chords_min_duration_sec,
    }
    given = {k: v for k, v in options.items() if v is not None}
    if not given:
        return list(result.chords)
    key = {**given, "seventh": args.chords_seventh, "inversions": args.detect_chord_inversions}
    return list(
        audio_io.cached(
            buffer,
            "detect_chords",
            key,
            lambda: (
                libsonare.detect_chords(
                    cast(Any, buffer.mono()),
                    buffer.sample_rate,
                    use_triads_only=not args.chords_seventh,
                    detect_inversions=args.detect_chord_inversions,
                    **given,
                ).chords
            ),
        )
    )


def _chord_functions(chords: list[Any], key: dict[str, Any]) -> list[Any]:
    """Functional labels of ``chords`` in ``key``, one per chord."""
    found = libsonare.chord_functions(chords, (libsonare.PitchClass(key["tonic_pc"]), key["mode"]))
    return list(found) if len(found) == len(chords) else []


def _downbeat_indices(result: Any) -> list[int]:
    """Indices into ``result.beats`` of the beats that open a bar."""
    if not result.beats or not result.downbeats:
        return []
    times = np.array([b.time_sec for b in result.beats])
    return [int(np.argmin(np.abs(times - d.time_sec))) for d in result.downbeats]


def _analyze_blocking(
    buffer: audio_io.AudioBuffer, args: AnalyzeArgs, ctx: ToolContext
) -> dict[str, Any]:
    result = _run_analysis(buffer, args, ctx)
    aspects = set(args.aspects)
    full = args.detail == "full"
    offset = audio_io.window_offset(buffer)
    beat_times = [b.time_sec for b in result.beats]
    grid = BeatGrid(
        beat_times,
        _downbeat_indices(result),
        result.time_signature.numerator,
        buffer.duration,
    )
    data: dict[str, Any] = {}
    warnings: list[str] = []
    truncated: list[dict[str, Any]] = []

    def paged(rows: list[Any], token: PagedList) -> list[Any]:
        start = args.offset if args.paged_list in (None, token) else 0
        return page(rows, start, args.limit, _list_field(token), truncated)

    def at(t: float) -> dict[str, Any]:
        return {"time_sec": round(t + offset, 3), **grid.tag(t)}

    if not grid.valid:
        warnings.append("no beat grid was found, so bar and beat are null")
    if buffer.window:
        warnings.append(
            f"times are on the file's timeline; bar numbers count from {format_time(offset)}"
        )

    mono, sr = buffer.mono(), buffer.sample_rate
    if "tempo" in aspects:
        found_tempo = audio_io.cached(
            buffer, "tempo_candidates", {}, lambda: leadsheet.tempo_candidates(mono, sr)
        )
        best = found_tempo[0]
        candidates = [
            {
                "tempo_bpm": num(c["tempo_bpm"], 2),
                "confidence": num(c["confidence"]),
                "relation": c["label"],
            }
            for c in found_tempo
        ]
        tempo: dict[str, Any] = {
            "tempo_bpm": num(best["tempo_bpm"], 2),
            "confidence": num(best["confidence"]),
            "alternatives": candidates if full else candidates[:3],
        }
        data["tempo"] = tempo
        if best["confidence"] < LOW_CONFIDENCE:
            warnings.append(
                f"tempo confidence is {best['confidence']:.2f}; check half and double time "
                f"({best['tempo_bpm'] / 2:.1f} / {best['tempo_bpm'] * 2:.1f} BPM)"
            )
        if args.compute_tempo_curve:
            curve = [
                {"time_sec": round(t + offset, 3), "tempo_bpm": num(b, 2)}
                for t, b in zip(beat_times, result.beat_local_bpm, strict=False)
            ]
            data["tempo_curve"] = paged(curve, "tempoCurve")
    if "meter" in aspects:
        ts = result.time_signature
        meter: dict[str, Any] = {
            "numerator": ts.numerator,
            "denominator": ts.denominator,
            "confidence": num(ts.confidence),
        }
        if full:
            meter["alternatives"] = [
                {
                    "numerator": c.numerator,
                    "denominator": c.denominator,
                    "confidence": num(c.confidence),
                }
                for c in result.time_signature_candidates
            ]
        data["meter"] = meter
        if ts.confidence < LOW_CONFIDENCE:
            warnings.append(
                f"meter {ts.numerator}/{ts.denominator} has low confidence ({ts.confidence:.2f}); "
                "bar and beat numbers are approximate"
            )
    if "beats" in aspects:
        rows = []
        for b in result.beats:
            row = at(b.time_sec)
            if full:
                row["strength"] = num(b.strength)
            rows.append(row)
        data["beats"] = paged(rows, "beats")
    if "onsets" in aspects:
        onsets = audio_io.cached(
            buffer, "onsets", {}, lambda: audio_io.to_sonare(buffer).detect_onsets()
        )
        data["onsets"] = paged([at(float(t)) for t in onsets], "onsets")
    keys: list[dict[str, Any]] = []
    if "key" in aspects or args.chords_functions:
        keys = list(
            audio_io.cached(
                buffer,
                "ranked_keys",
                {"profile": args.key_profile, "genre_hint": args.genre_hint},
                lambda: leadsheet.ranked_keys(
                    mono, sr, result, profile=args.key_profile, genre_hint=args.genre_hint
                ),
            )
        )
    if "key" in aspects:
        data["key"] = {"name": _key_name(keys[0]), "confidence": num(keys[0]["confidence"])}
        data["key_candidates"] = [
            {
                "key": _key_name(c),
                "confidence": num(c["confidence"]),
                "correlation": num(c["correlation"]),
            }
            for c in keys[: args.n_key_candidates]
        ]
        if keys[0]["confidence"] < LOW_CONFIDENCE:
            warnings.append(
                f"key confidence is {keys[0]['confidence']:.2f}; compare key_candidates "
                "(relative major/minor pairs are easily confused)"
            )
    if "chords" in aspects:
        chords = _chord_source(buffer, args, result)
        functions = _chord_functions(chords, keys[0]) if args.chords_functions else []
        rows = []
        for index, c in enumerate(chords):
            row = {
                "start_sec": round(c.start_sec + offset, 3),
                "end_sec": round(c.end_sec + offset, 3),
                **grid.tag(c.start_sec),
                "symbol": c.name or f"{c.root_name}:{c.quality}",
                "confidence": num(c.confidence),
            }
            if full:
                row.update(root=c.root_name, quality=c.quality, bass=c.bass_name)
                # The standalone detector's chords carry no numeral; chords_functions adds it.
                row["roman"] = getattr(c, "roman_numeral", None) or None
            if functions:
                row["roman"] = functions[index].roman_numeral or None
                row["function"] = functions[index].function
            rows.append(row)
        data["chords"] = paged(rows, "chords")
        data["chord_count"] = len(chords)
    if "sections" in aspects:
        rows = []
        for s in result.sections:
            row = {
                "type": s.type,
                "start_sec": round(s.start_sec + offset, 3),
                "end_sec": round(s.end_sec + offset, 3),
                **grid.tag(s.start_sec),
            }
            if full:
                row.update(energy_level=num(s.energy_level), confidence=num(s.confidence))
            rows.append(row)
        data["sections"] = rows
        data["form"] = result.form
    if "hits" in aspects:
        events = audio_io.cached(
            buffer, "hits", {}, lambda: libsonare.extract_percussive_events(mono, sr)
        )
        rows = []
        for h in events:
            row = {**at(h.onset_sample / sr), "strength": num(h.strength)}
            if full:
                row.update(
                    end_sec=num(h.offset_sample / sr + offset),
                    peak_db=num(20.0 * math.log10(max(h.peak_amplitude, 1e-9)), 1),
                    percussive_ratio=num(h.percussive_ratio),
                )
            rows.append(row)
        data["hits"] = paged(rows, "hits")
        data["hit_count"] = len(events)
    if "melody" in aspects:
        m = result.melody
        data["melody"] = {
            "pitch_range_octaves": num(m.pitch_range_octaves),
            "pitch_stability": num(m.pitch_stability),
            "mean_frequency_hz": num(m.mean_frequency_hz, 2),
            "vibrato_rate_hz": num(m.vibrato_rate_hz, 2),
        }
        if args.resolution != "none" and m.points:
            times = np.array([p.time_sec for p in m.points])
            freqs = np.array(
                [np.nan if p.frequency_hz is None else p.frequency_hz for p in m.points]
            )
            data["melody_contour"] = series_points(
                times, freqs, args.resolution, offset, "frequency_hz", 2
            )
    if "tuning" in aspects:
        data["tuning"] = {
            "tuning_cents": num(result.tuning_cents, 1),
            "reference_hz": num(libsonare.tuning_to_reference_hz(result.tuning_cents), 2),
        }
    if "timbre" in aspects:
        data["timbre"] = _pick(
            result.timbre, ("brightness", "warmth", "density", "roughness", "complexity")
        )
    if "dynamics" in aspects:
        data["dynamics"] = _pick(
            result.dynamics,
            (
                "dynamic_range_db",
                "peak_db",
                "rms_db",
                "crest_factor",
                "loudness_range_lu",
                "is_compressed",
            ),
        )
    if "rhythm" in aspects:
        data["rhythm"] = _pick(
            result.rhythm, ("syncopation", "groove_type", "pattern_regularity", "tempo_stability")
        )

    data["summary"] = _analyze_summary(data)
    if truncated:
        data["truncated"] = truncated
    data["warnings"] = warnings
    return data


def _analyze_summary(data: dict[str, Any]) -> str:
    parts = []
    if "tempo" in data:
        t = data["tempo"]
        parts.append(f"tempo {t['tempo_bpm']} BPM (confidence {t['confidence']})")
    if "meter" in data:
        m = data["meter"]
        parts.append(f"meter {m['numerator']}/{m['denominator']} ({m['confidence']})")
    if "key" in data:
        parts.append(f"key {data['key']['name']} ({data['key']['confidence']})")
    if "chord_count" in data:
        parts.append(f"{data['chord_count']} chords")
    if "sections" in data:
        parts.append(f"{len(data['sections'])} sections")
    for name in ("beats", "onsets", "hits"):
        if name in data:
            parts.append(f"{len(data[name])} {name} listed")
    text = ", ".join(parts) if parts else "analysis done"
    return f"Analysis: {text}. Estimates carry confidence; see warnings and alternatives."


async def _analyze_handler(args: AnalyzeArgs, ctx: ToolContext) -> ToolResult:
    _check_paging(args)
    warnings: list[str] = []
    buffer = audio_io.accept_loaded(
        ctx,
        await jobs.run_blocking(
            audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
        ),
    )
    await ctx.progress(0.1, "decoded")
    data = await jobs.run_blocking(_analyze_blocking, buffer, args, ctx, ctx=ctx)
    names: list[PagedList] = (
        [args.paged_list] if args.paged_list is not None else _paged_names(args)
    )
    return ToolResult(summary_first(data, warnings), paged=tuple(map(_list_field, names)))


def _analyze_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "aspects": list(ASPECTS),
        "n_key_candidates": 24,
        "chords_seventh": True,
        "detect_chord_inversions": True,
        "compute_tempo_curve": True,
        "chords_chroma_method": "cqt",
        "chords_functions": True,
        "key_profile": "temperley",
        "genre_hint": "pop",
        "list": "chords",
        "limit": 1000,
        "resolution": "fine",
        "detail": "full",
    }


_ANALYZE_TRUNCATABLE = (
    "melody_contour",
    "tempo_curve",
    "beats",
    "onsets",
    "hits",
    "chords",
    "sections",
)


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="audio_analyze",
            title="Analyze tempo, key and chords",
            description=(
                "Analyses music: tempo (BPM) with alternatives, beats, onsets, meter (time "
                "signature), key with ranked candidates, a chord timeline with bar and beat, "
                "sections, melody, tuning, timbre, dynamics, rhythm and percussive hits, with "
                "roman numerals and harmonic functions on request. Use it to answer 'what "
                "is the BPM / key / chord progression / structure of this song'. Every estimate "
                "carries a confidence and the warnings say where it is shaky, for example a "
                "wrong meter or a half-time tempo; bar and beat are always attached even when "
                "the meter is doubtful. Tempo and key are the derivation project_create and "
                "midi_compose use; the first key candidate is the bass-weighted full-analysis "
                "key and the rest are ranked by chroma alone, so their confidences are not "
                "comparable, and hits are rule-based detections. Do not use it for loudness "
                "(audio_loudness), a single "
                "pitch track (audio_pitch) or raw spectral features (audio_features); symbolic "
                'files go to midi_read and theory_analyze. Example: {"path": "song.wav", '
                '"aspects": ["tempo", "key", "chords"], "chords_seventh": true}.'
            ),
            input_model=AnalyzeArgs,
            handler=_analyze_handler,
            read_only=True,
            truncatable=_ANALYZE_TRUNCATABLE,
            budget_probe=_analyze_probe,
        ),
    ]
