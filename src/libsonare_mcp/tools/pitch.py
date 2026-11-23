"""Pitch (f0) tracking and note segmentation of one audio file: audio_pitch.

The tool is read-only and uses the mono downmix at the file's own sample rate. Times in results
are seconds on the file's own timeline, even when a `range` was analysed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field, model_validator

from ..core import audio_io, catalog, jobs, paths
from ..core.errors import ToolError, is_library_error
from ..core.piece import TrackRef, smf_track_index
from ..core.pitch import note_name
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
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

NAMING_ALLOW: dict[str, str] = {
    "stability": "f0 stability of a note in [0, 1]",
}


# Tracker hop: 10 ms, at least 64 samples.
HOP_SEC = 0.01
MIN_HOP_SAMPLES = 64
# Analysis frame: periods of the lowest pitch it must hold, rounded up to a power of two
# within these bounds.
FRAME_PERIODS = 2.5
MIN_FRAME_SAMPLES = 2048
MAX_FRAME_SAMPLES = 16384


class PitchReference(StrictModel):
    key: str | None = Field(
        default=None,
        description="Key whose scale tones are the targets, for example 'C major' or 'A minor'.",
    )
    midi: str | None = Field(
        default=None,
        description="Standard MIDI file whose notes are the targets (the melody being performed).",
    )
    track: TrackRef = Field(
        default=1,
        description="With midi: the track whose notes are the targets, by its id (integer from "
        "1) or its unique name as midi_read lists them. Default 1, the first.",
    )

    @model_validator(mode="after")
    def _one(self) -> PitchReference:
        if (self.key is None) == (self.midi is None):
            raise ValueError("give exactly one of 'key' or 'midi'")
        return self


class PitchArgs(DetailArgs):
    path: str = Field(description="Audio file with a monophonic voice or instrument.")
    method: Literal["pyin", "yin"] = Field(
        default="pyin",
        description="pyin: probabilistic, robust, slower (length-limited); yin: fast, noisier.",
    )
    f0_min_hz: float = Field(
        default=65.0, ge=20.0, le=4000.0, description="Lowest pitch to track, in Hz."
    )
    f0_max_hz: float = Field(
        default=2093.0, ge=40.0, le=10000.0, description="Highest pitch to track, in Hz."
    )
    reference: PitchReference | None = Field(
        default=None,
        description=(
            "Report each note's deviation in cents against a key's scale ({key}) or against the "
            "notes of a MIDI file ({midi, track}). Omit to compare with equal temperament only."
        ),
    )
    note_pitch_detail: bool = Field(
        default=False,
        description=(
            "Split each note's pitch into its center, slow drift and vibrato: adds "
            "center_hz, drift_range_cents and vibrato_extent_cents to every note."
        ),
    )
    resolution: Resolution = Field(
        default="none", description=RESOLUTION_HELP + " Series are in Hz."
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First note to return; past the end returns an empty list and its total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT, ge=1, le=1000, description="Maximum notes to return, 1-1000."
    )
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP)

    @model_validator(mode="after")
    def _ordered(self) -> PitchArgs:
        if self.f0_max_hz <= self.f0_min_hz:
            raise ValueError(
                f"f0_max_hz ({self.f0_max_hz}) must be greater than f0_min_hz ({self.f0_min_hz})"
            )
        return self


@dataclass
class _Track:
    times: np.ndarray
    f0: np.ndarray
    voiced: np.ndarray
    prob: np.ndarray
    hop: int


def _frame_length(sr: int, f0_min_hz: float) -> int:
    need = FRAME_PERIODS * sr / f0_min_hz
    return int(min(MAX_FRAME_SAMPLES, max(MIN_FRAME_SAMPLES, 2 ** math.ceil(math.log2(need)))))


def _track_pitch(buffer: audio_io.AudioBuffer, args: PitchArgs) -> _Track:
    sr = buffer.sample_rate
    hop = max(MIN_HOP_SAMPLES, round(sr * HOP_SEC))
    frame = _frame_length(sr, args.f0_min_hz)
    if buffer.frames < frame:
        raise ToolError(
            f"audio_pitch: the audio is {buffer.duration:.3f} s, shorter than one analysis frame "
            f"({frame / sr:.3f} s). Pass a longer file or range."
        )
    fn = libsonare.pitch_pyin if args.method == "pyin" else libsonare.pitch_yin
    res = fn(
        cast(Any, buffer.mono()),
        sr,
        frame_length=frame,
        hop_length=hop,
        f0_min_hz=args.f0_min_hz,
        f0_max_hz=args.f0_max_hz,
    )
    f0 = np.asarray(res.f0, dtype=float)
    voiced = np.asarray(res.voiced_flag, dtype=bool) & np.isfinite(f0) & (f0 > 0)
    return _Track(
        times=np.arange(f0.size) * libsonare.frames_to_time(1, sr, hop),
        f0=np.where(voiced, f0, np.nan),
        voiced=voiced,
        prob=np.asarray(res.voiced_prob, dtype=float),
        hop=hop,
    )


def _extract_notes(buffer: audio_io.AudioBuffer, track: _Track) -> list[dict[str, Any]]:
    sr = buffer.sample_rate
    raw = libsonare.extract_notes(
        cast(Any, buffer.mono()),
        sr,
        np.nan_to_num(track.f0, nan=0.0),
        sr / track.hop,
        voiced=track.voiced.astype(int),
        voiced_prob=track.prob,
    )
    notes = []
    for n in raw:
        if not n.median_hz or n.median_hz <= 0:
            continue
        start, end = audio_io.sample_span_sec(n, sr)
        notes.append(
            {
                "start_sec": start,
                "end_sec": end,
                "f0_hz": float(n.median_hz),
                "midi_float": libsonare.hz_to_midi(float(n.median_hz)),
                "stability": float(n.f0_stability),
                "frames": (int(n.frame_start), int(n.frame_end)),
            }
        )
    return notes


def _note_pitch_detail(track: _Track, sr: int, note: dict[str, Any]) -> dict[str, Any]:
    """Centre, drift and vibrato of one note's f0 frames."""
    first, last = note["frames"]
    f0 = np.nan_to_num(track.f0[first:last], nan=0.0)
    parts = libsonare.decompose_note_pitch(
        f0, sr / track.hop, note["f0_hz"], voiced=track.voiced[first:last].astype(int)
    )
    drift = np.asarray(parts.drift_cents, dtype=float)
    vibrato = np.asarray(parts.vibrato_cents, dtype=float)
    return {
        "center_hz": num(parts.center_hz, 2),
        "drift_range_cents": num(np.ptp(drift), 1) if drift.size else None,
        "vibrato_extent_cents": num(np.abs(vibrato).max(), 1) if vibrato.size else None,
    }


def _scale_pitch_classes(tool: str, key: str) -> set[int]:
    lc = catalog.cantus()
    try:
        scale = lc.to_key_scale(key)
    except Exception as exc:
        if not is_library_error(exc):
            raise
        raise ToolError(
            f"{tool}: unknown key '{key}'. Use a tonic and a scale name such as 'C major', "
            "'A minor' or 'F# dorian'; music_catalog kind=scales lists the scale names."
        ) from exc
    root, mask = int(scale["rootPc"]), int(scale["modeMask12"])
    return {(root + i) % 12 for i in range(12) if mask >> i & 1}


def _deviate_to_scale(notes: list[dict[str, Any]], classes: set[int]) -> None:
    for note in notes:
        midi = note["midi_float"]
        best = min(((midi - s + 6.0) % 12.0 - 6.0 for s in classes), key=lambda d: abs(d))
        note["target_midi"] = round(midi - best)
        note["deviation_cents"] = best * 100.0


def _deviate_to_midi(
    tool: str, notes: list[dict[str, Any]], ref: PitchReference, offset: float
) -> None:
    smf = paths.resolve_input(tool, cast(str, ref.midi)).read_bytes()
    index = smf_track_index(tool, smf, ref.track)
    targets = libsonare.note_targets_from_smf(smf, track_index=index)
    for note in notes:
        best, overlap = None, 0.0
        for target in targets:
            # Notes are on the window timeline; the reference is on the file timeline.
            shared = min(note["end_sec"] + offset, target.end_sec) - max(
                note["start_sec"] + offset, target.start_sec
            )
            if shared > overlap:
                best, overlap = target, shared
        if best is not None:
            note["target_midi"] = round(best.target_midi)
            note["deviation_cents"] = (note["midi_float"] - best.target_midi) * 100.0


def _deviation_stats(notes: list[dict[str, Any]]) -> dict[str, Any]:
    dev = np.array([n["deviation_cents"] for n in notes if "deviation_cents" in n])
    if dev.size == 0:
        return {"n_matched": 0, "n_unmatched": len(notes)}
    return {
        "n_matched": int(dev.size),
        "n_unmatched": len(notes) - int(dev.size),
        "mean_cents": num(dev.mean(), 1),
        "mean_abs_cents": num(np.abs(dev).mean(), 1),
        "std_cents": num(dev.std(), 1),
        "max_abs_cents": num(np.abs(dev).max(), 1),
        "within_10_cents_ratio": num((np.abs(dev) <= 10).mean(), 3),
        "within_25_cents_ratio": num((np.abs(dev) <= 25).mean(), 3),
    }


def _pitch_blocking(buffer: audio_io.AudioBuffer, args: PitchArgs) -> dict[str, Any]:
    tool = "audio_pitch"
    sr = buffer.sample_rate
    if args.f0_max_hz >= sr / 2:
        raise ToolError(
            f"{tool}: f0_max_hz {args.f0_max_hz:g} is not below the Nyquist frequency "
            f"{sr / 2:g} Hz of this file. Lower f0_max_hz."
        )
    full = args.detail == "full"
    offset = audio_io.window_offset(buffer)
    track = audio_io.cached(
        buffer,
        "audio_pitch.track",
        {"method": args.method, "f0_min_hz": args.f0_min_hz, "f0_max_hz": args.f0_max_hz},
        lambda: _track_pitch(buffer, args),
    )
    voiced = track.f0[track.voiced]
    data: dict[str, Any] = {}
    if voiced.size == 0:
        data["summary"] = "No pitched (voiced) frames were found in this audio."
        data["f0"] = {"voiced_ratio": 0.0, "n_frames": int(track.f0.size)}
        data["notes"] = []
        data["warnings"] = [
            "no voiced frames; the audio may be unpitched, polyphonic or outside "
            "f0_min_hz-f0_max_hz"
        ]
        return data
    median = float(np.median(voiced))
    midi = libsonare.hz_to_midi(median)
    nearest = round(midi)
    f0_stats = {
        "method": args.method,
        "voiced_ratio": num(voiced.size / track.f0.size, 3),
        "median_hz": num(median, 2),
        "mean_hz": num(voiced.mean(), 2),
        "p10_hz": num(np.percentile(voiced, 10), 2),
        "p90_hz": num(np.percentile(voiced, 90), 2),
        "median_note": note_name(nearest),
        "median_note_offset_cents": num((midi - nearest) * 100.0, 1),
    }
    tuning_cents = (
        float(
            audio_io.cached(
                buffer,
                "tuning",
                {},
                lambda: libsonare.estimate_tuning(cast(Any, buffer.mono()), sr),
            )
        )
        * 100.0
    )
    tuning = {
        "tuning_cents": num(tuning_cents, 1),
        "reference_hz": num(libsonare.tuning_to_reference_hz(tuning_cents), 2),
    }

    notes = _extract_notes(buffer, track)
    ref = args.reference
    deviation: dict[str, Any] | None = None
    if ref is not None and notes:
        if ref.key is not None:
            _deviate_to_scale(notes, _scale_pitch_classes(tool, ref.key))
        else:
            _deviate_to_midi(tool, notes, ref, offset)
        deviation = _deviation_stats(notes)
    rows = []
    for n in notes:
        midi_n = round(n["midi_float"])
        row: dict[str, Any] = {
            "start_sec": num(n["start_sec"] + offset, 3),
            "end_sec": num(n["end_sec"] + offset, 3),
            "note": note_name(midi_n),
            "f0_hz": num(n["f0_hz"], 2),
            "note_offset_cents": num((n["midi_float"] - midi_n) * 100.0, 1),
        }
        if args.note_pitch_detail:
            row.update(_note_pitch_detail(track, sr, n))
        if "deviation_cents" in n:
            row["target"] = note_name(n["target_midi"])
            row["deviation_cents"] = num(n["deviation_cents"], 1)
        elif ref is not None:
            row["target"] = None
            row["deviation_cents"] = None
        if full:
            row["stability"] = num(n["stability"], 3)
        rows.append(row)
    deviation_text = ""
    if deviation is not None and deviation.get("mean_abs_cents") is not None:
        deviation_text = (
            f" Mean absolute deviation from the reference: {deviation['mean_abs_cents']} cents."
        )
    data["summary"] = (
        f"Median f0 {f0_stats['median_hz']} Hz ({f0_stats['median_note']} "
        f"{f0_stats['median_note_offset_cents']:+} cents), {f0_stats['voiced_ratio']:.0%} voiced, "
        f"{len(notes)} notes.{deviation_text}"
    )
    data["f0"] = f0_stats
    data["tuning"] = tuning
    if deviation is not None:
        data["deviation"] = deviation
    truncated: list[dict[str, Any]] = []
    data["notes"] = page(rows, args.offset, args.limit, "notes", truncated)
    if truncated:
        data["truncated"] = truncated
    if args.resolution != "none":
        data["f0_series"] = series_points(
            track.times, track.f0, args.resolution, offset, "f0_hz", 2
        )
    return data


async def _pitch_handler(args: PitchArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = audio_io.accept_loaded(
        ctx,
        await jobs.run_blocking(
            audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
        ),
        heavy=args.method == "pyin",
    )
    await ctx.progress(0.2, f"tracking pitch ({args.method})")
    data = await jobs.run_blocking(_pitch_blocking, buffer, args, ctx=ctx)
    return ToolResult(summary_first(data, warnings), paged=("notes",))


def _pitch_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.song_3min),
        "reference": {"key": "C major"},
        "note_pitch_detail": True,
        "resolution": "fine",
        "detail": "full",
    }


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name="audio_pitch",
            title="Track pitch (f0) and notes",
            description=(
                "Tracks the fundamental frequency of a monophonic voice or instrument with pYIN "
                "or YIN, segments it into notes, estimates the tuning offset, and reports each "
                "note's deviation in cents from equal temperament, from a key's scale or from "
                "the notes of a MIDI file; note_pitch_detail splits each note into center, "
                "drift and vibrato. Use it for intonation checks, singing accuracy, "
                "tuning (A=440?) and extracting a melody line. Do not use it for chords or "
                "polyphonic music (audio_analyze, audio_transcribe) or to correct pitch "
                "(audio_vocal). pYIN is limited to 15 minutes of audio; pass 'range' for "
                'longer files. Example: {"path": "vocal.wav", "reference": {"key": '
                '"A minor"}, "resolution": "medium"}.'
            ),
            input_model=PitchArgs,
            handler=_pitch_handler,
            read_only=True,
            truncatable=("f0_series", "notes"),
            budget_probe=_pitch_probe,
        ),
    ]
