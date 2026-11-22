"""project_create, project_read, project_edit and project_render over .sonare.json files.

The file is the core's Project JSON, read and written only through ``core.project``.
project_edit applies a batch of ops to one in-memory Project and writes only when every op
succeeded; an op addresses what an earlier op of the batch created as ``{"op": <index>}``.
An op whose libsonare entry this libsonare lacks refuses naming that entry; nothing is
approximated.
"""

from __future__ import annotations

import copy
import dataclasses
import os
import re
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any, Literal, cast, get_args

import libsonare
import numpy as np
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, catalog, jobs, leadsheet, paths, project
from ..core.audio_io import AudioWriteArgs
from ..core.errors import ToolError, not_supported
from ..core.schema import (
    DetailArgs,
    Fixtures,
    OneOf,
    PpqRange,
    StrictModel,
    ToolContext,
    ToolDef,
    ToolResult,
)

CREATE = "project_create"
READ = "project_read"
EDIT = "project_edit"
RENDER = "project_render"

MAX_OPS = 64
MAX_INPUTS = 16
MAX_ID = 2**32 - 1
MAX_OFFSET = 2**31 - 1
DEFAULT_LIMIT = 100
MAX_LIMIT = 1000
DEFAULT_TEMPO_BPM = 120.0
MAX_TEMPO_BPM = 1000.0
DEFAULT_SAMPLE_RATE = 48000
GAIN_DB_MIN = -120.0
GAIN_DB_MAX = 24.0
DEFAULT_TRACK_LUFS = -18.0
MAX_ZONES = 128
MAX_SCENE_ITEMS = 64
MAX_DELAY_SAMPLES = 192000
AUTO_TAG = "project"
PROJECT_EXT = project.PROJECT_SUFFIX.lstrip(".")

NAMING_ALLOW: dict[str, str] = {
    "quality": "a lossy encoder setting from 0 to 1, not a physical quantity",
    "destination": "a MIDI destination id, an identifier rather than a quantity",
    "key_fifths": "a key signature's count of sharps (positive) or flats (negative)",
    "confidence": "a 0-1 rating the core gives a derived value, not a physical quantity",
    "tempo": "the 0-1 confidence of the derived tempo inside derived_from.confidence",
    "key": "the 0-1 confidence of the derived key inside derived_from.confidence",
    "chords": "the mean 0-1 confidence of the derived chords inside derived_from.confidence",
    "smf_track": "a 0-based track index inside a .mid file, an ordinal rather than a quantity",
    "count_in_bars": "a count whose unit is the bar of the project's meter, named in the key",
    "analyze_input": "a 0-based index into 'inputs', an ordinal rather than a quantity",
    "tempo_candidate": "a 0-based tempo candidate index (primary, half, double)",
    "value": "an automation value whose unit is the lane target's (dB or pan)",
    "lane": "an automation lane id, an identifier rather than a quantity",
    "new_track": "a track address (id, name or op reference), not a quantity",
}

_FADE_FIELDS = ("fade_in_length_ppq", "fade_out_length_ppq", "fade_in_curve", "fade_out_curve")
_NOTE_PC = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}
_TONIC = re.compile(r"^([A-Ga-g])([#b]?)$")

# Interval sets (semitones mod 12) of libsonare's chord qualities, for reading chord symbols.
_QUALITY_INTERVALS: dict[frozenset[int], str] = {
    frozenset({0, 4, 7}): "major",
    frozenset({0, 3, 7}): "minor",
    frozenset({0, 3, 6}): "diminished",
    frozenset({0, 4, 8}): "augmented",
    frozenset({0, 4, 7, 10}): "dominant7",
    frozenset({0, 4, 7, 11}): "major7",
    frozenset({0, 3, 7, 10}): "minor7",
    frozenset({0, 2, 7}): "sus2",
    frozenset({0, 5, 7}): "sus4",
    frozenset({0, 2, 4, 7}): "add9",
    frozenset({0, 2, 3, 7}): "minorAdd9",
    frozenset({0, 3, 6, 9}): "dim7",
    frozenset({0, 3, 6, 10}): "halfDim7",
    frozenset({0, 2, 4, 7, 11}): "major9",
    frozenset({0, 2, 4, 7, 10}): "dominant9",
    frozenset({0, 2, 5, 7}): "sus2Add4",
    frozenset({0, 4, 7, 9}): "major6",
    frozenset({0, 3, 7, 9}): "minor6",
    frozenset({0, 3, 7, 11}): "minorMajor7",
    frozenset({0, 5, 7, 10}): "dominant7Sus4",
    frozenset({0, 2, 4, 5, 7, 10}): "dominant11",
    frozenset({0, 2, 4, 7, 9, 10}): "dominant13",
    frozenset({0, 1, 4, 7, 10}): "dominant7Flat9",
    frozenset({0, 3, 4, 7, 10}): "dominant7Sharp9",
}

Component = Literal["tempo", "meter", "key", "chords", "sections"]
TrackKind = Literal["audio", "midi", "aux"]
FadeCurve = Literal["linear", "equalPower", "exponential", "logarithmic"]
LoopMode = Literal["off", "loop"]
KeyMode = Literal["major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian"]
MarkerKind = Literal["marker", "text", "cuePoint"]
AutomationTarget = Literal["trackFaderDb", "trackPan", "sendDb", "width", "insertParam"]
# Scene pan-law tokens; the core's 'const4.5Db' is not a valid token name here.
PanLaw = Literal["const3Db", "const4p5Db", "const6Db", "linear0Db"]
_PAN_LAW = {"const4p5Db": "const4.5Db"}
AutomationCurve = Literal["linear", "exponential", "hold", "sCurve"]
PartRigMode = Literal["bank", "none", "chain"]
ListName = Literal[
    "tracks", "clips", "sources", "chords", "keys", "sections", "markers", "tempo", "automation"
]

# project_read lists that come from a reader this libsonare may lack.
_LIST_READERS = {
    "keys": "key_annotations",
    "chords": "chord_annotations",
    "sections": "section_annotations",
    "automation": "automation_lanes",
}


def _r(value: float, digits: int = 3) -> float:
    return round(float(value), digits)


def _gain(gain_db: float) -> float:
    return float(10.0 ** (gain_db / 20.0))


def _has_field(record: type, name: str) -> bool:
    return dataclasses.is_dataclass(record) and any(
        f.name == name for f in dataclasses.fields(record)
    )


def _stem(path: Path) -> str:
    name = path.name
    if name.endswith(project.PROJECT_SUFFIX):
        return name[: -len(project.PROJECT_SUFFIX)] or "project"
    return path.stem


def _project_file(path: Path) -> dict[str, Any]:
    return {"path": str(path), "kind": "project"}


def _concise(summary: dict[str, Any]) -> dict[str, Any]:
    """The project summary without the parts a concise response leaves to project_read."""
    out = {k: v for k, v in summary.items() if k not in ("scene", "warnings")}
    for key in ("tracks", "clips", "sources", "markers"):
        out[f"n_{key}"] = len(summary.get(key, []))
    return out


# --- addresses ------------------------------------------------------------------------------


class OpRef(StrictModel):
    """What an earlier op of the same batch created."""

    op: int = Field(
        ge=0,
        lt=MAX_OPS,
        description="0-based index of an earlier op in this batch; names the item it created.",
    )


TrackId = Annotated[int, Field(ge=1, le=MAX_ID)]
TrackName = Annotated[str, Field(min_length=1)]
TrackRef = TrackId | TrackName | OpRef
ItemRef = TrackId | OpRef

TRACK_HELP = (
    "The track: its id (integer >= 1), its name (a string, unique in the project; '3' is a "
    'name), or {"op": n} for the track op n of this batch created. Tracks imported from a '
    ".mid file may share names or have none; address them by id."
)
CLIP_HELP = 'The clip: its id (integer >= 1) or {"op": n} for the clip op n of this batch created.'


def _track_field() -> Any:
    return Field(description=TRACK_HELP)


def _clip_field() -> Any:
    return Field(description=CLIP_HELP)


def _op_field(name: str) -> Any:
    return Field(description=f"Operation name: '{name}'.")


def _ppq_field(what: str, **kw: Any) -> Any:
    return Field(description=f"{what}, in quarter notes (PPQ) from the project start.", **kw)


def _gain_db_field(what: str, **kw: Any) -> Any:
    return Field(
        ge=GAIN_DB_MIN,
        le=GAIN_DB_MAX,
        description=f"{what} in dB, {GAIN_DB_MIN:g} to +{GAIN_DB_MAX:g}.",
        **kw,
    )


# --- project_edit ops -----------------------------------------------------------------------


class AddTrackOp(StrictModel):
    """Add a track."""

    op: Literal["addTrack"] = _op_field("addTrack")
    kind: TrackKind = Field(description="'audio', 'midi' or 'aux'.")
    name: TrackName = Field(description="Track name (non-empty); later ops may address it by it.")


class RemoveTrackOp(StrictModel):
    """Remove a track and its clips."""

    op: Literal["removeTrack"] = _op_field("removeTrack")
    track: TrackRef = _track_field()


class RenameTrackOp(StrictModel):
    """Rename a track."""

    op: Literal["renameTrack"] = _op_field("renameTrack")
    track: TrackRef = _track_field()
    name: TrackName = Field(description="The new name (non-empty).")


class AddAudioClipOp(StrictModel):
    """Place an audio file on a track."""

    op: Literal["addAudioClip"] = _op_field("addAudioClip")
    track: TrackRef = _track_field()
    path: str = Field(description="Audio file path; stored as an absolute path with its sha256.")
    start_ppq: float = _ppq_field("Where the clip starts", ge=0)
    source_offset_ppq: float = Field(
        default=0.0,
        ge=0,
        description="How far into the file playback starts, in PPQ (default 0).",
    )
    length_ppq: float | None = Field(
        default=None, gt=0, description="Clip length in PPQ. Default: the rest of the file."
    )
    gain_db: float = _gain_db_field("Clip gain (default 0)", default=0.0)


class AddMidiClipOp(StrictModel):
    """Place a .mid file on a track as one MIDI clip."""

    op: Literal["addMidiClip"] = _op_field("addMidiClip")
    track: TrackRef = _track_field()
    path: str = Field(description="A .mid/.midi file path; write one with the midi_ tools.")
    start_ppq: float = _ppq_field("Where the clip starts (default 0)", default=0.0, ge=0)
    smf_track: int | None = Field(
        default=None,
        ge=0,
        description="0-based track of the .mid file to place. Default: all tracks merged.",
    )


class SetClipSourceOp(StrictModel):
    """Point an audio clip at another audio file."""

    op: Literal["setClipSource"] = _op_field("setClipSource")
    clip: ItemRef = _clip_field()
    path: str = Field(
        description="The new audio file (for example the output of audio_process or audio_vocal); "
        "the clip's length follows the new file."
    )


class RelinkSourceOp(StrictModel):
    """Point a source at a moved or changed file."""

    op: Literal["relinkSource"] = _op_field("relinkSource")
    source: TrackId = Field(description="The source id (project_read list 'sources').")
    path: str = Field(description="Where the file is now; the same path accepts changed content.")


class MoveClipOp(StrictModel):
    """Move a clip in time, to another track, or both."""

    op: Literal["moveClip"] = _op_field("moveClip")
    clip: ItemRef = _clip_field()
    new_start_ppq: float | None = _ppq_field("New start (default: unchanged)", default=None, ge=0)
    new_track: TrackRef | None = Field(
        default=None, description="Track to move the clip to (default: unchanged). " + TRACK_HELP
    )

    @model_validator(mode="after")
    def _some(self) -> MoveClipOp:
        if self.new_start_ppq is None and self.new_track is None:
            raise ValueError("moveClip needs new_start_ppq, new_track or both")
        return self


class TrimClipOp(StrictModel):
    """Change where a clip starts or how long it is."""

    op: Literal["trimClip"] = _op_field("trimClip")
    clip: ItemRef = _clip_field()
    new_start_ppq: float | None = _ppq_field("New start (default: unchanged)", default=None, ge=0)
    new_length_ppq: float | None = Field(
        default=None, gt=0, description="New length in PPQ (default: unchanged)."
    )

    @model_validator(mode="after")
    def _some(self) -> TrimClipOp:
        if self.new_start_ppq is None and self.new_length_ppq is None:
            raise ValueError("trimClip needs new_start_ppq, new_length_ppq or both")
        return self


class SplitClipOp(StrictModel):
    """Split a clip in two; ``created`` names the right part."""

    op: Literal["splitClip"] = _op_field("splitClip")
    clip: ItemRef = _clip_field()
    split_ppq: float = _ppq_field("Where to split, inside the clip", gt=0)


class DuplicateClipOp(StrictModel):
    """Copy a clip to another position on its track."""

    op: Literal["duplicateClip"] = _op_field("duplicateClip")
    clip: ItemRef = _clip_field()
    new_start_ppq: float = _ppq_field("Where the copy starts", ge=0)


class RemoveClipOp(StrictModel):
    """Remove a clip."""

    op: Literal["removeClip"] = _op_field("removeClip")
    clip: ItemRef = _clip_field()


class SetTrackOp(StrictModel):
    """Set a track's fader, pan, mute or solo; omitted fields keep their value."""

    op: Literal["setTrack"] = _op_field("setTrack")
    track: TrackRef = _track_field()
    gain_db: float | None = _gain_db_field("Fader gain", default=None)
    pan: float | None = Field(default=None, ge=-1, le=1, description="Pan, -1 (left) to 1.")
    mute: bool | None = Field(default=None, description="Mute the track.")
    solo: bool | None = Field(default=None, description="Solo the track.")

    @model_validator(mode="after")
    def _some(self) -> SetTrackOp:
        if all(v is None for v in (self.gain_db, self.pan, self.mute, self.solo)):
            raise ValueError("setTrack needs at least one of gain_db, pan, mute, solo")
        return self


class SetTrackRouteOp(StrictModel):
    """Route a track to a mixer-scene strip."""

    op: Literal["setTrackRoute"] = _op_field("setTrackRoute")
    track: TrackRef = _track_field()
    strip: str = Field(
        min_length=1,
        description="A strip id of the project's mixer scene (music_catalog kind "
        "'mixerPresets'), or 'master'.",
    )


class SetClipOp(StrictModel):
    """Set a clip's gain, fades, loop or warp mode; omitted fields keep their value."""

    op: Literal["setClip"] = _op_field("setClip")
    clip: ItemRef = _clip_field()
    gain_db: float | None = _gain_db_field("Clip gain", default=None)
    fade_in_length_ppq: float | None = Field(default=None, ge=0, description="Fade-in length.")
    fade_out_length_ppq: float | None = Field(default=None, ge=0, description="Fade-out length.")
    fade_in_curve: FadeCurve | None = Field(default=None, description="Fade-in curve.")
    fade_out_curve: FadeCurve | None = Field(default=None, description="Fade-out curve.")
    loop_mode: LoopMode | None = Field(default=None, description="'off' or 'loop'.")
    loop_length_ppq: float | None = Field(default=None, gt=0, description="Loop length.")
    loop_crossfade_ppq: float | None = Field(
        default=None, ge=0, description="Crossfade at the loop point."
    )
    warp_mode: libsonare.ProjectWarpMode | None = Field(
        default=None,
        description="How an audio clip follows the tempo map: 'off', 'repitch', 'tempoSync' or "
        "'timeStretch'.",
    )

    def fades(self) -> tuple[Any, ...]:
        return (
            self.fade_in_length_ppq,
            self.fade_out_length_ppq,
            self.fade_in_curve,
            self.fade_out_curve,
        )

    def loop(self) -> tuple[Any, ...]:
        return (self.loop_mode, self.loop_length_ppq, self.loop_crossfade_ppq)

    @model_validator(mode="after")
    def _some(self) -> SetClipOp:
        rest = (self.gain_db, self.warp_mode, *self.fades(), *self.loop())
        if all(v is None for v in rest):
            raise ValueError("setClip needs at least one field besides clip")
        return self


class GmDefaultInstrument(StrictModel):
    """The SoundFont-less General MIDI bank, voiced by the clips' programs."""

    kind: Literal["gmDefault"] = Field(description="'gmDefault'.")


PATCH_HELP = (
    "SynthPatch fields by their snake_case name (music_catalog kind 'synthPresets' shows a "
    'preset\'s full patch), e.g. {"waveform": "saw", "cutoff_hz": 2000, '
    '"amp_release_ms": 300}; given fields override the preset.'
)


class SynthInstrument(StrictModel):
    """A libsonare synth: a preset, a patch, or a preset with patch overrides."""

    kind: Literal["synth"] = Field(description="'synth'.")
    preset: str | None = Field(
        default=None,
        description="Synth preset name (music_catalog kind 'synthPresets'). Default: the "
        "plain patch.",
    )
    patch: dict[str, Any] | None = Field(default=None, description=PATCH_HELP)
    controller_profile: str | None = Field(
        default=None,
        description="How performance controllers drive the synth: 'gm', 'breath', "
        "'breathAftertouch' or 'mpe'.",
    )
    articulation: libsonare.Articulation | None = Field(
        default=None,
        description="Voice allocation: 'poly', 'monoRetrigger' or 'monoLegato'.",
    )


class BuiltinInstrument(StrictModel):
    """The core's simple built-in oscillator synth."""

    kind: Literal["builtin"] = Field(description="'builtin'.")
    waveform: libsonare.SynthWaveform = Field(
        default="sine", description="Oscillator: sine, saw, sawtooth, square or triangle."
    )
    gain_db: float = _gain_db_field("Output gain (default 0)", default=0.0)
    attack_ms: float | None = Field(default=None, ge=0, le=10000, description="Attack in ms.")
    decay_ms: float | None = Field(default=None, ge=0, le=10000, description="Decay in ms.")
    sustain: float | None = Field(default=None, ge=0, le=1, description="Sustain level, 0-1.")
    release_ms: float | None = Field(default=None, ge=0, le=10000, description="Release in ms.")
    polyphony: int | None = Field(default=None, ge=1, le=256, description="Voices, 1-256.")


class Sf2Instrument(StrictModel):
    """A program of a SoundFont file."""

    kind: Literal["sf2"] = Field(description="'sf2'.")
    sound_font_path: str = Field(description="The .sf2 file path.")
    bank_msb: int | None = Field(default=None, ge=0, le=127, description="Bank select MSB.")
    bank_lsb: int | None = Field(default=None, ge=0, le=127, description="Bank select LSB.")
    program: int | None = Field(
        default=None,
        ge=0,
        le=127,
        description="Program number, 0-127. Default: the programs the clips already carry.",
    )
    gs_efx_realization: libsonare.GsEfxRealization = Field(
        default="modern",
        description="How GS insertion effects are realized: 'modern' or 'classic'.",
    )


class SampleZone(StrictModel):
    """One audio file mapped onto a key and velocity range."""

    path: str = Field(description="Audio file of the sample; its mono downmix is played.")
    root_key: int = Field(
        default=60, ge=0, le=127, description="MIDI note that plays the file unshifted."
    )
    key_lo: int = Field(default=0, ge=0, le=127, description="Lowest MIDI note of the zone.")
    key_hi: int = Field(default=127, ge=0, le=127, description="Highest MIDI note of the zone.")
    vel_lo: int = Field(default=1, ge=1, le=127, description="Lowest velocity of the zone.")
    vel_hi: int = Field(default=127, ge=1, le=127, description="Highest velocity of the zone.")
    tune_cents: float = Field(default=0.0, ge=-1200, le=1200, description="Fine tune in cents.")
    gain_db: float = _gain_db_field("Zone gain (default 0)", default=0.0)
    loop_mode: libsonare.SampleDescLoopMode = Field(
        default="none",
        description="'none' plays once, 'continuous' loops, 'keyDown' loops while held.",
    )
    loop_start: int = Field(default=0, ge=0, description="Loop start, in samples of the file.")
    loop_end: int = Field(
        default=0, ge=0, description="Loop end, in samples of the file; used when looping."
    )

    @model_validator(mode="after")
    def _ranges(self) -> SampleZone:
        if self.key_lo > self.key_hi or self.vel_lo > self.vel_hi:
            raise ValueError("key_lo/vel_lo must not be above key_hi/vel_hi")
        if self.loop_mode != "none" and self.loop_end <= self.loop_start:
            raise ValueError("a looping zone needs loop_end after loop_start")
        return self


class SamplerInstrument(StrictModel):
    """A synth whose oscillator plays audio files mapped onto keys."""

    kind: Literal["sampler"] = Field(description="'sampler'.")
    zones: list[SampleZone] = Field(
        min_length=1, max_length=MAX_ZONES, description=f"1-{MAX_ZONES} sample zones."
    )
    patch: dict[str, Any] | None = Field(
        default=None, description="Envelope and filter overrides. " + PATCH_HELP
    )


Instrument = Annotated[
    GmDefaultInstrument | SynthInstrument | BuiltinInstrument | Sf2Instrument | SamplerInstrument,
    Field(discriminator="kind"),
]


class SetInstrumentOp(StrictModel):
    """Bind the instrument a MIDI track plays through."""

    op: Literal["setInstrument"] = _op_field("setInstrument")
    track: TrackRef = _track_field()
    instrument: Instrument = Field(description="What the track's destination plays.")


class SetProgramOp(StrictModel):
    """Set the program (and bank) a MIDI clip starts with."""

    op: Literal["setProgram"] = _op_field("setProgram")
    clip: ItemRef = _clip_field()
    program: int = Field(ge=0, le=127, description="Program number, 0-127.")
    channel: int = Field(default=0, ge=0, le=15, description="MIDI channel 0-15 (default 0).")
    bank_msb: int | None = Field(
        default=None, ge=0, le=127, description="Bank select MSB; give it with bank_lsb."
    )
    bank_lsb: int | None = Field(
        default=None, ge=0, le=127, description="Bank select LSB; give it with bank_msb."
    )

    @model_validator(mode="after")
    def _bank(self) -> SetProgramOp:
        if (self.bank_msb is None) != (self.bank_lsb is None):
            raise ValueError("bank_msb and bank_lsb go together; pass both or neither")
        return self


class RigInsert(StrictModel):
    """One processor of a part's insert chain."""

    processor: str = Field(description="Processor id (music_catalog kind 'processors').")
    params: dict[str, float | int | bool | str] = Field(
        default_factory=dict, description="Processor parameters by id."
    )


class SetPartRigOp(StrictModel):
    """Choose the rig one part (or every part) of a MIDI track's instrument plays through."""

    op: Literal["setPartRig"] = _op_field("setPartRig")
    track: TrackRef = _track_field()
    part: int | None = Field(
        default=None, ge=0, le=15, description="MIDI part 0-15. Default: every part."
    )
    mode: PartRigMode = Field(
        description="'bank' (the instrument's own rig), 'none' (dry) or 'chain' (inserts)."
    )
    inserts: list[RigInsert] | None = Field(
        default=None, min_length=1, max_length=8, description="1-8 inserts for mode 'chain'."
    )


class SetMixerSceneOp(StrictModel):
    """Replace the project's mixer scene with a preset."""

    op: Literal["setMixerScene"] = _op_field("setMixerScene")
    preset: str = Field(description="Mixer preset name (music_catalog kind 'mixerPresets').")


class SuggestMixOp(StrictModel):
    """Let the mixing assistant set the scene and route every track to it."""

    op: Literal["suggestMix"] = _op_field("suggestMix")
    target_track_lufs: float = Field(
        default=DEFAULT_TRACK_LUFS,
        ge=-60,
        le=0,
        description=f"Loudness each track is balanced toward (default {DEFAULT_TRACK_LUFS:g}).",
    )


SceneId = Annotated[str, Field(min_length=1, max_length=64)]
STRIP_HELP = (
    "A strip id of the project's mixer scene; a track routed with setTrackRoute plays "
    "through the strip of that id."
)
SCENE_HELP = "Needs the current scene: put setMixerScene or suggestMix earlier in the same batch."


class SurroundPan(StrictModel):
    """Surround position of a strip."""

    azimuth: float = Field(
        default=0.0, ge=-180, le=180, description="Direction in degrees, 0 = front centre."
    )
    divergence: float = Field(default=0.0, ge=0, le=1, description="Spread to other speakers.")
    lfe: float = Field(default=0.0, ge=0, le=1, description="Level sent to the LFE channel.")


class DualPan(StrictModel):
    """Positions of the left and right input in panMode 'dualPan'."""

    left: float = Field(ge=-1, le=1, description="Left input position, -1 (left) to 1.")
    right: float = Field(ge=-1, le=1, description="Right input position, -1 (left) to 1.")


class SetStripOp(StrictModel):
    """Add a mixer-scene strip or change one; omitted fields keep their value."""

    op: Literal["setStrip"] = _op_field("setStrip")
    strip: SceneId = Field(description=STRIP_HELP + " A new id adds a strip. " + SCENE_HELP)
    fader_db: float | None = _gain_db_field("Fader", default=None)
    input_trim_db: float | None = _gain_db_field("Input trim", default=None)
    vca_offset_db: float | None = _gain_db_field("Offset on top of the VCA group", default=None)
    pan: float | None = Field(default=None, ge=-1, le=1, description="Pan, -1 (left) to 1.")
    pan_mode: libsonare.PanMode | None = Field(
        default=None, description="'balance', 'stereoPan' or 'dualPan'."
    )
    pan_law: PanLaw | None = Field(
        default=None,
        description="Centre attenuation: 'const3Db', 'const4p5Db' (4.5 dB), 'const6Db' or "
        "'linear0Db'.",
    )
    dual_pan: DualPan | None = Field(default=None, description="Positions for panMode 'dualPan'.")
    width: float | None = Field(
        default=None, ge=0, le=2, description="Stereo width, 0 (mono) to 2; 1 keeps it."
    )
    surround_pan: SurroundPan | None = Field(default=None, description="Surround position.")
    polarity_invert_left: bool | None = Field(default=None, description="Invert the left input.")
    polarity_invert_right: bool | None = Field(default=None, description="Invert the right input.")
    channel_delay_samples: int | None = Field(
        default=None,
        ge=0,
        le=MAX_DELAY_SAMPLES,
        description=f"Delay of the strip in samples, 0-{MAX_DELAY_SAMPLES}.",
    )
    muted: bool | None = Field(default=None, description="Mute the strip.")
    soloed: bool | None = Field(default=None, description="Solo the strip.")
    solo_safe: bool | None = Field(default=None, description="Keep it audible when others solo.")
    output_bus: SceneId | None = Field(
        default=None, description="Bus the strip feeds (addBus), or 'master'."
    )


class AddBusOp(StrictModel):
    """Add a bus to the mixer scene."""

    op: Literal["addBus"] = _op_field("addBus")
    bus: SceneId = Field(description="New bus id, unique among buses. " + SCENE_HELP)
    role: libsonare.MixBusRole = Field(
        default="aux", description="'aux' (send return), 'submix' (group) or 'master'."
    )
    output_bus: SceneId | None = Field(
        default=None, description="Bus this bus feeds. Default: master."
    )


class RemoveBusOp(StrictModel):
    """Remove a bus, its connections and the sends to it."""

    op: Literal["removeBus"] = _op_field("removeBus")
    bus: SceneId = Field(description="The bus id. " + SCENE_HELP)


class AddSendOp(StrictModel):
    """Send a strip to a bus."""

    op: Literal["addSend"] = _op_field("addSend")
    strip: SceneId = Field(description="The sending strip. " + SCENE_HELP)
    send: SceneId = Field(description="New send id, unique on the strip.")
    bus: SceneId = Field(description="The destination bus id.")
    send_db: float = _gain_db_field("Send level (default 0)", default=0.0)
    timing: libsonare.SendTiming = Field(
        default="postFader", description="'preFader' or 'postFader' (default)."
    )


class RemoveSendOp(StrictModel):
    """Remove a send from a strip."""

    op: Literal["removeSend"] = _op_field("removeSend")
    strip: SceneId = Field(description="The sending strip. " + SCENE_HELP)
    send: SceneId = Field(description="The send id.")


class AddVcaGroupOp(StrictModel):
    """Add a VCA group: one gain that offsets the faders of its member strips."""

    op: Literal["addVcaGroup"] = _op_field("addVcaGroup")
    group: SceneId = Field(description="New group id. " + SCENE_HELP)
    gain_db: float = _gain_db_field("Group gain (default 0)", default=0.0)
    members: list[SceneId] = Field(
        min_length=1, max_length=MAX_SCENE_ITEMS, description="Member strip ids."
    )


class RemoveVcaGroupOp(StrictModel):
    """Remove a VCA group."""

    op: Literal["removeVcaGroup"] = _op_field("removeVcaGroup")
    group: SceneId = Field(description="The group id. " + SCENE_HELP)


class SetSidechainOp(StrictModel):
    """Key an insert of a strip or bus from another strip or bus (ducking, gating)."""

    op: Literal["setSidechain"] = _op_field("setSidechain")
    strip: SceneId = Field(description="Strip or bus holding the insert. " + SCENE_HELP)
    insert_index: int = Field(
        ge=0, lt=MAX_SCENE_ITEMS, description="0-based index into its inserts."
    )
    source: SceneId | None = Field(
        description="Strip or bus id whose signal keys the insert; null removes the key."
    )


class SetOverlapPolicyOp(StrictModel):
    """Choose whether clips on one track may overlap."""

    op: Literal["setOverlapPolicy"] = _op_field("setOverlapPolicy")
    policy: libsonare.ProjectOverlapPolicy = Field(description="'disallow' or 'allow'.")


class TempoSegment(StrictModel):
    """One tempo segment."""

    start_ppq: float = _ppq_field("Segment start", ge=0)
    tempo_bpm: float = Field(gt=0, le=MAX_TEMPO_BPM, description="Tempo in quarter notes/minute.")
    end_tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=MAX_TEMPO_BPM,
        description="Tempo at the segment end for a ramp. Default: constant.",
    )


class SetTempoSegmentsOp(StrictModel):
    """Replace the tempo map; audio clips keep their place in seconds."""

    op: Literal["setTempoSegments"] = _op_field("setTempoSegments")
    segments: list[TempoSegment] = Field(
        min_length=1, description="The whole map; the first segment starts at start_ppq 0."
    )

    @field_validator("segments")
    @classmethod
    def _first(cls, value: list[TempoSegment]) -> list[TempoSegment]:
        if value[0].start_ppq != 0:
            raise ValueError("the first tempo segment must start at start_ppq 0")
        return value


class MeterSegment(StrictModel):
    """One time-signature segment."""

    start_ppq: float = _ppq_field("Segment start", ge=0)
    numerator: int = Field(ge=1, le=32, description="Beats per bar, 1-32.")
    denominator: Annotated[int, OneOf(1, 2, 4, 8, 16, 32)] = Field(
        description="Beat unit: 1, 2, 4, 8, 16 or 32."
    )


class SetTimeSignaturesOp(StrictModel):
    """Replace the time-signature map."""

    op: Literal["setTimeSignatures"] = _op_field("setTimeSignatures")
    segments: list[MeterSegment] = Field(
        min_length=1, description="The whole map; the first segment starts at start_ppq 0."
    )

    @field_validator("segments")
    @classmethod
    def _first(cls, value: list[MeterSegment]) -> list[MeterSegment]:
        if value[0].start_ppq != 0:
            raise ValueError("the first time-signature segment must start at start_ppq 0")
        return value


class _Span(StrictModel):
    start_ppq: float = _ppq_field("Start", ge=0)
    end_ppq: float = _ppq_field("End, after start_ppq", gt=0)

    @model_validator(mode="after")
    def _ordered(self) -> _Span:
        if self.end_ppq <= self.start_ppq:
            raise ValueError(f"end_ppq ({self.end_ppq}) must be after start_ppq ({self.start_ppq})")
        return self


class KeySegment(_Span):
    """One key annotation."""

    tonic: str = Field(description="Tonic note name: C, C#, Db ... B.")
    mode: KeyMode = Field(description="Mode: major, minor or a church mode.")

    @field_validator("tonic")
    @classmethod
    def _tonic(cls, value: str) -> str:
        if _TONIC.match(value.strip()) is None:
            raise ValueError(f"tonic '{value}' is not a note name such as C, F# or Bb")
        return value


class ChordSegment(_Span):
    """One chord annotation."""

    symbol: str = Field(min_length=1, description="Chord symbol such as Am, G7, Cmaj7, D/F#.")


class SectionSegment(_Span):
    """One section annotation."""

    label: str = Field(min_length=1, description="Section label such as verse or chorus.")


class AnnotateKeysOp(StrictModel):
    """Replace the key annotations."""

    op: Literal["annotateKeys"] = _op_field("annotateKeys")
    segments: list[KeySegment] = Field(description="The whole stream; [] clears it.")


class AnnotateChordsOp(StrictModel):
    """Replace the chord annotations."""

    op: Literal["annotateChords"] = _op_field("annotateChords")
    segments: list[ChordSegment] = Field(description="The whole stream; [] clears it.")


class AnnotateSectionsOp(StrictModel):
    """Replace the section annotations."""

    op: Literal["annotateSections"] = _op_field("annotateSections")
    segments: list[SectionSegment] = Field(description="The whole stream; [] clears it.")


class SetMarkerOp(StrictModel):
    """Add a marker."""

    op: Literal["setMarker"] = _op_field("setMarker")
    position_ppq: float = _ppq_field("Marker position", ge=0)
    name: str = Field(min_length=1, description="Marker name.")
    kind: MarkerKind = Field(default="marker", description="'marker', 'text' or 'cuePoint'.")


class AutomationPoint(StrictModel):
    """One breakpoint of an automation lane."""

    position_ppq: float = _ppq_field("Breakpoint position", ge=0)
    value: float = Field(
        ge=GAIN_DB_MIN,
        le=GAIN_DB_MAX,
        description="dB for a trackFaderDb or sendDb lane, -1 to 1 for a trackPan lane, 0-2 for "
        "a width lane, the parameter's own unit for insertParam.",
    )
    curve_to_next: AutomationCurve = Field(
        default="linear", description="Curve to the next point: linear, exponential, hold, sCurve."
    )


TARGET_HELP = "'trackFaderDb', 'trackPan', 'sendDb', 'width' or 'insertParam'."


class AddAutomationLaneOp(StrictModel):
    """Add an automation lane to a track."""

    op: Literal["addAutomationLane"] = _op_field("addAutomationLane")
    track: TrackRef = _track_field()
    target: AutomationTarget = Field(description=TARGET_HELP)
    points: list[AutomationPoint] = Field(min_length=1, description="Breakpoints, 1 or more.")

    @model_validator(mode="after")
    def _range(self) -> AddAutomationLaneOp:
        if self.target == "trackPan" and any(abs(p.value) > 1 for p in self.points):
            raise ValueError("trackPan values are -1 to 1")
        return self


LaneRef = TrackId | OpRef
LANE_HELP = 'The lane: its id on the track, or {"op": n} for the lane op n of this batch created.'


class EditAutomationLaneOp(StrictModel):
    """Replace the breakpoints of an automation lane."""

    op: Literal["editAutomationLane"] = _op_field("editAutomationLane")
    track: TrackRef = _track_field()
    lane: LaneRef = Field(description=LANE_HELP)
    points: list[AutomationPoint] = Field(min_length=1, description="Breakpoints, 1 or more.")


class RemoveAutomationLaneOp(StrictModel):
    """Remove an automation lane."""

    op: Literal["removeAutomationLane"] = _op_field("removeAutomationLane")
    track: TrackRef = _track_field()
    lane: LaneRef = Field(description=LANE_HELP)


class AutomationFromMidiCcOp(StrictModel):
    """Turn a MIDI clip's controller moves into an automation lane of a track."""

    op: Literal["automationFromMidiCc"] = _op_field("automationFromMidiCc")
    track: TrackRef = _track_field()
    target: AutomationTarget = Field(description=TARGET_HELP)
    clip: ItemRef = Field(
        description="The MIDI clip whose controller events are read. " + CLIP_HELP
    )
    kind: libsonare.ProjectMidiCcBindingKind = Field(
        default="controlChange7",
        description="'controlChange7', 'controlChange14' (MSB + LSB pair), 'rpn' or 'nrpn'.",
    )
    cc_number: int = Field(ge=0, le=127, description="Controller number (the MSB for 14-bit).")
    cc_lsb_number: int = Field(
        default=0, ge=0, le=127, description="LSB controller number for 'controlChange14'."
    )
    selector_msb: int = Field(default=0, ge=0, le=127, description="RPN / NRPN number MSB.")
    selector_lsb: int = Field(default=0, ge=0, le=127, description="RPN / NRPN number LSB.")
    channel: int | None = Field(
        default=None, ge=0, le=15, description="MIDI channel 0-15. Default: any channel."
    )
    min_value: float = Field(description="Lane value at controller 0 (dB or pan).")
    max_value: float = Field(description="Lane value at the controller's maximum.")


EditOp = Annotated[
    AddTrackOp
    | RemoveTrackOp
    | RenameTrackOp
    | AddAudioClipOp
    | AddMidiClipOp
    | SetClipSourceOp
    | RelinkSourceOp
    | MoveClipOp
    | TrimClipOp
    | SplitClipOp
    | DuplicateClipOp
    | RemoveClipOp
    | SetTrackOp
    | SetTrackRouteOp
    | SetClipOp
    | SetInstrumentOp
    | SetProgramOp
    | SetPartRigOp
    | SetMixerSceneOp
    | SuggestMixOp
    | SetStripOp
    | AddBusOp
    | RemoveBusOp
    | AddSendOp
    | RemoveSendOp
    | AddVcaGroupOp
    | RemoveVcaGroupOp
    | SetSidechainOp
    | SetOverlapPolicyOp
    | SetTempoSegmentsOp
    | SetTimeSignaturesOp
    | AnnotateKeysOp
    | AnnotateChordsOp
    | AnnotateSectionsOp
    | SetMarkerOp
    | AddAutomationLaneOp
    | EditAutomationLaneOp
    | RemoveAutomationLaneOp
    | AutomationFromMidiCcOp,
    Field(discriminator="op"),
]


class EditArgs(DetailArgs):
    """Arguments of project_edit."""

    path: str = Field(description="The project file (.sonare.json) to edit.")
    ops: list[EditOp] = Field(
        min_length=1,
        max_length=MAX_OPS,
        description=f"1-{MAX_OPS} ops applied in order; all or none take effect.",
    )
    output: str | None = Field(
        default=None,
        description="Write the result to this .sonare.json file instead of updating 'path'.",
    )
    overwrite: bool = Field(default=False, description="Replace an existing 'output' file.")
    dry_run: bool = Field(
        default=False, description="Apply the ops to a scratch copy and report; write nothing."
    )


@dataclass
class _Batch:
    """The project being edited and what the ops so far created."""

    loaded: project.LoadedProject
    created: dict[int, tuple[str, int]] = field(default_factory=dict)
    lanes: dict[int, tuple[int, str]] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    scene: dict[str, Any] | None = None

    @property
    def project(self) -> libsonare.Project:
        return self.loaded.project

    def record(self, index: int, kind: str, ident: int, **extra: Any) -> None:
        self.created[index] = (kind, ident)
        self.records.append({"op_index": index, "kind": kind, "id": ident, **extra})


def _earlier(where: str, index: int, ref: OpRef, kind: str, batch: _Batch) -> int:
    if ref.op >= index:
        raise ToolError(
            f'{where}: {{"op": {ref.op}}} does not name an earlier op. Reference an op with '
            f"an index below {index}."
        )
    made = batch.created.get(ref.op)
    if made is None or made[0] != kind:
        raise ToolError(
            f'{where}: {{"op": {ref.op}}} names an op that created no {kind}. Reference the '
            f"op that added the {kind}, or pass its id."
        )
    return made[1]


def _track(where: str, index: int, ref: int | str | OpRef, batch: _Batch) -> libsonare.ProjectTrack:
    tracks = batch.project.tracks()
    if isinstance(ref, OpRef):
        ident = _earlier(where, index, ref, "track", batch)
        return next(t for t in tracks if t.id == ident)
    if isinstance(ref, int):
        found = [t for t in tracks if t.id == ref]
        if not found:
            raise ToolError(
                f"{where}: track {ref} does not exist. Pass an id or name from project_read "
                "list 'tracks'."
            )
        return found[0]
    named = [t for t in tracks if t.name == ref]
    if not named:
        raise ToolError(
            f"{where}: no track is named '{ref}'. Pass an id or name from project_read list "
            "'tracks'."
        )
    if len(named) > 1:
        ids = ", ".join(str(t.id) for t in named)
        raise ToolError(f"{where}: {len(named)} tracks are named '{ref}' (ids {ids}). Pass the id.")
    return named[0]


def _clip(where: str, index: int, ref: int | OpRef, batch: _Batch) -> libsonare.ProjectClip:
    ident = _earlier(where, index, ref, "clip", batch) if isinstance(ref, OpRef) else ref
    found = [c for c in batch.project.clips() if c.id == ident]
    if not found:
        raise ToolError(
            f"{where}: clip {ident} does not exist. Pass an id from project_read list 'clips'."
        )
    return found[0]


def _midi_track(where: str, track: libsonare.ProjectTrack) -> int:
    if track.kind != "midi":
        raise ToolError(
            f"{where}: track {track.id} is an {track.kind} track; this op applies to MIDI tracks."
        )
    return track.midi_destination_id


def _entry(where: str, name: str, what: str, owner: Any = None) -> Callable[..., Any]:
    """``Project.<name>`` of the edited project, or the refusal naming it."""
    fn = getattr(owner, name, None)
    if fn is None:
        raise not_supported(where, what, f"Project.{name}")
    return fn


def _tonic_pc(text: str) -> int:
    match = cast(re.Match[str], _TONIC.match(text.strip()))
    letter, accidental = match.groups()
    return (_NOTE_PC[letter.upper()] + {"": 0, "#": 1, "b": -1}[accidental]) % 12


def _chord_fields(where: str, symbol: str) -> dict[str, object]:
    """The annotation fields of a chord symbol, through libsonare's own conversion."""
    result = cast(dict[str, Any], catalog.cantus().try_parse_chord_symbol(symbol))
    if not result["ok"]:
        raise ToolError(
            f"{where}: '{symbol}' is not a chord symbol. Write symbols such as Am, G7, Cmaj7 "
            "or D/F#."
        )
    parsed = cast(dict[str, Any], result["value"])
    intervals = frozenset(int(i) % 12 for i in parsed["intervals"])
    quality = _QUALITY_INTERVALS.get(intervals)
    if quality is None:
        raise ToolError(
            f"{where}: chord '{symbol}' has no libsonare chord quality. Use a triad, a "
            "seventh, sixth, ninth, eleventh or thirteenth chord, or a sus chord."
        )
    bass = parsed.get("bassPc")
    chord = libsonare.Chord(
        root=libsonare.PitchClass(int(parsed["rootPc"])),
        quality=quality,
        start_sec=0.0,
        end_sec=0.0,
        confidence=1.0,
        bass=None if bass is None else libsonare.PitchClass(int(bass)),
    )
    return libsonare.chord_symbol_from_analysis(chord)


OpFn = Callable[[str, int, Any, _Batch], None]


def _add_track(where: str, i: int, op: AddTrackOp, b: _Batch) -> None:
    if op.kind == "midi":
        ident = project.add_midi_track(b.project, op.name)
    else:
        ident = b.project.add_track(op.kind, name=op.name)
    b.record(i, "track", ident)


def _remove_track(where: str, i: int, op: RemoveTrackOp, b: _Batch) -> None:
    b.project.remove_track(_track(where, i, op.track, b).id)


def _rename_track(where: str, i: int, op: RenameTrackOp, b: _Batch) -> None:
    b.project.rename_track(_track(where, i, op.track, b).id, op.name)


def _add_audio_clip(where: str, i: int, op: AddAudioClipOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    clip = project.add_audio_clip(
        where,
        b.project,
        track.id,
        op.path,
        op.start_ppq,
        source_offset_ppq=op.source_offset_ppq,
        length_ppq=op.length_ppq,
        gain=_gain(op.gain_db),
    )
    b.record(i, "clip", clip)


def _add_midi_clip(where: str, i: int, op: AddMidiClipOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    kind, _ = project.reference_kind(where, op.path)
    if kind != "midi":
        raise ToolError(f"{where}: {op.path} is not a .mid/.midi file. Pass a MIDI file.")
    clip = project.add_midi_clip_from_smf(
        where, b.project, track.id, op.path, op.start_ppq, op.smf_track
    )
    b.record(i, "clip", clip)


def _set_clip_source(where: str, i: int, op: SetClipSourceOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    if clip.source_kind != "audio":
        raise ToolError(f"{where}: clip {clip.id} is a MIDI clip; setClipSource needs audio.")
    project.set_clip_source(where, b.project, clip.id, op.path)


def _relink_source(where: str, i: int, op: RelinkSourceOp, b: _Batch) -> None:
    p = b.project
    relink = _entry(where, "relink_source", "relinkSource", p)
    found = [s for s in p.sources() if s.id == op.source]
    if not found:
        raise ToolError(
            f"{where}: source {op.source} does not exist. Pass an id from project_read list "
            "'sources'."
        )
    resolved = paths.resolve_input(where, op.path)
    relink(op.source, str(resolved))
    p.set_audio_source_metadata(
        op.source,
        content_hash=project.file_sha256(resolved),
        external_stem_role=found[0].external_stem_role,
    )


def _move_clip(where: str, i: int, op: MoveClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    target = None if op.new_track is None else _track(where, i, op.new_track, b).id
    start = clip.start_ppq if op.new_start_ppq is None else op.new_start_ppq
    b.project.move_clip(clip.id, start, new_track_id=target)


def _trim_clip(where: str, i: int, op: TrimClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    start = clip.start_ppq if op.new_start_ppq is None else op.new_start_ppq
    length = clip.length_ppq if op.new_length_ppq is None else op.new_length_ppq
    b.project.trim_clip(clip.id, start, length)


def _split_clip(where: str, i: int, op: SplitClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    b.record(i, "clip", b.project.split_clip(clip.id, op.split_ppq))


def _duplicate_clip(where: str, i: int, op: DuplicateClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    b.record(i, "clip", b.project.duplicate_clip(clip.id, op.new_start_ppq))


def _remove_clip(where: str, i: int, op: RemoveClipOp, b: _Batch) -> None:
    b.project.remove_clip(_clip(where, i, op.clip, b).id)


def _set_track(where: str, i: int, op: SetTrackOp, b: _Batch) -> None:
    ident = _track(where, i, op.track, b).id
    p = b.project
    if op.gain_db is not None:
        p.set_track_gain(ident, _gain(op.gain_db))
    if op.pan is not None:
        p.set_track_pan(ident, op.pan)
    if op.mute is not None:
        p.set_track_mute(ident, op.mute)
    if op.solo is not None:
        p.set_track_solo(ident, op.solo)


def _set_track_route(where: str, i: int, op: SetTrackRouteOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    # The core sets strip and output target together; the output target must be read back.
    if not _has_field(libsonare.ProjectTrack, "output_target"):
        raise not_supported(where, "setTrackRoute", "ProjectTrack.output_target")
    b.project.set_track_route(
        track.id,
        channel_strip_ref=None if op.strip == "master" else op.strip,
        output_target=getattr(track, "output_target", None),
    )


def _set_clip(where: str, i: int, op: SetClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    p = b.project
    if op.gain_db is not None:
        p.set_clip_gain(clip.id, _gain(op.gain_db))
    fades = op.fades()
    if any(v is not None for v in fades):
        if any(v is None for v in fades) and not _has_field(
            libsonare.ProjectClip, "fade_in_length_ppq"
        ):
            raise not_supported(
                where, "setClip with only some fade fields", "ProjectClip.fade_in_length_ppq"
            )
        current = [getattr(clip, name, None) for name in _FADE_FIELDS]
        fade_in, fade_out, curve_in, curve_out = cast(
            list[Any],
            [
                given if given is not None else now
                for given, now in zip(fades, current, strict=True)
            ],
        )
        p.set_clip_fade(
            clip.id, fade_in, fade_out, fade_in_curve=curve_in, fade_out_curve=curve_out
        )
    if any(v is not None for v in op.loop()):
        crossfade = op.loop_crossfade_ppq
        if crossfade is None:
            if not _has_field(libsonare.ProjectClip, "loop_crossfade_ppq"):
                raise not_supported(
                    where, "setClip without loop_crossfade_ppq", "ProjectClip.loop_crossfade_ppq"
                )
            crossfade = getattr(clip, "loop_crossfade_ppq", 0.0)
        p.set_clip_loop(
            clip.id,
            op.loop_mode or clip.loop_mode,
            op.loop_length_ppq if op.loop_length_ppq is not None else clip.loop_length_ppq,
            crossfade,
        )
    if op.warp_mode is not None:
        p.set_clip_warp_mode(clip.id, op.warp_mode)


_PATCH_FIXED = ("preset", "sample_bank", "sample_set", "mod_routings")


def _patch(where: str, preset: str | None, overrides: dict[str, Any] | None, **fixed: Any) -> Any:
    """A synth preset name, or a SynthPatch of the preset with ``overrides`` and ``fixed``."""
    if preset is not None:
        preset = catalog.require_name(where, "synth preset", preset, catalog.synth_preset_names())
    given = dict(overrides or {})
    allowed = {f.name for f in dataclasses.fields(libsonare.SynthPatch)} - set(_PATCH_FIXED)
    unknown = sorted(set(given) - allowed)
    if unknown:
        raise ToolError(
            f"{where}: patch has no field '{unknown[0]}'. Use SynthPatch field names such as "
            f"waveform, cutoff_hz or amp_release_ms ({', '.join(_PATCH_FIXED)} are not set here)."
        )
    if preset is not None and not given and not fixed:
        return preset
    return libsonare.SynthPatch(preset=preset, **given, **fixed)


def _instrument_config(where: str, spec: Any, stack: ExitStack) -> Any:
    """The core config one instrument spec binds; a sample bank is closed by ``stack``."""
    if isinstance(spec, GmDefaultInstrument):
        return libsonare.Sf2InstrumentConfig()
    if isinstance(spec, SynthInstrument):
        return _patch(where, spec.preset, spec.patch)
    if isinstance(spec, BuiltinInstrument):
        return libsonare.BuiltinSynthConfig(
            waveform=spec.waveform,
            gain=_gain(spec.gain_db),
            attack_ms=spec.attack_ms,
            decay_ms=spec.decay_ms,
            sustain=spec.sustain,
            release_ms=spec.release_ms,
            polyphony=spec.polyphony,
        )
    if isinstance(spec, Sf2Instrument):
        return libsonare.Sf2InstrumentConfig(gs_efx_realization=spec.gs_efx_realization)
    assert isinstance(spec, SamplerInstrument)
    zones = [{**z.model_dump(exclude={"gain_db"}), "gain": _gain(z.gain_db)} for z in spec.zones]
    bank = stack.enter_context(project.sample_bank(where, zones))
    return _patch(where, None, spec.patch, engine_mode="sample", sample_set=0, sample_bank=bank)


def _set_instrument(where: str, i: int, op: SetInstrumentOp, b: _Batch) -> None:
    bind = _entry(where, "set_destination_instrument", "setInstrument", b.project)
    destination = _midi_track(where, _track(where, i, op.track, b))
    with ExitStack() as stack:
        bind(destination, _instrument_config(where, op.instrument, stack))


def _set_program(where: str, i: int, op: SetProgramOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    if clip.source_kind != "midi":
        raise ToolError(f"{where}: clip {clip.id} is an audio clip; setProgram needs MIDI.")
    b.project.set_program(
        clip.id, op.program, bank_msb=op.bank_msb, bank_lsb=op.bank_lsb, channel=op.channel
    )


def _set_part_rig(where: str, i: int, op: SetPartRigOp, b: _Batch) -> None:
    destination = _midi_track(where, _track(where, i, op.track, b))
    inserts = None if op.inserts is None else [x.model_dump() for x in op.inserts]
    part = libsonare.PART_RIG_ALL_PARTS if op.part is None else op.part
    b.project.set_part_rig(destination, part, mode=op.mode, inserts=inserts)


def _set_mixer_scene(where: str, i: int, op: SetMixerSceneOp, b: _Batch) -> None:
    name = catalog.require_name(where, "mixer preset", op.preset, catalog.mixing_scene_names())
    b.scene = copy.deepcopy(dict(libsonare.mixing_scene_preset(name)))
    _store_scene(where, b)


def _suggest_mix(where: str, i: int, op: SuggestMixOp, b: _Batch) -> None:
    result, warnings = project.suggest_mix(where, b.loaded, op.target_track_lufs)
    b.scene = copy.deepcopy(dict(result.scene))
    b.warnings += warnings


def _scene(where: str, b: _Batch) -> dict[str, Any]:
    if b.scene is None:
        b.scene = project.read_scene(
            where, b.project, "editing the stored mixer scene (start the batch with setMixerScene)"
        )
    return b.scene


def _store_scene(where: str, b: _Batch) -> None:
    b.warnings += project.write_scene(where, b.project, cast(dict[str, Any], b.scene))


def _rows(scene: dict[str, Any], key: str) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], scene.setdefault(key, []))


def _row(where: str, scene: dict[str, Any], key: str, ident: str, what: str) -> dict[str, Any]:
    found = next((r for r in _rows(scene, key) if r.get("id") == ident), None)
    if found is None:
        ids = ", ".join(str(r.get("id")) for r in _rows(scene, key)) or "none"
        raise ToolError(
            f"{where}: the mixer scene has no {what} '{ident}' ({key}: {ids}). Pass one of "
            "those ids, or add it earlier in the batch."
        )
    return found


def _no_row(where: str, scene: dict[str, Any], key: str, ident: str, what: str) -> None:
    if any(r.get("id") == ident for r in _rows(scene, key)):
        raise ToolError(f"{where}: the mixer scene already has a {what} '{ident}'. Pick a new id.")


def _connect(where: str, scene: dict[str, Any], source: str, bus: str) -> None:
    _row(where, scene, "buses", bus, "bus")
    kept = [c for c in _rows(scene, "connections") if c.get("source") != source]
    scene["connections"] = [*kept, {"source": source, "destination": bus}]


_STRIP_KEYS = {
    "fader_db": "faderDb",
    "input_trim_db": "inputTrimDb",
    "vca_offset_db": "vcaOffsetDb",
    "pan": "pan",
    "pan_mode": "panMode",
    "width": "width",
    "polarity_invert_left": "polarityInvertLeft",
    "polarity_invert_right": "polarityInvertRight",
    "channel_delay_samples": "channelDelaySamples",
    "muted": "muted",
    "soloed": "soloed",
    "solo_safe": "soloSafe",
}


def _set_strip(where: str, i: int, op: SetStripOp, b: _Batch) -> None:
    scene = _scene(where, b)
    strips = _rows(scene, "strips")
    row: dict[str, Any] | None = next((s for s in strips if s.get("id") == op.strip), None)
    if row is None:
        row = {"id": op.strip}
        strips.append(row)
    for name, key in _STRIP_KEYS.items():
        value = getattr(op, name)
        if value is not None:
            row[key] = value
    if op.pan_law is not None:
        row["panLaw"] = _PAN_LAW.get(op.pan_law, op.pan_law)
    if op.dual_pan is not None:
        row["dualPanLeft"], row["dualPanRight"] = op.dual_pan.left, op.dual_pan.right
    if op.surround_pan is not None:
        row["surroundPan"] = op.surround_pan.model_dump()
    if op.output_bus is not None:
        _connect(where, scene, op.strip, op.output_bus)
    _store_scene(where, b)


def _add_bus(where: str, i: int, op: AddBusOp, b: _Batch) -> None:
    scene = _scene(where, b)
    _no_row(where, scene, "buses", op.bus, "bus")
    _rows(scene, "buses").append({"id": op.bus, "role": op.role, "inserts": []})
    output = op.output_bus
    if output is None and op.role != "master":
        output = next((r["id"] for r in _rows(scene, "buses") if r.get("role") == "master"), None)
    if output is not None:
        _connect(where, scene, op.bus, output)
    _store_scene(where, b)


def _remove_bus(where: str, i: int, op: RemoveBusOp, b: _Batch) -> None:
    scene = _scene(where, b)
    bus = _row(where, scene, "buses", op.bus, "bus")
    if bus.get("role") == "master":
        raise ToolError(
            f"{where}: '{op.bus}' is the master bus, which the scene needs. Remove another bus."
        )
    scene["buses"] = [r for r in _rows(scene, "buses") if r is not bus]
    scene["connections"] = [
        c
        for c in _rows(scene, "connections")
        if op.bus not in (c.get("source"), c.get("destination"))
    ]
    for strip in _rows(scene, "strips"):
        strip["sends"] = [s for s in strip.get("sends", []) if s.get("destinationBusId") != op.bus]
    _store_scene(where, b)


def _add_send(where: str, i: int, op: AddSendOp, b: _Batch) -> None:
    scene = _scene(where, b)
    strip = _row(where, scene, "strips", op.strip, "strip")
    _row(where, scene, "buses", op.bus, "bus")
    sends = cast(list[dict[str, Any]], strip.setdefault("sends", []))
    if any(s.get("id") == op.send for s in sends):
        raise ToolError(
            f"{where}: strip '{op.strip}' already has a send '{op.send}'. Pick a new id."
        )
    sends.append(
        {"id": op.send, "destinationBusId": op.bus, "sendDb": op.send_db, "timing": op.timing}
    )
    _store_scene(where, b)


def _remove_send(where: str, i: int, op: RemoveSendOp, b: _Batch) -> None:
    scene = _scene(where, b)
    strip = _row(where, scene, "strips", op.strip, "strip")
    sends = [s for s in strip.get("sends", []) if s.get("id") != op.send]
    if len(sends) == len(strip.get("sends", [])):
        raise ToolError(
            f"{where}: strip '{op.strip}' has no send '{op.send}'. Pass the id of one of its sends."
        )
    strip["sends"] = sends
    _store_scene(where, b)


def _add_vca_group(where: str, i: int, op: AddVcaGroupOp, b: _Batch) -> None:
    scene = _scene(where, b)
    _no_row(where, scene, "vcaGroups", op.group, "VCA group")
    for member in op.members:
        _row(where, scene, "strips", member, "strip")
    _rows(scene, "vcaGroups").append(
        {"id": op.group, "gainDb": op.gain_db, "members": list(op.members)}
    )
    _store_scene(where, b)


def _remove_vca_group(where: str, i: int, op: RemoveVcaGroupOp, b: _Batch) -> None:
    scene = _scene(where, b)
    group = _row(where, scene, "vcaGroups", op.group, "VCA group")
    scene["vcaGroups"] = [g for g in _rows(scene, "vcaGroups") if g is not group]
    _store_scene(where, b)


def _set_sidechain(where: str, i: int, op: SetSidechainOp, b: _Batch) -> None:
    scene = _scene(where, b)
    ids = {r.get("id") for r in [*_rows(scene, "strips"), *_rows(scene, "buses")]}
    owner = next(
        (r for r in [*_rows(scene, "strips"), *_rows(scene, "buses")] if r.get("id") == op.strip),
        None,
    )
    if owner is None:
        raise ToolError(
            f"{where}: the mixer scene has no strip or bus '{op.strip}'. Pass a strip or bus "
            "id of the scene."
        )
    inserts = owner.get("inserts", [])
    if op.insert_index >= len(inserts):
        raise ToolError(
            f"{where}: '{op.strip}' has {len(inserts)} insert(s); insert_index "
            f"{op.insert_index} does not exist. Pass 0..{max(len(inserts) - 1, 0)}."
        )
    if op.source is None:
        inserts[op.insert_index].pop("sidechainKey", None)
    elif op.source not in ids or op.source == op.strip:
        raise ToolError(
            f"{where}: source '{op.source}' is not another strip or bus of the mixer scene. "
            "Pass a different strip or bus id."
        )
    else:
        inserts[op.insert_index]["sidechainKey"] = op.source
    _store_scene(where, b)


def _set_overlap_policy(where: str, i: int, op: SetOverlapPolicyOp, b: _Batch) -> None:
    b.project.set_overlap_policy(op.policy)


def _set_tempo(where: str, i: int, op: SetTempoSegmentsOp, b: _Batch) -> None:
    segments = [s.model_dump(exclude_none=True) for s in op.segments]
    b.warnings += project.set_tempo_segments_keep_audio(where, b.project, segments)


def _set_meter(where: str, i: int, op: SetTimeSignaturesOp, b: _Batch) -> None:
    b.project.set_time_signatures([s.model_dump() for s in op.segments])


def _annotate_keys(where: str, i: int, op: AnnotateKeysOp, b: _Batch) -> None:
    b.project.annotate_keys(
        [
            {
                "start_ppq": s.start_ppq,
                "end_ppq": s.end_ppq,
                "tonic_pc": _tonic_pc(s.tonic),
                "mode": s.mode,
            }
            for s in op.segments
        ]
    )


def _annotate_chords(where: str, i: int, op: AnnotateChordsOp, b: _Batch) -> None:
    b.project.annotate_chords(
        [
            {"start_ppq": s.start_ppq, "end_ppq": s.end_ppq, **_chord_fields(where, s.symbol)}
            for s in op.segments
        ]
    )


def _annotate_sections(where: str, i: int, op: AnnotateSectionsOp, b: _Batch) -> None:
    annotate = _entry(where, "annotate_sections", "annotateSections", b.project)
    annotate([s.model_dump() for s in op.segments])


def _set_marker(where: str, i: int, op: SetMarkerOp, b: _Batch) -> None:
    b.record(i, "marker", b.project.set_marker(op.position_ppq, name=op.name, kind=op.kind))


def _points(points: Sequence[AutomationPoint]) -> list[libsonare.AutomationPoint]:
    return [libsonare.AutomationPoint(p.position_ppq, p.value, p.curve_to_next) for p in points]


def _lane_records(where: str, what: str, b: _Batch, track_id: int) -> list[dict[str, Any]]:
    reader = _entry(where, "automation_lanes", what, b.project)
    rows = [project.as_record(r) for r in reader()]
    return [r for r in rows if r.get("track_id") == track_id]


def _require_target(where: str, target: str) -> None:
    if target not in get_args(libsonare.ProjectAutomationTargetKind):
        raise not_supported(
            where, f"automation target '{target}'", f"ProjectAutomationTargetKind '{target}'"
        )


def _new_lane(
    where: str, i: int, b: _Batch, track_id: int, target: str, what: str
) -> tuple[int, Callable[[Sequence[libsonare.AutomationPoint]], None]]:
    """The next lane id of a track and the call that adds the lane with its points."""
    lanes = _lane_records(where, what, b, track_id)
    lane = 1 + max((int(r["target_param_id"]) for r in lanes), default=0)

    def add(points: Sequence[libsonare.AutomationPoint]) -> None:
        b.project.add_automation_lane(track_id, lane, points, target_kind=cast(Any, target))
        b.lanes[i] = (track_id, target)
        b.record(i, "lane", lane, track=track_id)

    return lane, add


def _add_lane(where: str, i: int, op: AddAutomationLaneOp, b: _Batch) -> None:
    _require_target(where, op.target)
    track = _track(where, i, op.track, b)
    _, add = _new_lane(where, i, b, track.id, op.target, "addAutomationLane")
    add(_points(op.points))


def _lane_from_cc(where: str, i: int, op: AutomationFromMidiCcOp, b: _Batch) -> None:
    _require_target(where, op.target)
    track = _track(where, i, op.track, b)
    clip = _clip(where, i, op.clip, b)
    if clip.source_kind != "midi":
        raise ToolError(f"{where}: clip {clip.id} is an audio clip; pass a MIDI clip.")
    read_events = _entry(where, "midi_events", "automationFromMidiCc", b.project)
    lane, add = _new_lane(where, i, b, track.id, op.target, "automationFromMidiCc")
    binding = libsonare.MidiCcBinding(
        cc_number=op.cc_number,
        channel=op.channel,
        kind=op.kind,
        cc_lsb_number=op.cc_lsb_number,
        selector_msb=op.selector_msb,
        selector_lsb=op.selector_lsb,
        param_id=lane,
        min_value=op.min_value,
        max_value=op.max_value,
    )
    origin = clip.start_ppq - clip.source_offset_ppq
    points = []
    for event in sorted(read_events(clip.id), key=lambda e: e.ppq):
        point = libsonare.Project.midi_cc_to_breakpoint([binding], event)
        if point is not None:
            points.append(dataclasses.replace(point, ppq=origin + point.ppq))
    if not points:
        raise ToolError(
            f"{where}: clip {clip.id} has no {op.kind} events of controller {op.cc_number}"
            f"{'' if op.channel is None else f' on channel {op.channel}'}. Check cc_number, "
            "kind and channel against midi_read."
        )
    add(points)


def _lane(
    where: str, i: int, ref: int | OpRef, track_id: int, b: _Batch, what: str
) -> tuple[int, str | None]:
    if isinstance(ref, OpRef):
        lane = _earlier(where, i, ref, "lane", b)
        owner, target = b.lanes[ref.op]
        if owner != track_id:
            raise ToolError(
                f"{where}: lane {{'op': {ref.op}}} is on track {owner}. Pass that track."
            )
        return lane, target
    found = [r for r in _lane_records(where, what, b, track_id) if r["target_param_id"] == ref]
    if not found:
        raise ToolError(f"{where}: track {track_id} has no lane {ref}. Pass a lane id it has.")
    return ref, found[0].get("target_kind")


def _edit_lane(where: str, i: int, op: EditAutomationLaneOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    lane, target = _lane(where, i, op.lane, track.id, b, "editAutomationLane")
    b.project.edit_automation_lane(
        track.id, lane, _points(op.points), target_kind=cast(Any, target)
    )


def _remove_lane(where: str, i: int, op: RemoveAutomationLaneOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    lane = op.lane if isinstance(op.lane, int) else _lane(where, i, op.lane, track.id, b, "")[0]
    b.project.remove_automation_lane(track.id, lane)


_OPS: dict[str, OpFn] = {
    "addTrack": _add_track,
    "removeTrack": _remove_track,
    "renameTrack": _rename_track,
    "addAudioClip": _add_audio_clip,
    "addMidiClip": _add_midi_clip,
    "setClipSource": _set_clip_source,
    "relinkSource": _relink_source,
    "moveClip": _move_clip,
    "trimClip": _trim_clip,
    "splitClip": _split_clip,
    "duplicateClip": _duplicate_clip,
    "removeClip": _remove_clip,
    "setTrack": _set_track,
    "setTrackRoute": _set_track_route,
    "setClip": _set_clip,
    "setInstrument": _set_instrument,
    "setProgram": _set_program,
    "setPartRig": _set_part_rig,
    "setMixerScene": _set_mixer_scene,
    "suggestMix": _suggest_mix,
    "setStrip": _set_strip,
    "addBus": _add_bus,
    "removeBus": _remove_bus,
    "addSend": _add_send,
    "removeSend": _remove_send,
    "addVcaGroup": _add_vca_group,
    "removeVcaGroup": _remove_vca_group,
    "setSidechain": _set_sidechain,
    "setOverlapPolicy": _set_overlap_policy,
    "setTempoSegments": _set_tempo,
    "setTimeSignatures": _set_meter,
    "annotateKeys": _annotate_keys,
    "annotateChords": _annotate_chords,
    "annotateSections": _annotate_sections,
    "setMarker": _set_marker,
    "addAutomationLane": _add_lane,
    "editAutomationLane": _edit_lane,
    "removeAutomationLane": _remove_lane,
    "automationFromMidiCc": _lane_from_cc,
}
OP_NAMES: tuple[str, ...] = tuple(_OPS)


def _apply(batch: _Batch, ops: Sequence[Any]) -> None:
    for index, op in enumerate(ops):
        where = f"{EDIT}: ops[{index}] ({op.op})"
        try:
            _OPS[op.op](where, index, op, batch)
        except libsonare.SonareError as exc:
            raise ToolError(
                f"{where}: libsonare refused it: {exc}. Change this op; nothing was written."
            ) from exc


def _check_output_name(tool: str, output: str | None) -> None:
    if output is not None and not project.is_project_name(paths.expand(tool, output)):
        raise ToolError(
            f"{tool}: output {output} does not end in {project.PROJECT_SUFFIX}. Name project "
            f"files <name>{project.PROJECT_SUFFIX} (lowercase)."
        )


async def _edit(args: EditArgs, ctx: ToolContext) -> ToolResult:
    _check_output_name(EDIT, args.output)
    full = any(op.op == "suggestMix" for op in args.ops)
    loaded = await jobs.run_blocking(project.load, EDIT, args.path, full=full, ctx=ctx)
    assert loaded.path is not None
    ctx.stem = _stem(loaded.path)
    batch = _Batch(loaded)
    await jobs.run_blocking(_apply, batch, args.ops, ctx=ctx)
    summary = project.summary(loaded.project)
    warnings = [*loaded.warnings, *batch.warnings, *summary.pop("warnings")]
    files: list[dict[str, Any]] = []
    if args.dry_run:
        text = f"Would apply {len(args.ops)} op(s) to {loaded.path.name}; nothing was written."
    else:
        written = project.save(EDIT, loaded, output=args.output, overwrite=args.overwrite)
        files.append(_project_file(written))
        text = f"Applied {len(args.ops)} op(s) and wrote {written}."
    return ToolResult(
        {
            "summary": text,
            "applied": [{"op_index": i, "op": op.op} for i, op in enumerate(args.ops)],
            "created": batch.records,
            "project": summary if args.detail == "full" else _concise(summary),
            "files": files,
            "warnings": warnings,
        }
    )


def _edit_probe(fx: Fixtures) -> dict[str, Any]:
    return {
        "path": str(fx.project_song),
        "ops": [
            {"op": "addTrack", "kind": "midi", "name": "keys"},
            {"op": "setTrack", "track": {"op": 0}, "gain_db": -6, "pan": -0.3},
            {"op": "setMarker", "position_ppq": 16, "name": "chorus"},
        ],
        "dry_run": True,
    }


# --- project_read ---------------------------------------------------------------------------


class ReadArgs(DetailArgs):
    """Arguments of project_read."""

    path: str = Field(description="The project file (.sonare.json).")
    paged_list: ListName | None = Field(
        default=None,
        alias="list",
        description=(
            "Return only this list, paged by offset and limit: tracks, clips, sources, chords, "
            "keys, sections, markers, tempo or automation. Default: the overview."
        ),
    )
    offset: int = Field(
        default=0,
        ge=0,
        le=MAX_OFFSET,
        description="First item of 'list' to return; past the end returns [] and the total.",
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=MAX_LIMIT,
        description=f"Most items per list, 1-{MAX_LIMIT} (default {DEFAULT_LIMIT}).",
    )

    @model_validator(mode="after")
    def _offset_needs_list(self) -> ReadArgs:
        if self.offset > 0 and self.paged_list is None:
            raise ValueError("offset pages one list; pass 'list' with it")
        return self


_OVERVIEW_LISTS = ("tracks", "clips", "sources", "markers", "tempo", "time_signatures")
_READ_LISTS = (*_OVERVIEW_LISTS, "keys", "chords", "sections", "automation")


def _page(
    items: list[Any], offset: int, limit: int, name: str, truncated: list[dict[str, Any]]
) -> list[Any]:
    page = items[offset : offset + limit]
    record: dict[str, Any] = {"field": name, "returned": len(page), "total": len(items)}
    if offset + len(page) < len(items):
        truncated.append({**record, "next_offset": offset + len(page)})
    elif offset > 0 and not page:
        truncated.append(record)
    return page


def _read_blocking(args: ReadArgs) -> dict[str, Any]:
    loaded = project.load(READ, args.path)
    assert loaded.path is not None
    summary = project.summary(loaded.project)
    warnings = [*loaded.warnings, *summary.pop("warnings")]
    truncated: list[dict[str, Any]] = []
    name = loaded.path.name
    if args.paged_list is not None:
        key = args.paged_list
        if key not in summary:
            raise not_supported(READ, f"list '{key}'", f"Project.{_LIST_READERS[key]}")
        items = list(summary[key])
        return {
            "summary": f"{name}: {len(items)} {key}.",
            "list": key,
            key: _page(items, args.offset, args.limit, key, truncated),
            "total": len(items),
            "truncated": truncated,
            "warnings": warnings,
        }
    out: dict[str, Any] = {k: v for k, v in summary.items() if k not in _READ_LISTS}
    if args.detail == "concise":
        out.pop("scene", None)
    for key in _READ_LISTS:
        if key in summary and (args.detail == "full" or key in _OVERVIEW_LISTS):
            out[key] = _page(list(summary[key]), 0, args.limit, key, truncated)
    counts = {f"n_{k}": len(summary[k]) for k in ("tracks", "clips", "sources") if k in summary}
    text = (
        f"{name}: {counts['n_tracks']} track(s), {counts['n_clips']} clip(s), "
        f"{counts['n_sources']} source(s)."
    )
    return {"summary": text, **counts, **out, "truncated": truncated, "warnings": warnings}


async def _read(args: ReadArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = Path(args.path).name.removesuffix(project.PROJECT_SUFFIX) or "project"
    return ToolResult(await jobs.run_blocking(_read_blocking, args, ctx=ctx))


def _read_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.project_song), "detail": "full"}


# --- project_create -------------------------------------------------------------------------


class CreateInput(StrictModel):
    """One input of project_create."""

    path: str = Field(description="An audio file or a .mid/.midi file.")
    name: TrackName | None = Field(
        default=None,
        description="Track name for an audio input. Default: the file stem. A .mid input "
        "keeps the names of its own tracks.",
    )


class CreateArgs(DetailArgs):
    """Arguments of project_create."""

    inputs: list[CreateInput] = Field(
        min_length=1, max_length=MAX_INPUTS, description=f"1-{MAX_INPUTS} audio or .mid files."
    )
    layout: Literal["overlay", "sequence"] = Field(
        default="overlay",
        description="'overlay' starts every input at the project start; 'sequence' plays "
        "them one after another, each on its own track.",
    )
    crossfade_sec: float | None = Field(
        default=None,
        gt=0,
        description="layout 'sequence' only: overlap of neighbouring inputs in seconds, "
        "shorter than the shorter of the two.",
    )
    analyze: list[Component] = Field(
        default_factory=list,
        description="What to derive from an audio input: tempo, meter, key, chords, sections.",
    )
    analyze_input: int | None = Field(
        default=None,
        ge=0,
        description="0-based index of the audio input to analyze. Default: the first audio input.",
    )
    tempo_candidate: int | None = Field(
        default=None,
        ge=0,
        le=2,
        description="With 'tempo' in analyze: 0 primary, 1 half, 2 double tempo (default 0).",
    )
    tempo_bpm: float | None = Field(
        default=None,
        gt=0,
        le=MAX_TEMPO_BPM,
        description="A constant tempo for the project; excludes 'tempo' in analyze.",
    )
    sample_rate: int | None = Field(
        default=None,
        ge=audio_io.MIN_SAMPLE_RATE,
        le=audio_io.MAX_SAMPLE_RATE,
        description=f"Project sample rate in Hz. Default: the first audio input's, else "
        f"{DEFAULT_SAMPLE_RATE}.",
    )
    output: str | None = Field(
        default=None,
        description=f"Project file to write, ending in {project.PROJECT_SUFFIX}. Default: "
        f"'<first input stem>.{AUTO_TAG}{project.PROJECT_SUFFIX}' in the output directory.",
    )
    overwrite: bool = Field(default=False, description="Replace an existing 'output' file.")
    dry_run: bool = Field(default=False, description="Build the project and report; write nothing.")

    @model_validator(mode="after")
    def _check(self) -> CreateArgs:
        if len(set(self.analyze)) != len(self.analyze):
            raise ValueError("analyze must not repeat a component")
        if self.crossfade_sec is not None and self.layout != "sequence":
            raise ValueError("crossfade_sec applies to layout 'sequence' only")
        if self.analyze_input is not None and not self.analyze:
            raise ValueError("analyze_input applies only together with analyze")
        if self.tempo_candidate is not None and "tempo" not in self.analyze:
            raise ValueError("tempo_candidate applies only with 'tempo' in analyze")
        if self.tempo_bpm is not None and "tempo" in self.analyze:
            raise ValueError("tempo_bpm and 'tempo' in analyze exclude each other; pass one")
        return self


@dataclass
class _Input:
    index: int
    kind: project.RefKind
    path: Path
    name: str | None
    buffer: audio_io.AudioBuffer | None = None


def _classify(args: CreateArgs) -> list[_Input]:
    out: list[_Input] = []
    for index, item in enumerate(args.inputs):
        kind, path = project.reference_kind(CREATE, item.path)
        if kind == "project":
            raise ToolError(
                f"{CREATE}: inputs[{index}] {path.name} is a project file. Pass audio or .mid "
                "files; edit an existing project with project_edit."
            )
        buffer = audio_io.load_audio(CREATE, str(path)) if kind == "audio" else None
        out.append(_Input(index, kind, path, item.name, buffer))
    return out


def _analyzed(args: CreateArgs, inputs: list[_Input]) -> _Input | None:
    if not args.analyze:
        return None
    if args.analyze_input is None:
        found = next((i for i in inputs if i.kind == "audio"), None)
        if found is None:
            raise ToolError(
                f"{CREATE}: analyze needs an audio input and every input is a .mid file. Add "
                "an audio input, or drop analyze."
            )
        return found
    if args.analyze_input >= len(inputs) or inputs[args.analyze_input].kind != "audio":
        raise ToolError(
            f"{CREATE}: analyze_input {args.analyze_input} does not name an audio input. Pass "
            "the index of an audio entry of 'inputs'."
        )
    return inputs[args.analyze_input]


def _require_conversions(inputs: list[_Input], args: CreateArgs) -> None:
    """Refuse before any analysis when placing the inputs needs a missing PPQ/seconds entry."""
    scratch = libsonare.Project()
    if any(i.kind == "audio" for i in inputs):
        _entry(CREATE, "ppq_to_seconds", "placing an audio input", scratch)
        _entry(CREATE, "seconds_to_ppq", "placing an audio input", scratch)
    if args.layout == "sequence" and len(inputs) > 1:
        _entry(CREATE, "seconds_to_ppq", "layout 'sequence'", scratch)
        _entry(CREATE, "ppq_to_seconds", "layout 'sequence'", scratch)
        _entry(CREATE, "midi_events", "layout 'sequence'", scratch)


def _smf_seconds(path: Path) -> float:
    """The length of a .mid file in seconds on its own tempo map (last event)."""
    scratch = libsonare.Project()
    scratch.import_smf(path.read_bytes())
    read_events = _entry(CREATE, "midi_events", "layout 'sequence'", scratch)
    end = max(
        (
            c.start_ppq + e.ppq - c.source_offset_ppq
            for c in scratch.clips()
            for e in read_events(c.id)
        ),
        default=0.0,
    )
    return float(_entry(CREATE, "ppq_to_seconds", "layout 'sequence'", scratch)(end))


def _starts_sec(args: CreateArgs, inputs: list[_Input]) -> list[float]:
    if args.layout == "overlay" or len(inputs) == 1:
        return [0.0] * len(inputs)
    lengths = [i.buffer.duration if i.buffer is not None else _smf_seconds(i.path) for i in inputs]
    fade = args.crossfade_sec or 0.0
    for a, b, la, lb in zip(inputs, inputs[1:], lengths, lengths[1:], strict=False):
        if fade >= min(la, lb):
            raise ToolError(
                f"{CREATE}: crossfade_sec {fade:g} is not shorter than inputs[{a.index}] and "
                f"inputs[{b.index}] (the shorter is {min(la, lb):.3f} s). Pass a smaller one."
            )
    starts = [0.0]
    for length in lengths[:-1]:
        starts.append(starts[-1] + length - fade)
    return starts


def _shifted(segments: Sequence[dict[str, Any]], offset_ppq: float) -> list[dict[str, Any]]:
    """A tempo map moved later by ``offset_ppq``; its first tempo also covers the gap."""
    if offset_ppq == 0 or not segments:
        return [dict(s) for s in segments]
    rest = [{**s, "start_ppq": float(s["start_ppq"]) + offset_ppq} for s in segments[1:]]
    return [dict(segments[0]), *rest]


def _derived(
    arg: str, kind: str, path: Path, confidence: dict[str, float], overridden: list[str]
) -> dict[str, Any]:
    return {
        "argument": arg,
        "kind": kind,
        "path": str(path),
        "confidence": {k: _r(v) for k, v in confidence.items()},
        "overridden": overridden,
    }


def _annotate_from(
    p: libsonare.Project, sheet: leadsheet.Leadsheet, wanted: list[Component], offset_ppq: float
) -> None:
    def spans(rows: Sequence[dict[str, Any]], what: str) -> list[dict[str, Any]]:
        if rows and "start_ppq" not in rows[0]:
            raise not_supported(
                CREATE, f"{what} annotations from analyze", "Project.seconds_to_ppq"
            )
        return [
            {**r, "start_ppq": r["start_ppq"] + offset_ppq, "end_ppq": r["end_ppq"] + offset_ppq}
            for r in rows
        ]

    if "key" in wanted:
        p.annotate_keys(
            [
                {
                    "start_ppq": r["start_ppq"],
                    "end_ppq": r["end_ppq"],
                    "tonic_pc": r["tonic_pc"],
                    "mode": r["mode"],
                }
                for r in spans(sheet.key_segments, "key")
            ]
        )
    if "chords" in wanted:
        rows = []
        for r in spans(sheet.chord_segments, "chord"):
            chord = libsonare.Chord(
                root=libsonare.PitchClass(int(r["root_pc"])),
                quality=r["quality"],
                start_sec=r["start_sec"],
                end_sec=r["end_sec"],
                confidence=r["confidence"],
            )
            rows.append(
                {
                    "start_ppq": r["start_ppq"],
                    "end_ppq": r["end_ppq"],
                    **libsonare.chord_symbol_from_analysis(chord),
                }
            )
        p.annotate_chords(rows)
    if "sections" in wanted:
        annotate = _entry(CREATE, "annotate_sections", "section annotations from analyze", p)
        annotate(
            [
                {"start_ppq": r["start_ppq"], "end_ppq": r["end_ppq"], "label": r["label"]}
                for r in spans(sheet.section_segments, "section")
            ]
        )


def _create_blocking(args: CreateArgs) -> dict[str, Any]:
    inputs = _classify(args)
    _check_output_name(CREATE, args.output)
    analyzed = _analyzed(args, inputs)
    _require_conversions(inputs, args)
    first_audio = next((i for i in inputs if i.buffer is not None), None)
    rate = args.sample_rate or (
        first_audio.buffer.sample_rate
        if first_audio is not None and first_audio.buffer
        else DEFAULT_SAMPLE_RATE
    )
    loaded = project.new_project(rate)
    p = loaded.project
    warnings: list[str] = []
    derived: list[dict[str, Any]] = []
    starts = _starts_sec(args, inputs)
    sheet: leadsheet.Leadsheet | None = None
    offset_ppq = 0.0
    if analyzed is not None:
        sheet = leadsheet.derive_leadsheet(
            CREATE, str(analyzed.path), args.analyze, tempo_candidate=args.tempo_candidate or 0
        )
        warnings += sheet.warnings
        derived.append(
            _derived(
                f"inputs[{analyzed.index}]", "audio", analyzed.path, dict(sheet.confidence), []
            )
        )
    if args.tempo_bpm is not None:
        p.set_tempo_segments([{"start_ppq": 0.0, "bpm": args.tempo_bpm}])
    elif sheet is not None and sheet.tempo_segments:
        assert analyzed is not None
        start_sec = starts[analyzed.index]
        first_bpm = float(sheet.tempo_segments[0]["tempo_bpm"])
        offset_ppq = start_sec * first_bpm / 60.0
        segments = _shifted(sheet.tempo_segments, offset_ppq)
        project.set_tempo_segments_keep_audio(CREATE, p, segments)
    smf = next((i for i in inputs if i.kind == "midi"), None)
    if not p.tempo_segments() and smf is not None:
        smf_sheet = leadsheet.derive_leadsheet(CREATE, str(smf.path), ("tempo", "meter"))
        project.set_tempo_segments_keep_audio(CREATE, p, smf_sheet.tempo_segments)
        if smf_sheet.time_signatures and "meter" not in args.analyze:
            p.set_time_signatures(list(smf_sheet.time_signatures))
        derived.append(_derived(f"inputs[{smf.index}]", "midi", smf.path, {}, []))
    if not p.tempo_segments():
        p.set_tempo_segments([{"start_ppq": 0.0, "bpm": DEFAULT_TEMPO_BPM}])
        warnings.append(
            f"no tempo was given or derived; the project is at {DEFAULT_TEMPO_BPM:g} BPM"
        )
    if sheet is not None and "meter" in args.analyze and sheet.time_signatures:
        p.set_time_signatures(list(sheet.time_signatures))
    sequence = args.layout == "sequence" and len(inputs) > 1
    to_ppq = getattr(p, "seconds_to_ppq", None)
    fade_ppq: list[tuple[int, float, float]] = []
    for item, start_sec in zip(inputs, starts, strict=True):
        start_ppq = float(cast(Any, to_ppq)(start_sec)) if sequence else 0.0
        if item.kind == "audio":
            track = p.add_track("audio", name=item.name or item.path.stem)
            clip = project.add_audio_clip(CREATE, p, track, str(item.path), start_ppq)
            if sequence and args.crossfade_sec:
                fade = float(cast(Any, to_ppq)(start_sec + args.crossfade_sec)) - start_ppq
                fade_ppq.append((clip, fade if item.index > 0 else 0.0, fade))
        elif sequence:
            track = project.add_midi_track(p, item.name or item.path.stem)
            project.add_midi_clip_from_smf(CREATE, p, track, str(item.path), start_ppq)
        else:
            project.import_smf_tracks(CREATE, p, str(item.path))
    for clip, fade_in, fade_out in fade_ppq:
        last = clip == fade_ppq[-1][0] and inputs[-1].kind == "audio"
        p.set_clip_fade(
            clip,
            fade_in,
            0.0 if last else fade_out,
            fade_in_curve="equalPower",
            fade_out_curve="equalPower",
        )
    if sheet is not None:
        _annotate_from(p, sheet, args.analyze, offset_ppq)
    summary = project.summary(p)
    warnings += summary.pop("warnings")
    files: list[dict[str, Any]] = []
    stem = _stem(inputs[0].path)
    if args.dry_run:
        text = f"Would create a project from {len(inputs)} input(s); nothing was written."
    else:
        output = args.output or str(paths.suggest_name(stem, AUTO_TAG, PROJECT_EXT))
        written = project.save(CREATE, loaded, output=output, overwrite=args.overwrite)
        files.append(_project_file(written))
        text = f"Created {written.name} from {len(inputs)} input(s) ({args.layout})."
    data: dict[str, Any] = {
        "summary": text,
        "project": summary if args.detail == "full" else _concise(summary),
        "derived_from": derived,
        "files": files,
        "warnings": warnings,
    }
    if sheet is not None and sheet.tempo_candidates:
        data["tempo_candidates"] = [dict(c) for c in sheet.tempo_candidates]
    return data


async def _create(args: CreateArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = Path(args.inputs[0].path).stem
    return ToolResult(await jobs.run_blocking(_create_blocking, args, ctx=ctx))


def _create_probe(fx: Fixtures) -> dict[str, Any]:
    return {"inputs": [{"path": str(fx.smf_two_tracks)}], "dry_run": True}


# --- project_render -------------------------------------------------------------------------


class RenderInstrument(StrictModel):
    """The instrument one MIDI track plays for this render."""

    track: TrackId | TrackName = Field(
        description="The MIDI track: its id (integer >= 1) or its unique name."
    )
    instrument: Instrument = Field(description="What the track plays in this render.")


class RenderArgs(AudioWriteArgs, DetailArgs):
    """Arguments of project_render."""

    source: str = Field(
        description="A project file (.sonare.json) or a .mid file (rendered through the "
        "General MIDI bank)."
    )
    instruments: list[RenderInstrument] = Field(
        default_factory=list,
        max_length=MAX_OPS,
        description="Instruments for this render only, one entry per MIDI track; the file is "
        "not changed. Other MIDI tracks play the General MIDI bank. A SoundFont applies to "
        "every track that plays one, so all sf2 entries must name the same file.",
    )
    metronome: bool = Field(default=False, description="Mix a metronome click into the render.")
    count_in_bars: int | None = Field(
        default=None, ge=1, le=16, description="Bars of click before the project starts, 1-16."
    )
    range: PpqRange | None = Field(
        default=None,
        description="Keep only this window ({start_ppq, end_ppq}, quarter notes). Default: the "
        "whole timeline.",
    )

    @field_validator("instruments")
    @classmethod
    def _one_each(cls, value: list[RenderInstrument]) -> list[RenderInstrument]:
        tracks = [v.track for v in value]
        if len(set(tracks)) != len(tracks):
            raise ValueError("each track may appear once in instruments")
        return value


def _render_source(args: RenderArgs, *, full: bool) -> project.LoadedProject:
    kind, path = project.reference_kind(RENDER, args.source)
    if kind == "audio":
        raise ToolError(
            f"{RENDER}: {path.name} is already audio. Pass a project file or a .mid file."
        )
    if kind == "project":
        return project.load(RENDER, path, full=full)
    loaded = project.new_project(args.sample_rate or DEFAULT_SAMPLE_RATE)
    project.import_smf_tracks(RENDER, loaded.project, str(path))
    return loaded


def _render_options(args: RenderArgs) -> dict[str, Any]:
    """Further ``Project.bounce`` keywords; refuses the ones this libsonare lacks."""
    options: dict[str, Any] = {}
    if args.metronome:
        project.require_bounce_keyword(RENDER, "metronome", "metronome")
        options["metronome"] = True
    if args.count_in_bars is not None:
        project.require_bounce_keyword(RENDER, "count_in_bars", "count_in_bars")
        options["count_in_bars"] = args.count_in_bars
    for entry in args.instruments:
        spec = entry.instrument
        if isinstance(spec, SynthInstrument) and spec.controller_profile is not None:
            catalog.require_name(
                RENDER,
                "controller profile",
                spec.controller_profile,
                libsonare.controller_profile_names(),
            )
            project.require_bounce_keyword(RENDER, "controller_profile", "controller_profiles")
        if isinstance(spec, SynthInstrument) and spec.articulation is not None:
            project.require_bounce_keyword(RENDER, "articulation", "articulations")
    return options


def _render_track(p: libsonare.Project, ref: int | str) -> libsonare.ProjectTrack:
    tracks = p.tracks()
    found = [t for t in tracks if (t.id if isinstance(ref, int) else t.name) == ref]
    if len(found) != 1:
        what = "track" if not found else f"{len(found)} tracks"
        raise ToolError(
            f"{RENDER}: instruments: {what} '{ref}' "
            + ("does not exist" if not found else "share that name; pass the id")
            + ". Use an id or unique name from project_read list 'tracks'."
        )
    if found[0].kind != "midi":
        raise ToolError(f"{RENDER}: instruments: track '{ref}' is not a MIDI track.")
    return found[0]


def _bind_instruments(
    args: RenderArgs,
    p: libsonare.Project,
    stack: ExitStack,
    options: dict[str, Any],
    warnings: list[str],
) -> dict[int, Any]:
    """Destination -> config for ``args.instruments``; loads the SoundFont and programs.

    Controller profiles and articulations go into ``options`` by destination.
    """
    bound: dict[int, Any] = {}
    fonts = {
        paths.resolve_input(RENDER, e.instrument.sound_font_path)
        for e in args.instruments
        if isinstance(e.instrument, Sf2Instrument)
    }
    if len(fonts) > 1:
        raise ToolError(
            f"{RENDER}: instruments name {len(fonts)} SoundFont files; one render loads one. "
            "Use one .sf2 file for every sf2 entry."
        )
    if fonts:
        p.load_sound_font(next(iter(fonts)).read_bytes())
        warnings.append("the SoundFont also voices every MIDI track without an instrument")
    for entry in args.instruments:
        track = _render_track(p, entry.track)
        spec = entry.instrument
        if isinstance(spec, Sf2Instrument) and spec.program is not None:
            for clip in p.clips():
                if clip.track_id == track.id and clip.source_kind == "midi":
                    p.set_program(
                        clip.id, spec.program, bank_msb=spec.bank_msb, bank_lsb=spec.bank_lsb
                    )
        destination = track.midi_destination_id
        bound[destination] = _instrument_config(RENDER, spec, stack)
        if isinstance(spec, SynthInstrument) and spec.controller_profile is not None:
            options.setdefault("controller_profiles", []).append(
                (destination, spec.controller_profile)
            )
        if isinstance(spec, SynthInstrument) and spec.articulation is not None:
            options.setdefault("articulations", []).append((destination, spec.articulation))
    return bound


def _check_not_a_source(args: RenderArgs, p: libsonare.Project) -> None:
    if args.output is None:
        return
    target = os.path.realpath(paths.expand(RENDER, args.output))
    for source in p.sources():
        if source.kind == "audio" and source.name_or_uri:
            uri = os.path.realpath(paths.expand(RENDER, source.name_or_uri))
            if uri == target:
                raise ToolError(
                    f"{RENDER}: output {args.output} is source {source.id} of the project. "
                    "Write the render to another file."
                )


def _render_blocking(args: RenderArgs, ctx: ToolContext) -> dict[str, Any]:
    options = _render_options(args)
    loaded = _render_source(args, full=not args.dry_run)
    p = loaded.project
    _check_not_a_source(args, p)
    origin = Path(args.source)
    stem = _stem(origin)
    tag = audio_io.output_tag(RENDER)
    rate = round(p.sample_rate)
    warnings = list(loaded.warnings)
    tracks = p.tracks()
    if tracks and all(t.mute for t in tracks):
        warnings.append("every track is muted, so the render is silent")
    if args.dry_run:
        if not p.clips():
            project.bounce(RENDER, loaded)
        entry = audio_io.plan_audio_output(
            RENDER, args, sample_rate=rate, channels=2, frames=0, source=None, stem=stem, tag=tag
        )
        warnings += entry.pop("warnings")
        return {
            "summary": f"Would render {origin.name} to {entry['path']}.",
            "files": [entry],
            "warnings": warnings,
        }
    ctx.progress_from_thread(0.1, "render")
    with ExitStack() as stack:
        instruments = _bind_instruments(args, p, stack, options, warnings)
        try:
            audio = project.bounce(RENDER, loaded, instruments=instruments, options=options)
        except libsonare.SonareError as exc:
            raise ToolError(
                f"{RENDER}: libsonare refused the render: {exc}. Check the instruments and "
                "their patch fields."
            ) from exc
    if args.range is not None:
        sec = project.ppq_to_seconds_fn(p)
        first, last = (round(sec(x) * rate) for x in (args.range.start_ppq, args.range.end_ppq))
        if first >= audio.shape[0]:
            raise ToolError(
                f"{RENDER}: range starts at {sec(args.range.start_ppq):.3f} s, after the end of "
                f"the render ({audio.shape[0] / rate:.3f} s). Pass an earlier start_ppq."
            )
        audio = audio[first:last]
    channels = np.ascontiguousarray(audio.T, dtype=np.float32)
    ctx.progress_from_thread(0.8, "encode")
    entry = audio_io.write_audio_output(
        RENDER, args, channels, rate, source=None, stem=stem, tag=tag, warnings=warnings
    )
    peak = float(np.max(np.abs(channels), initial=0.0))
    return {
        "summary": f"Rendered {origin.name} to {entry['path']}.",
        "duration_sec": _r(channels.shape[1] / rate),
        "peak_dbfs": _r(20 * np.log10(peak), 2) if peak > 0 else None,
        "files": [entry],
        "warnings": warnings,
    }


async def _render(args: RenderArgs, ctx: ToolContext) -> ToolResult:
    ctx.stem = _stem(Path(args.source))
    return ToolResult(await jobs.run_blocking(_render_blocking, args, ctx, ctx=ctx))


def _render_probe(fx: Fixtures) -> dict[str, Any]:
    return {"source": str(fx.project_song), "dry_run": True}


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=CREATE,
            title="Create a project from audio and MIDI files",
            description=(
                "Creates a project file (.sonare.json): the workspace that carries one song "
                "between tools. Each audio input becomes an audio track, each .mid input its "
                "tracks; 'overlay' starts all inputs together, 'sequence' plays them in turn "
                "with an optional crossfade. 'analyze' derives tempo, meter, key, chords and "
                "sections from an audio input into the project's tempo map and annotations, and "
                "the response lists the tempo candidates. Use it as the first step of arranging, "
                "mixing or rendering a song. Do not use it to edit an existing project "
                "(project_edit). Example: "
                '{"inputs": [{"path": "song.wav"}], "analyze": ["tempo", "key", "chords"]}.'
            ),
            input_model=CreateArgs,
            handler=_create,
            read_only=False,
            truncatable=("project.clips", "project.tracks"),
            budget_probe=_create_probe,
        ),
        ToolDef(
            name=READ,
            title="Read a project",
            description=(
                "Reads a project file: tracks (gain, pan, mute, solo, instrument), clips "
                "(positions in PPQ with their seconds), sources (path, resolved, hash match, "
                "orphan), tempo map, time signatures, markers and annotations. 'list' returns "
                "one list paged by offset and limit. Use it to find track, clip and source ids "
                "before project_edit, or to see where a section lies in seconds. Do not use it "
                "to read notes (midi_read). Example: "
                '{"path": "song.sonare.json", "list": "clips", "limit": 50}.'
            ),
            input_model=ReadArgs,
            handler=_read,
            read_only=True,
            truncatable=tuple(_READ_LISTS),
            budget_probe=_read_probe,
        ),
        ToolDef(
            name=EDIT,
            title="Edit a project",
            description=(
                "Applies a batch of ops to a project file: tracks (addTrack, removeTrack, "
                "renameTrack, setTrack, setTrackRoute, setInstrument, setPartRig), clips "
                "(addAudioClip, addMidiClip, setClipSource, moveClip, trimClip, splitClip, "
                "duplicateClip, removeClip, setClip, setProgram, setOverlapPolicy), sources "
                "(relinkSource), the mixer scene (setMixerScene, suggestMix, setStrip, addBus, "
                "removeBus, addSend, removeSend, addVcaGroup, removeVcaGroup, setSidechain), "
                "tempo and meter (setTempoSegments, setTimeSignatures), annotations "
                "(annotateKeys, annotateChords, annotateSections, setMarker) and automation "
                "(addAutomationLane, editAutomationLane, removeAutomationLane, "
                "automationFromMidiCc). All ops succeed or nothing is "
                'written; an op can address what an earlier op created as {"op": n}, and the '
                "response lists created ids. The file is updated in place; pass 'output' or "
                "'dry_run' to keep it. Notes are written with the midi_ tools, not here. "
                'Example: {"path": "song.sonare.json", "ops": [{"op": "addTrack", "kind": '
                '"midi", "name": "bass"}, {"op": "addMidiClip", "track": {"op": 0}, "path": '
                '"bass.mid"}, {"op": "setTrack", "track": "bass", "gain_db": -6}]}.'
            ),
            input_model=EditArgs,
            handler=_edit,
            read_only=False,
            truncatable=("project.clips", "project.tracks", "created"),
            budget_probe=_edit_probe,
        ),
        ToolDef(
            name=RENDER,
            title="Render a project or MIDI file to audio",
            description=(
                "Renders a project file, or a .mid file through the General MIDI bank, to a "
                "stereo audio file. 'instruments' plays chosen MIDI tracks through a synth "
                "preset or patch, the built-in oscillator synth, a SoundFont program or a "
                "sampler built from audio files, for this render only; other MIDI tracks play "
                "the General MIDI bank. 'range' keeps one window in quarter notes. Use it to "
                "hear a project, or before audio_master and the audio_ measuring tools. It "
                "does not master (audio_master). Example: "
                '{"source": "song.sonare.json", "instruments": [{"track": "bass", '
                '"instrument": {"kind": "synth", "preset": "subBass"}}], "format": "wav"}.'
            ),
            input_model=RenderArgs,
            handler=_render,
            read_only=False,
            truncatable=(),
            budget_probe=_render_probe,
        ),
    ]
