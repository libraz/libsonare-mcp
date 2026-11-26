"""project_edit over .sonare.json files.

The file is the core's Project JSON, read and written only through ``core.project``.
project_edit applies a batch of ops to one in-memory Project and writes only when every op
succeeded; an op addresses what an earlier op of the batch created as ``{"op": <index>}``.
An op whose libsonare entry this libsonare lacks refuses naming that entry; nothing is
approximated.
"""

from __future__ import annotations

import copy
import dataclasses
import re
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast

import libsonare
from pydantic import Field, field_validator, model_validator

from ..core import audio_io, catalog, jobs, paths, project
from ..core.errors import ToolError, library_message
from ..core.piece import TrackRef as SmfTrackRef
from ..core.piece import smf_track_index
from ..core.project import (
    MAX_PPQ,
    MAX_TEMPO_BPM,
    check_output_name,
    concise_summary,
    project_file,
    project_stem,
)
from ..core.project_instruments import (
    GAIN_DB_MAX,
    GAIN_DB_MIN,
    BuiltinInstrument,
    GmDefaultInstrument,
    PersistedInstrument,
    PersistedSynthInstrument,
    Sf2Instrument,
    TrackId,
    TrackName,
    gain_db_field,
    instrument_config,
)
from ..core.response import num
from ..core.schema import (
    MAX_OPS,
    DetailArgs,
    Fixtures,
    StrictModel,
    TimeSignature,
    ToolContext,
    ToolDef,
    ToolResult,
    op_field,
)

EDIT = "project_edit"

DEFAULT_TRACK_LUFS = -18.0
MAX_SCENE_ITEMS = 64
MAX_DELAY_SAMPLES = 192000

NAMING_ALLOW: dict[str, str] = {
    "destination": "a MIDI destination id, an identifier rather than a quantity",
    "key_fifths": "a key signature's count of sharps (positive) or flats (negative)",
    "smf_track": "a track of a .mid file by id or name, an identifier rather than a quantity",
    "value": "an automation value whose unit is the lane target's (dB or pan)",
    "lane": "an automation lane id, an identifier rather than a quantity",
    "new_track": "a track address (id, name or op reference), not a quantity",
}

# The ProjectClip fields a partial fade edit keeps, in the order of SetClipOp.fades().
_CLIP_FADE_FIELDS = ("fade_in_ppq", "fade_out_ppq", "fade_in_curve", "fade_out_curve")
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

TrackKind = Literal["audio", "midi", "aux"]
FadeCurve = Literal["linear", "equalPower", "exponential", "logarithmic"]
LoopMode = Literal["off", "loop"]
KeyMode = Literal["major", "minor", "dorian", "phrygian", "lydian", "mixolydian", "locrian"]
MarkerKind = Literal["marker", "text", "cuePoint"]
AutomationTarget = Literal["trackFaderDb", "trackPan", "width"]
# Scene pan-law tokens; the core's 'const4.5Db' is not a valid token name here.
PanLaw = Literal["const3Db", "const4p5Db", "const6Db", "linear0Db"]
_PAN_LAW = {"const4p5Db": "const4.5Db"}
AutomationCurve = Literal["linear", "exponential", "hold", "sCurve"]
PartRigMode = Literal["bank", "none", "chain"]


# --- addresses ------------------------------------------------------------------------------


class OpRef(StrictModel):
    """What an earlier op of the same batch created."""

    op: int = Field(
        ge=0,
        lt=MAX_OPS,
        description="0-based index of an earlier op in this batch; names the item it created.",
    )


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


def _ppq_field(what: str, **kw: Any) -> Any:
    """A position in quarter notes from the project start, within the Project's PPQ range."""
    return Field(
        description=f"{what}, in quarter notes (PPQ) from the project start.", le=MAX_PPQ, **kw
    )


def _ppq_length_field(what: str, **kw: Any) -> Any:
    """A length in quarter notes, within the Project's PPQ range."""
    return Field(description=f"{what}, in quarter notes (PPQ).", le=MAX_PPQ, **kw)


# --- project_edit ops -----------------------------------------------------------------------


class AddTrackOp(StrictModel):
    """Add a track."""

    op: Literal["addTrack"] = op_field("addTrack")
    kind: TrackKind = Field(description="'audio', 'midi' or 'aux'.")
    name: TrackName = Field(description="Track name (non-empty); later ops may address it by it.")


class RemoveTrackOp(StrictModel):
    """Remove a track and its clips."""

    op: Literal["removeTrack"] = op_field("removeTrack")
    track: TrackRef = _track_field()


class RenameTrackOp(StrictModel):
    """Rename a track."""

    op: Literal["renameTrack"] = op_field("renameTrack")
    track: TrackRef = _track_field()
    name: TrackName = Field(description="The new name (non-empty).")


class AddAudioClipOp(StrictModel):
    """Place an audio file on a track."""

    op: Literal["addAudioClip"] = op_field("addAudioClip")
    track: TrackRef = _track_field()
    path: str = Field(description="Audio file path; stored as an absolute path with its sha256.")
    start_ppq: float = _ppq_field("Where the clip starts", ge=0)
    source_offset_ppq: float = _ppq_length_field(
        "How far into the file playback starts (default 0)", default=0.0, ge=0
    )
    length_ppq: float | None = _ppq_length_field(
        "Clip length (default: the rest of the file)", default=None, gt=0
    )
    gain_db: float = gain_db_field("Clip gain (default 0)", default=0.0)


class AddMidiClipOp(StrictModel):
    """Place a .mid file on a track as one MIDI clip."""

    op: Literal["addMidiClip"] = op_field("addMidiClip")
    track: TrackRef = _track_field()
    path: str = Field(description="A .mid/.midi file path; write one with the midi_ tools.")
    start_ppq: float = _ppq_field("Where the clip starts (default 0)", default=0.0, ge=0)
    smf_track: SmfTrackRef | None = Field(
        default=None,
        description="The track of the .mid file to place, by its id (integer from 1) or its "
        "unique name as midi_read lists them. Default: all tracks merged.",
    )


class SetClipSourceOp(StrictModel):
    """Point an audio clip at another audio file."""

    op: Literal["setClipSource"] = op_field("setClipSource")
    clip: ItemRef = _clip_field()
    path: str = Field(
        description="The new audio file (for example the output of audio_process or audio_vocal); "
        "the clip's length follows the new file."
    )


class RelinkSourceOp(StrictModel):
    """Point a source at a moved or changed file."""

    op: Literal["relinkSource"] = op_field("relinkSource")
    source: TrackId = Field(description="The source id (project_read list 'sources').")
    path: str = Field(description="Where the file is now; the same path accepts changed content.")


class MoveClipOp(StrictModel):
    """Move a clip in time, to another track, or both."""

    op: Literal["moveClip"] = op_field("moveClip")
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

    op: Literal["trimClip"] = op_field("trimClip")
    clip: ItemRef = _clip_field()
    new_start_ppq: float | None = _ppq_field("New start (default: unchanged)", default=None, ge=0)
    new_length_ppq: float | None = _ppq_length_field(
        "New length (default: unchanged)", default=None, gt=0
    )

    @model_validator(mode="after")
    def _some(self) -> TrimClipOp:
        if self.new_start_ppq is None and self.new_length_ppq is None:
            raise ValueError("trimClip needs new_start_ppq, new_length_ppq or both")
        return self


class SplitClipOp(StrictModel):
    """Split a clip in two; ``created`` names the right part."""

    op: Literal["splitClip"] = op_field("splitClip")
    clip: ItemRef = _clip_field()
    split_ppq: float = _ppq_field("Where to split, inside the clip", gt=0)


class DuplicateClipOp(StrictModel):
    """Copy a clip to another position on its track."""

    op: Literal["duplicateClip"] = op_field("duplicateClip")
    clip: ItemRef = _clip_field()
    new_start_ppq: float = _ppq_field("Where the copy starts", ge=0)


class RemoveClipOp(StrictModel):
    """Remove a clip."""

    op: Literal["removeClip"] = op_field("removeClip")
    clip: ItemRef = _clip_field()


class SetTrackOp(StrictModel):
    """Set a track's fader, pan, mute or solo; omitted fields keep their value."""

    op: Literal["setTrack"] = op_field("setTrack")
    track: TrackRef = _track_field()
    gain_db: float | None = gain_db_field("Fader gain", default=None)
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

    op: Literal["setTrackRoute"] = op_field("setTrackRoute")
    track: TrackRef = _track_field()
    strip: str = Field(
        min_length=1,
        description="A strip id of the project's mixer scene (music_catalog kind "
        "'mixerPresets'), or 'master'.",
    )


class SetClipOp(StrictModel):
    """Set a clip's gain, fades, loop or warp mode; omitted fields keep their value."""

    op: Literal["setClip"] = op_field("setClip")
    clip: ItemRef = _clip_field()
    gain_db: float | None = gain_db_field("Clip gain", default=None)
    fade_in_length_ppq: float | None = _ppq_length_field("Fade-in length", default=None, ge=0)
    fade_out_length_ppq: float | None = _ppq_length_field("Fade-out length", default=None, ge=0)
    fade_in_curve: FadeCurve | None = Field(default=None, description="Fade-in curve.")
    fade_out_curve: FadeCurve | None = Field(default=None, description="Fade-out curve.")
    loop_mode: LoopMode | None = Field(default=None, description="'off' or 'loop'.")
    loop_length_ppq: float | None = _ppq_length_field("Loop length", default=None, gt=0)
    loop_crossfade_ppq: float | None = _ppq_length_field(
        "Crossfade at the loop point", default=None, ge=0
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


class SetInstrumentOp(StrictModel):
    """Bind the instrument a MIDI track plays through."""

    op: Literal["setInstrument"] = op_field("setInstrument")
    track: TrackRef = _track_field()
    instrument: PersistedInstrument = Field(description="What the track's destination plays.")


class SetProgramOp(StrictModel):
    """Set the program (and bank) a MIDI clip starts with."""

    op: Literal["setProgram"] = op_field("setProgram")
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

    op: Literal["setPartRig"] = op_field("setPartRig")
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

    op: Literal["setMixerScene"] = op_field("setMixerScene")
    preset: str = Field(description="Mixer preset name (music_catalog kind 'mixerPresets').")


class SuggestMixOp(StrictModel):
    """Let the mixing assistant set the scene and route every track to it; its applied row
    lists each strip's trim, fader, pan, sends and inserts, the buses, and the reasons.
    """

    op: Literal["suggestMix"] = op_field("suggestMix")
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
        default=0.0, ge=-180, le=180, description="Direction in degrees, 0 = front center."
    )
    divergence: float = Field(default=0.0, ge=0, le=1, description="Spread to other speakers.")
    lfe: float = Field(default=0.0, ge=0, le=1, description="Level sent to the LFE channel.")


class DualPan(StrictModel):
    """Positions of the left and right input in panMode 'dualPan'."""

    left: float = Field(ge=-1, le=1, description="Left input position, -1 (left) to 1.")
    right: float = Field(ge=-1, le=1, description="Right input position, -1 (left) to 1.")


class SetStripOp(StrictModel):
    """Add a mixer-scene strip or change one; omitted fields keep their value."""

    op: Literal["setStrip"] = op_field("setStrip")
    strip: SceneId = Field(description=STRIP_HELP + " A new id adds a strip. " + SCENE_HELP)
    fader_db: float | None = gain_db_field("Fader", default=None)
    input_trim_db: float | None = gain_db_field("Input trim", default=None)
    vca_offset_db: float | None = gain_db_field("Offset on top of the VCA group", default=None)
    pan: float | None = Field(default=None, ge=-1, le=1, description="Pan, -1 (left) to 1.")
    pan_mode: libsonare.PanMode | None = Field(
        default=None, description="'balance', 'stereoPan' or 'dualPan'."
    )
    pan_law: PanLaw | None = Field(
        default=None,
        description="Center attenuation: 'const3Db', 'const4p5Db' (4.5 dB), 'const6Db' or "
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

    op: Literal["addBus"] = op_field("addBus")
    bus: SceneId = Field(description="New bus id, unique among buses. " + SCENE_HELP)
    role: libsonare.MixBusRole = Field(
        default="aux", description="'aux' (send return), 'submix' (group) or 'master'."
    )
    output_bus: SceneId | None = Field(
        default=None, description="Bus this bus feeds. Default: master."
    )


class RemoveBusOp(StrictModel):
    """Remove a bus, its connections and the sends to it."""

    op: Literal["removeBus"] = op_field("removeBus")
    bus: SceneId = Field(description="The bus id. " + SCENE_HELP)


class AddSendOp(StrictModel):
    """Send a strip to a bus."""

    op: Literal["addSend"] = op_field("addSend")
    strip: SceneId = Field(description="The sending strip. " + SCENE_HELP)
    send: SceneId = Field(description="New send id, unique on the strip.")
    bus: SceneId = Field(description="The destination bus id.")
    send_db: float = gain_db_field("Send level (default 0)", default=0.0)
    timing: libsonare.SendTiming = Field(
        default="postFader", description="'preFader' or 'postFader' (default)."
    )


class RemoveSendOp(StrictModel):
    """Remove a send from a strip."""

    op: Literal["removeSend"] = op_field("removeSend")
    strip: SceneId = Field(description="The sending strip. " + SCENE_HELP)
    send: SceneId = Field(description="The send id.")


class AddVcaGroupOp(StrictModel):
    """Add a VCA group: one gain that offsets the faders of its member strips."""

    op: Literal["addVcaGroup"] = op_field("addVcaGroup")
    group: SceneId = Field(description="New group id. " + SCENE_HELP)
    gain_db: float = gain_db_field("Group gain (default 0)", default=0.0)
    members: list[SceneId] = Field(
        min_length=1, max_length=MAX_SCENE_ITEMS, description="Member strip ids."
    )


class RemoveVcaGroupOp(StrictModel):
    """Remove a VCA group."""

    op: Literal["removeVcaGroup"] = op_field("removeVcaGroup")
    group: SceneId = Field(description="The group id. " + SCENE_HELP)


class SetSidechainOp(StrictModel):
    """Key an insert of a strip or bus from another strip or bus (ducking, gating)."""

    op: Literal["setSidechain"] = op_field("setSidechain")
    strip: SceneId = Field(description="Strip or bus holding the insert. " + SCENE_HELP)
    insert_index: int = Field(
        ge=0, lt=MAX_SCENE_ITEMS, description="0-based index into its inserts."
    )
    source: SceneId | None = Field(
        description="Strip or bus id whose signal keys the insert; null removes the key."
    )


class SetOverlapPolicyOp(StrictModel):
    """Choose whether clips on one track may overlap."""

    op: Literal["setOverlapPolicy"] = op_field("setOverlapPolicy")
    policy: libsonare.ProjectOverlapPolicy = Field(description="'disallow' or 'allow'.")


class TempoSegment(StrictModel):
    """One tempo segment."""

    start_ppq: float = _ppq_field("Segment start", ge=0)
    tempo_bpm: float = Field(
        ge=project.MIN_PROJECT_TEMPO_BPM,
        le=MAX_TEMPO_BPM,
        description="Tempo in quarter notes/minute.",
    )
    end_tempo_bpm: float | None = Field(
        default=None,
        ge=project.MIN_PROJECT_TEMPO_BPM,
        le=MAX_TEMPO_BPM,
        description="Tempo at the segment end for a ramp. Default: constant.",
    )


class SetTempoSegmentsOp(StrictModel):
    """Replace the tempo map; audio clips keep their place in seconds."""

    op: Literal["setTempoSegments"] = op_field("setTempoSegments")
    segments: list[TempoSegment] = Field(
        min_length=1, description="The whole map; the first segment starts at start_ppq 0."
    )

    @field_validator("segments")
    @classmethod
    def _first(cls, value: list[TempoSegment]) -> list[TempoSegment]:
        if value[0].start_ppq != 0:
            raise ValueError("the first tempo segment must start at start_ppq 0")
        return value


class MeterSegment(TimeSignature):
    """One time-signature segment."""

    start_ppq: float = _ppq_field("Segment start", ge=0)


class SetTimeSignaturesOp(StrictModel):
    """Replace the time-signature map."""

    op: Literal["setTimeSignatures"] = op_field("setTimeSignatures")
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

    op: Literal["annotateKeys"] = op_field("annotateKeys")
    segments: list[KeySegment] = Field(description="The whole stream; [] clears it.")


class AnnotateChordsOp(StrictModel):
    """Replace the chord annotations."""

    op: Literal["annotateChords"] = op_field("annotateChords")
    segments: list[ChordSegment] = Field(description="The whole stream; [] clears it.")


class AnnotateSectionsOp(StrictModel):
    """Replace the section annotations."""

    op: Literal["annotateSections"] = op_field("annotateSections")
    segments: list[SectionSegment] = Field(description="The whole stream; [] clears it.")


class SetMarkerOp(StrictModel):
    """Add a marker."""

    op: Literal["setMarker"] = op_field("setMarker")
    position_ppq: float = _ppq_field("Marker position", ge=0)
    name: str = Field(min_length=1, description="Marker name.")
    kind: MarkerKind = Field(default="marker", description="'marker', 'text' or 'cuePoint'.")


class AutomationPoint(StrictModel):
    """One breakpoint of an automation lane."""

    position_ppq: float = _ppq_field("Breakpoint position", ge=0)
    value: float = Field(
        ge=GAIN_DB_MIN,
        le=GAIN_DB_MAX,
        description="dB for a trackFaderDb lane, -1 to 1 for trackPan, or 0-2 for width.",
    )
    curve_to_next: AutomationCurve = Field(
        default="linear", description="Curve to the next point: linear, exponential, hold, sCurve."
    )


TARGET_HELP = "'trackFaderDb', 'trackPan' or 'width'."


_AUTOMATION_TARGET_KINDS: dict[str, libsonare.ProjectAutomationTargetKind] = {
    "trackFaderDb": "trackFaderDb",
    "trackPan": "trackPan",
    "width": "trackWidth",
}


class AddAutomationLaneOp(StrictModel):
    """Add an automation lane to a track."""

    op: Literal["addAutomationLane"] = op_field("addAutomationLane")
    track: TrackRef = _track_field()
    target: AutomationTarget = Field(description=TARGET_HELP)
    points: list[AutomationPoint] = Field(min_length=1, description="Breakpoints, 1 or more.")

    @model_validator(mode="after")
    def _range(self) -> AddAutomationLaneOp:
        if self.target == "trackPan" and any(abs(p.value) > 1 for p in self.points):
            raise ValueError("trackPan values are -1 to 1")
        return self


LaneRef = TrackId | OpRef
LANE_HELP = 'The project lane id, or {"op": n} for the lane op n of this batch created.'


class EditAutomationLaneOp(StrictModel):
    """Replace the breakpoints of an automation lane."""

    op: Literal["editAutomationLane"] = op_field("editAutomationLane")
    track: TrackRef = _track_field()
    lane: LaneRef = Field(description=LANE_HELP)
    points: list[AutomationPoint] = Field(min_length=1, description="Breakpoints, 1 or more.")


class RemoveAutomationLaneOp(StrictModel):
    """Remove an automation lane."""

    op: Literal["removeAutomationLane"] = op_field("removeAutomationLane")
    track: TrackRef = _track_field()
    lane: LaneRef = Field(description=LANE_HELP)


class AutomationFromMidiCcOp(StrictModel):
    """Turn a MIDI clip's controller moves into an automation lane of a track."""

    op: Literal["automationFromMidiCc"] = op_field("automationFromMidiCc")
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
    lanes: dict[int, int] = field(default_factory=dict)
    records: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)
    scene: libsonare.MixSceneDocument | None = None
    decided: dict[int, dict[str, Any]] = field(default_factory=dict)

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
        gain=audio_io.db_to_gain(op.gain_db),
    )
    b.record(i, "clip", clip)


def _add_midi_clip(where: str, i: int, op: AddMidiClipOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    kind, path = project.reference_kind(where, op.path)
    if kind != "midi":
        raise ToolError(f"{where}: {op.path} is not a .mid/.midi file. Pass a MIDI file.")
    index = (
        None
        if op.smf_track is None
        else smf_track_index(f"{where}: {path.name}", path.read_bytes(), op.smf_track)
    )
    clip = project.add_midi_clip_from_smf(where, b.project, track.id, op.path, op.start_ppq, index)
    b.record(i, "clip", clip)


def _set_clip_source(where: str, i: int, op: SetClipSourceOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    if clip.source_kind != "audio":
        raise ToolError(f"{where}: clip {clip.id} is a MIDI clip; setClipSource needs audio.")
    project.set_clip_source(where, b.project, clip.id, op.path)


def _relink_source(where: str, i: int, op: RelinkSourceOp, b: _Batch) -> None:
    p = b.project
    relink = p.relink_source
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
        p.set_track_gain(ident, audio_io.db_to_gain(op.gain_db))
    if op.pan is not None:
        p.set_track_pan(ident, op.pan)
    if op.mute is not None:
        p.set_track_mute(ident, op.mute)
    if op.solo is not None:
        p.set_track_solo(ident, op.solo)


def _set_track_route(where: str, i: int, op: SetTrackRouteOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    # The core sets strip and output target together; preserve the target as it is read back.
    b.project.set_track_route(
        track.id,
        channel_strip_ref=None if op.strip == "master" else op.strip,
        output_target=track.output_target or None,
    )


def _set_clip(where: str, i: int, op: SetClipOp, b: _Batch) -> None:
    clip = _clip(where, i, op.clip, b)
    p = b.project
    if op.gain_db is not None:
        p.set_clip_gain(clip.id, audio_io.db_to_gain(op.gain_db))
    fades = op.fades()
    if any(v is not None for v in fades):
        current = [getattr(clip, name) for name in _CLIP_FADE_FIELDS]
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
            crossfade = clip.loop_crossfade_ppq
        p.set_clip_loop(
            clip.id,
            op.loop_mode or clip.loop_mode,
            op.loop_length_ppq if op.loop_length_ppq is not None else clip.loop_length_ppq,
            crossfade,
        )
    if op.warp_mode is not None:
        p.set_clip_warp_mode(clip.id, op.warp_mode)


def _set_instrument(where: str, i: int, op: SetInstrumentOp, b: _Batch) -> None:
    spec = op.instrument
    bind = b.project.set_destination_instrument
    track = _track(where, i, op.track, b)
    destination = _midi_track(where, track)
    with ExitStack() as stack:
        config = instrument_config(where, spec, stack)
        if isinstance(spec, GmDefaultInstrument):
            assert isinstance(config, libsonare.Sf2InstrumentConfig)
            instrument = libsonare.ProjectInstrument(kind="sf2", config=config)
        elif isinstance(spec, PersistedSynthInstrument):
            assert isinstance(config, libsonare.SynthPatch)
            instrument = libsonare.ProjectInstrument(kind="synth", patch=config)
        elif isinstance(spec, BuiltinInstrument):
            assert isinstance(config, libsonare.BuiltinSynthConfig)
            instrument = libsonare.ProjectInstrument(kind="builtin", config=config)
        else:
            assert isinstance(spec, Sf2Instrument)
            assert isinstance(config, libsonare.Sf2InstrumentConfig)
            font = paths.resolve_input(where, spec.sound_font_path)
            font_uri = font.resolve().as_uri()
            b.project.load_sound_font(font.read_bytes(), uri=font_uri)
            instrument = libsonare.ProjectInstrument(
                kind="sf2",
                config=config,
                sound_font_uri=font_uri,
                bank_msb=spec.bank_msb,
                bank_lsb=spec.bank_lsb,
                program=spec.program,
            )
            if spec.program is not None:
                for clip in b.project.clips():
                    if clip.track_id == track.id and clip.source_kind == "midi":
                        b.project.set_program(
                            clip.id,
                            spec.program,
                            bank_msb=spec.bank_msb,
                            bank_lsb=spec.bank_lsb,
                        )
        bind(destination, instrument)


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
    b.decided[i] = _mix_report(result)


def _mix_report(result: libsonare.MixAssistantResult) -> dict[str, Any]:
    """What the assistant set, in the names setStrip, addSend and addBus take."""
    profiles = {t.strip_id: t for t in result.tracks}
    strips: list[dict[str, Any]] = []
    for row in result.scene.get("strips", []):
        entry: dict[str, Any] = {
            "strip": row["id"],
            "input_trim_db": num(row.get("inputTrimDb"), 1),
            "fader_db": num(row.get("faderDb"), 1),
            "pan": num(row.get("pan"), 2),
            "sends": [
                {"send": s["id"], "bus": s["destinationBusId"], "send_db": num(s.get("sendDb"), 1)}
                for s in row.get("sends", [])
            ],
            "inserts": [i["processor"] for i in row.get("inserts", [])],
        }
        profile = profiles.get(row["id"])
        if profile is not None:
            entry["source"] = profile.source
            entry["source_confidence"] = num(profile.source_confidence, 2)
            entry["integrated_lufs"] = num(profile.integrated_lufs, 1)
            if not profile.usable:
                entry["excluded"] = profile.exclusion_reason
        strips.append(entry)
    buses = [
        {"bus": r["id"], "role": r.get("role"), "input_trim_db": num(r.get("inputTrimDb", 0.0), 1)}
        for r in result.scene.get("buses", [])
    ]
    return {"strips": strips, "buses": buses, "explanation": list(result.explanation)}


def _scene(where: str, b: _Batch) -> libsonare.MixSceneDocument:
    if b.scene is None:
        scene = project.read_scene(b.project)
        if scene is None:
            raise ToolError(
                f"{where}: the project has no mixer scene. Start this batch with setMixerScene."
            )
        b.scene = scene
    return b.scene


def _store_scene(where: str, b: _Batch) -> None:
    assert b.scene is not None
    b.warnings += project.write_scene(where, b.project, b.scene)


def _rows(scene: libsonare.MixSceneDocument, key: str) -> list[dict[str, Any]]:
    return cast(list[dict[str, Any]], scene.setdefault(key, []))


def _row(
    where: str, scene: libsonare.MixSceneDocument, key: str, ident: str, what: str
) -> dict[str, Any]:
    found = next((r for r in _rows(scene, key) if r.get("id") == ident), None)
    if found is None:
        ids = ", ".join(str(r.get("id")) for r in _rows(scene, key)) or "none"
        raise ToolError(
            f"{where}: the mixer scene has no {what} '{ident}' ({key}: {ids}). Pass one of "
            "those ids, or add it earlier in the batch."
        )
    return found


def _no_row(where: str, scene: libsonare.MixSceneDocument, key: str, ident: str, what: str) -> None:
    if any(r.get("id") == ident for r in _rows(scene, key)):
        raise ToolError(f"{where}: the mixer scene already has a {what} '{ident}'. Pick a new id.")


def _connect(where: str, scene: libsonare.MixSceneDocument, source: str, bus: str) -> None:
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
    rows = [*_rows(scene, "strips"), *_rows(scene, "buses")]
    ids = {r.get("id") for r in rows}
    owner = next((r for r in rows if r.get("id") == op.strip), None)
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
    sections: list[libsonare.ProjectSection] = [
        {"start_ppq": s.start_ppq, "end_ppq": s.end_ppq, "label": s.label} for s in op.segments
    ]
    b.project.annotate_sections(sections)


def _set_marker(where: str, i: int, op: SetMarkerOp, b: _Batch) -> None:
    b.record(i, "marker", b.project.set_marker(op.position_ppq, name=op.name, kind=op.kind))


def _points(points: Sequence[AutomationPoint]) -> list[libsonare.AutomationPoint]:
    return [libsonare.AutomationPoint(p.position_ppq, p.value, p.curve_to_next) for p in points]


def _require_target(target: AutomationTarget) -> libsonare.ProjectAutomationTargetKind:
    return _AUTOMATION_TARGET_KINDS[target]


def _store_lane(
    i: int,
    b: _Batch,
    track_id: int,
    target_kind: libsonare.ProjectAutomationTargetKind,
    points: Sequence[libsonare.AutomationPoint],
) -> None:
    lane = b.project.add_automation_lane(track_id, points, target_kind=target_kind)
    b.lanes[i] = track_id
    b.record(i, "lane", lane, track=track_id)


def _add_lane(where: str, i: int, op: AddAutomationLaneOp, b: _Batch) -> None:
    target_kind = _require_target(op.target)
    track = _track(where, i, op.track, b)
    _store_lane(i, b, track.id, target_kind, _points(op.points))


def _lane_from_cc(where: str, i: int, op: AutomationFromMidiCcOp, b: _Batch) -> None:
    target_kind = _require_target(op.target)
    track = _track(where, i, op.track, b)
    clip = _clip(where, i, op.clip, b)
    if clip.source_kind != "midi":
        raise ToolError(f"{where}: clip {clip.id} is an audio clip; pass a MIDI clip.")
    read_events = b.project.midi_events
    binding = libsonare.MidiCcBinding(
        cc_number=op.cc_number,
        channel=op.channel,
        kind=op.kind,
        cc_lsb_number=op.cc_lsb_number,
        selector_msb=op.selector_msb,
        selector_lsb=op.selector_lsb,
        # The converter uses this only to match the single temporary binding below.
        param_id=1,
        min_value=op.min_value,
        max_value=op.max_value,
    )
    origin = clip.start_ppq - clip.source_offset_ppq
    points = []
    for event in sorted(read_events(clip.id), key=lambda e: e.ppq):
        if event.sysex is not None:
            continue
        point = libsonare.midi_cc_to_breakpoint([binding], event)
        if point is not None:
            points.append(dataclasses.replace(point, ppq=origin + point.ppq))
    if not points:
        raise ToolError(
            f"{where}: clip {clip.id} has no {op.kind} events of controller {op.cc_number}"
            f"{'' if op.channel is None else f' on channel {op.channel}'}. Check cc_number, "
            "kind and channel against midi_read."
        )
    _store_lane(i, b, track.id, target_kind, points)


def _lane(
    where: str,
    i: int,
    ref: int | OpRef,
    track_id: int,
    b: _Batch,
) -> int:
    if isinstance(ref, OpRef):
        lane = _earlier(where, i, ref, "lane", b)
        owner = b.lanes[ref.op]
        if owner != track_id:
            raise ToolError(
                f"{where}: lane {{'op': {ref.op}}} is on track {owner}. Pass that track."
            )
        return lane
    if not any(
        lane.track_id == track_id and lane.lane_id == ref for lane in b.project.automation_lanes()
    ):
        raise ToolError(f"{where}: track {track_id} has no lane {ref}. Pass a lane id it has.")
    return ref


def _edit_lane(where: str, i: int, op: EditAutomationLaneOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    lane = _lane(where, i, op.lane, track.id, b)
    b.project.edit_automation_lane(track.id, lane, _points(op.points))


def _remove_lane(where: str, i: int, op: RemoveAutomationLaneOp, b: _Batch) -> None:
    track = _track(where, i, op.track, b)
    lane = _lane(where, i, op.lane, track.id, b)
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
                library_message(
                    where,
                    exc,
                    op.model_dump(exclude_none=True),
                    fix="Change this op; nothing was written.",
                )
            ) from exc


async def _edit(args: EditArgs, ctx: ToolContext) -> ToolResult:
    check_output_name(EDIT, args.output)
    full = any(op.op == "suggestMix" for op in args.ops)
    loaded = await jobs.run_blocking(project.load, EDIT, args.path, full=full, ctx=ctx)
    assert loaded.path is not None
    ctx.stem = project_stem(loaded.path)
    batch = _Batch(loaded)
    await jobs.run_blocking(_apply, batch, args.ops, ctx=ctx)
    summary = project.summary(loaded.project)
    warnings = [*loaded.warnings, *batch.warnings, *summary.pop("warnings")]
    files: list[dict[str, Any]] = []
    if args.dry_run:
        project.save_target(EDIT, loaded, args.output, args.overwrite)
        text = f"Would apply {len(args.ops)} op(s) to {loaded.path.name}; nothing was written."
    else:
        written = project.save(EDIT, loaded, output=args.output, overwrite=args.overwrite)
        files.append(project_file(written))
        text = f"Applied {len(args.ops)} op(s) and wrote {written}."
    return ToolResult(
        {
            "summary": text,
            "applied": [
                {"op_index": i, "op": op.op, **batch.decided.get(i, {})}
                for i, op in enumerate(args.ops)
            ],
            "created": batch.records,
            "project": summary if args.detail == "full" else concise_summary(summary),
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


# --- registry -------------------------------------------------------------------------------


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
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
                "'dry_run' to keep it. Notes are written with midi_write or midi_compose and "
                "placed with addMidiClip; read results with project_read. "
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
    ]
