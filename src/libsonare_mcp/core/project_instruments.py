"""The instrument specs and track-address types shared by project_edit and project_render.

``instrument_config`` turns one instrument spec into the core config a Project binds.
"""

from __future__ import annotations

import dataclasses
from contextlib import ExitStack
from typing import Annotated, Any, Literal

import libsonare
from pydantic import Field, model_validator

from . import audio_io, catalog, project
from .errors import ToolError
from .schema import StrictModel

MAX_ID = 2**32 - 1
ENVELOPE_MS_MAX = 10000
GAIN_DB_MIN = -120.0
GAIN_DB_MAX = 24.0
MAX_ZONES = 128

TrackId = Annotated[int, Field(ge=1, le=MAX_ID)]
TrackName = Annotated[str, Field(min_length=1)]


def gain_db_field(what: str, **kw: Any) -> Any:
    return Field(
        ge=GAIN_DB_MIN,
        le=GAIN_DB_MAX,
        description=f"{what} in dB, {GAIN_DB_MIN:g} to +{GAIN_DB_MAX:g}.",
        **kw,
    )


class GmDefaultInstrument(StrictModel):
    """The SoundFont-less General MIDI bank, voiced by the clips' programs."""

    kind: Literal["gmDefault"] = Field(description="'gmDefault'.")


PATCH_HELP = (
    "SynthPatch fields by their snake_case name (music_catalog kind 'synthPresets' shows a "
    'preset\'s full patch), e.g. {"waveform": "saw", "cutoff_hz": 2000, '
    '"amp_release_ms": 300}; given fields override the preset.'
)


class _SynthInstrumentFields(StrictModel):
    """Fields shared by a persistent synth and a render-only synth."""

    kind: Literal["synth"] = Field(description="'synth'.")
    preset: str | None = Field(
        default=None,
        description="Synth preset name (music_catalog kind 'synthPresets'). Default: the "
        "plain patch.",
    )
    patch: dict[str, Any] | None = Field(default=None, description=PATCH_HELP)


class SynthInstrument(_SynthInstrumentFields):
    """A render-only libsonare synth with optional performance settings."""

    controller_profile: str | None = Field(
        default=None,
        description="How performance controllers drive the synth: 'gm', 'breath', "
        "'breathAftertouch' or 'mpe'.",
    )
    articulation: libsonare.Articulation | None = Field(
        default=None,
        description="Voice allocation: 'poly', 'monoRetrigger' or 'monoLegato'.",
    )


class PersistedSynthInstrument(_SynthInstrumentFields):
    """A synth configuration stored on a project destination."""


class BuiltinInstrument(StrictModel):
    """The core's simple built-in oscillator synth."""

    kind: Literal["builtin"] = Field(description="'builtin'.")
    waveform: libsonare.SynthWaveform = Field(
        default="sine", description="Oscillator: sine, saw, sawtooth, square or triangle."
    )
    gain_db: float = gain_db_field("Output gain (default 0)", default=0.0)
    attack_ms: float | None = Field(
        default=None, ge=0, le=ENVELOPE_MS_MAX, description="Attack in ms."
    )
    decay_ms: float | None = Field(
        default=None, ge=0, le=ENVELOPE_MS_MAX, description="Decay in ms."
    )
    sustain: float | None = Field(default=None, ge=0, le=1, description="Sustain level, 0-1.")
    release_ms: float | None = Field(
        default=None, ge=0, le=ENVELOPE_MS_MAX, description="Release in ms."
    )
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

    @model_validator(mode="after")
    def _bank_pair(self) -> Sf2Instrument:
        if (self.bank_msb is None) != (self.bank_lsb is None):
            raise ValueError("bank_msb and bank_lsb go together; pass both or neither")
        return self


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
    gain_db: float = gain_db_field("Zone gain (default 0)", default=0.0)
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
PersistedInstrument = Annotated[
    GmDefaultInstrument | PersistedSynthInstrument | BuiltinInstrument | Sf2Instrument,
    Field(discriminator="kind"),
]


_PATCH_FIXED = ("preset", "sample_bank", "sample_set", "mod_routings")


def _patch(
    where: str, preset: str | None, overrides: dict[str, Any] | None, **fixed: Any
) -> libsonare.SynthPatch:
    """A SynthPatch of the preset with ``overrides`` and ``fixed``."""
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
    return libsonare.SynthPatch(preset=preset, **given, **fixed)


def instrument_config(
    where: str, spec: Any, stack: ExitStack
) -> libsonare.SynthPatch | libsonare.BuiltinSynthConfig | libsonare.Sf2InstrumentConfig:
    """The core config one instrument spec binds; a sample bank is closed by ``stack``."""
    if isinstance(spec, GmDefaultInstrument):
        return libsonare.Sf2InstrumentConfig()
    if isinstance(spec, (SynthInstrument, PersistedSynthInstrument)):
        return _patch(where, spec.preset, spec.patch)
    if isinstance(spec, BuiltinInstrument):
        return libsonare.BuiltinSynthConfig(
            waveform=spec.waveform,
            gain=audio_io.db_to_gain(spec.gain_db),
            attack_ms=spec.attack_ms,
            decay_ms=spec.decay_ms,
            sustain=spec.sustain,
            release_ms=spec.release_ms,
            polyphony=spec.polyphony,
        )
    if isinstance(spec, Sf2Instrument):
        return libsonare.Sf2InstrumentConfig(gs_efx_realization=spec.gs_efx_realization)
    assert isinstance(spec, SamplerInstrument)
    zones = [
        {**z.model_dump(exclude={"gain_db"}), "gain": audio_io.db_to_gain(z.gain_db)}
        for z in spec.zones
    ]
    bank = stack.enter_context(project.sample_bank(where, zones))
    return _patch(where, None, spec.patch, engine_mode="sample", sample_set=0, sample_bank=bank)
