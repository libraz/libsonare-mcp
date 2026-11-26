"""Room acoustics: audio_acoustics.

The tool is read-only. It reads an impulse response or estimates a room from a recording.
"""

from __future__ import annotations

import math
from typing import Any, Literal, cast

import libsonare
import numpy as np
from pydantic import Field

from ..core import acoustics, audio_io, jobs
from ..core.response import ABSENT, Reported, num, stated
from ..core.schema import (
    DetailArgs,
    Fixtures,
    ToolContext,
    ToolDef,
    ToolResult,
)
from ..core.timefmt import TimeRange

ACOUSTICS = "audio_acoustics"


# Crest factor (dB) under which an input is unlikely to be an impulse response.
IR_MIN_CREST_DB = 12.0
OCTAVE_BAND_FIRST_HZ = 125.0


NAMING_ALLOW: dict[str, str] = {
    "confidence": "estimator score in [0, 1]",
    "volume_m3": "room volume in cubic meters; the unit list has no volume unit",
}


AcousticsMode = Literal["ir", "estimate"]


class AcousticsArgs(DetailArgs):
    path: str = Field(description="Audio file: an impulse response (mode ir) or a recording.")
    mode: AcousticsMode = Field(
        default="ir",
        description=(
            "'ir': the file is a measured or synthesized room impulse response; returns RT60, "
            "EDT, C50, C80, D50 overall and per octave band. 'estimate': the file is any "
            "recording (speech, music) or an impulse response; estimates the equivalent room "
            "(volume, dimensions, absorption, direct-to-reverberant ratio) blindly, which is "
            "slow on long files. Unmeasured RT60 and absorption values are omitted and named "
            "in warnings."
        ),
    )
    n_octave_bands: int = Field(
        default=6,
        ge=1,
        le=8,
        description=(
            "Octave bands to report, starting at 125 Hz and doubling: 6 covers 125 Hz to 4 kHz, "
            "8 reaches 16 kHz. Range 1 to 8."
        ),
    )
    range: TimeRange | None = Field(default=None, description=audio_io.RANGE_HELP_CLIPPED)


def _band_rows(
    rt60: np.ndarray,
    edt: np.ndarray | None,
    c50: np.ndarray | None,
    c80: np.ndarray | None,
) -> list[dict[str, Any]]:
    rows = []
    for i, value in enumerate(rt60):
        rows.append(
            {
                "band_index": i,
                "center_hz": OCTAVE_BAND_FIRST_HZ * 2**i,
                "rt60_sec": _rt60_num(value),
                "edt_sec": num(edt[i]) if edt is not None and i < len(edt) else None,
                "c50_db": num(c50[i], 2) if c50 is not None and i < len(c50) else None,
                "c80_db": num(c80[i], 2) if c80 is not None and i < len(c80) else None,
            }
        )
    return rows


def _rt60_num(value: Any) -> Reported:
    """A finite RT60 value, or an absent result when the decay was not measured."""
    if value is None or not math.isfinite(float(value)) or float(value) <= 0.0:
        return ABSENT
    return num(value)


def _unmeasured_band_warning(
    values: np.ndarray, measure: str, *, positive_only: bool = False
) -> str | None:
    """Name the octave bands whose requested measure has no finite result."""
    missing = [
        f"{OCTAVE_BAND_FIRST_HZ * 2**index:g} Hz"
        for index, value in enumerate(values)
        if not math.isfinite(float(value)) or (positive_only and float(value) <= 0.0)
    ]
    if not missing:
        return None
    return f"{measure} was not measured in the {', '.join(missing)} octave bands."


def _ir_result(buffer: audio_io.AudioBuffer, bands: int) -> dict[str, Any]:
    warnings: list[str] = []
    mono = cast(Any, buffer.mono())
    crest = libsonare.metering_crest_factor_db(mono, buffer.sample_rate)
    if crest is None:
        warnings.append("The input crest factor is unmeasured because it has no signal.")
    elif crest < IR_MIN_CREST_DB:
        warnings.append(
            f"The input has a crest factor of {crest:.1f} dB, which is unlike an impulse "
            "response; the values may be meaningless. Use mode 'estimate' for recordings."
        )
    result = libsonare.analyze_impulse_response(mono, buffer.sample_rate, bands)
    unmeasured_rt60 = _unmeasured_band_warning(result.rt60_bands, "RT60", positive_only=True)
    if unmeasured_rt60 is not None:
        warnings.append(unmeasured_rt60)
    if not result.is_blind and result.confidence < 0.5:
        warnings.append(
            f"Low confidence ({result.confidence:.2f}): the decay could not be fitted well."
        )
    return {
        "rt60_sec": _rt60_num(result.rt60),
        "edt_sec": num(result.edt),
        "c50_db": num(result.c50, 2),
        "c80_db": num(result.c80, 2),
        "d50_ratio": num(result.d50),
        "confidence": num(result.confidence, 2),
        "blind": bool(result.is_blind),
        "bands": _band_rows(
            result.rt60_bands, result.edt_bands, result.c50_bands, result.c80_bands
        ),
        "warnings": warnings,
    }


def _estimate_result(buffer: audio_io.AudioBuffer, bands: int) -> dict[str, Any]:
    warnings: list[str] = []
    result = libsonare.estimate_room(
        cast(Any, buffer.mono()), buffer.sample_rate, n_octave_bands=bands
    )
    rows = _band_rows(result.rt60_bands, None, None, None)
    measured_rt60 = np.isfinite(result.rt60_bands) & (result.rt60_bands > 0.0)
    measured_absorption = np.isfinite(result.band_absorption) & measured_rt60
    unmeasured_rt60 = _unmeasured_band_warning(result.rt60_bands, "RT60", positive_only=True)
    if unmeasured_rt60 is not None:
        warnings.append(unmeasured_rt60)
    unmeasured_absorption = _unmeasured_band_warning(
        np.where(measured_absorption, result.band_absorption, np.nan), "Absorption ratio"
    )
    if unmeasured_absorption is not None:
        warnings.append(unmeasured_absorption)
    for row, measured, absorption in zip(
        rows, measured_absorption, result.band_absorption, strict=True
    ):
        # The fallback absorption prior is not a measurement when that band's decay did not fit.
        if measured:
            row["absorption_ratio"] = num(absorption)
    unmeasured = acoustics.room_warning(result)
    if unmeasured is not None:
        warnings.append(unmeasured)
    return {
        "volume_m3": num(result.volume, 1),
        "dimensions": {
            "length_m": num(result.length_m, 2),
            "width_m": num(result.width_m, 2),
            "height_m": num(result.height_m, 2),
        },
        "drr_db": num(result.drr_db, 2),
        "confidence": num(result.confidence, 2),
        "bands": rows,
        "warnings": warnings,
    }


def _plain(value: Reported) -> str:
    """A unitless reported number for a summary sentence."""
    return stated(value, "").strip()


def _acoustics_summary(mode: str, out: dict[str, Any]) -> str:
    if mode == "ir":
        return (
            f"RT60 {stated(out['rt60_sec'], 's')}, "
            f"EDT {stated(out['edt_sec'], 's')}, "
            f"C50 {stated(out['c50_db'], 'dB')}, "
            f"C80 {stated(out['c80_db'], 'dB')} (confidence {_plain(out['confidence'])})."
        )
    if not isinstance(out["volume_m3"], float):
        return "The room could not be estimated: no measurable decay."
    dims = out["dimensions"]
    return (
        f"Equivalent room of about {out['volume_m3']} m3 ({_plain(dims['length_m'])} x "
        f"{_plain(dims['width_m'])} x {_plain(dims['height_m'])} m), direct-to-reverberant "
        f"ratio {stated(out['drr_db'], 'dB')}, confidence {_plain(out['confidence'])}. "
        "The shape is a prior-anchored guess, not a measurement."
    )


async def _acoustics(args: AcousticsArgs, ctx: ToolContext) -> ToolResult:
    warnings: list[str] = []
    buffer = await jobs.run_blocking(
        audio_io.load_range, ctx.tool, args.path, args.range, warnings, ctx=ctx
    )
    if args.mode == "estimate":
        audio_io.check_heavy(ACOUSTICS, buffer)
    if buffer.info.path is not None:
        ctx.stem = buffer.info.path.stem
    if buffer.n_channels > 1:
        warnings.append("The channels were averaged to mono.")
    compute = _ir_result if args.mode == "ir" else _estimate_result
    await ctx.progress(0.1, "analyzing")

    def work() -> dict[str, Any]:
        return audio_io.cached(
            buffer,
            f"audio_acoustics.{args.mode}",
            {"bands": args.n_octave_bands},
            lambda: compute(buffer, args.n_octave_bands),
        )

    out = dict(await jobs.run_blocking(work, ctx=ctx))
    warnings.extend(out.pop("warnings"))
    data: dict[str, Any] = {"summary": _acoustics_summary(args.mode, out), "mode": args.mode}
    data.update(out)
    if args.detail == "concise":
        keep = ("band_index", "center_hz", "rt60_sec", "absorption_ratio")
        data["bands"] = [{k: v for k, v in b.items() if k in keep} for b in out["bands"]]
    window = audio_io.window_json(buffer)
    if window:
        data["window"] = window
    data["warnings"] = warnings
    return ToolResult(data)


def _acoustics_probe(fx: Fixtures) -> dict[str, Any]:
    return {"path": str(fx.sine_440), "mode": "ir", "n_octave_bands": 8, "detail": "full"}


def tools() -> list[ToolDef]:
    """Tools defined by this module."""
    return [
        ToolDef(
            name=ACOUSTICS,
            title="Measure room acoustics",
            description=(
                "Measures room acoustics: from an impulse response it reports reverberation "
                "time (RT60), early decay time, clarity (C50, C80) and definition (D50) per "
                "octave band. Unmeasured RT60 and absorption values are omitted and named in "
                "warnings. From any recording it estimates the equivalent room (volume, "
                "dimensions, per-band absorption, direct-to-reverberant ratio) blindly, which "
                "can take tens of seconds on a long file. Use it to judge a room, a reverb or a "
                "convolution impulse. Do not use it to add or remove reverb (audio_process, "
                "audio_repair) or to make an impulse response (audio_generate kind roomIr). "
                'Example: {"path": "hall_ir.wav", "mode": "ir", "n_octave_bands": 6}.'
            ),
            input_model=AcousticsArgs,
            handler=_acoustics,
            read_only=True,
            truncatable=("bands",),
            budget_probe=_acoustics_probe,
        ),
    ]
