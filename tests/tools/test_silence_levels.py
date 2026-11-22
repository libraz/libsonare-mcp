"""Every dB level the server converts itself reads null for no energy and as computed otherwise."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import audio_io, processing
from libsonare_mcp.tools import diagnose

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.diagnose",
    "libsonare_mcp.tools.loudness",
    "libsonare_mcp.tools.repair",
)

SR = 48000
QUIET_DBFS = -150.0


@pytest.fixture
def call_tool(call_tool, module_server):
    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def _tone(seconds: float = 3.0) -> np.ndarray:
    t = np.arange(round(SR * seconds)) / SR
    return (10 ** (QUIET_DBFS / 20) * np.sin(2 * np.pi * 1000.0 * t)).astype(np.float32)


def _write(path: Path, left: np.ndarray, right: np.ndarray) -> Path:
    sf.write(path, np.stack([left, right], axis=1), SR, subtype="FLOAT")
    return path


SIGNALS = {
    "silence": lambda t: (np.zeros_like(t), np.zeros_like(t)),
    "quiet_left": lambda t: (t, np.zeros_like(t)),
    "quiet_opposed": lambda t: (t, -t),
}


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (lambda: audio_io.amplitude_db(0.0), None),
        (lambda: audio_io.amplitude_db(10 ** (QUIET_DBFS / 20)), QUIET_DBFS),
        (lambda: audio_io.power_db(0.0), None),
        (lambda: audio_io.power_db(10 ** (QUIET_DBFS / 10)), QUIET_DBFS),
    ],
    ids=["amplitude_zero", "amplitude_quiet", "power_zero", "power_quiet"],
)
def test_conversions_report_null_for_no_energy(value, expected) -> None:
    got = value()
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("signal", "key", "expected"),
    [
        ("silence", "mono_fold_loss_db", None),
        ("quiet_left", "mono_fold_loss_db", -3.01),
        ("quiet_opposed", "mono_fold_loss_db", None),
        ("silence", "side_to_mid_db", None),
        # The core reports the width of a -150 dBFS one-sided pair as 0, not 1.
        pytest.param("quiet_left", "side_to_mid_db", 0.0, marks=pytest.mark.needs_core),
        ("quiet_opposed", "side_to_mid_db", None),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_phase_levels(tmp_path: Path, signal: str, key: str, expected: float | None) -> None:
    path = _write(tmp_path / f"{signal}.wav", *SIGNALS[signal](_tone()))
    out = diagnose._phase(audio_io.load_audio("audio_diagnose", str(path)))
    assert out[key] == expected


@pytest.mark.parametrize("signal", ["silence", "quiet_left"])
def test_bandwidth_peak_is_null_only_without_energy(tmp_path: Path, signal: str) -> None:
    left, _ = SIGNALS[signal](_tone())
    out = diagnose.bandwidth_limit(left, SR)
    if signal == "silence":
        assert out["peak_db"] is None and out["limit_hz"] is None
    else:
        assert out["peak_db"] is not None and out["limit_hz"] is not None


@pytest.mark.parametrize("signal", ["silence", "quiet_left"])
async def test_band_balance_is_null_only_without_energy(call_tool, tmp_path, signal) -> None:
    path = _write(tmp_path / f"{signal}.wav", *SIGNALS[signal](_tone()))
    data, result = await call_tool("audio_loudness", {"path": str(path), "detail": "full"})
    assert result.is_error is False, data
    bands = {k: data["band_balance"][k] for k in ("low_db", "mid_db", "high_db", "tilt_db")}
    if signal == "silence":
        assert set(bands.values()) == {None}
    else:
        assert bands["mid_db"] == pytest.approx(0.0, abs=0.01)
        assert all(v is not None for v in bands.values())


# The core's repair analysis reads a silent file's integrated loudness (null on its wire) as a
# float and fails; audio_diagnose and audio_repair auto both go through it.
@pytest.mark.needs_core
@pytest.mark.parametrize(
    ("tool", "extra"),
    [("audio_diagnose", {}), ("audio_repair", {"auto": True, "dry_run": True})],
    ids=["diagnose", "repair"],
)
async def test_silence_is_analyzed_not_refused(call_tool, tmp_path, tool, extra) -> None:
    path = _write(tmp_path / "silence.wav", *SIGNALS["silence"](_tone()))
    data, result = await call_tool(tool, {"path": str(path), **extra})
    assert result.is_error is False, data


def test_a_silent_report_states_silence() -> None:
    silent = processing.measure(np.zeros((2, SR * 2), np.float32), SR)
    sentence = processing.loudness_sentence(processing.report(silent, silent))
    assert sentence.startswith("Loudness silent -> silent,") and "None" not in sentence
