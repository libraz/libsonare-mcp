"""Every dB level the server converts itself reads null for no energy and as computed otherwise."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import audio_io, processing
from libsonare_mcp.server import build_server, collect_tools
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
    async def call(name: str, arguments: dict[str, Any] | None = None, server: Any = None):
        return await call_tool(name, arguments, server=server or module_server)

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


AUDIO_SUFFIXES = (".wav", ".flac", ".mp3", ".ogg", ".aiff")
AUDIO_TOOLS = sorted(t.name for t in collect_tools() if t.name.startswith("audio_"))


def _onto(value: Any, path: str) -> Any:
    """``value`` with every existing audio file path in it replaced by ``path``."""
    if isinstance(value, str) and value.endswith(AUDIO_SUFFIXES) and Path(value).exists():
        return path
    if isinstance(value, list):
        return [_onto(v, path) for v in value]
    if isinstance(value, dict):
        return {k: _onto(v, path) for k, v in value.items()}
    return value


@pytest.fixture(scope="module")
def full_server() -> Any:
    return build_server()


@pytest.mark.parametrize("tool", AUDIO_TOOLS)
async def test_a_silent_file_reads_as_silence(call_tool, full_server, fx, tmp_path, tool) -> None:
    silent = _write(tmp_path / "silent.wav", *SIGNALS["silence"](_tone()))
    probe = next(t for t in collect_tools() if t.name == tool).budget_probe(fx)
    args = _onto(probe, str(silent))
    if "dry_run" in args:
        args["dry_run"] = False
    text, result = await call_tool(tool, args, server=full_server)
    assert "internal error" not in str(text), text
    if not result.is_error:
        assert "NaN" not in json.dumps(text) and "Infinity" not in json.dumps(text)
        assert "None" not in text["summary"], text["summary"]
