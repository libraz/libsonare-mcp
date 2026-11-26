"""Every dB level the server converts itself reads null for no energy and as computed otherwise."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import audio_io, processing, response
from libsonare_mcp.core.response import ABSENT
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
        (lambda: audio_io.amplitude_db(0.0), -math.inf),
        (lambda: audio_io.amplitude_db(10 ** (QUIET_DBFS / 20)), QUIET_DBFS),
        (lambda: audio_io.power_db(0.0), -math.inf),
        (lambda: audio_io.power_db(10 ** (QUIET_DBFS / 10)), QUIET_DBFS),
    ],
    ids=["amplitude_zero", "amplitude_quiet", "power_zero", "power_quiet"],
)
def test_conversions_read_no_energy_as_minus_infinity(value, expected) -> None:
    got = value()
    if math.isinf(expected):
        assert got == expected and response.num(got) is None
    else:
        assert got == pytest.approx(expected, abs=1e-6)


@pytest.mark.parametrize(
    ("signal", "key", "expected"),
    [
        ("silence", "mono_fold_loss_db", None),
        ("quiet_left", "mono_fold_loss_db", -3.01),
        ("quiet_opposed", "mono_fold_loss_db", None),
        ("silence", "side_to_mid_db", ABSENT),
        # The core reports the width of a -150 dBFS one-sided pair as 0, not 1.
        ("quiet_left", "side_to_mid_db", 0.0),
        ("quiet_opposed", "side_to_mid_db", None),
    ],
    ids=lambda v: v if isinstance(v, str) else None,
)
def test_phase_levels(
    tmp_path: Path, signal: str, key: str, expected: float | response.Absent | None
) -> None:
    path = _write(tmp_path / f"{signal}.wav", *SIGNALS[signal](_tone()))
    out = diagnose._phase(audio_io.load_audio("audio_diagnose", str(path)))
    if expected is ABSENT:
        assert out[key] is ABSENT
        assert key not in response.sanitize(out, [])
    else:
        assert out[key] == expected


@pytest.mark.parametrize("signal", ["silence", "quiet_left"])
def test_bandwidth_peak_is_null_only_without_energy(tmp_path: Path, signal: str) -> None:
    left, _ = SIGNALS[signal](_tone())
    out = diagnose.bandwidth_limit(left, SR)
    if signal == "silence":
        assert out["peak_db"] is None and out["limit_hz"] is ABSENT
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
LEVEL_SUFFIXES = ("_db", "_dbfs", "_dbtp", "_lufs")
# Reported settings, not measurements of the audio: silence leaves them as they were set.
SETTINGS = frozenset({"target_lufs", "ceiling_dbtp", "drop_db"})
# Loudness matching requires a measurable source and reference.
SILENT_PAIR_REFUSALS = {
    "audio_compare": "mastering_ab_match_loudness: reference has no measurable loudness",
    "audio_master": "mastering_analyze_pair: source has no measurable level",
}
SILENT_UNMEASURED_LEVELS = {
    "audio_analyze": {".dynamics.dynamic_range_db"},
    "audio_loudness": {
        ".loudness.plr_db",
        ".loudness.crest_factor_db",
        ".loudness.dynamic_range_db",
        ".platforms[].normalization_gain_db",
        ".platforms[].true_peak_after_gain_dbtp",
    },
    "audio_diagnose": {
        ".issues[].metrics.crest_factor_db",
        ".issues[].metrics.side_to_mid_db",
        ".issues[].metrics.late_decay_ratio_db",
        ".detectors[].reverb.late_decay_ratio_db",
    },
}
INPUTS = ("silent", "normal", "short")


def _onto(value: Any, path: str) -> Any:
    """``value`` with every existing audio file path in it replaced by ``path``."""
    if isinstance(value, str) and value.endswith(AUDIO_SUFFIXES) and Path(value).exists():
        return path
    if isinstance(value, list):
        return [_onto(v, path) for v in value]
    if isinstance(value, dict):
        return {k: _onto(v, path) for k, v in value.items()}
    return value


def _levels(node: Any, path: str = "") -> dict[str, list[Any]]:
    """Every level key in a reply, by path (list items share a ``[]`` path)."""
    out: dict[str, list[Any]] = {}
    items = node.items() if isinstance(node, dict) else []
    for key, value in items:
        where = f"{path}.{key}"
        if key.endswith(LEVEL_SUFFIXES) and not isinstance(value, dict | list):
            out.setdefault(where, []).append(value)
            continue
        children = value if isinstance(value, list) else [value]
        suffix = "[]" if isinstance(value, list) else ""
        for child in children:
            for k, v in _levels(child, where + suffix).items():
                out.setdefault(k, []).extend(v)
    return out


@pytest.fixture(scope="module")
def full_server() -> Any:
    return build_server()


@pytest.fixture(scope="module")
def inputs(tmp_path_factory) -> dict[str, str]:
    """A silent file, broadband noise, and noise too short for any windowed measure."""
    rng = np.random.default_rng(0)
    signals = {
        "silent": np.zeros((SR * 3, 2)),
        "normal": 0.1 * rng.standard_normal((SR * 3, 2)),
        "short": 0.1 * rng.standard_normal((SR // 20, 2)),
    }
    root = tmp_path_factory.mktemp("levels")
    for name, data in signals.items():
        sf.write(root / f"{name}.wav", data.astype(np.float32), SR, subtype="FLOAT")
    return {name: str(root / f"{name}.wav") for name in signals}


_REPLIES: dict[tuple[str, str], tuple[Any, bool]] = {}


async def _reply(call_tool, server, fx, inputs, tool: str, kind: str) -> tuple[Any, bool]:
    if (tool, kind) not in _REPLIES:
        definition = next(t for t in collect_tools() if t.name == tool)
        args = _onto(definition.budget_probe(fx), inputs[kind])
        if "dry_run" in args:
            args["dry_run"] = False
        if "overwrite" in definition.input_model.model_fields:
            args["overwrite"] = True
        text, result = await call_tool(tool, args, server=server)
        _REPLIES[tool, kind] = (text, bool(result.is_error))
    return _REPLIES[tool, kind]


def _silence_measurement_tools() -> list[str]:
    """Tools measuring silence: every audio tool that does not refuse a silent pair."""
    return [tool for tool in AUDIO_TOOLS if tool not in SILENT_PAIR_REFUSALS]


@pytest.mark.parametrize("kind", ["silent", "short"])
@pytest.mark.parametrize("tool", AUDIO_TOOLS)
async def test_degenerate_input_replies_cleanly(
    call_tool, full_server, fx, inputs, tool, kind
) -> None:
    text, is_error = await _reply(call_tool, full_server, fx, inputs, tool, kind)
    assert "internal error" not in str(text), text
    if not is_error:
        assert "NaN" not in json.dumps(text) and "Infinity" not in json.dumps(text)
        assert "None" not in text["summary"] and "ABSENT" not in text["summary"], text


@pytest.mark.parametrize("tool", _silence_measurement_tools())
async def test_silence_distinguishes_unmeasured_levels(
    call_tool, full_server, fx, inputs, tool
) -> None:
    normal, normal_error = await _reply(call_tool, full_server, fx, inputs, tool, "normal")
    silent, silent_error = await _reply(call_tool, full_server, fx, inputs, tool, "silent")
    if normal_error:
        return
    assert not silent_error, silent
    have = _levels(silent)
    # A key under a list is compared only when the silent reply has rows in that list.
    rowed = {k[: k.rindex("[]") + 2] for k in have if "[]" in k}
    lost = {
        k
        for k in _levels(normal)
        if k not in have and ("[]" not in k or k[: k.rindex("[]") + 2] in rowed)
    }
    unmeasured = SILENT_UNMEASURED_LEVELS.get(tool, set())
    assert have.keys().isdisjoint(unmeasured)
    assert lost == unmeasured


@pytest.mark.parametrize("tool", SILENT_PAIR_REFUSALS)
async def test_silent_pair_refuses_matching(call_tool, full_server, fx, inputs, tool) -> None:
    normal, normal_error = await _reply(call_tool, full_server, fx, inputs, tool, "normal")
    assert not normal_error, normal
    silent, silent_error = await _reply(call_tool, full_server, fx, inputs, tool, "silent")
    assert silent_error, silent
    assert SILENT_PAIR_REFUSALS[tool] in silent


@pytest.mark.parametrize("tool", AUDIO_TOOLS)
async def test_an_unmeasurable_level_is_absent(call_tool, full_server, fx, inputs, tool) -> None:
    short, is_error = await _reply(call_tool, full_server, fx, inputs, tool, "short")
    if is_error:
        return
    nulls = {k for k, values in _levels(short).items() if any(v is None for v in values)}
    # The probe uses the same burst for both files, leaving a silent comparison residual.
    expected = (
        {".differences[].null.residual_rms_db", ".differences[].null.residual_vs_reference_db"}
        if tool == "audio_compare"
        else set()
    )
    assert nulls == expected, f"a short noise burst reported these levels as silent: {nulls}"


@pytest.mark.parametrize("tool", _silence_measurement_tools())
async def test_silence_reads_null_not_a_floor(call_tool, full_server, fx, inputs, tool) -> None:
    silent, is_error = await _reply(call_tool, full_server, fx, inputs, tool, "silent")
    _, normal_error = await _reply(call_tool, full_server, fx, inputs, tool, "normal")
    if normal_error:
        return
    assert not is_error, silent
    finite = {
        k: [v for v in values if isinstance(v, int | float) and not isinstance(v, bool)]
        for k, values in _levels(silent).items()
        if k.rsplit(".", 1)[-1] not in SETTINGS and "gain" not in k.rsplit(".", 1)[-1]
    }
    assert {k: v for k, v in finite.items() if v} == {}
