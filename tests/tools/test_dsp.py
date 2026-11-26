"""audio_process, audio_master and audio_repair over an in-memory MCP client."""

from __future__ import annotations

import typing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import catalog, response
from libsonare_mcp.core.errors import ToolError
from libsonare_mcp.core.schema import ToolDef
from libsonare_mcp.tools import master as master_tools
from libsonare_mcp.tools import process as process_tools
from libsonare_mcp.tools import repair as repair_tools

pytestmark = pytest.mark.anyio

MODULES = (
    "libsonare_mcp.tools.process",
    "libsonare_mcp.tools.master",
    "libsonare_mcp.tools.repair",
)


def _tools() -> list[ToolDef]:
    return [*process_tools.tools(), *master_tools.tools(), *repair_tools.tools()]


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the dsp tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def read(path: str) -> tuple[np.ndarray, int]:
    data, sr = sf.read(path, dtype="float32", always_2d=True)
    return np.ascontiguousarray(data.T), sr


def loudness(path: str) -> tuple[float, float]:
    """Integrated LUFS (BS.1770 channel sum) and true peak (max over channels) of a file."""
    data, sr = read(path)
    interleaved = np.ascontiguousarray(data.T).reshape(-1)
    lufs = libsonare.lufs_interleaved(interleaved, data.shape[0], sr).integrated_lufs
    peak = max(libsonare.metering_true_peak_dbtp(np.array(row), sr) for row in data)
    return lufs, peak


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


# --- audio_master ---------------------------------------------------------------------------


async def test_master_reaches_target_and_ceiling(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master", {"path": str(fx.song_3min), "target_lufs": -14, "ceiling_dbtp": -1}
    )
    ok(result)
    lufs, peak = loudness(data["files"][0]["path"])
    assert -14.5 <= lufs <= -13.5
    assert peak <= -1.0
    assert data["target_lufs"] == -14 and data["ceiling_dbtp"] == -1
    assert data["before"]["integrated_lufs"] < data["after"]["integrated_lufs"]
    assert set(data["change"]["band_balance"]) == {"low_db", "mid_db", "high_db", "tilt_db"}


async def test_master_preset_on_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "preset": "pop",
            "target_lufs": -16,
            "range": {"start_sec": 2, "end_sec": 10},
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape[1] == pytest.approx(8 * sr, abs=1)
    assert data["base_preset"] == "pop"
    assert data["window"] == {"start_sec": 2.0, "end_sec": 10.0}
    assert "loudness.optimize" in data["stages_run"]


async def test_master_dry_run_suggests_and_writes_nothing(fx, call_tool, output_dir) -> None:
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.progression_c),
            "platform": "youtube",
            "reference": str(fx.clicks_120),
            "dry_run": True,
            "detail": "full",
        },
    )
    ok(result)
    assert data["reasons"] and data["chain"]
    assert {p["platform"] for p in data["streaming_preview"]} >= {"Spotify"}
    assert data["reference"]["match_eq_curve"]
    assert data["profile"]["tempo_bpm"] > 0
    assert data["target_lufs"] == data["reference"]["integrated_lufs"]
    assert not Path(data["output"]["path"]).exists()
    assert not output_dir.exists() or not any(output_dir.iterdir())


async def test_master_rejects_unknown_preset_with_suggestion(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "preset": "popp"})
    assert "'pop'" in error_text(result)


async def test_master_rejects_ceiling_above_zero(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "ceiling_dbtp": 0.5})
    assert "ceiling_dbtp" in error_text(result)


# --- audio_process --------------------------------------------------------------------------


async def test_process_gain_chain_changes_loudness(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {
            "path": str(fx.progression_c),
            "chain": [{"processor": "utility.gain", "params": {"levelDb": -6}}],
        },
    )
    ok(result)
    assert data["chain"][0]["processor"] == "utility.gain"
    assert data["change"]["integrated_lufs"] == pytest.approx(-6, abs=0.1)
    before, _ = loudness(str(fx.progression_c))
    after, _ = loudness(data["files"][0]["path"])
    assert after - before == pytest.approx(-6, abs=0.1)


async def test_window_is_reported_to_the_millisecond(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [], "range": {"start_sec": 1.0123456, "end_sec": 2.5}},
    )
    ok(result)
    assert data["window"] == {"start_sec": 1.012, "end_sec": 2.5}


@pytest.mark.parametrize(
    ("tool", "extra"),
    [
        ("audio_process", {"chain": []}),
        ("audio_master", {"dry_run": True}),
        ("audio_repair", {"stages": [{"stage": "declick"}], "dry_run": True}),
    ],
)
async def test_a_whole_file_leaves_the_window_out(fx, call_tool, tool, extra) -> None:
    data, result = await call_tool(tool, {"path": str(fx.sine_440), **extra})
    ok(result)
    assert "window" not in data, data


async def test_process_mono_input_and_empty_chain_with_range(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [], "range": {"start_sec": 1, "end_sec": 2.5}},
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape == (1, round(1.5 * sr))


async def test_process_rejects_pair_processor(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process",
        {"path": str(fx.progression_c), "chain": [{"processor": "match.applyMatchEq"}]},
    )
    assert "audio_master" in error_text(result)


async def test_process_rejects_unknown_processor_and_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "chain": [{"processor": "eq.parametrc"}]}
    )
    assert "eq.parametric" in error_text(result)
    _, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [{"processor": "utility.gain", "params": {"lvl": 1}}]},
    )
    assert "levelDb" in error_text(result)


async def test_process_rejects_out_of_range_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process",
        {
            "path": str(fx.progression_c),
            "chain": [{"processor": "stereo.imager", "params": {"width": 2.5}}],
        },
    )
    assert "out of range" in error_text(result)


async def test_process_rejects_stereo_only_processor_on_mono(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "chain": [{"processor": "stereo.imager"}]}
    )
    assert "stereo" in error_text(result)


# --- audio_repair ---------------------------------------------------------------------------


async def test_repair_stages_report_repairs(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair",
        {"path": str(fx.damaged), "stages": [{"stage": "declick"}], "detail": "full"},
    )
    ok(result)
    report = data["stage_reports"][0]
    assert report["stage"] == "declick"
    assert report["reports"][0]["repaired_runs"] >= 1
    assert Path(data["files"][0]["path"]).exists()


def test_repair_presets_are_the_restoration_presets() -> None:
    restoration = set(catalog.restoration_preset_names())
    assert set(typing.get_args(repair_tools.RepairPreset)) == restoration


async def test_master_sends_restoration_presets_to_repair(fx, call_tool) -> None:
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "preset": "vinyl"})
    assert result.is_error is True
    assert "restoration preset; run it with audio_repair" in error_text(result)


def test_every_repair_stage_names_its_work_field() -> None:
    assert set(repair_tools.REPAIR_STAGE_WORK) == set(typing.get_args(repair_tools.RepairStageName))


async def test_repair_stage_that_changes_nothing_says_so(fx, call_tool) -> None:
    """damaged.wav is flat-topped at 0.5, below declip's default threshold."""
    data, result = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "stages": [{"stage": "declip"}]}
    )
    ok(result)
    (warning,) = [w for w in data["warnings"] if w.startswith("stage 'declip'")]
    assert "left the audio unchanged" in warning
    assert "at -6.0 dBFS" in warning and "clipThresholdDb: -6.1" in warning
    with_noise, _ = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "stages": [{"stage": "declick"}]}
    )
    assert not [w for w in with_noise.get("warnings", []) if "left the audio unchanged" in w]


async def test_declip_stays_bounded_on_heavy_clipping(call_tool, tmp_path) -> None:
    """A sine clipped on more than half its samples is rebuilt near its true peak."""
    sr = 48000
    t = np.arange(sr * 2) / sr
    clipped = np.clip(1.6 * np.sin(2 * np.pi * 220 * t), -1.0, 1.0).astype(np.float32)
    path = tmp_path / "heavy.wav"
    sf.write(path, clipped, sr, subtype="FLOAT")
    data, result = await call_tool(
        "audio_repair",
        {"path": str(path), "stages": [{"stage": "declip"}], "bit_depth": "float32"},
    )
    ok(result)
    out, _ = read(data["files"][0]["path"])
    assert float(np.max(np.abs(out))) < 2.0


async def test_repair_auto_applies_recommended_stages(fx, call_tool) -> None:
    data, result = await call_tool("audio_repair", {"path": str(fx.damaged), "auto": True})
    ok(result)
    assert "declick" in [s["stage"] for s in data["stages"]]
    assert data["analysis"]["reasons"]


async def test_repair_preset_on_stereo(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair",
        {"path": str(fx.progression_c), "preset": "vinyl", "range": {"start_sec": 0, "end_sec": 4}},
    )
    ok(result)
    assert data["stages_run"]


async def test_repair_accepts_more_than_two_channels(call_tool, tmp_path) -> None:
    rng = np.random.default_rng(1)
    noise = (rng.standard_normal((4, 48000)) * 0.05).astype(np.float32)
    noise[:, 1000] = 0.9
    path = tmp_path / "quad.wav"
    sf.write(path, noise.T, 48000, subtype="FLOAT")
    data, result = await call_tool(
        "audio_repair", {"path": str(path), "stages": [{"stage": "declick"}]}
    )
    ok(result)
    out, _ = read(data["files"][0]["path"])
    assert out.shape[0] == 4
    _, result = await call_tool("audio_process", {"path": str(path)})
    assert "4 channels" in error_text(result)


async def test_repair_requires_exactly_one_mode(fx, call_tool) -> None:
    _, result = await call_tool("audio_repair", {"path": str(fx.damaged)})
    assert "exactly one" in error_text(result)
    _, result = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "auto": True, "preset": "vinyl"}
    )
    assert "exactly one" in error_text(result)


async def test_repair_rejects_unknown_stage_param(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_repair",
        {"path": str(fx.damaged), "stages": [{"stage": "denoise", "params": {"reduction": 6}}]},
    )
    text = error_text(result)
    assert "stages[0]" in text and "reductionDb" in text


# --- audio_process: automation, EQ report and playback render --------------------------------

SINE_PEAK_EQ = {
    "processor": "eq.parametric",
    "params": {"band0.type": "peak", "band0.frequencyHz": 440, "band0.gainDb": 0, "band0.q": 1},
}


def tone_file(path: Path, channels: int, seconds: float = 4.0, sr: int = 48000) -> str:
    t = np.arange(round(seconds * sr)) / sr
    wave = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    sf.write(path, np.tile(wave[:, None], (1, channels)), sr, subtype="FLOAT")
    return str(path)


def rms(data: np.ndarray, sr: int, start: float, end: float) -> float:
    return float(np.sqrt(np.mean(data[:, int(start * sr) : int(end * sr)] ** 2)))


@pytest.mark.parametrize("channels", [1, 2])
async def test_process_automation_moves_a_parameter_over_time(
    call_tool, tmp_path, channels
) -> None:
    path = tone_file(tmp_path / "tone.wav", channels)
    data, result = await call_tool(
        "audio_process",
        {
            "path": path,
            "chain": [SINE_PEAK_EQ],
            "automation": [
                {
                    "processor_index": 0,
                    "param": "band0.gainDb",
                    "points": [{"time_sec": 0, "value": 0}, {"time_sec": 4, "value": -24}],
                }
            ],
        },
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape == (channels, 4 * sr)
    drop_db = 20 * np.log10(rms(out, sr, 3.5, 4.0) / rms(out, sr, 0.0, 0.5))
    assert -26 < drop_db < -15
    assert data["automation"] == [{"processor_index": 0, "param": "band0.gainDb", "point_count": 2}]


async def test_process_automation_refuses_what_cannot_move(call_tool, tmp_path) -> None:
    path = tone_file(tmp_path / "tone.wav", 2, seconds=1.0)
    lane = {
        "processor_index": 0,
        "param": "band0.coeffMode",
        "points": [{"time_sec": 0, "value": 1}],
    }
    _, result = await call_tool(
        "audio_process", {"path": path, "chain": [SINE_PEAK_EQ], "automation": [lane]}
    )
    assert "no automatable parameter 'band0.coeffMode'" in error_text(result)
    _, result = await call_tool(
        "audio_process",
        {"path": path, "chain": [SINE_PEAK_EQ], "automation": [{**lane, "processor_index": 3}]},
    )
    assert "chain length" in error_text(result)
    _, result = await call_tool(
        "audio_process",
        {
            "path": path,
            "chain": [SINE_PEAK_EQ],
            "automation": [
                {
                    "processor_index": 0,
                    "param": "band0.gainDb",
                    "points": [{"time_sec": 1, "value": 0}, {"time_sec": 1, "value": 3}],
                }
            ],
        },
    )
    assert "strictly increasing" in error_text(result)


async def test_process_eq_response_reports_the_curve_without_writing(
    fx, call_tool, output_dir
) -> None:
    peak = {
        "processor": "eq.parametric",
        "params": {
            "band0.type": "peak",
            "band0.frequencyHz": 1000,
            "band0.gainDb": 6,
            "band0.q": 1,
        },
    }
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [peak], "dry_run": True, "report": "eqResponse"},
    )
    ok(result)
    curve = {p["frequency_hz"]: p["gain_db"] for p in data["eq_response"]["points"]}
    assert curve[1000.0] == pytest.approx(6, abs=0.3)
    points = data["eq_response"]["points"]
    assert abs(points[0]["gain_db"]) < 0.5 and abs(points[-1]["gain_db"]) < 1.0
    assert data["eq_response"]["steps"] == [{"chain_index": 0, "band_count": 1}]
    assert not output_dir.exists() or not any(output_dir.iterdir())
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "chain": [peak], "report": "eqResponse"}
    )
    assert "dry_run" in error_text(result)
    gain = {"processor": "utility.gain", "params": {"levelDb": -3}}
    _, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "chain": [gain], "dry_run": True, "report": "eqResponse"},
    )
    assert "needs an eq.parametric step" in error_text(result)


async def test_process_playback_render_folds_surround_to_binaural_stereo(
    call_tool, tmp_path
) -> None:
    path = tone_file(tmp_path / "surround.wav", 6, seconds=1.0)
    data, result = await call_tool(
        "audio_process",
        {"path": path, "playback_render": {"config": {"target": {"kind": "headphones"}}}},
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape == (2, sr)
    assert np.isfinite(out).all() and rms(out, sr, 0.2, 0.9) > 0.01
    _, result = await call_tool(
        "audio_process",
        {
            "path": path,
            "chain": [{"processor": "utility.gain", "params": {"levelDb": -3}}],
            "playback_render": {"config": {"target": {"kind": "headphones"}}},
        },
    )
    assert "6 channels" in error_text(result)
    _, result = await call_tool(
        "audio_process", {"path": path, "playback_render": {"config": {"bad_key": 1}}}
    )
    assert "bad_key" in error_text(result)


async def test_process_hrtf_path_selects_the_set(fx, call_tool, tmp_path) -> None:
    path = tone_file(tmp_path / "surround.wav", 6, seconds=1.0)
    render = {"config": {"target": {"kind": "headphones"}}}
    broken = tmp_path / "broken.shrf"
    broken.write_bytes(b"SHRF\x00\x00\x00\x00")
    _, result = await call_tool(
        "audio_process", {"path": path, "playback_render": render, "hrtf_path": str(broken)}
    )
    assert error_text(result)
    _, result = await call_tool("audio_process", {"path": path, "hrtf_path": str(broken)})
    assert "playback_render" in error_text(result)
    data, result = await call_tool("audio_process", {"path": path, "playback_render": render})
    ok(result)
    built_in, sr = read(data["files"][0]["path"])
    shrf = fx.hrtf_left_ear
    data, result = await call_tool(
        "audio_process", {"path": path, "playback_render": render, "hrtf_path": str(shrf)}
    )
    ok(result)
    chosen, _ = read(data["files"][0]["path"])
    assert chosen.shape == built_in.shape == (2, sr)
    assert not np.allclose(chosen, built_in, atol=1e-3)
    source, _ = sf.read(path, dtype="float32", always_2d=True)
    with libsonare.HrtfSet.from_bytes(shrf.read_bytes()) as hrtf:
        direct = libsonare.render_playback(
            np.ascontiguousarray(source).reshape(-1),
            num_channels=6,
            sample_rate=sr,
            config=render["config"],
            hrtf=hrtf,
        )
    np.testing.assert_allclose(chosen, np.asarray(direct, np.float32).T, atol=1e-4)


# --- audio_master: chain document -----------------------------------------------------------


def test_master_and_normalize_take_the_same_loudness_targets() -> None:
    from libsonare_mcp.tools import editing

    def bounds(model: typing.Any) -> tuple[float, float]:
        field = model.model_json_schema()["properties"]["target_lufs"]["anyOf"][0]
        return field["minimum"], field["maximum"]

    assert bounds(master_tools.MasterArgs) == bounds(editing.NormalizeOp) == (-70, 0)


def test_master_preset_cutoff_alias_stays_a_scalar_override(monkeypatch) -> None:
    key = "dynamics.multibandComp.cutoff1Hz"
    document = {"params": {key: 2300}}
    stage = {
        "enabled": True,
        "crossover": {"cutoffsHz": [120, 2000]},
        "bands": [{"ratio": 2}, {"ratio": 3}, {"ratio": 4}],
    }
    monkeypatch.setattr(
        master_tools.libsonare,
        "mastering_preset_params",
        lambda _: {"dynamics.multibandComp": stage},
    )

    args = master_tools.MasterArgs(path="track.wav", preset="pop", overrides=document)
    base, overrides, effective, suggestion = master_tools._resolve_master(args, [], 48000, [])

    assert base == "pop"
    assert suggestion is None
    assert overrides == {key: 2300}
    assert effective["dynamics.multibandComp"] == {**stage, "crossover": {"cutoffsHz": [120, 2300]}}


def test_master_assistant_cutoff_alias_updates_its_structured_stage(monkeypatch) -> None:
    key = "dynamics.multibandComp.cutoff1Hz"
    document = {"params": {key: 2300}}
    full = {
        "dynamics.multibandComp": {
            "enabled": True,
            "crossover": {"cutoffsHz": [120, 2300]},
            "bands": [{"ratio": 2}, {"ratio": 3}, {"ratio": 4}],
        }
    }
    stage = {
        "enabled": True,
        "crossover": {"cutoffsHz": [150, 1800], "slope": "lr4"},
        "bands": [{"ratio": 2.5}, {"ratio": 3.5}, {"ratio": 4.5}],
    }
    suggestion = SimpleNamespace(
        chain_config={"dynamics.multibandComp": stage, "loudness.targetLufs": -14}
    )
    monkeypatch.setattr(master_tools.libsonare, "mastering_chain_config_from_json", lambda _: full)
    monkeypatch.setattr(master_tools, "_assistant", lambda *_: suggestion)

    args = master_tools.MasterArgs(path="track.wav", overrides=document)
    base, overrides, _, resolved_suggestion = master_tools._resolve_master(args, [], 48000, [])

    assert base == master_tools.ASSISTANT_BASE_PRESET
    assert resolved_suggestion is suggestion
    assert overrides["dynamics.multibandComp"] == {
        "enabled": True,
        "crossover": {"cutoffsHz": [150, 2300], "slope": "lr4"},
        "bands": stage["bands"],
    }
    assert "dynamics.multibandComp.cutoff1Hz" not in overrides
    assert overrides["loudness.targetLufs"] == -14
    assert stage["crossover"]["cutoffsHz"] == [150, 1800]
    assert args.overrides is not None
    assert list(args.overrides["params"]) == [key]


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
def test_master_structured_stage_and_scalar_cutoff_forward_as_one_stage(preset, monkeypatch):
    stage = "dynamics.multibandComp"
    scalar = f"{stage}.cutoff1Hz"
    document = {"params": {stage: {"enabled": False}, scalar: 2300}}
    suggestion = SimpleNamespace(
        chain_config={stage: {"enabled": True, "crossover": {"cutoffsHz": [150, 1800]}}}
    )
    monkeypatch.setattr(master_tools, "_assistant", lambda *_: suggestion)

    args = master_tools.MasterArgs(path="track.wav", preset=preset, overrides=document)
    _, overrides, _, _ = master_tools._resolve_master(args, [], 48000, [])

    assert scalar not in overrides
    assert overrides[stage]["enabled"] is False
    assert overrides[stage]["crossover"]["cutoffsHz"][1] == 2300


def test_master_assistant_cutoff_alias_out_of_range_is_reported() -> None:
    key = "dynamics.multibandComp.cutoff1Hz"
    config = {"dynamics.multibandComp": {"crossover": {"cutoffsHz": [150]}}}

    with pytest.raises(ToolError, match=r"cutoff1Hz is past the end.*valid indices: 0\.\.0"):
        master_tools._merge_multiband_overrides(config, {key: 2300})


def test_master_assistant_cutoff_alias_without_list_stays_scalar() -> None:
    key = "dynamics.multibandComp.cutoff1Hz"
    config = {"dynamics.multibandComp": {"enabled": True}}

    assert master_tools._merge_multiband_overrides(config, {key: 2300}) == {key: 2300}


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
def test_master_cutoff_list_replaces_and_resizes_the_stage(preset, monkeypatch) -> None:
    stage = "dynamics.multibandComp"
    document = {"params": {f"{stage}.crossover.cutoffsHz.0": 740.5}}
    base_stage = {
        "enabled": True,
        "crossover": {"cutoffsHz": [120, 2000], "slope": "lr4"},
        "bands": [{"ratio": 2}, {"ratio": 3}, {"ratio": 4}],
    }
    suggestion = SimpleNamespace(chain_config={stage: base_stage})
    monkeypatch.setattr(master_tools, "_assistant", lambda *_: suggestion)
    monkeypatch.setattr(
        master_tools.libsonare,
        "mastering_preset_params",
        lambda _: {stage: base_stage},
    )

    args = master_tools.MasterArgs(path="track.wav", preset=preset, overrides=document)
    _, overrides, effective, _ = master_tools._resolve_master(args, [], 48000, [])
    resolved = effective[stage]

    assert resolved["crossover"]["cutoffsHz"] == [740.5]
    assert resolved["bands"] == base_stage["bands"][:2]
    # The mapping sent to master_audio must be identical to the effective display on both paths.
    assert overrides[stage] == resolved


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
def test_master_cutoff_list_past_the_end_grows_the_bands(preset, monkeypatch) -> None:
    stage = "dynamics.multibandComp"
    cutoffs = [150, 800, 3000, 9000]
    document = {"params": {f"{stage}.crossover.cutoffsHz.{i}": hz for i, hz in enumerate(cutoffs)}}
    base_stage = {
        "enabled": True,
        "crossover": {"cutoffsHz": [120, 2000], "slope": "lr4"},
        "bands": [{"ratio": 2}, {"ratio": 3}, {"ratio": 4}],
    }
    suggestion = SimpleNamespace(chain_config={stage: base_stage})
    monkeypatch.setattr(master_tools, "_assistant", lambda *_: suggestion)
    monkeypatch.setattr(
        master_tools.libsonare,
        "mastering_preset_params",
        lambda _: {stage: base_stage},
    )
    _, normalized = master_tools._document_overrides(document)
    default_bands = normalized[stage]["bands"]

    args = master_tools.MasterArgs(path="track.wav", preset=preset, overrides=document)
    _, overrides, effective, _ = master_tools._resolve_master(args, [], 48000, [])
    resolved = effective[stage]

    assert resolved["crossover"]["cutoffsHz"] == cutoffs
    assert len(resolved["bands"]) == len(cutoffs) + 1
    assert resolved["bands"][:3] == base_stage["bands"]
    assert resolved["bands"][3:] == default_bands[3:5]
    assert overrides[stage] == resolved


async def test_master_cutoff_list_past_the_band_limit_is_refused(fx, call_tool) -> None:
    stage = "dynamics.multibandComp"
    # libsonare accepts 2 to 64 bands, so 64 cutoffs (65 bands) is one past the limit.
    cutoffs = np.geomspace(40, 18000, 64).round(1).tolist()
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.song_am),
            "preset": "pop",
            "overrides": {
                "params": {f"{stage}.crossover.cutoffsHz.{i}": hz for i, hz in enumerate(cutoffs)}
            },
            "dry_run": True,
        },
    )
    assert result.is_error
    assert "between 2 and 64" in str(data)


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
async def test_master_dry_run_shows_enabled_multiband_overrides(fx, call_tool, preset) -> None:
    stage = "dynamics.multibandComp"
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.song_am),
            "preset": preset,
            "overrides": {"params": {f"{stage}.enabled": True, f"{stage}.cutoff1Hz": 2300}},
            "dry_run": True,
            "detail": "full",
        },
    )
    assert not result.is_error, data
    settings = next(row["params"] for row in data["chain"] if row["stage"] == stage)
    assert {"name": "crossover.cutoffsHz.1", "value": 2300} in settings


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
async def test_master_dry_run_shows_replaced_cutoff_list(fx, call_tool, preset) -> None:
    stage = "dynamics.multibandComp"
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.song_am),
            "preset": preset,
            "overrides": {"params": {f"{stage}.crossover.cutoffsHz.0": 2300}},
            "dry_run": True,
            "detail": "full",
        },
    )
    assert not result.is_error, data
    settings = next(row["params"] for row in data["chain"] if row["stage"] == stage)
    names = {row["name"] for row in settings}
    assert {"crossover.cutoffsHz.0", "bands.0.ratio", "bands.1.ratio"} <= names
    assert "crossover.cutoffsHz.1" not in names
    assert "bands.2.ratio" not in names


@pytest.mark.parametrize("preset", ["pop", None], ids=["preset", "assistant"])
async def test_master_dry_run_shows_grown_cutoff_list(fx, call_tool, preset) -> None:
    stage = "dynamics.multibandComp"
    cutoffs = [150, 800, 3000, 9000]
    data, result = await call_tool(
        "audio_master",
        {
            "path": str(fx.song_am),
            "preset": preset,
            "overrides": {
                "params": {f"{stage}.crossover.cutoffsHz.{i}": hz for i, hz in enumerate(cutoffs)}
            },
            "dry_run": True,
            "detail": "full",
        },
    )
    assert not result.is_error, data
    settings = next(row["params"] for row in data["chain"] if row["stage"] == stage)
    names = {row["name"] for row in settings}
    assert {"crossover.cutoffsHz.3", "bands.4.ratio"} <= names
    assert "bands.5.ratio" not in names


async def test_master_overrides_change_only_the_named_settings(fx, call_tool) -> None:
    document = {"params": {"loudness.enabled": True, "loudness.targetLufs": -20}}
    data, result = await call_tool(
        "audio_master", {"path": str(fx.song_3min), "preset": "pop", "overrides": document}
    )
    ok(result)
    lufs, _ = loudness(data["files"][0]["path"])
    assert -20.7 <= lufs <= -19.3
    assert data["target_lufs"] == -20
    assert data["overridden"] == ["loudness.enabled", "loudness.targetLufs"]
    _, result = await call_tool(
        "audio_master",
        {"path": str(fx.sine_440), "overrides": {"params": {"loudness.bogus": 1}}},
    )
    text = error_text(result)
    assert "unknown key params.loudness.bogus (expected " in text
    assert "loudness.targetLufs" in text.partition("(expected ")[2]
    _, result = await call_tool("audio_master", {"path": str(fx.sine_440), "overrides": {}})
    assert "params" in error_text(result)


# --- audio_repair: room-matched dereverb ----------------------------------------------------


def reverberant_file(path: Path, sr: int = 48000) -> str:
    rng = np.random.default_rng(3)
    dry = np.zeros(sr * 6, dtype=np.float64)
    for start in (0.2, 1.6, 3.0, 4.4):
        first = int(start * sr)
        dry[first : first + sr // 2] = rng.standard_normal(sr // 2) * 0.3
    rir = np.asarray(libsonare.synthesize_rir(sample_rate=sr, absorption=0.05, seed=1).rir)
    size = len(dry) + len(rir)
    wet = np.fft.irfft(np.fft.rfft(dry, size) * np.fft.rfft(rir, size), size)[: len(dry)]
    sf.write(path, (wet / np.max(np.abs(wet)) * 0.5).astype(np.float32), sr, subtype="FLOAT")
    return str(path)


async def test_repair_dereverb_from_room_uses_the_measured_reverberation(
    call_tool, tmp_path
) -> None:
    path = reverberant_file(tmp_path / "wet.wav")
    args = {"path": path, "stages": [{"stage": "dereverb"}], "detail": "full"}
    plain, result = await call_tool("audio_repair", args)
    ok(result)
    assert "room" not in plain
    data, result = await call_tool("audio_repair", {**args, "dereverb_from_room": True})
    ok(result)
    assert data["room"]["t60_sec"] > 0.8
    params = {p["name"]: p["value"] for p in data["stages"][0]["params"]}
    assert params["t60Sec"] == pytest.approx(data["room"]["t60_sec"], abs=1e-3)
    assert params["lateDelayMs"] == pytest.approx(data["room"]["late_delay_ms"], abs=0.1)
    assert Path(data["files"][0]["path"]).exists()


async def test_repair_dereverb_from_an_unmeasured_room_warns(call_tool, tmp_path) -> None:
    path = tmp_path / "silence.wav"
    sf.write(path, np.zeros(48000, np.float32), 48000)
    args = {"path": str(path), "stages": [{"stage": "dereverb"}], "dereverb_from_room": True}
    data, result = await call_tool("audio_repair", args)
    ok(result)
    assert any("no measured volume" in w for w in data["warnings"])


async def test_repair_dereverb_from_room_validates_its_use(fx, call_tool) -> None:
    _, result = await call_tool(
        "audio_repair", {"path": str(fx.damaged), "preset": "vinyl", "dereverb_from_room": True}
    )
    assert "dereverb_from_room" in error_text(result)
    _, result = await call_tool(
        "audio_repair",
        {
            "path": str(fx.damaged),
            "stages": [{"stage": "dereverb", "params": {"t60Sec": 0.6}}],
            "dereverb_from_room": True,
        },
    )
    assert "t60Sec" in error_text(result)
    data, result = await call_tool(
        "audio_repair",
        {"path": str(fx.damaged), "stages": [{"stage": "declick"}], "dereverb_from_room": True},
    )
    ok(result)
    assert any("no dereverb stage" in w for w in data["warnings"])


# --- detail levels, ranges and tool set -----------------------------------------------------


async def test_process_lists_parameters_as_name_value_pairs_only_in_full(fx, call_tool) -> None:
    args = {
        "path": str(fx.progression_c),
        "chain": [{"processor": "utility.gain", "params": {"levelDb": -3}}],
    }
    concise, result = await call_tool("audio_process", args)
    ok(result)
    assert "params" not in concise["chain"][0]
    full, result = await call_tool("audio_process", {**args, "detail": "full"})
    ok(result)
    assert full["chain"][0]["params"] == [{"name": "levelDb", "value": -3}]


async def test_range_end_past_the_file_is_clipped_with_a_warning(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_process",
        {"path": str(fx.sine_440), "range": {"start_sec": 1, "end_sec": 99}},
    )
    ok(result)
    out, sr = read(data["files"][0]["path"])
    assert out.shape[1] == pytest.approx(2 * sr, abs=1)
    assert any("clipped" in w for w in data["warnings"])
    _, result = await call_tool(
        "audio_process", {"path": str(fx.sine_440), "range": {"start_sec": 99, "end_sec": 100}}
    )
    assert "start_sec" in error_text(result)


async def test_repair_enum_parameters_take_their_choice_names(fx, call_tool) -> None:
    data, result = await call_tool(
        "audio_repair",
        {
            "path": str(fx.damaged),
            "stages": [{"stage": "denoise", "params": {"mode": "mmseStsa", "reductionDb": 6}}],
            "detail": "full",
        },
    )
    ok(result)
    assert {"name": "mode", "value": "mmseStsa"} in data["stages"][0]["params"]
    assert data["stage_reports"][0]["stage"] == "denoise"


async def test_module_defines_no_mixing_tool() -> None:
    assert [t.name for t in _tools()] == ["audio_process", "audio_master", "audio_repair"]


# --- response budget ------------------------------------------------------------------------


@pytest.mark.parametrize("tool", _tools(), ids=lambda t: t.name)
async def test_budget_probe(tool, fx, call_tool) -> None:
    _, result = await call_tool(tool.name, tool.budget_probe(fx))
    ok(result)
    assert len(result.content[0].text) <= response.DEFAULT_MAX_CHARS


async def test_every_band_balance_reads_the_same(fx) -> None:
    import json

    from mcp import Client, types

    from libsonare_mcp.server import build_server

    server = build_server(
        modules=(*MODULES, "libsonare_mcp.tools.loudness", "libsonare_mcp.tools.compare")
    )
    path = str(fx.song_am)
    calls = {
        "audio_loudness": {"path": path},
        "audio_compare": {"paths": [path, str(fx.lowpassed)]},
        "audio_process": {"path": path, "chain": []},
        "audio_master": {"path": path, "target_lufs": -14},
        "audio_repair": {"path": path, "stages": [{"stage": "declick"}]},
    }
    seen = {}
    for name, arguments in calls.items():
        async with Client(server) as client:
            result = await client.call_tool(name, arguments)
        ok(result)
        data = json.loads(next(b.text for b in result.content if isinstance(b, types.TextContent)))
        if name == "audio_loudness":
            seen[name] = data["band_balance"]
        elif name == "audio_compare":
            seen[name] = data["inputs"][0]["band_balance"]
        else:
            seen[name] = data["before"]["band_balance"]
    keys = ("low_db", "mid_db", "high_db", "tilt_db")
    reference = seen["audio_loudness"]
    for name, balance in seen.items():
        assert balance == pytest.approx(reference, abs=1e-9), name
        assert all(balance[k] is not None for k in keys), name


async def test_master_dry_run_explains_the_suggestion_it_shows(fx, call_tool, monkeypatch) -> None:
    calls: list[Any] = []
    real = master_tools._assistant

    def counted(planes: Any, sr: int, params: dict[str, Any]) -> Any:
        calls.append(real(planes, sr, params))
        return calls[-1]

    monkeypatch.setattr(master_tools, "_assistant", counted)
    data, result = await call_tool(
        "audio_master", {"path": str(fx.song_am), "target_lufs": -10, "dry_run": True}
    )
    ok(result)
    assert len(calls) == 1
    assert data["reasons"] == list(calls[0].explanation)
