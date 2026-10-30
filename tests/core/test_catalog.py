from __future__ import annotations

import re
import subprocess
import sys
from typing import Any, cast

import libcantus
import libsonare
import numpy as np
import pytest

from libsonare_mcp.core import catalog
from libsonare_mcp.core.catalog import ChainStep
from libsonare_mcp.core.errors import ToolError


def chain(processor: str, **params: object) -> list[ChainStep]:
    return [ChainStep.model_validate({"processor": processor, "params": params})]


def test_validate_chain_normalizes_and_runs() -> None:
    entries = catalog.validate_chain(
        "audio_process",
        [
            {"processor": "dynamics.compressor", "params": {"detector": "rms", "ratio": 4}},
            {"processor": "dynamics.compressor", "params": {"detector": 2, "autoMakeup": True}},
            {"processor": "utility.gain"},
        ],
    )
    assert entries[0] == {
        "processor": "dynamics.compressor",
        "params": {"detector": 1, "ratio": 4},
        "kind": "realtime",
        "stereo_only": False,
        "channel_policy": "multichannel",
    }
    assert entries[1]["params"] == {"detector": 2, "autoMakeup": True}
    assert entries[2]["params"] == {}
    assert catalog.validate_chain("audio_process", []) == []
    x = (np.sin(np.arange(4800) / 48000 * 2 * np.pi * 440) * 0.3).astype(np.float32)
    for e in entries:
        libsonare.mastering_process(cast(Any, e["processor"]), x, 48000, e["params"])


def test_unknown_processor_and_param_get_suggestions() -> None:
    with pytest.raises(
        ToolError,
        match=r"chain\[0\]: unknown processor 'eq\.parametrc'; did you mean 'eq\.parametric'",
    ):
        catalog.validate_chain("audio_process", chain("eq.parametrc"))
    with pytest.raises(
        ToolError, match=r"unknown parameter of dynamics\.compressor 'ratoi'; did you mean 'ratio'"
    ):
        catalog.validate_chain("audio_process", chain("dynamics.compressor", ratoi=2))
    with pytest.raises(ToolError, match=r"unknown detector choice 'rmss'; did you mean 'rms'"):
        catalog.validate_chain("audio_process", chain("dynamics.compressor", detector="rmss"))


def test_ranges_use_min_max_only() -> None:
    # brickwallLimiter.ceilingDb: min null, max 0, uiMin -24 (not a bound).
    catalog.validate_chain("t", chain("dynamics.brickwallLimiter", ceilingDb=0))
    catalog.validate_chain("t", chain("dynamics.brickwallLimiter", ceilingDb=-200))
    with pytest.raises(
        ToolError, match=r"'ceilingDb' = 0.001 is out of range \(allowed: \(-inf, 0\]\)"
    ):
        catalog.validate_chain("t", chain("dynamics.brickwallLimiter", ceilingDb=0.001))
    # releaseMs: min 0 inclusive, max null.
    catalog.validate_chain("t", chain("dynamics.brickwallLimiter", releaseMs=0))
    catalog.validate_chain("t", chain("dynamics.brickwallLimiter", releaseMs=1e6))
    with pytest.raises(ToolError, match=r"\[0, \+inf\)"):
        catalog.validate_chain("t", chain("dynamics.brickwallLimiter", releaseMs=-0.001))


def test_exclusive_and_nyquist_bounds() -> None:
    # bandPassFrequencyHz: (0, nyquist) exclusive at both ends.
    with pytest.raises(ToolError, match=r"allowed: \(0, 22050\)"):
        catalog.validate_chain("t", chain("eq.bandPass", bandPassFrequencyHz=0), sample_rate=44100)
    with pytest.raises(ToolError, match="out of range"):
        catalog.validate_chain(
            "t", chain("eq.bandPass", bandPassFrequencyHz=22050), sample_rate=44100
        )
    catalog.validate_chain("t", chain("eq.bandPass", bandPassFrequencyHz=22049), sample_rate=44100)
    # Without a sample rate the relative maximum is not checked.
    catalog.validate_chain("t", chain("eq.bandPass", bandPassFrequencyHz=30000))


def test_param_types() -> None:
    with pytest.raises(ToolError, match="'autoMakeup' takes true or false"):
        catalog.validate_chain("t", chain("dynamics.compressor", autoMakeup=1))
    with pytest.raises(ToolError, match="'ratio' takes a number"):
        catalog.validate_chain("t", chain("dynamics.compressor", ratio=True))
    with pytest.raises(ToolError, match="'ratio' takes a number"):
        catalog.validate_chain("t", chain("dynamics.compressor", ratio="4"))
    with pytest.raises(ToolError, match="must be finite"):
        catalog.validate_chain("t", chain("dynamics.compressor", ratio=float("nan")))
    with pytest.raises(ToolError, match="'detector' takes one of peak, rms, logRms"):
        catalog.validate_chain("t", chain("dynamics.compressor", detector=7))
    with pytest.raises(ToolError, match="'preset' \\(string\\) cannot be set"):
        catalog.validate_chain("t", chain("saturation.ampSim", preset="x"))


def test_pair_processors_point_to_audio_master() -> None:
    pairs = [p["id"] for p in catalog.list_entries("processors") if p["kind"] == "pair"]
    assert pairs and all(p.startswith("match.") for p in pairs)
    for pid in pairs:
        with pytest.raises(ToolError, match="audio_master with 'reference'"):
            catalog.validate_chain("audio_process", chain(pid))


def test_chain_step_model_is_strict_and_described() -> None:
    props = ChainStep.model_json_schema()["properties"]
    assert all(p.get("description") for p in props.values())
    with pytest.raises(ValueError, match="Extra inputs"):
        ChainStep.model_validate({"processor": "utility.gain", "parms": {}})


def test_every_kind_lists() -> None:
    expected_minimum = {
        "processors": 95,
        "mastering_presets": 30,
        "mastering_platforms": 8,
        "mixing_scenes": 3,
        "synth_presets": 70,
        "synth_engine": 16,
        "voice_presets": 6,
        "gm_programs": 128,
        "gm_drums": 47,
        "progression_styles": 4,
        "drum_styles": 9,
        "bass_styles": 5,
        "instruments": 5,
        "scales": 23,
        "chord_qualities": 40,
        "theory_ops": 700,
    }
    assert set(expected_minimum) | {"processor"} == set(catalog.CATALOG_KINDS)
    for kind, minimum in expected_minimum.items():
        listing = catalog.catalog_list("music_catalog", kind, limit=1000)
        assert listing["total"] >= minimum, kind
        assert len(listing["items"]) == listing["total"], kind


def test_names_match_the_libraries() -> None:
    assert catalog.mastering_preset_names() == libsonare.mastering_preset_names()
    assert catalog.synth_preset_names() == libsonare.synth_preset_names()
    assert "acoustic-piano" in catalog.synth_preset_names()
    platforms = [e["name"] for e in catalog.list_entries("mastering_platforms")]
    assert platforms == libsonare.mastering_platform_names()
    styles = [e["name"] for e in catalog.list_entries("progression_styles")]
    assert styles == ["dance", "idol", "minimal", "rock"]
    assert [e["name"] for e in catalog.list_entries("bass_styles")] == list(libcantus.BASS_STYLES)
    programs = catalog.list_entries("gm_programs")
    assert programs[33] == {"program": 33, "name": libsonare.Project.gm_instrument_name(33)}
    drums = {e["note"]: e["name"] for e in catalog.list_entries("gm_drums")}
    assert drums[36] == libsonare.Project.gm_drum_name(36)
    major = next(e for e in catalog.list_entries("scales") if e["name"] == "major")
    assert major["intervals"] == [0, 2, 4, 5, 7, 9, 11]
    dom7 = next(e for e in catalog.list_entries("chord_qualities") if e["name"] == "dom7")
    assert dom7["intervals"] == [0, 4, 7, 10]
    for mode in (e["name"] for e in catalog.list_entries("synth_engine")):
        libsonare.synth_engine_param_info(mode)


def test_drum_styles_match_generate_drums() -> None:
    for style in catalog.DRUM_STYLES:
        libcantus.generate_drums({"bars": 1, "style": style, "section": "verse"})
    with pytest.raises(libcantus.CantusError) as err:
        libcantus.generate_drums({"bars": 1, "style": "nope", "section": "verse"})
    listed = re.search(r"one of ([a-z, ]+);", str(err.value))
    assert listed is not None
    assert tuple(listed.group(1).split(", ")) == catalog.DRUM_STYLES


def test_paging_and_query() -> None:
    page = catalog.catalog_list("music_catalog", "processors", offset=10, limit=5)
    assert page["total"] == 95 and page["offset"] == 10 and len(page["items"]) == 5
    everything = catalog.list_entries("processors")
    assert page["items"] == everything[10:15]
    reverbs = catalog.catalog_list("music_catalog", "processors", query="REVERB", limit=100)
    assert reverbs["total"] >= 6
    assert all("reverb" in e["id"].lower() for e in reverbs["items"])
    bass = catalog.catalog_list("music_catalog", "gm_programs", query="33")
    assert bass["items"] == [{"program": 33, "name": "Electric Bass (finger)"}]
    assert catalog.catalog_list("music_catalog", "scales", offset=1000)["items"] == []


def test_lookup_by_id() -> None:
    proc = catalog.catalog_list("music_catalog", "processor", ident="eq.midSide", limit=10)
    entry = proc["entry"]
    assert entry["id"] == "eq.midSide" and len(entry["params"]) == 10
    assert entry["params_total"] > 1000 and entry["usable_in_chain"] is True
    filtered = catalog.catalog_list(
        "music_catalog", "processor", ident="eq.bandPass", query="frequency"
    )["entry"]
    freq = next(p for p in filtered["params"] if p["name"] == "bandPassFrequencyHz")
    assert freq["max"].startswith("nyquist") and freq["min_exclusive"] is True
    limiter = catalog.lookup("t", "processors", "dynamics.brickwallLimiter")
    ceiling = next(p for p in limiter["params"] if p["name"] == "ceilingDb")
    assert "min" not in ceiling and ceiling["max"] == 0 and ceiling["typical"] == [-24, 0]
    pop = catalog.lookup("t", "mastering_presets", "pop")
    assert pop["targetLufs"] == -14 and "loudness.targetLufs" in pop["params"]
    assert catalog.lookup("t", "gm_programs", "0")["name"] == "Acoustic Grand Piano"
    assert catalog.lookup("t", "gm_programs", "Acoustic Grand Piano")["program"] == 0
    assert catalog.lookup("t", "synth_presets", "warm-pad")["patch"]["engine_mode"] == "subtractive"
    assert catalog.lookup("t", "synth_engine", "fm")["params"][0]["name"] == "algorithm"
    assert catalog.lookup("t", "voice_presets", "bright-idol")["preset"]["id"] == "bright-idol"
    assert "buses" in catalog.lookup("t", "mixing_scenes", "vocalReverbSend")["scene"]
    rock = catalog.lookup("t", "progression_styles", "rock")["progressions"]
    assert rock and all("rock" in p["styles"] for p in rock)
    with pytest.raises(ToolError, match=r"unknown mastering_presets id 'popp'; did you mean 'pop'"):
        catalog.catalog_list("music_catalog", "mastering_presets", ident="popp")
    with pytest.raises(ToolError, match="kind 'processor' needs 'id'"):
        catalog.catalog_list("music_catalog", "processor")
    with pytest.raises(ToolError, match="unknown catalog kind 'scale'; did you mean 'scales'"):
        catalog.list_entries("scale")


def test_tool_helpers() -> None:
    assert catalog.instrument_profile("theory_check", "bass4") == dict(libcantus.BASS_4_STRING)
    with pytest.raises(ToolError, match=r"did you mean 'bass5', 'bass4'\? List"):
        catalog.instrument_profile("theory_check", "bass")
    assert catalog.theory_op("theory_call", "detectChordBest") == {
        "name": "detectChordBest",
        "callbacks": False,
        "handles": False,
    }
    assert catalog.theory_op("theory_call", "createRng")["handles"] is True
    with pytest.raises(ToolError, match="unknown libcantus op 'detectChordBset'"):
        catalog.theory_op("theory_call", "detectChordBset")
    assert catalog.require_name("t", "preset", "pop", catalog.mastering_preset_names()) == "pop"
    with pytest.raises(ToolError, match="did you mean 'hipHop'"):
        catalog.require_name("audio_master", "preset", "hiphop", catalog.mastering_preset_names())


def test_missing_libcantus_is_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise OSError("libcantus.dylib not found")

    monkeypatch.setattr(catalog, "_cantus_module", broken)
    with pytest.raises(ToolError, match="libcantus is not available"):
        catalog.cantus()


def test_importing_catalog_does_not_load_libcantus() -> None:
    code = "import sys, libsonare_mcp.core.catalog; print('libcantus' in sys.modules)"
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
