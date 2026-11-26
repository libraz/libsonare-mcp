from __future__ import annotations

import math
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


def validate(tool: str, steps: Any, form: catalog.ProcessorForm = "offline", **kw: Any) -> Any:
    return catalog.validate_chain(tool, steps, form=form, **kw)


def test_validate_chain_normalizes_and_runs() -> None:
    entries = validate(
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
    assert validate("audio_process", []) == []
    x = (np.sin(np.arange(4800) / 48000 * 2 * np.pi * 440) * 0.3).astype(np.float32)
    for e in entries:
        libsonare.mastering_apply_processor(cast(Any, e["processor"]), x, 48000, e["params"])


def test_unknown_processor_and_param_get_suggestions() -> None:
    with pytest.raises(
        ToolError,
        match=r"chain\[0\]: unknown processor 'eq\.parametrc'; did you mean 'eq\.parametric'",
    ):
        validate("audio_process", chain("eq.parametrc"))
    with pytest.raises(
        ToolError, match=r"unknown parameter of dynamics\.compressor 'ratoi'; did you mean 'ratio'"
    ) as refused:
        validate("audio_process", chain("dynamics.compressor", ratoi=2))
    assert str(refused.value).startswith("audio_process: chain[0] (dynamics.compressor): ")
    with pytest.raises(ToolError, match=r"valid names: .*\bratio\b") as unknown:
        validate("audio_process", chain("dynamics.compressor", zzzz=2))
    assert str(unknown.value).count("valid names:") == 1
    assert "(expected " not in str(unknown.value)
    with pytest.raises(ToolError, match=r"unknown detector choice 'rmss'; did you mean 'rms'"):
        validate("audio_process", chain("dynamics.compressor", detector="rmss"))


def test_ranges_use_min_max_only() -> None:
    # brickwallLimiter.ceilingDb: min null, max 0, uiMin -24 (not a bound).
    validate("t", chain("dynamics.brickwallLimiter", ceilingDb=0))
    validate("t", chain("dynamics.brickwallLimiter", ceilingDb=-200))
    with pytest.raises(
        ToolError, match=r"'ceilingDb' = 0.001 is out of range \(allowed: \(-inf, 0\]\)"
    ):
        validate("t", chain("dynamics.brickwallLimiter", ceilingDb=0.001))
    # releaseMs: min 0 inclusive, max null.
    validate("t", chain("dynamics.brickwallLimiter", releaseMs=0))
    validate("t", chain("dynamics.brickwallLimiter", releaseMs=1e6))
    with pytest.raises(ToolError, match=r"\[0, \+inf\)"):
        validate("t", chain("dynamics.brickwallLimiter", releaseMs=-0.001))


def test_exclusive_and_nyquist_bounds() -> None:
    # bandPassFrequencyHz: (0, min(max, nyquist)) exclusive at both ends.
    with pytest.raises(ToolError, match=r"allowed: \(0, 22050\)"):
        validate("t", chain("eq.bandPass", bandPassFrequencyHz=0), sample_rate=44100)
    with pytest.raises(ToolError, match="out of range"):
        validate("t", chain("eq.bandPass", bandPassFrequencyHz=22050), sample_rate=44100)
    validate("t", chain("eq.bandPass", bandPassFrequencyHz=22049), sample_rate=44100)
    # Without a sample rate only the catalog maximum is checked.
    validate("t", chain("eq.bandPass", bandPassFrequencyHz=23000))
    with pytest.raises(ToolError, match=r"allowed: \(0, 24000\)"):
        validate("t", chain("eq.bandPass", bandPassFrequencyHz=30000))


def test_param_types() -> None:
    with pytest.raises(ToolError, match="'autoMakeup' takes true or false"):
        validate("t", chain("dynamics.compressor", autoMakeup=1))
    with pytest.raises(ToolError, match="'ratio' takes a number"):
        validate("t", chain("dynamics.compressor", ratio=True))
    with pytest.raises(ToolError, match="'ratio' takes a number"):
        validate("t", chain("dynamics.compressor", ratio="4"))
    with pytest.raises(ValueError, match="finite number"):
        validate("t", [{"processor": "dynamics.compressor", "params": {"ratio": math.nan}}])
    with pytest.raises(ToolError, match="'detector' takes one of peak, rms, logRms"):
        validate("t", chain("dynamics.compressor", detector=7))
    with pytest.raises(ToolError, match="'preset' \\(string\\) cannot be set"):
        validate("t", chain("saturation.ampSim", preset="x"), form="realtime")


def test_pair_processors_point_to_audio_master() -> None:
    pairs = [p["id"] for p in catalog.list_entries("processors") if p["kind"] == "pair"]
    assert pairs and all(p.startswith("match.") for p in pairs)
    for pid in pairs:
        with pytest.raises(ToolError, match="audio_master with 'reference'"):
            validate("audio_process", chain(pid))


def test_chain_step_model_is_strict_and_described() -> None:
    props = ChainStep.model_json_schema()["properties"]
    assert all(p.get("description") for p in props.values())
    with pytest.raises(ValueError, match="Extra inputs"):
        ChainStep.model_validate({"processor": "utility.gain", "parms": {}})


def test_every_kind_lists() -> None:
    expected_minimum = {
        "processors": 94,
        "masteringPresets": 30,
        "masteringPlatforms": 8,
        "ampPresets": 5,
        "mixerPresets": 3,
        "mixSourceClasses": 10,
        "synthPresets": 70,
        "synthEngine": 16,
        "gsRhythmSets": 10,
        "voicePresets": 12,
        "gmPrograms": 128,
        "gmDrums": 47,
        "progressionStyles": 4,
        "drumStyles": 9,
        "bassStyles": 5,
        "instruments": 5,
        "scales": 23,
        "chordQualities": 40,
        "theoryOps": 200,
    }
    assert set(expected_minimum) | {"processor"} == set(catalog.CATALOG_KINDS)
    for kind, minimum in expected_minimum.items():
        listing = catalog.catalog_list("music_catalog", kind, limit=1000)
        assert listing["total"] >= minimum, kind
        assert len(listing["items"]) == listing["total"], kind


def test_names_match_the_libraries() -> None:
    presets = [*catalog.mastering_preset_names(), *catalog.restoration_preset_names()]
    assert sorted(presets) == sorted(libsonare.mastering_preset_names())
    assert catalog.synth_preset_names() == libsonare.synth_preset_names()
    assert "acousticPiano" in catalog.synth_preset_names()
    platforms = [e["name"] for e in catalog.list_entries("masteringPlatforms")]
    assert platforms == libsonare.mastering_platform_names()
    styles = [e["name"] for e in catalog.list_entries("progressionStyles")]
    assert styles == ["dance", "idol", "minimal", "rock"]
    assert [e["name"] for e in catalog.list_entries("bassStyles")] == list(libcantus.BASS_STYLES)
    programs = catalog.list_entries("gmPrograms")
    assert programs[33] == {"program": 33, "name": libsonare.gm_instrument_name(33)}
    drums = {e["pitch"]: e["name"] for e in catalog.list_entries("gmDrums")}
    assert drums[36] == libsonare.gm_drum_name(36)
    major = next(e for e in catalog.list_entries("scales") if e["name"] == "major")
    assert major["intervals_semitones"] == [0, 2, 4, 5, 7, 9, 11]
    dom7 = next(e for e in catalog.list_entries("chordQualities") if e["name"] == "dom7")
    assert dom7["intervals_semitones"] == [0, 4, 7, 10]
    for mode in (e["name"] for e in catalog.list_entries("synthEngine")):
        libsonare.synth_engine_param_info(mode)


def test_new_kinds_follow_the_library() -> None:
    amps = catalog.list_entries("ampPresets")
    assert [e["name"] for e in amps] == [e.name for e in libsonare.mastering_amp_preset_catalog()]
    rig = catalog.lookup("t", "ampPresets", amps[0]["name"])
    assert rig["params"] and rig["index"] == 0
    classes = [e["name"] for e in catalog.list_entries("mixSourceClasses")]
    assert classes == libsonare.mixing_assistant_source_class_names()
    kits = {e["program"]: e for e in catalog.list_entries("gsRhythmSets")}
    assert kits[0]["name"] == libsonare.synth_gs_drum_kit_name(0) == "Standard"
    assert kits[8]["voiced_apart_from_standard"] is libsonare.synth_gs_drum_kit_is_voiced_apart(8)
    piano = catalog.lookup("t", "gmPrograms", "0")
    assert piano["voiced_variation_banks"] == [
        b for b in range(1, 128) if libsonare.synth_gs_variation_is_voiced_apart(b, 0)
    ]
    assert piano["voiced_variation_banks"]


def test_processor_entries_carry_latency_and_tail() -> None:
    summary = next(
        e for e in catalog.list_entries("processors") if e["id"] == "dynamics.brickwallLimiter"
    )
    assert summary["latency_samples"] == 48 and summary["tail_samples"] == 0
    detail = catalog.lookup("t", "processor", "effects.reverb.convolution")
    assert detail["latency_samples"] == 256 and detail["tail_samples"] == 72000


def test_playability_instrument_tokens_are_lower_camel() -> None:
    assert list(catalog.PLAYABILITY_PROFILES) == [
        "bass4",
        "bass5",
        "guitar",
        "guitarDropD",
        "drums",
    ]
    assert catalog.instrument_profile("t", "guitarDropD") == dict(libcantus.GUITAR_DROP_D)
    with pytest.raises(ToolError, match="unknown instrument 'guitar_drop_d'"):
        catalog.instrument_profile("t", "guitar_drop_d")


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
    assert page["total"] == 94 and page["offset"] == 10 and len(page["items"]) == 5
    everything = catalog.list_entries("processors")
    assert page["items"] == everything[10:15]
    reverbs = catalog.catalog_list("music_catalog", "processors", query="REVERB", limit=100)
    assert reverbs["total"] >= 6
    assert all("reverb" in e["id"].lower() or e.get("matching_params") for e in reverbs["items"])
    bass = catalog.catalog_list("music_catalog", "gmPrograms", query="33")
    assert bass["items"] == [{"program": 33, "name": "Electric Bass (finger)"}]
    assert catalog.catalog_list("music_catalog", "scales", offset=1000)["items"] == []


def test_processor_query_matches_parameter_names() -> None:
    found = catalog.catalog_list("music_catalog", "processors", query="Width", limit=100)
    by_id = {e["id"]: e for e in found["items"]}
    assert by_id["stereo.imager"]["matching_params"] == ["width"]
    assert "matching_params" not in catalog.list_entries("processors")[0]
    by_name = catalog.catalog_list("music_catalog", "processors", query="imager", limit=100)
    assert all("matching_params" not in e for e in by_name["items"])


def test_full_listing_returns_detailed_entries() -> None:
    page = catalog.catalog_list("music_catalog", "mixerPresets", limit=2, full=True)
    assert page["total"] == 3 and len(page["items"]) == 2
    assert all("document" in item for item in page["items"])
    instruments = catalog.list_entries("instruments")
    bass = next(i for i in instruments if i["name"] == "bass4")
    assert bass["lowest_pitch"] == 28 and bass["tuning"] == [28, 33, 38, 43]


def test_lookup_by_id() -> None:
    proc = catalog.catalog_list("music_catalog", "processor", ident="eq.midSide", limit=10)
    entry = proc["entry"]
    assert entry["id"] == "eq.midSide" and entry["forms"] == ["realtime", "offline"]
    assert [len(entry["params"][f]) for f in entry["forms"]] == [10, 10]
    offline = next(m for m in entry["matching"] if m["form"] == "offline")
    assert offline["param_count"] > 100 and entry["usable_in_chain"] is True
    filtered = catalog.catalog_list(
        "music_catalog", "processor", ident="eq.bandPass", query="frequency"
    )["entry"]
    freq = next(p for p in filtered["params"]["offline"] if p["name"] == "bandPassFrequencyHz")
    assert freq["max"].startswith("nyquist") and freq["min_exclusive"] is True
    limiter = catalog.lookup("t", "processors", "dynamics.brickwallLimiter")
    ceiling = next(p for p in limiter["params"]["offline"] if p["name"] == "ceilingDb")
    assert "min" not in ceiling and ceiling["max"] == 0 and ceiling["typical"] == [-24, 0]
    pop = catalog.lookup("t", "masteringPresets", "pop")
    assert pop["target_lufs"] == -14 and "loudness.targetLufs" in pop["document"]
    assert catalog.lookup("t", "gmPrograms", "0")["name"] == "Acoustic Grand Piano"
    assert catalog.lookup("t", "gmPrograms", "Acoustic Grand Piano")["program"] == 0
    assert (
        catalog.lookup("t", "synthPresets", "warmPad")["document"]["engine_mode"] == "subtractive"
    )
    assert catalog.lookup("t", "synthEngine", "fm")["params"][0]["name"] == "algorithm"
    assert catalog.lookup("t", "voicePresets", "brightIdol")["document"]["id"] == "brightIdol"
    scene = catalog.lookup("t", "mixerPresets", "vocalReverbSend")
    assert scene["strips"] == [s["id"] for s in scene["document"]["strips"]]
    assert "master" in scene["buses"]
    rock = catalog.lookup("t", "progressionStyles", "rock")["progressions"]
    assert rock and all("rock" in p["styles"] for p in rock)
    with pytest.raises(ToolError, match=r"unknown masteringPresets id 'popp'; did you mean 'pop'"):
        catalog.catalog_list("music_catalog", "masteringPresets", ident="popp")
    with pytest.raises(ToolError, match="kind 'processor' needs 'id'"):
        catalog.catalog_list("music_catalog", "processor")
    with pytest.raises(ToolError, match="unknown catalog kind 'scale'; did you mean 'scales'"):
        catalog.list_entries("scale")


def test_tool_helpers() -> None:
    assert catalog.instrument_profile("theory_check", "bass4") == dict(libcantus.BASS_4_STRING)
    with pytest.raises(ToolError, match=r"did you mean 'bass5', 'bass4'\? List"):
        catalog.instrument_profile("theory_check", "bass")
    assert catalog.require_name("t", "preset", "pop", catalog.mastering_preset_names()) == "pop"
    with pytest.raises(ToolError, match="did you mean 'hipHop'"):
        catalog.require_name("audio_master", "preset", "hiphop", catalog.mastering_preset_names())


def test_theory_ops_list_the_exposed_functions() -> None:
    from libsonare_mcp.core import cantus_ops

    ops = catalog.list_entries("theoryOps")
    assert [o["op"] for o in ops] == list(cantus_ops.exposed_ops())
    entry = catalog.lookup("t", "theoryOps", "make_chord")
    assert entry == cantus_ops.describe("make_chord")
    assert not any(o["op"] in cantus_ops.EXCLUDED for o in ops)


def test_missing_libcantus_is_a_tool_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def broken() -> None:
        raise OSError("libcantus.dylib not found")

    monkeypatch.setattr(catalog, "_cantus_module", broken)
    with pytest.raises(ToolError, match="libcantus is not available"):
        catalog.cantus()


def test_importing_catalog_does_not_load_libcantus() -> None:
    code = (
        "import sys, libsonare_mcp.core.catalog; "
        "ffi = sys.modules.get('libcantus._ffi'); "
        "print(ffi is not None and ffi._library is not None)"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "False"
