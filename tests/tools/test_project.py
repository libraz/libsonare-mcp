"""project_create, project_read, project_edit and project_render over an in-memory MCP client.

Batch combinations of project_edit (pairwise, strength 2), generated with coverwise:
  factors:
    op       = addTrack, renameTrack, setTrack, splitClip, duplicateClip, setMarker,
               setTimeSignatures, annotateKeys      (the main op of the batch)
    ref      = none, opTrack, opClip   (an addTrack / duplicateClip followed by an op that
                                        addresses its result as {"op": n})
    failure  = none, first, last       (a failing op placed before or after the others)
    dry_run  = false, true
    output   = inPlace, newFile, existingFile   (existingFile passes overwrite: true)
  constraints: none.
The 31 generated rows cover every pair of values (133 of 133 tuples, coverage 1.0).
"""

from __future__ import annotations

import dataclasses
import json
import math
import shutil
from pathlib import Path
from typing import Any

import libsonare
import pytest
import soundfile as sf

from libsonare_mcp.core import project
from libsonare_mcp.tools import project as project_tools

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.project",)

SONG_TRACK = "song"
BASS_TRACK = "bass"
AUDIO_CLIP = 1
BASS_CLIP = 2
FAILING_OP = {"op": "removeTrack", "track": "nonexistent"}


@pytest.fixture
def call_tool(call_tool, module_server):
    """``call_tool`` against a server that lists only the project tools."""

    async def call(name: str, arguments: dict[str, Any] | None = None):
        return await call_tool(name, arguments, server=module_server)

    return call


def ok(result: Any) -> None:
    assert result.is_error is False, result.content[0].text


def error_text(result: Any) -> str:
    assert result.is_error is True
    return result.content[0].text


def song_copy(fx: Any, tmp_path: Path, name: str = "song.sonare.json") -> Path:
    """A private copy of the project_song fixture (its audio source stays shared)."""
    path = tmp_path / name
    shutil.copyfile(fx.project_song, path)
    return path


def song_audio(fx: Any) -> Path:
    """The audio project_song references; ``fx.song_am`` would rewrite it under the project."""
    return Path(fx.project_song).parent / "song_am.wav"


def tracks_by_name(p: libsonare.Project) -> dict[str | None, libsonare.ProjectTrack]:
    return {t.name: t for t in p.tracks()}


def clip(p: libsonare.Project, ident: int) -> libsonare.ProjectClip:
    return next(c for c in p.clips() if c.id == ident)


def needs_missing(owner: Any, entry: str) -> None:
    """Skip a refusal test once libsonare provides the entry it refuses for."""
    if hasattr(owner, entry):
        pytest.skip(f"this libsonare provides {entry}")


def missing_record_field(record: type, name: str) -> None:
    if any(f.name == name for f in dataclasses.fields(record)):
        pytest.skip(f"this libsonare provides {record.__name__}.{name}")


# --- project_edit: the pairwise batch table -------------------------------------------------

# (op, ref, failure, dry_run, output)
PAIRWISE_ROWS = [
    ("addTrack", "opTrack", "last", False, "inPlace"),
    ("renameTrack", "none", "none", False, "existingFile"),
    ("duplicateClip", "opClip", "first", False, "newFile"),
    ("annotateKeys", "none", "last", True, "newFile"),
    ("setTrack", "opTrack", "first", True, "existingFile"),
    ("setTimeSignatures", "none", "first", True, "inPlace"),
    ("setMarker", "opClip", "last", False, "existingFile"),
    ("setTrack", "none", "none", True, "inPlace"),
    ("annotateKeys", "opClip", "none", False, "inPlace"),
    ("splitClip", "opTrack", "last", False, "newFile"),
    ("annotateKeys", "opTrack", "first", False, "existingFile"),
    ("setTrack", "opClip", "last", False, "newFile"),
    ("renameTrack", "opClip", "first", True, "inPlace"),
    ("setMarker", "none", "none", True, "newFile"),
    ("setTimeSignatures", "opClip", "none", False, "existingFile"),
    ("addTrack", "none", "none", True, "newFile"),
    ("duplicateClip", "opTrack", "none", True, "inPlace"),
    ("splitClip", "none", "none", True, "newFile"),
    ("setMarker", "none", "none", False, "inPlace"),
    ("setTimeSignatures", "opTrack", "last", False, "existingFile"),
    ("setMarker", "opTrack", "none", False, "existingFile"),
    ("setTimeSignatures", "opClip", "first", True, "newFile"),
    ("duplicateClip", "none", "last", True, "existingFile"),
    ("addTrack", "none", "first", False, "existingFile"),
    ("splitClip", "opTrack", "first", True, "existingFile"),
    ("addTrack", "opClip", "none", True, "existingFile"),
    ("renameTrack", "opTrack", "none", False, "newFile"),
    ("setMarker", "opClip", "first", False, "existingFile"),
    ("renameTrack", "none", "last", False, "inPlace"),
    ("splitClip", "opClip", "first", False, "existingFile"),
    ("splitClip", "opClip", "none", False, "inPlace"),
]

MAIN_OPS: dict[str, dict[str, Any]] = {
    "addTrack": {"op": "addTrack", "kind": "aux", "name": "fx"},
    "renameTrack": {"op": "renameTrack", "track": BASS_TRACK, "name": "bass2"},
    "setTrack": {"op": "setTrack", "track": SONG_TRACK, "gain_db": -6.0, "mute": True},
    "splitClip": {"op": "splitClip", "clip": BASS_CLIP, "split_ppq": 32.0},
    "duplicateClip": {"op": "duplicateClip", "clip": BASS_CLIP, "new_start_ppq": 128.0},
    "setMarker": {"op": "setMarker", "position_ppq": 16.0, "name": "chorus"},
    "setTimeSignatures": {
        "op": "setTimeSignatures",
        "segments": [{"start_ppq": 0.0, "numerator": 3, "denominator": 4}],
    },
    "annotateKeys": {
        "op": "annotateKeys",
        "segments": [{"start_ppq": 0.0, "end_ppq": 64.0, "tonic": "A", "mode": "minor"}],
    },
}
CREATES = {"addTrack": "track", "splitClip": "clip", "duplicateClip": "clip", "setMarker": "marker"}


def build_batch(op: str, ref: str, failure: str) -> tuple[list[dict[str, Any]], int | None]:
    """The ops of one table row and the index of the failing op."""
    ops: list[dict[str, Any]] = []
    if failure == "first":
        ops.append(FAILING_OP)
    if ref == "opTrack":
        ops.append({"op": "addTrack", "kind": "midi", "name": "lead"})
        ops.append({"op": "renameTrack", "track": {"op": len(ops) - 1}, "name": "lead2"})
    elif ref == "opClip":
        ops.append({"op": "duplicateClip", "clip": BASS_CLIP, "new_start_ppq": 64.0})
        ops.append({"op": "setClip", "clip": {"op": len(ops) - 1}, "gain_db": -3.0})
    ops.append(MAIN_OPS[op])
    if failure == "last":
        ops.append(FAILING_OP)
    failing = {"none": None, "first": 0, "last": len(ops) - 1}[failure]
    return ops, failing


def check_main_effect(op: str, p: libsonare.Project, made: int | None, doc: dict[str, Any]) -> None:
    names = tracks_by_name(p)
    if op == "addTrack":
        assert names["fx"].kind == "aux"
    elif op == "renameTrack":
        assert "bass2" in names and BASS_TRACK not in names
    elif op == "setTrack":
        assert math.isclose(names[SONG_TRACK].gain, 10 ** (-6 / 20), rel_tol=1e-6)
        assert names[SONG_TRACK].mute is True
    elif op == "splitClip":
        assert made is not None
        right = clip(p, made)
        assert clip(p, BASS_CLIP).length_ppq == pytest.approx(32.0)
        assert right.start_ppq == pytest.approx(32.0)
    elif op == "duplicateClip":
        assert made is not None
        assert clip(p, made).start_ppq == pytest.approx(128.0)
    elif op == "setMarker":
        assert [m["name"] for m in project.summary(p)["markers"]] == ["chorus"]
    elif op == "setTimeSignatures":
        assert project.read_time_signatures(p) == [
            {"start_ppq": 0.0, "numerator": 3, "denominator": 4}
        ]
    elif op == "annotateKeys":
        # No key reader exists in this libsonare, so the stored document is checked.
        keys = doc["annotation"]["keys"]
        assert [(k["startPpq"], k["endPpq"], k["tonicPc"]) for k in keys] == [(0, 64, 9)]


@pytest.mark.parametrize(
    ("op", "ref", "failure", "dry_run", "output"),
    PAIRWISE_ROWS,
    ids=[f"{r[0]}-{r[1]}-{r[2]}-{'dry' if r[3] else 'write'}-{r[4]}" for r in PAIRWISE_ROWS],
)
async def test_edit_batch_table(
    call_tool, fx, tmp_path, op: str, ref: str, failure: str, dry_run: bool, output: str
) -> None:
    source = song_copy(fx, tmp_path)
    before = source.read_bytes()
    ops, failing = build_batch(op, ref, failure)
    args: dict[str, Any] = {"path": str(source), "ops": ops, "dry_run": dry_run}
    target = source
    existing = b"not a project"
    if output != "inPlace":
        target = tmp_path / "result.sonare.json"
        args["output"] = str(target)
    if output == "existingFile":
        target.write_bytes(existing)
        args["overwrite"] = True
    data, result = await call_tool("project_edit", args)

    if failing is not None:
        text = error_text(result)
        assert f"ops[{failing}] (removeTrack)" in text
        assert "nonexistent" in text
        assert source.read_bytes() == before
        if output == "newFile":
            assert not target.exists()
        if output == "existingFile":
            assert target.read_bytes() == existing
        return

    ok(result)
    main_index = ops.index(MAIN_OPS[op])
    created = {r["op_index"]: r["id"] for r in data["created"]}
    kinds = {r["op_index"]: r["kind"] for r in data["created"]}
    if op in CREATES:
        assert kinds[main_index] == CREATES[op]
    if ref != "none":
        assert kinds[main_index - 2] == ("track" if ref == "opTrack" else "clip")
    if dry_run:
        assert not data.get("files")
        assert source.read_bytes() == before
        if output == "newFile":
            assert not target.exists()
        if output == "existingFile":
            assert target.read_bytes() == existing
        return

    assert data["files"] == [{"path": str(target), "kind": "project"}]
    if output != "inPlace":
        assert source.read_bytes() == before
    p = project.load("test", target).project
    check_main_effect(op, p, created.get(main_index), json.loads(target.read_bytes()))
    if ref == "opTrack":
        lead = tracks_by_name(p)["lead2"]
        assert lead.kind == "midi" and lead.id == created[main_index - 2]
    elif ref == "opClip":
        copy = clip(p, created[main_index - 2])
        assert copy.start_ppq == pytest.approx(64.0)
        assert math.isclose(copy.gain, 10 ** (-3 / 20), rel_tol=1e-6)


# --- project_edit: references and per-op behaviour ------------------------------------------


@pytest.mark.parametrize(
    ("ops", "needle"),
    [
        (
            [{"op": "renameTrack", "track": {"op": 0}, "name": "x"}],
            'ops[0] (renameTrack): {"op": 0} does not name an earlier op',
        ),
        (
            [
                {"op": "setMarker", "position_ppq": 4.0, "name": "a"},
                {"op": "renameTrack", "track": {"op": 0}, "name": "x"},
            ],
            'ops[1] (renameTrack): {"op": 0} names an op that created no track',
        ),
        (
            [
                {"op": "addTrack", "kind": "midi", "name": "t"},
                {"op": "setClip", "clip": {"op": 0}, "gain_db": -1.0},
            ],
            'ops[1] (setClip): {"op": 0} names an op that created no clip',
        ),
    ],
)
async def test_edit_op_reference_errors(call_tool, fx, tmp_path, ops, needle) -> None:
    source = song_copy(fx, tmp_path)
    before = source.read_bytes()
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    assert needle in error_text(result)
    assert source.read_bytes() == before


async def test_edit_reference_chain_and_names(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {"op": "duplicateClip", "clip": BASS_CLIP, "new_start_ppq": 64.0},
        {"op": "splitClip", "clip": {"op": 0}, "split_ppq": 96.0},
        {"op": "moveClip", "clip": {"op": 1}, "new_start_ppq": 160.0},
        {"op": "trimClip", "clip": {"op": 1}, "new_length_ppq": 8.0},
        {"op": "addTrack", "kind": "midi", "name": "keys"},
        {"op": "moveClip", "clip": {"op": 0}, "new_track": "keys"},
        {"op": "setTrack", "track": {"op": 4}, "pan": -0.5, "solo": True},
        {"op": "setProgram", "clip": {"op": 0}, "program": 4, "bank_msb": 0, "bank_lsb": 1},
        {"op": "removeClip", "clip": AUDIO_CLIP},
    ]
    data, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    created = {r["op_index"]: r["id"] for r in data["created"]}
    assert sorted(created) == [0, 1, 4]
    p = project.load("test", source).project
    keys = tracks_by_name(p)["keys"]
    left, right = clip(p, created[0]), clip(p, created[1])
    assert left.track_id == keys.id
    assert (left.start_ppq, left.length_ppq) == (pytest.approx(64.0), pytest.approx(32.0))
    assert (right.start_ppq, right.length_ppq) == (pytest.approx(160.0), pytest.approx(8.0))
    assert keys.pan == pytest.approx(-0.5) and keys.solo is True
    assert AUDIO_CLIP not in {c.id for c in p.clips()}


async def test_edit_duplicate_track_names_need_an_id(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {"op": "addTrack", "kind": "midi", "name": BASS_TRACK},
        {"op": "setTrack", "track": BASS_TRACK, "gain_db": -3.0},
    ]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    assert "ops[1] (setTrack): 2 tracks are named 'bass'" in error_text(result)


async def test_edit_library_refusal_names_the_op(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [{"op": "splitClip", "clip": BASS_CLIP, "split_ppq": 500.0}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    text = error_text(result)
    assert text.startswith("project_edit: ops[0] (splitClip): libsonare refused it")


async def test_edit_clip_fades_loop_annotations(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {
            "op": "setClip",
            "clip": BASS_CLIP,
            "fade_in_length_ppq": 1.0,
            "fade_out_length_ppq": 2.0,
            "fade_in_curve": "linear",
            "fade_out_curve": "equalPower",
            "loop_mode": "loop",
            "loop_length_ppq": 16.0,
            "loop_crossfade_ppq": 0.5,
        },
        {
            "op": "annotateChords",
            "segments": [
                {"start_ppq": 0.0, "end_ppq": 4.0, "symbol": "Am7"},
                {"start_ppq": 4.0, "end_ppq": 8.0, "symbol": "G/B"},
            ],
        },
        {"op": "setPartRig", "track": BASS_TRACK, "mode": "none"},
    ]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    doc = json.loads(source.read_bytes())
    chords = doc["annotation"]["chords"]
    assert [(c["rootPc"], c["extensions"]) for c in chords] == [(9, [7]), (7, [])]
    assert chords[1]["slashBassPc"] == 11
    p = project.load("test", source).project
    assert clip(p, BASS_CLIP).loop_mode == "loop"


async def test_edit_rejects_unknown_chord_quality(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [{"op": "annotateChords", "segments": [{"start_ppq": 0, "end_ppq": 4, "symbol": "H7"}]}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    assert "ops[0] (annotateChords): 'H7' is not a chord symbol" in error_text(result)


async def test_edit_tempo_on_a_midi_only_project(call_tool, fx, tmp_path) -> None:
    created, result = await call_tool(
        "project_create",
        {"inputs": [{"path": str(fx.smf_two_tracks)}], "output": str(tmp_path / "m.sonare.json")},
    )
    ok(result)
    path = created["files"][0]["path"]
    segments = [
        {"start_ppq": 0.0, "tempo_bpm": 100.0},
        {"start_ppq": 8.0, "tempo_bpm": 140.0, "end_tempo_bpm": 70.0},
    ]
    ops = [{"op": "setTempoSegments", "segments": segments}]
    _, result = await call_tool("project_edit", {"path": path, "ops": ops})
    ok(result)
    assert project.read_tempo(project.load("test", path).project) == segments


@pytest.mark.parametrize(
    ("op", "entry", "owner"),
    [
        (
            {"op": "setInstrument", "track": BASS_TRACK, "instrument": {"kind": "gmDefault"}},
            "Project.set_destination_instrument",
            libsonare.Project,
        ),
        ({"op": "setMixerScene", "preset": "x"}, "Project.set_mixer_scene", libsonare.Project),
        ({"op": "suggestMix"}, "Project.set_mixer_scene", libsonare.Project),
        ({"op": "relinkSource", "source": 1, "path": "x.wav"}, "Project.relink_source", None),
        (
            {"op": "setClipSource", "clip": AUDIO_CLIP, "path": "x.wav"},
            "Project.add_audio_source",
            None,
        ),
        (
            {"op": "annotateSections", "segments": []},
            "Project.annotate_sections",
            libsonare.Project,
        ),
        (
            {
                "op": "addAutomationLane",
                "track": SONG_TRACK,
                "target": "trackFaderDb",
                "points": [{"position_ppq": 0.0, "value": -6.0}],
            },
            "Project.automation_lanes",
            libsonare.Project,
        ),
        (
            {
                "op": "editAutomationLane",
                "track": SONG_TRACK,
                "lane": 1,
                "points": [{"position_ppq": 0.0, "value": 0.0}],
            },
            "Project.automation_lanes",
            libsonare.Project,
        ),
        (
            {"op": "addAudioClip", "track": SONG_TRACK, "path": "AUDIO", "start_ppq": 0.0},
            "Project.ppq_to_seconds",
            libsonare.Project,
        ),
        (
            {"op": "addMidiClip", "track": BASS_TRACK, "path": "SMF"},
            "Project.midi_events",
            libsonare.Project,
        ),
        (
            {"op": "setTrackRoute", "track": SONG_TRACK, "strip": "master"},
            "ProjectTrack.output_target",
            None,
        ),
        (
            {"op": "setClip", "clip": BASS_CLIP, "fade_in_length_ppq": 1.0},
            "ProjectClip.fade_in_length_ppq",
            None,
        ),
        (
            {
                "op": "setTempoSegments",
                "segments": [{"start_ppq": 0.0, "tempo_bpm": 90.0}],
            },
            "Project.ppq_to_seconds",
            libsonare.Project,
        ),
    ],
    ids=lambda v: v["op"] if isinstance(v, dict) else None,
)
async def test_edit_refuses_without_core_entry(call_tool, fx, tmp_path, op, entry, owner) -> None:
    owner_name, attr = entry.split(".")
    if owner_name == "Project":
        needs_missing(libsonare.Project, attr)
    else:
        missing_record_field(getattr(libsonare, owner_name), attr)
    source = song_copy(fx, tmp_path)
    before = source.read_bytes()
    paths_in = {
        "AUDIO": str(song_audio(fx)),
        "SMF": str(fx.smf_two_tracks),
        "x.wav": str(fx.sine_440),
    }
    op = {k: paths_in.get(v, v) if isinstance(v, str) else v for k, v in op.items()}
    ops = [{"op": "addTrack", "kind": "aux", "name": "before"}, op]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    text = error_text(result)
    assert text.startswith(f"project_edit: ops[1] ({op['op']}):"), text
    assert f"needs libsonare {entry}" in text
    assert source.read_bytes() == before


async def test_edit_remove_lane_and_add_audio_clip_with_length(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {
            "op": "addAudioClip",
            "track": SONG_TRACK,
            "path": str(fx.sine_440),
            "start_ppq": 200.0,
            "length_ppq": 2.0,
            "gain_db": -6.0,
        },
        {"op": "removeTrack", "track": BASS_TRACK},
    ]
    data, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    p = project.load("test", source).project
    added = clip(p, data["created"][0]["id"])
    assert (added.start_ppq, added.length_ppq) == (pytest.approx(200.0), pytest.approx(2.0))
    assert math.isclose(added.gain, 0.5011872, rel_tol=1e-5)
    assert BASS_TRACK not in tracks_by_name(p)


@pytest.mark.needs_core
async def test_edit_set_instrument_binds_the_destination(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [{"op": "setInstrument", "track": BASS_TRACK, "instrument": {"kind": "gmDefault"}}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    summary = project.summary(project.load("test", source).project)
    bass = next(t for t in summary["tracks"] if t["name"] == BASS_TRACK)
    assert bass["instrument"]["kind"] == "gmDefault"


@pytest.mark.needs_core
async def test_edit_set_clip_source_follows_the_new_file(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [{"op": "setClipSource", "clip": AUDIO_CLIP, "path": str(fx.sine_440)}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    p = project.load("test", source).project
    uris = {s.name_or_uri for s in p.sources()}
    assert str(Path(fx.sine_440).resolve()) in uris


# --- project_create -------------------------------------------------------------------------


async def test_create_from_smf_keeps_its_maps(call_tool, fx, output_dir) -> None:
    data, result = await call_tool("project_create", {"inputs": [{"path": str(fx.smf_two_tracks)}]})
    ok(result)
    written = Path(data["files"][0]["path"])
    assert written.parent == output_dir
    assert written.name == "smf_two_tracks.project.sonare.json"
    p = project.load("test", written).project
    reference = libsonare.Project()
    reference.import_smf(Path(fx.smf_two_tracks).read_bytes())
    assert project.read_tempo(p) == project.read_tempo(reference)
    assert project.read_time_signatures(p) == project.read_time_signatures(reference)
    assert sorted(t.name or "" for t in p.tracks()) == ["bass", "drums"]
    assert data["derived_from"][0]["kind"] == "midi"


async def test_create_tempo_bpm_and_dry_run(call_tool, fx, output_dir) -> None:
    args = {"inputs": [{"path": str(fx.smf_two_tracks)}], "tempo_bpm": 96.0, "dry_run": True}
    data, result = await call_tool("project_create", args)
    ok(result)
    assert data["project"]["tempo"] == [{"start_ppq": 0.0, "tempo_bpm": 96.0}]
    assert not data.get("files")
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_create_refuses_audio_without_conversions(call_tool, fx) -> None:
    needs_missing(libsonare.Project, "ppq_to_seconds")
    args = {"inputs": [{"path": str(song_audio(fx))}], "analyze": ["tempo", "key"]}
    _, result = await call_tool("project_create", args)
    assert "needs libsonare Project.ppq_to_seconds" in error_text(result)


@pytest.mark.parametrize(
    ("args", "needle"),
    [
        ({"crossfade_sec": 1.0}, "crossfade_sec applies to layout 'sequence' only"),
        ({"tempo_candidate": 1}, "tempo_candidate applies only with 'tempo' in analyze"),
        ({"analyze": ["tempo"], "tempo_bpm": 90.0}, "exclude each other"),
        ({"analyze": ["key", "key"]}, "must not repeat"),
        ({"analyze_input": 0}, "analyze_input applies only together with analyze"),
        ({"output": "x.json"}, "does not end in .sonare.json"),
    ],
)
async def test_create_rejects_bad_arguments(call_tool, fx, args, needle) -> None:
    _, result = await call_tool(
        "project_create", {"inputs": [{"path": str(fx.smf_two_tracks)}], **args}
    )
    assert needle in error_text(result)


async def test_create_rejects_a_project_input(call_tool, fx) -> None:
    _, result = await call_tool("project_create", {"inputs": [{"path": str(fx.project_song)}]})
    assert "is a project file" in error_text(result)


# --- project_read ---------------------------------------------------------------------------


async def test_read_overview(call_tool, fx) -> None:
    data, result = await call_tool("project_read", {"path": str(fx.project_song)})
    ok(result)
    assert (data["n_tracks"], data["n_clips"], data["n_sources"]) == (2, 2, 2)
    assert [t["name"] for t in data["tracks"]] == [SONG_TRACK, BASS_TRACK]
    assert data["tempo"] == [{"start_ppq": 0.0, "tempo_bpm": 120.0}]


async def test_read_list_pages(call_tool, fx) -> None:
    args = {"path": str(fx.project_song), "list": "clips", "limit": 1}
    data, result = await call_tool("project_read", args)
    ok(result)
    assert [c["id"] for c in data["clips"]] == [AUDIO_CLIP]
    assert data["truncated"] == [{"field": "clips", "returned": 1, "total": 2, "next_offset": 1}]
    data, result = await call_tool("project_read", {**args, "offset": 1})
    ok(result)
    assert [c["id"] for c in data["clips"]] == [BASS_CLIP]
    assert "truncated" not in data


async def test_read_list_without_reader_refuses(call_tool, fx) -> None:
    needs_missing(libsonare.Project, "key_annotations")
    _, result = await call_tool("project_read", {"path": str(fx.project_song), "list": "keys"})
    assert "needs libsonare Project.key_annotations" in error_text(result)


async def test_read_offset_needs_list(call_tool, fx) -> None:
    _, result = await call_tool("project_read", {"path": str(fx.project_song), "offset": 2})
    assert "offset pages one list" in error_text(result)


# --- project_render -------------------------------------------------------------------------


async def test_render_project(call_tool, fx, tmp_path) -> None:
    out = tmp_path / "song.wav"
    data, result = await call_tool(
        "project_render", {"source": str(fx.project_song), "output": str(out)}
    )
    ok(result)
    info = sf.info(str(out))
    assert info.channels == 2
    assert data["duration_sec"] == pytest.approx(info.duration, abs=1e-3)
    assert data["peak_dbfs"] is not None


async def test_render_midi_file(call_tool, fx, output_dir) -> None:
    data, result = await call_tool("project_render", {"source": str(fx.smf_two_tracks)})
    ok(result)
    written = Path(data["files"][0]["path"])
    assert written.parent == output_dir and written.suffix == ".wav"
    assert data["peak_dbfs"] is not None


async def test_render_refuses_audio_and_dry_runs(call_tool, fx, output_dir) -> None:
    _, result = await call_tool("project_render", {"source": str(song_audio(fx))})
    assert "is already audio" in error_text(result)
    data, result = await call_tool(
        "project_render", {"source": str(fx.project_song), "dry_run": True}
    )
    ok(result)
    assert data["files"][0]["path"].endswith(".render.wav")
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_render_refuses_writing_over_a_source(call_tool, fx) -> None:
    out = str(song_audio(fx))
    _, result = await call_tool(
        "project_render", {"source": str(fx.project_song), "output": out, "overwrite": True}
    )
    assert "is source 1 of the project" in error_text(result)


# --- registry -------------------------------------------------------------------------------


def test_registry_and_op_names() -> None:
    from libsonare_mcp.server import TOOL_ORDER

    names = [t.name for t in project_tools.tools()]
    assert names == ["project_create", "project_read", "project_edit", "project_render"]
    assert set(names) <= set(TOOL_ORDER)
    assert "setInstrument" in project_tools.OP_NAMES
    assert len(project_tools.OP_NAMES) == len(set(project_tools.OP_NAMES))
