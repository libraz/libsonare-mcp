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
import inspect
import json
import math
import shutil
import typing
from pathlib import Path
from typing import Any

import libsonare
import numpy as np
import pytest
import soundfile as sf

from libsonare_mcp.core import project, project_midi
from libsonare_mcp.tools import project as project_tools
from libsonare_mcp.tools import project_edit

pytestmark = pytest.mark.anyio

MODULES = ("libsonare_mcp.tools.project", "libsonare_mcp.tools.project_edit")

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

    assert data["files"] == [{"path": str(target), "kind": "project", "format": "sonare.json"}]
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
    assert text == (
        "project_edit: ops[0] (splitClip): libsonare refused the call in its current state: "
        "[7] Project.split_clip: the edit was not applied. Change this op; nothing was written."
    )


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


async def test_project_read_positions_round_trip_through_project_edit(
    call_tool, fx, tmp_path
) -> None:
    """Positions read from a project are reported unrounded, so writing them back is identity."""
    source = song_copy(fx, tmp_path)
    fine = [
        {"start_ppq": 0.0, "tempo_bpm": 97.123456789},
        {"start_ppq": 5.123456789, "tempo_bpm": 131.987654321},
    ]
    ops = [{"op": "setTempoSegments", "segments": fine}]
    ok((await call_tool("project_edit", {"path": str(source), "ops": ops}))[1])
    before = stored(source)
    data, result = await call_tool("project_read", {"path": str(source), "detail": "full"})
    ok(result)
    keys = ("start_ppq", "tempo_bpm", "end_tempo_bpm")
    read = [{k: row[k] for k in keys if k in row} for row in data["tempo"]]
    assert read == fine
    ops = [{"op": "setTempoSegments", "segments": read}]
    ok((await call_tool("project_edit", {"path": str(source), "ops": ops}))[1])
    assert stored(source) == before


@pytest.mark.parametrize(
    ("op", "entry", "owner"),
    [
        (
            {"op": "setInstrument", "track": BASS_TRACK, "instrument": {"kind": "gmDefault"}},
            "Project.set_destination_instrument",
            libsonare.Project,
        ),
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


async def test_add_midi_clip_names_the_tracks_of_the_file(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    op = {"op": "addMidiClip", "track": BASS_TRACK, "path": str(fx.smf_two_tracks)}
    _, result = await call_tool(
        "project_edit", {"path": str(source), "ops": [op | {"smf_track": 3}]}
    )
    text = error_text(result)
    assert text.startswith("project_edit: ops[0] (addMidiClip): smf_two_tracks.mid: "), text
    assert "there is no track with id 3. Pass one of the ids 1, 2" in text


async def test_edit_add_audio_clip_without_length_plays_the_file(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {"op": "addAudioClip", "track": SONG_TRACK, "path": str(song_audio(fx)), "start_ppq": 200.0}
    ]
    data, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    p = project.load("test", source).project
    added = clip(p, data["created"][0]["id"])
    to_sec = project.ppq_to_seconds_fn(p)
    seconds = to_sec(added.start_ppq + added.length_ppq) - to_sec(added.start_ppq)
    assert seconds == pytest.approx(sf.info(str(song_audio(fx))).duration, abs=1e-3)


async def test_edit_set_tempo_segments_keeps_audio_clips_in_seconds(
    call_tool, fx, tmp_path
) -> None:
    source = song_copy(fx, tmp_path)
    before_p = project.load("test", source).project
    audio = clip(before_p, AUDIO_CLIP)
    to_sec = project.ppq_to_seconds_fn(before_p)
    start = to_sec(audio.start_ppq)
    ops = [{"op": "setTempoSegments", "segments": [{"start_ppq": 0.0, "tempo_bpm": 90.0}]}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    p = project.load("test", source).project
    moved = clip(p, AUDIO_CLIP)
    assert project.ppq_to_seconds_fn(p)(moved.start_ppq) == pytest.approx(start, abs=1e-3)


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
    assert data["project"]["tempo"] == [{"start_ppq": 0.0, "tempo_bpm": 96.0, "start_sec": 0.0}]
    assert not data.get("files")
    assert not output_dir.exists() or not list(output_dir.iterdir())


async def test_create_from_audio_places_the_clip_and_annotates(call_tool, fx, output_dir) -> None:
    args = {"inputs": [{"path": str(song_audio(fx))}], "analyze": ["tempo", "key", "chords"]}
    data, result = await call_tool("project_create", args)
    ok(result)
    p = project.load("test", Path(data["files"][0]["path"])).project
    audio = next(c for c in p.clips() if c.source_kind == "audio")
    assert audio.start_ppq == 0.0 and audio.length_ppq > 0
    assert not any("ppq_to_seconds" in w or "seconds_to_ppq" in w for w in data["warnings"])
    doc = json.loads(p.to_json_bytes())["annotation"]
    assert [k["tonicPc"] for k in doc["keys"]] == [9]
    assert [(c["startPpq"], c["endPpq"]) for c in doc["chords"]][:2] == [
        (pytest.approx(0.0), pytest.approx(4.0, abs=0.1)),
        (pytest.approx(4.0, abs=0.1), pytest.approx(8.0, abs=0.1)),
    ]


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
    assert data["tempo"] == [{"start_ppq": 0.0, "tempo_bpm": 120.0, "start_sec": 0.0}]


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


async def test_render_of_a_four_bar_midi_file_is_not_padded(call_tool, tmp_path) -> None:
    notes = [
        {"pitch": 36, "start_ppq": float(i), "length_ppq": 0.5, "velocity": 90, "channel": 0}
        for i in range(16)
    ]
    smf = tmp_path / "bass.mid"
    smf.write_bytes(
        project_midi.smf_bytes(
            [project_midi.MidiPart(name="bass", channel=0, program=33, notes=notes)],
            [{"start_ppq": 0.0, "tempo_bpm": 120.0}],
            [{"start_ppq": 0.0, "numerator": 4, "denominator": 4}],
        )
    )
    out = tmp_path / "bass.wav"
    _, result = await call_tool("project_render", {"source": str(smf), "output": str(out)})
    ok(result)
    assert 7.75 <= sf.info(str(out)).duration <= 8.0 + project.SF2_TAIL_SEC


async def test_read_refuses_an_unreadable_project_file(call_tool, tmp_path) -> None:
    for name, content in (("a.sonare.json", b"not json"), ("b.sonare.json", b'{"hello": 1}')):
        (tmp_path / name).write_bytes(content)
        _, result = await call_tool("project_read", {"path": str(tmp_path / name)})
        text = error_text(result)
        assert "is not a readable project file" in text and "WAV" not in text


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

    names = [t.name for t in (*project_tools.tools(), *project_edit.tools())]
    assert names == ["project_create", "project_read", "project_render", "project_edit"]
    assert set(names) <= set(TOOL_ORDER)
    assert "setInstrument" in project_edit.OP_NAMES
    assert len(project_edit.OP_NAMES) == len(set(project_edit.OP_NAMES))


# --- project_edit: mixer scene, overlap policy, warp mode ------------------------------------

SCENE_PRESET = "vocalReverbSend"
PRESET_STRIP = "vocal"


def stored(path: Path) -> dict[str, Any]:
    return json.loads(path.read_bytes())


def scene_of(path: Path) -> dict[str, Any]:
    return stored(path)["scene"]


def by_id(rows: list[dict[str, Any]], ident: str | int) -> dict[str, Any]:
    return next(r for r in rows if r["id"] == ident)


# setStrip field groups (pairwise, strength 2), generated with coverwise:
#   strip = existing, new; gain = none, fader, trimAndVca;
#   pan_mode = none, balance, stereoPan, dualPan;
#   pan_law = none, const3Db, const4p5Db, const6Db, linear0Db; width, surround,
#   polarity_delay, flags = none, set; output_bus = none, master, missing.
# 25 rows cover 273 of 273 pairs (coverage 1.0); 'missing' rows must fail and store nothing.
SET_STRIP_ROWS = [
    ("existing", "fader", "dualPan", "const6Db", "set", "set", "set", "none", "master"),
    ("existing", "trimAndVca", "balance", "linear0Db", "none", "none", "none", "set", "missing"),
    ("new", "none", "none", "none", "none", "none", "set", "set", "master"),
    ("new", "none", "stereoPan", "const3Db", "set", "set", "none", "none", "missing"),
    ("new", "trimAndVca", "dualPan", "const3Db", "set", "none", "none", "set", "master"),
    ("new", "fader", "stereoPan", "const4p5Db", "none", "set", "none", "set", "none"),
    ("new", "trimAndVca", "dualPan", "const6Db", "none", "none", "none", "none", "none"),
    ("existing", "trimAndVca", "none", "none", "set", "set", "set", "none", "none"),
    ("existing", "trimAndVca", "stereoPan", "const4p5Db", "none", "none", "set", "none", "missing"),
    ("existing", "fader", "none", "const3Db", "none", "none", "none", "set", "none"),
    ("existing", "none", "none", "const4p5Db", "set", "none", "set", "set", "missing"),
    ("new", "none", "none", "linear0Db", "none", "set", "set", "none", "none"),
    ("new", "fader", "balance", "none", "set", "set", "none", "none", "missing"),
    ("existing", "fader", "stereoPan", "linear0Db", "none", "none", "set", "set", "master"),
    ("existing", "none", "dualPan", "linear0Db", "set", "none", "none", "set", "none"),
    ("new", "none", "stereoPan", "const6Db", "none", "none", "set", "set", "none"),
    ("existing", "none", "balance", "const6Db", "set", "none", "set", "none", "missing"),
    ("existing", "none", "balance", "const4p5Db", "set", "none", "none", "set", "master"),
    ("new", "fader", "dualPan", "none", "none", "set", "set", "set", "missing"),
    ("existing", "fader", "none", "const6Db", "set", "none", "set", "none", "master"),
    ("existing", "none", "dualPan", "const4p5Db", "set", "none", "none", "none", "missing"),
    ("new", "fader", "none", "const3Db", "none", "set", "set", "none", "master"),
    ("existing", "fader", "stereoPan", "none", "none", "set", "none", "set", "missing"),
    ("existing", "trimAndVca", "balance", "const6Db", "set", "none", "none", "none", "none"),
    ("existing", "fader", "balance", "const3Db", "none", "none", "none", "none", "missing"),
]


def _set_strip_op(row: tuple[str, ...]) -> tuple[dict[str, Any], dict[str, Any]]:
    """The setStrip op of a row and the scene keys it must store."""
    strip, gain, pan_mode, pan_law, width, surround, polarity_delay, flags, output = row
    op: dict[str, Any] = {
        "op": "setStrip",
        "strip": PRESET_STRIP if strip == "existing" else "lead",
    }
    want: dict[str, Any] = {}
    if gain == "fader":
        op["fader_db"], want["faderDb"] = -9.0, -9.0
    elif gain == "trimAndVca":
        op |= {"input_trim_db": 3.0, "vca_offset_db": -2.0}
        want |= {"inputTrimDb": 3.0, "vcaOffsetDb": -2.0}
    if pan_mode != "none":
        op |= {"pan_mode": pan_mode, "pan": 0.25}
        want |= {"panMode": pan_mode, "pan": 0.25}
        if pan_mode == "dualPan":
            op["dual_pan"] = {"left": -0.5, "right": 0.75}
            want |= {"dualPanLeft": -0.5, "dualPanRight": 0.75}
    if pan_law != "none":
        op["pan_law"] = pan_law
        want["panLaw"] = "const4.5Db" if pan_law == "const4p5Db" else pan_law
    if width == "set":
        op["width"], want["width"] = 1.5, 1.5
    if surround == "set":
        op["surround_pan"] = {"azimuth": 30.0, "divergence": 0.25, "lfe": 0.5}
    if polarity_delay == "set":
        op |= {"polarity_invert_left": True, "channel_delay_samples": 48}
        want |= {"polarityInvertLeft": True, "channelDelaySamples": 48}
    if flags == "set":
        op |= {"muted": True, "soloed": True, "solo_safe": True}
        want |= {"muted": True, "soloed": True, "soloSafe": True}
    if output != "none":
        op["output_bus"] = "master" if output == "master" else "nowhere"
    return op, want


@pytest.mark.parametrize("row", SET_STRIP_ROWS, ids=lambda r: "-".join(r))
async def test_edit_set_strip_writes_the_scene(call_tool, fx, tmp_path, row) -> None:
    source = song_copy(fx, tmp_path)
    before = source.read_bytes()
    op, want = _set_strip_op(row)
    ops = [{"op": "setMixerScene", "preset": SCENE_PRESET}, op]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    if row[-1] == "missing":
        assert "has no bus 'nowhere'" in error_text(result)
        assert source.read_bytes() == before
        return
    ok(result)
    scene = scene_of(source)
    strip = by_id(scene["strips"], op["strip"])
    assert strip | want == strip
    if "surround_pan" in op:
        assert strip["surroundPan"] == op["surround_pan"]
    if row[-1] == "master":
        assert {"source": op["strip"], "destination": "master"} in scene["connections"]
    if row[0] == "existing":
        assert len(strip["inserts"]) == 2


async def test_edit_scene_buses_sends_vca_and_sidechain(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {"op": "setMixerScene", "preset": SCENE_PRESET},
        {"op": "addBus", "bus": "group", "role": "submix"},
        {"op": "addSend", "strip": PRESET_STRIP, "send": "toGroup", "bus": "group", "send_db": -6},
        {"op": "addVcaGroup", "group": "all", "gain_db": -1.5, "members": [PRESET_STRIP]},
        {"op": "setSidechain", "strip": "vocal-verb-return", "insert_index": 0, "source": "vocal"},
        {"op": "removeSend", "strip": PRESET_STRIP, "send": "vocal-to-verb"},
    ]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    scene = scene_of(source)
    assert by_id(scene["buses"], "group")["role"] == "submix"
    assert {"source": "group", "destination": "master"} in scene["connections"]
    sends = by_id(scene["strips"], PRESET_STRIP)["sends"]
    assert [(s["id"], s["destinationBusId"], s["sendDb"]) for s in sends] == [
        ("toGroup", "group", -6.0)
    ]
    assert scene["vcaGroups"] == [{"id": "all", "gainDb": -1.5, "members": [PRESET_STRIP]}]
    reverb = by_id(scene["strips"], "vocal-verb-return")["inserts"][0]
    assert reverb["sidechainKey"] == "vocal"

    ops = [
        {"op": "setMixerScene", "preset": SCENE_PRESET},
        {"op": "addBus", "bus": "group"},
        {"op": "removeBus", "bus": "vocal-verb"},
        {"op": "addVcaGroup", "group": "g", "members": [PRESET_STRIP]},
        {"op": "removeVcaGroup", "group": "g"},
        {"op": "setSidechain", "strip": "vocal-verb-return", "insert_index": 0, "source": None},
    ]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    scene = scene_of(source)
    assert [b["id"] for b in scene["buses"]] == ["master", "group"]
    assert by_id(scene["strips"], PRESET_STRIP)["sends"] == []
    assert scene["vcaGroups"] == []
    assert "sidechainKey" not in by_id(scene["strips"], "vocal-verb-return")["inserts"][0]


@pytest.mark.parametrize(
    "op",
    [
        {"op": "setStrip", "strip": "lead", "fader_db": -3.0},
        {"op": "addBus", "bus": "group"},
        {"op": "removeBus", "bus": "group"},
        {"op": "addSend", "strip": "lead", "send": "s", "bus": "group"},
        {"op": "removeSend", "strip": "lead", "send": "s"},
        {"op": "addVcaGroup", "group": "g", "members": ["lead"]},
        {"op": "removeVcaGroup", "group": "g"},
        {"op": "setSidechain", "strip": "lead", "insert_index": 0, "source": "kick"},
    ],
    ids=lambda v: v["op"],
)
async def test_scene_ops_without_a_scene_need_mixer_scene(call_tool, fx, tmp_path, op) -> None:
    needs_missing(libsonare.Project, "mixer_scene")
    source = song_copy(fx, tmp_path)
    before = source.read_bytes()
    _, result = await call_tool("project_edit", {"path": str(source), "ops": [op]})
    text = error_text(result)
    assert text.startswith(f"project_edit: ops[0] ({op['op']}):"), text
    assert "needs libsonare Project.mixer_scene" in text
    assert source.read_bytes() == before


async def test_edit_scene_ops_check_ids(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    preset = {"op": "setMixerScene", "preset": SCENE_PRESET}
    cases = [
        ({"op": "addBus", "bus": "vocal-verb"}, "already has a bus 'vocal-verb'"),
        ({"op": "removeBus", "bus": "master"}, "is the master bus"),
        ({"op": "addSend", "strip": "x", "send": "s", "bus": "master"}, "has no strip 'x'"),
        ({"op": "removeSend", "strip": PRESET_STRIP, "send": "x"}, "has no send 'x'"),
        ({"op": "addVcaGroup", "group": "g", "members": ["x"]}, "has no strip 'x'"),
        (
            {"op": "setSidechain", "strip": PRESET_STRIP, "insert_index": 5, "source": "master"},
            "insert_index 5 does not exist",
        ),
        (
            {"op": "setSidechain", "strip": PRESET_STRIP, "insert_index": 0, "source": "vocal"},
            "is not another strip or bus",
        ),
    ]
    for op, needle in cases:
        _, result = await call_tool("project_edit", {"path": str(source), "ops": [preset, op]})
        assert needle in error_text(result), op


async def test_edit_suggest_mix_stores_the_assistant_scene(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [{"op": "suggestMix"}, {"op": "setStrip", "strip": "track2", "fader_db": -20.0}]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    strips = scene_of(source)["strips"]
    assert {"track1", "track2"} <= {s["id"] for s in strips}
    assert by_id(strips, "track2")["faderDb"] == -20.0


async def test_edit_suggest_mix_reports_what_it_set(call_tool, fx, tmp_path) -> None:
    """The applied row reads back as the stored scene, in the names setStrip takes."""
    source = song_copy(fx, tmp_path)
    data, result = await call_tool(
        "project_edit", {"path": str(source), "ops": [{"op": "suggestMix"}]}
    )
    ok(result)
    (row,) = data["applied"]
    assert row["explanation"]
    stored_strips = {s["id"]: s for s in scene_of(source)["strips"]}
    reported = {s["strip"]: s for s in row["strips"]}
    assert set(reported) == set(stored_strips)
    for strip, entry in reported.items():
        assert entry["input_trim_db"] == pytest.approx(
            stored_strips[strip]["inputTrimDb"], abs=0.05
        )
        assert entry["fader_db"] == pytest.approx(stored_strips[strip]["faderDb"], abs=0.05)
    assert {"source", "integrated_lufs"} <= set(reported["track1"])
    assert "master" in {b["bus"] for b in row["buses"]}


async def test_edit_overlap_policy_and_warp_mode(call_tool, fx, tmp_path) -> None:
    source = song_copy(fx, tmp_path)
    ops = [
        {"op": "setOverlapPolicy", "policy": "allow"},
        {"op": "setClip", "clip": AUDIO_CLIP, "warp_mode": "timeStretch"},
    ]
    _, result = await call_tool("project_edit", {"path": str(source), "ops": ops})
    ok(result)
    doc = stored(source)
    assert doc["overlapPolicy"] == "allow"
    assert by_id(doc["clips"], AUDIO_CLIP)["warpMode"] == "timeStretch"


# --- project_edit: automation targets the core lacks -----------------------------------------


@pytest.mark.parametrize("target", ["sendDb", "width", "insertParam"])
async def test_automation_target_needs_the_core_kind(call_tool, fx, tmp_path, target) -> None:
    if target in typing.get_args(libsonare.ProjectAutomationTargetKind):
        pytest.skip(f"this libsonare provides automation target {target}")
    source = song_copy(fx, tmp_path)
    ops = [
        {
            "op": "addAutomationLane",
            "track": SONG_TRACK,
            "target": target,
            "points": [{"position_ppq": 0.0, "value": 0.0}],
        },
        {
            "op": "automationFromMidiCc",
            "track": SONG_TRACK,
            "target": target,
            "clip": BASS_CLIP,
            "cc_number": 7,
            "min_value": 0.0,
            "max_value": 1.0,
        },
    ]
    for op in ops:
        _, result = await call_tool("project_edit", {"path": str(source), "ops": [op]})
        assert f"needs libsonare ProjectAutomationTargetKind '{target}'" in error_text(result)


async def test_automation_from_midi_cc_needs_midi_events(call_tool, fx, tmp_path) -> None:
    needs_missing(libsonare.Project, "midi_events")
    source = song_copy(fx, tmp_path)
    op = {
        "op": "automationFromMidiCc",
        "track": SONG_TRACK,
        "target": "trackFaderDb",
        "clip": BASS_CLIP,
        "cc_number": 7,
        "min_value": -60.0,
        "max_value": 0.0,
    }
    _, result = await call_tool("project_edit", {"path": str(source), "ops": [op]})
    assert "needs libsonare Project.midi_events" in error_text(result)
    op = {**op, "clip": AUDIO_CLIP}
    _, result = await call_tool("project_edit", {"path": str(source), "ops": [op]})
    assert "is an audio clip" in error_text(result)


# --- project_render: instruments, range and the keywords the core lacks ----------------------

# Render instruments (pairwise, strength 2), generated with coverwise:
#   instrument = gmDefault, synthPreset, synthPatch, builtin, sampler; track_ref = id, name;
#   source = project, midiFile; range = none, set.  13 rows cover 42 of 42 pairs.
RENDER_ROWS = [
    ("synthPatch", "name", "project", "set"),
    ("builtin", "id", "midiFile", "set"),
    ("synthPreset", "id", "project", "none"),
    ("gmDefault", "name", "project", "none"),
    ("builtin", "name", "project", "none"),
    ("sampler", "id", "project", "set"),
    ("gmDefault", "id", "midiFile", "set"),
    ("sampler", "name", "project", "none"),
    ("synthPatch", "id", "project", "none"),
    ("sampler", "name", "midiFile", "none"),
    ("synthPreset", "name", "project", "set"),
    ("synthPatch", "name", "midiFile", "none"),
    ("synthPreset", "id", "midiFile", "set"),
]
RENDER_RANGE = {"start_ppq": 0.0, "end_ppq": 4.0}
_baselines: dict[str, Any] = {}


def _instrument(kind: str, fx: Any) -> dict[str, Any]:
    return {
        "gmDefault": {"kind": "gmDefault"},
        "synthPreset": {"kind": "synth", "preset": "subBass"},
        "synthPatch": {"kind": "synth", "preset": "sawLead", "patch": {"cutoff_hz": 800.0}},
        "builtin": {"kind": "builtin", "waveform": "square", "release_ms": 50.0},
        "sampler": {"kind": "sampler", "zones": [{"path": str(fx.sine_440), "root_key": 69}]},
    }[kind]


async def _baseline(call_tool, source: str, tmp_path: Path) -> Any:
    if source not in _baselines:
        out = tmp_path / "baseline.wav"
        _, result = await call_tool("project_render", {"source": source, "output": str(out)})
        ok(result)
        _baselines[source] = sf.read(str(out), dtype="float32")[0]
    return _baselines[source]


@pytest.mark.parametrize("row", RENDER_ROWS, ids=lambda r: "-".join(r))
async def test_render_instruments(call_tool, fx, tmp_path, row) -> None:
    kind, ref, which, ranged = row
    source = str(fx.project_song if which == "project" else fx.smf_two_tracks)
    loaded = project_tools._render_source(project_tools.RenderArgs(source=source), full=False)
    bass = tracks_by_name(loaded.project)[BASS_TRACK]
    args: dict[str, Any] = {
        "source": source,
        "output": str(tmp_path / "out.wav"),
        "instruments": [
            {"track": bass.id if ref == "id" else BASS_TRACK, "instrument": _instrument(kind, fx)}
        ],
    }
    if ranged == "set":
        args["range"] = RENDER_RANGE
    data, result = await call_tool("project_render", args)
    ok(result)
    audio = sf.read(args["output"], dtype="float32")[0]
    baseline = await _baseline(call_tool, source, tmp_path)
    if ranged == "set":
        assert data["duration_sec"] == pytest.approx(RENDER_RANGE["end_ppq"] * 0.5, abs=1e-3)
    # Instruments differ in release tail, so compare the shared prefix.
    n = min(audio.shape[0], baseline.shape[0])
    assert audio.shape[1] == baseline.shape[1] == 2
    if kind == "gmDefault":
        assert np.allclose(audio[:n], baseline[:n], atol=1e-6)
    else:
        assert not np.allclose(audio[:n], baseline[:n], atol=1e-4)
    assert (
        loaded.project.to_json_bytes()
        == project_tools._render_source(
            project_tools.RenderArgs(source=source), full=False
        ).project.to_json_bytes()
    )


async def test_render_instrument_checks(call_tool, fx, tmp_path) -> None:
    base = {"source": str(fx.project_song), "output": str(tmp_path / "x.wav")}
    cases = [
        ({"track": SONG_TRACK, "instrument": {"kind": "gmDefault"}}, "is not a MIDI track"),
        ({"track": "nope", "instrument": {"kind": "gmDefault"}}, "track 'nope' does not exist"),
        (
            {"track": BASS_TRACK, "instrument": {"kind": "synth", "patch": {"bogus": 1}}},
            "bogus",
        ),
    ]
    for entry, needle in cases:
        _, result = await call_tool("project_render", {**base, "instruments": [entry]})
        assert needle in error_text(result), entry
    twice = [{"track": BASS_TRACK, "instrument": {"kind": "gmDefault"}}] * 2
    _, result = await call_tool("project_render", {**base, "instruments": twice})
    assert "each track may appear once" in error_text(result)


async def test_render_range_past_the_end(call_tool, fx, tmp_path) -> None:
    args = {
        "source": str(fx.smf_two_tracks),
        "output": str(tmp_path / "x.wav"),
        "range": {"start_ppq": 10000.0, "end_ppq": 10004.0},
    }
    _, result = await call_tool("project_render", args)
    assert "after the end of the render" in error_text(result)


@pytest.mark.parametrize(
    ("extra", "keyword"),
    [
        ({"metronome": True}, "metronome"),
        ({"count_in_bars": 2}, "count_in_bars"),
        (
            {
                "instruments": [
                    {
                        "track": BASS_TRACK,
                        "instrument": {"kind": "synth", "controller_profile": "breath"},
                    }
                ]
            },
            "controller_profiles",
        ),
        (
            {
                "instruments": [
                    {
                        "track": BASS_TRACK,
                        "instrument": {"kind": "synth", "articulation": "monoLegato"},
                    }
                ]
            },
            "articulations",
        ),
    ],
    ids=["metronome", "count_in_bars", "controller_profile", "articulation"],
)
async def test_render_refuses_bounce_keywords_the_core_lacks(
    call_tool, fx, tmp_path, extra, keyword
) -> None:
    if keyword in inspect.signature(libsonare.Project.bounce).parameters:
        pytest.skip(f"this libsonare's Project.bounce takes {keyword}")
    out = tmp_path / "x.wav"
    args = {"source": str(fx.project_song), "output": str(out), **extra}
    _, result = await call_tool("project_render", args)
    assert f"needs libsonare Project.bounce({keyword}=...)" in error_text(result)
    assert not out.exists()


async def test_render_rejects_an_unknown_controller_profile(call_tool, fx) -> None:
    entry = {"track": BASS_TRACK, "instrument": {"kind": "synth", "controller_profile": "harp"}}
    _, result = await call_tool(
        "project_render", {"source": str(fx.project_song), "instruments": [entry]}
    )
    assert "harp" in error_text(result)


def _edit_models() -> list[type]:
    return [
        obj
        for obj in vars(project_edit).values()
        if inspect.isclass(obj)
        and issubclass(obj, project_edit.StrictModel)
        and obj.__module__ == project_edit.__name__
    ]


def test_every_edit_ppq_field_stops_at_the_project_range() -> None:
    """Each PPQ field of project_edit is bounded by the one Project PPQ ceiling."""
    unbounded = [
        f"{model.__name__}.{name}"
        for model in _edit_models()
        for name, info in model.model_fields.items()
        if name.endswith("_ppq")
        and not any(getattr(m, "le", None) == project.MAX_PPQ for m in info.metadata)
    ]
    assert not unbounded, f"PPQ fields without the Project ceiling: {unbounded}"
    with pytest.raises(ValueError, match="less than or equal to 1000000000000"):
        project_edit.SetClipOp.model_validate(
            {"op": "setClip", "clip": 0, "loop_length_ppq": 2 * project.MAX_PPQ}
        )
