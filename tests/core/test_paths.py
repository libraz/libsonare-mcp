from __future__ import annotations

import os
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

from libsonare_mcp.core import paths
from libsonare_mcp.core.errors import ToolError


def test_expand_forms(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("HOME", str(tmp_path))
    assert paths.expand("t", "a.wav") == tmp_path / "a.wav"
    assert paths.expand("t", "~/b.wav") == tmp_path / "b.wav"
    assert paths.expand("t", f"file://{tmp_path}/c%20d.wav") == tmp_path / "c d.wav"
    assert paths.expand("t", "x/../ü.wav") == tmp_path / "ü.wav"


def test_expand_rejects_surrogates_and_empty() -> None:
    with pytest.raises(ToolError, match="surrogate"):
        paths.expand("t", "bad\udc80.wav")
    with pytest.raises(ToolError, match="empty"):
        paths.expand("t", "  ")


def test_resolve_input(tmp_path: Path) -> None:
    f = tmp_path / "in.wav"
    f.write_bytes(b"x")
    assert paths.resolve_input("t", str(f)) == f
    with pytest.raises(ToolError, match="no such file"):
        paths.resolve_input("t", str(tmp_path / "missing.wav"))
    with pytest.raises(ToolError, match="not a regular file"):
        paths.resolve_input("t", str(tmp_path))


def test_output_dir_precedence(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, output_dir: Path
) -> None:
    assert paths.output_dir("t") == output_dir
    assert output_dir.is_dir()
    monkeypatch.delenv(paths.OUTPUT_DIR_ENV)
    monkeypatch.chdir(tmp_path)
    assert paths.output_dir("t") == tmp_path / "sonare-out"
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.chdir("/")
    assert paths.output_dir("t") == tmp_path / "home" / "Music" / "libsonare-mcp"


def test_reserve_name_collisions(output_dir: Path) -> None:
    first = paths.reserve_name("t", "song", "master", "wav")
    second = paths.reserve_name("t", "song", "master", "wav")
    assert first.name == "song.master.wav"
    assert second.name == "song.master-2.wav"
    assert paths.suggest_name("t", "song", "master", "wav").name == "song.master-3.wav"


def test_reserve_name_is_exclusive_under_concurrency(output_dir: Path) -> None:
    with ThreadPoolExecutor(8) as pool:
        names = list(pool.map(lambda _: paths.reserve_name("t", "s", "edit", "wav"), range(32)))
    assert len(set(names)) == 32


def test_explicit_output_refuses_existing(tmp_path: Path, output_dir: Path) -> None:
    target = tmp_path / "out.wav"
    target.write_bytes(b"old")
    with pytest.raises(ToolError, match="overwrite: true"):
        paths.resolve_output("t", str(target), stem="s", tag="edit", ext="wav", overwrite=False)
    out = paths.resolve_output("t", str(target), stem="s", tag="edit", ext="wav", overwrite=True)
    assert out.path == target and not out.reserved
    nested = paths.resolve_output(
        "t", str(tmp_path / "a" / "b.wav"), stem="s", tag="e", ext="wav", overwrite=False
    )
    assert nested.path.parent.is_dir()


def test_output_under_a_file_says_what_to_do(tmp_path: Path, output_dir: Path) -> None:
    blocker = tmp_path / "taken"
    blocker.write_bytes(b"x")
    with pytest.raises(ToolError, match=r"cannot create .*taken .*\. Pass an output in a writable"):
        paths.resolve_output(
            "t", str(blocker / "b.wav"), stem="s", tag="e", ext="wav", overwrite=False
        )


def test_atomic_write_replaces_and_cleans_up(output_dir: Path) -> None:
    target = paths.resolve_output("t", None, stem="s", tag="edit", ext="wav", overwrite=False)
    assert target.reserved and target.path.exists()

    def write(p: Path) -> None:
        p.write_bytes(b"data")

    paths.atomic_write("t", target, write)
    assert target.path.read_bytes() == b"data"

    failing = paths.resolve_output("t", None, stem="s", tag="edit", ext="wav", overwrite=False)

    def boom(p: Path) -> None:
        p.write_bytes(b"partial")
        raise OSError("disk full")

    with pytest.raises(OSError):
        paths.atomic_write("t", failing, boom)
    assert not failing.path.exists()
    assert sorted(os.listdir(output_dir)) == ["s.edit.wav"]


def test_atomic_write_many_all_or_nothing(tmp_path: Path) -> None:
    d = tmp_path / "split"

    def ok(p: Path) -> None:
        p.write_bytes(b"1")

    def bad(p: Path) -> None:
        raise OSError("nope")

    with pytest.raises(OSError):
        paths.atomic_write_many("t", d, {"a.wav": ok, "b.wav": bad}, overwrite=False)
    assert os.listdir(d) == []
    written = paths.atomic_write_many("t", d, {"a.wav": ok, "b.wav": ok}, overwrite=False)
    assert [p.name for p in written] == ["a.wav", "b.wav"]
    with pytest.raises(ToolError, match="already exist"):
        paths.atomic_write_many("t", d, {"a.wav": ok}, overwrite=False)
    paths.atomic_write_many("t", d, {"a.wav": ok}, overwrite=True)


def test_a_canceled_scope_lands_no_write(tmp_path: Path) -> None:
    def ok(p: Path) -> None:
        p.write_bytes(b"x")

    event = threading.Event()
    event.set()
    target = paths.resolve_output("t", None, stem="s", tag="t", ext="wav", overwrite=False)
    with paths.cancel_scope(event):
        with pytest.raises(ToolError, match="the call was canceled; nothing was written"):
            paths.atomic_write("t", target, ok)
        with pytest.raises(ToolError, match="the call was canceled"):
            paths.atomic_write_many("t", tmp_path / "many", {"a.wav": ok}, overwrite=False)
    assert not target.path.exists()
    assert list((tmp_path / "many").iterdir()) == []


def test_single_and_multi_file_outputs_get_the_same_umask_mode(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    umask = os.umask(0o022)
    os.umask(umask)
    expected = 0o666 & ~umask

    def ok(p: Path) -> None:
        p.write_bytes(b"x")

    monkeypatch.setenv(paths.OUTPUT_DIR_ENV, str(tmp_path / "out"))
    for output in (None, str(tmp_path / "explicit.wav")):
        target = paths.resolve_output("t", output, stem="s", tag="e", ext="wav", overwrite=False)
        written = paths.atomic_write("t", target, ok)
        assert written.stat().st_mode & 0o777 == expected, output
    [many] = paths.atomic_write_many("t", tmp_path / "many", {"a.wav": ok}, overwrite=False)
    assert many.stat().st_mode & 0o777 == expected


def test_an_unwritable_destination_is_a_tool_error_naming_the_directory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def ok(p: Path) -> None:
        p.write_bytes(b"x")

    locked = tmp_path / "locked"
    locked.mkdir()
    locked.chmod(0o555)
    try:
        target = paths.resolve_output(
            "audio_edit", str(locked / "a.wav"), stem="a", tag="e", ext="wav", overwrite=False
        )
        with pytest.raises(ToolError, match=r"^audio_edit: cannot write to .*locked"):
            paths.atomic_write("audio_edit", target, ok)
        monkeypatch.setenv(paths.OUTPUT_DIR_ENV, str(locked))
        with pytest.raises(ToolError, match=r"^audio_edit: cannot write to .*locked"):
            paths.reserve_name("audio_edit", "a", "e", "wav")
        with pytest.raises(ToolError, match=r"^audio_split: cannot write to .*locked"):
            paths.atomic_write_many("audio_split", locked, {"a.wav": ok}, overwrite=False)
    finally:
        locked.chmod(0o755)
    blocker = tmp_path / "file"
    blocker.write_bytes(b"")
    with pytest.raises(ToolError, match=r"^audio_split: cannot write to .*file"):
        paths.atomic_write_many("audio_split", blocker / "sub", {"a.wav": ok}, overwrite=False)
    monkeypatch.setenv(paths.OUTPUT_DIR_ENV, str(blocker / "sub"))
    with pytest.raises(ToolError, match=r"^audio_edit: cannot create the output directory"):
        paths.output_dir("audio_edit")


def test_a_file_created_during_the_write_is_not_replaced_without_overwrite(
    tmp_path: Path,
) -> None:
    target_path = tmp_path / "out.wav"
    target = paths.resolve_output(
        "audio_edit", str(target_path), stem="a", tag="e", ext="wav", overwrite=False
    )

    def racing(p: Path) -> None:
        p.write_bytes(b"mine")
        target_path.write_bytes(b"theirs")

    with pytest.raises(ToolError, match=r"^audio_edit: output .*out\.wav already exists"):
        paths.atomic_write("audio_edit", target, racing)
    assert target_path.read_bytes() == b"theirs"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["out.wav"]

    many = tmp_path / "many"

    def racing_many(p: Path) -> None:
        p.write_bytes(b"mine")
        (many / "b.wav").write_bytes(b"theirs")

    def ok(p: Path) -> None:
        p.write_bytes(b"mine")

    with pytest.raises(ToolError, match=r"^audio_split: .*b\.wav already exists"):
        paths.atomic_write_many(
            "audio_split", many, {"a.wav": ok, "b.wav": racing_many}, overwrite=False
        )
    assert sorted(p.name for p in many.iterdir()) == ["b.wav"]
    assert (many / "b.wav").read_bytes() == b"theirs"
