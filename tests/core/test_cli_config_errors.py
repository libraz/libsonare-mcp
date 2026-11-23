from __future__ import annotations

import json
from pathlib import Path

import pytest

from libsonare_mcp import __main__ as cli
from libsonare_mcp import install


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def test_config_that_is_not_utf8_is_one_line_error(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = home / ".claude.json"
    cfg.write_bytes(b"\xff\xfe{}")
    assert cli.main(["init", "--client", "claude-code"]) == 1
    err = capsys.readouterr().err
    assert str(cfg) in err and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_config_that_cannot_be_read_is_one_line_error(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = home / ".claude.json"
    cfg.mkdir()
    assert cli.main(["init", "--client", "claude-code"]) == 1
    err = capsys.readouterr().err
    assert str(cfg) in err and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_config_that_cannot_be_written_is_one_line_error(
    home: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    cfg = home / ".claude.json"
    cfg.write_text("{}")
    home.chmod(0o500)
    try:
        assert cli.main(["init", "--client", "claude-code"]) == 1
    finally:
        home.chmod(0o700)
    err = capsys.readouterr().err
    assert str(cfg) in err and "Traceback" not in err and len(err.strip().splitlines()) == 1


def test_second_run_keeps_the_first_backup(home: Path) -> None:
    cfg = home / ".claude.json"
    original = {"theme": "dark"}
    cfg.write_text(json.dumps(original))
    install.init(["claude-code"])
    install.init(["claude-code"])
    install.uninstall(["claude-code"])
    backup = home / ".claude.json.libsonare-mcp.bak"
    assert json.loads(backup.read_text()) == original
