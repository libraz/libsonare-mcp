from __future__ import annotations

import json
import sys
import tomllib
from pathlib import Path

import libcantus
import libsonare
import pytest

from libsonare_mcp import install


@pytest.fixture
def home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setenv("HOME", str(tmp_path))
    return tmp_path


def _desktop(home: Path) -> Path:
    if sys.platform == "darwin":
        return home / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    return home / ".config" / "Claude" / "claude_desktop_config.json"


def test_no_client_found_is_an_error(home: Path) -> None:
    with pytest.raises(install.InstallError, match="--client"):
        install.init()


def test_claude_code_keeps_other_keys_and_backs_up(home: Path) -> None:
    cfg = home / ".claude.json"
    cfg.write_text(json.dumps({"theme": "dark", "mcpServers": {"other": {"command": "x"}}}))
    install.init()
    data = json.loads(cfg.read_text())
    assert data["theme"] == "dark"
    assert data["mcpServers"]["other"] == {"command": "x"}
    assert data["mcpServers"]["libsonare-mcp"] == {
        "type": "stdio",
        "command": sys.executable,
        "args": ["-m", "libsonare_mcp"],
    }
    backup = home / ".claude.json.libsonare-mcp.bak"
    assert "libsonare-mcp" not in json.loads(backup.read_text())["mcpServers"]

    install.uninstall()
    data = json.loads(cfg.read_text())
    assert data == {"theme": "dark", "mcpServers": {"other": {"command": "x"}}}
    assert install.uninstall() == [f"claude-code: not registered in {cfg}"]


def test_desktop_created_on_request(home: Path) -> None:
    install.init(["claude-desktop"])
    data = json.loads(_desktop(home).read_text())
    assert data["mcpServers"]["libsonare-mcp"] == {
        "command": sys.executable,
        "args": ["-m", "libsonare_mcp"],
    }


def test_codex_toml_section(home: Path) -> None:
    cfg = home / ".codex" / "config.toml"
    cfg.parent.mkdir()
    cfg.write_text('model = "o3"\n\n[mcp_servers.other]\ncommand = "x"\n')
    install.init()
    install.init()  # idempotent: the section is replaced, not duplicated
    parsed = tomllib.loads(cfg.read_text())
    assert parsed["model"] == "o3"
    assert parsed["mcp_servers"]["other"] == {"command": "x"}
    assert parsed["mcp_servers"]["libsonare-mcp"] == {
        "command": sys.executable,
        "args": ["-m", "libsonare_mcp"],
    }
    assert cfg.read_text().count("[mcp_servers.libsonare-mcp]") == 1

    install.uninstall(["codex"])
    parsed = tomllib.loads(cfg.read_text())
    assert "libsonare-mcp" not in parsed["mcp_servers"]
    assert parsed["mcp_servers"]["other"] == {"command": "x"}


def test_invalid_existing_file_is_left_alone(home: Path) -> None:
    cfg = home / ".claude.json"
    cfg.write_text("{not json")
    with pytest.raises(install.InstallError, match="not valid JSON"):
        install.init()
    assert cfg.read_text() == "{not json"


def test_init_reports_the_loaded_libraries(home: Path) -> None:
    from libsonare import _ffi

    lines = install.init(["claude-desktop"])
    assert lines[0].startswith("libsonare ") and _ffi.resolved_library_path() in lines[0]
    assert f"ABI {libsonare.abi_version():#010x}" in lines[0]
    assert lines[1].startswith("libcantus ")
    assert lines[-1].startswith("claude-desktop: registered in ")


def test_unloadable_libsonare_registers_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> int:
        raise libsonare.SonareError(int(libsonare.ErrorCode.ABI_MISMATCH), "ABI mismatch")

    monkeypatch.setattr(libsonare, "abi_version", broken)
    with pytest.raises(install.InstallError, match=r"libsonare cannot load.*ABI mismatch"):
        install.init(["claude-desktop"])
    assert not _desktop(home).exists()


def test_unloadable_libcantus_registers_nothing(
    home: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken() -> str:
        raise OSError("no libcantus shared library")

    monkeypatch.setattr(libcantus, "version", broken)
    with pytest.raises(
        install.InstallError, match=r"libcantus cannot load.*no libcantus shared library"
    ):
        install.init(["claude-desktop"])
    assert not _desktop(home).exists()


def test_rewriting_a_config_keeps_its_file_mode(home: Path) -> None:
    cfg = home / ".claude.json"
    cfg.write_text("{}")
    cfg.chmod(0o600)
    install.init(["claude-code"])
    assert cfg.stat().st_mode & 0o777 == 0o600


def test_rewriting_a_symlinked_config_writes_through_the_link(home: Path) -> None:
    real = home / "dotfiles" / "claude.json"
    real.parent.mkdir()
    real.write_text(json.dumps({"theme": "dark"}))
    cfg = home / ".claude.json"
    cfg.symlink_to(real)
    install.init(["claude-code"])
    assert cfg.is_symlink()
    assert "libsonare-mcp" in json.loads(real.read_text())["mcpServers"]
