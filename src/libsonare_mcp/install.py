"""Register or remove this server in MCP client configuration files.

Each file keeps every other key; one backup generation ``<file>.libsonare-mcp.bak`` is
written before a change. The launch command is this interpreter's absolute path with
``-m libsonare_mcp``, so the server runs from the environment it was installed into.
Registration first checks that this environment loads libsonare's shared library at the
ABI its binding expects and loads libcantus; the server needs both.
Codex's TOML is edited as text (the standard library only reads TOML) and re-parsed
afterwards to prove the result is still valid.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import sys
import tomllib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

SERVER_KEY = "libsonare-mcp"
BACKUP_SUFFIX = ".libsonare-mcp.bak"


class InstallError(Exception):
    """A configuration file could not be read or written."""


def launch_command() -> tuple[str, list[str]]:
    """The command and arguments a client runs to start this server."""
    return sys.executable, ["-m", "libsonare_mcp"]


def environment() -> list[str]:
    """Check the libraries this environment loads; return one report line per library.

    Raises ``InstallError`` when libsonare or libcantus cannot load; the server needs both.
    """
    import libcantus
    import libsonare
    from libsonare import _ffi

    try:
        path = _ffi.resolved_library_path()
        abi = libsonare.abi_version()
        version = libsonare.version()
    except (OSError, libsonare.SonareError) as exc:
        raise InstallError(
            f"libsonare cannot load in {sys.executable} ({type(exc).__name__}: {exc}); "
            "reinstall it (pip install --force-reinstall libsonare) or set SONARE_LIB_PATH, "
            "and run again."
        ) from exc
    lines = [f"libsonare {version} (ABI {abi:#010x}) from {path}"]
    try:
        lines.append(f"libcantus {libcantus.version()} from {libcantus._ffi.find_library()}")
    except (OSError, libcantus.CantusError) as exc:
        raise InstallError(
            f"libcantus cannot load in {sys.executable} ({type(exc).__name__}: {exc}); "
            "reinstall it (pip install --force-reinstall libcantus) or set CANTUS_LIB, "
            "and run again."
        ) from exc
    return lines


def _home() -> Path:
    return Path(os.environ.get("HOME", str(Path.home())))


@dataclass(frozen=True)
class Client:
    name: str
    path: Callable[[], Path]
    present: Callable[[], bool]


def _desktop_path() -> Path:
    if sys.platform == "darwin":
        return _home() / "Library" / "Application Support" / "Claude" / "claude_desktop_config.json"
    return _home() / ".config" / "Claude" / "claude_desktop_config.json"


_CLIENTS = {
    "claude-code": Client(
        "claude-code", lambda: _home() / ".claude.json", lambda: (_home() / ".claude.json").exists()
    ),
    "claude-desktop": Client(
        "claude-desktop", _desktop_path, lambda: _desktop_path().parent.exists()
    ),
    "codex": Client(
        "codex", lambda: _home() / ".codex" / "config.toml", lambda: (_home() / ".codex").exists()
    ),
}
CLIENTS = tuple(_CLIENTS)


def _select(names: list[str] | None) -> list[Client]:
    if names:
        return [_CLIENTS[n] for n in dict.fromkeys(names)]
    found = [c for c in _CLIENTS.values() if c.present()]
    if not found:
        raise InstallError(
            "no MCP client configuration found (looked for Claude Code, Claude Desktop, Codex); "
            "pass --client to create one."
        )
    return found


def _backup(path: Path) -> None:
    # The first backup holds the original; later runs leave it alone.
    backup = path.with_name(path.name + BACKUP_SUFFIX)
    if path.exists() and not backup.exists():
        shutil.copy2(path, backup)


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError) as exc:
        why = exc.strerror if isinstance(exc, OSError) and exc.strerror else exc
        raise InstallError(f"cannot read {path} ({why}); fix it before running again.") from exc


def _read_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    try:
        data = json.loads(_read_text(path) or "{}")
    except json.JSONDecodeError as exc:
        raise InstallError(
            f"{path} is not valid JSON ({exc}); fix it before running again."
        ) from exc
    if not isinstance(data, dict):
        raise InstallError(f"{path} does not hold a JSON object.")
    return data


def _replace_text(path: Path, text: str, check: Callable[[str], object] | None = None) -> None:
    """Back up ``path`` and replace it with ``text`` through a temporary file.

    ``check`` is called on the text read back from the temporary file, before the swap.
    """
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        _backup(path)
        # Write through a symlink to its target and keep the file's mode.
        target = Path(os.path.realpath(path))
        tmp = target.with_name(target.name + ".tmp")
        if target.exists():
            tmp.touch()
            shutil.copymode(target, tmp)
        tmp.write_text(text, encoding="utf-8")
        if check is not None:
            check(tmp.read_text(encoding="utf-8"))
        os.replace(tmp, target)
    except OSError as exc:
        raise InstallError(
            f"cannot write {path} ({exc.strerror or exc}); check its permissions and run again."
        ) from exc


def _write_json(path: Path, data: dict[str, Any]) -> None:
    _replace_text(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", check=json.loads)


def _json_entry(client: str) -> dict[str, Any]:
    command, args = launch_command()
    entry: dict[str, Any] = {"command": command, "args": args}
    if client == "claude-code":
        entry = {"type": "stdio", **entry}
    return entry


_SECTION = re.compile(r"^\s*\[(.+?)\]\s*$")
_TABLE = f"mcp_servers.{SERVER_KEY}"
_HEADER = f"[{_TABLE}]"


def _strip_section(text: str) -> str:
    """Remove the ``[mcp_servers.libsonare-mcp]`` table (and its sub-tables) from TOML text."""
    out: list[str] = []
    skipping = False
    for line in text.splitlines(keepends=True):
        match = _SECTION.match(line)
        if match:
            name = match.group(1).strip().strip("[]").replace('"', "").strip()
            skipping = name == _TABLE or name.startswith(f"{_TABLE}.")
        if not skipping:
            out.append(line)
    return "".join(out)


def _toml_string(value: str) -> str:
    return json.dumps(value, ensure_ascii=False)


def _write_toml(path: Path, text: str) -> None:
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InstallError(
            f"refusing to write {path}: the result would not be valid TOML ({exc}). "
            f"The file is unchanged."
        ) from exc
    _replace_text(path, text)


def _read_toml_text(path: Path) -> str:
    if not path.exists():
        return ""
    text = _read_text(path)
    try:
        tomllib.loads(text)
    except tomllib.TOMLDecodeError as exc:
        raise InstallError(
            f"{path} is not valid TOML ({exc}); fix it before running again."
        ) from exc
    return text


def init(names: list[str] | None = None) -> list[str]:
    """Register the server in each selected client; return the environment and client lines."""
    clients = _select(names)
    lines = environment()
    for client in clients:
        path = client.path()
        if client.name == "codex":
            command, args = launch_command()
            body = _strip_section(_read_toml_text(path)).rstrip("\n")
            block = (
                f"{_HEADER}\ncommand = {_toml_string(command)}\n"
                f"args = [{', '.join(_toml_string(a) for a in args)}]\n"
            )
            _write_toml(path, (body + "\n\n" if body else "") + block)
        else:
            data = _read_json(path)
            servers = data.setdefault("mcpServers", {})
            if not isinstance(servers, dict):
                raise InstallError(f"{path}: 'mcpServers' is not an object.")
            servers[SERVER_KEY] = _json_entry(client.name)
            _write_json(path, data)
        lines.append(f"{client.name}: registered in {path}")
    return lines


def uninstall(names: list[str] | None = None) -> list[str]:
    """Remove the server from each selected client; return one report line per client."""
    lines = []
    for client in _select(names):
        path = client.path()
        if not path.exists():
            lines.append(f"{client.name}: {path} does not exist; nothing to remove")
            continue
        if client.name == "codex":
            text = _read_toml_text(path)
            stripped = _strip_section(text)
            if stripped == text:
                lines.append(f"{client.name}: not registered in {path}")
                continue
            _write_toml(path, stripped.rstrip("\n") + "\n" if stripped.strip() else "")
        else:
            data = _read_json(path)
            servers = data.get("mcpServers")
            if not isinstance(servers, dict) or SERVER_KEY not in servers:
                lines.append(f"{client.name}: not registered in {path}")
                continue
            del servers[SERVER_KEY]
            _write_json(path, data)
        lines.append(f"{client.name}: removed from {path}")
    return lines
