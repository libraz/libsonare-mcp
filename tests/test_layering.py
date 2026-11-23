"""The package's import layering, checked by AST against one table.

``CORE_IMPORTS`` lists, for every module under core/, the package modules it imports. An
import missing from the table fails, and so does a table entry the module no longer makes.
Tool modules import core and the package root only, never another tool module or the server.
pitch is a leaf any layer may import; it imports nothing from the package.
"""

from __future__ import annotations

import ast
from pathlib import Path

import pytest

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "libsonare_mcp"
PACKAGE = "libsonare_mcp"

CORE_IMPORTS: dict[str, frozenset[str]] = {
    "_tempo_map": frozenset({"errors"}),
    "acoustics": frozenset(),
    "audio_io": frozenset({"cache", "errors", "paths", "response", "schema", "timefmt"}),
    "audio_write": frozenset({"audio_io", "errors", "paths", "response", "schema"}),
    "beat_grid": frozenset(),
    "cache": frozenset({"errors"}),
    "cantus_ops": frozenset(),
    "catalog": frozenset({"cantus_ops", "errors", "schema"}),
    "errors": frozenset(),
    "jobs": frozenset({"errors", "paths", "schema"}),
    "leadsheet": frozenset({"audio_io", "cache", "errors", "project"}),
    "metering": frozenset({"audio_io", "response"}),
    "paths": frozenset({"errors"}),
    "piece": frozenset({"errors", "paths", "project", "project_midi", "response", "schema"}),
    "pitch": frozenset(),
    "processing": frozenset(
        {"audio_io", "audio_write", "metering", "response", "schema", "timefmt"}
    ),
    "project": frozenset({"_tempo_map", "audio_io", "cache", "errors", "paths", "project_midi"}),
    "project_instruments": frozenset({"audio_io", "catalog", "errors", "project", "schema"}),
    "project_midi": frozenset({"_tempo_map", "errors", "schema"}),
    "render": frozenset({"errors", "pitch"}),
    "response": frozenset({"errors"}),
    "schema": frozenset(),
    "theory_notes": frozenset(
        {"cantus_ops", "errors", "piece", "project", "project_midi", "schema"}
    ),
    "timefmt": frozenset({"errors"}),
}


def _modules(directory: str) -> list[Path]:
    return sorted(p for p in (PACKAGE_DIR / directory).glob("*.py") if p.name != "__init__.py")


def _exists(dotted: str) -> bool:
    relative = Path(*dotted.split(".")[1:])
    return (PACKAGE_DIR / relative).with_suffix(".py").exists() or (
        PACKAGE_DIR / relative / "__init__.py"
    ).exists()


def package_imports(path: Path, source: str | None = None) -> set[str]:
    """The dotted ``libsonare_mcp`` modules ``path`` imports, relative imports resolved.

    ``source`` replaces the file's text, resolved as if it lived at ``path``.
    """
    parts = [PACKAGE, *path.relative_to(PACKAGE_DIR).with_suffix("").parts]
    found: set[str] = set()
    for node in ast.walk(ast.parse(path.read_text() if source is None else source)):
        if isinstance(node, ast.Import):
            found |= {a.name for a in node.names if a.name.split(".")[0] == PACKAGE}
        elif isinstance(node, ast.ImportFrom):
            if node.level:
                base = ".".join([*parts[: -node.level], *([node.module] if node.module else [])])
            elif node.module and node.module.split(".")[0] == PACKAGE:
                base = node.module
            else:
                continue
            submodules = {f"{base}.{a.name}" for a in node.names if _exists(f"{base}.{a.name}")}
            found |= submodules or {base}
    return found


@pytest.mark.parametrize("path", _modules("core"), ids=lambda p: p.stem)
def test_core_module_imports_exactly_its_table_row(path: Path) -> None:
    assert path.stem in CORE_IMPORTS, f"core/{path.name} has no CORE_IMPORTS row"
    prefix = f"{PACKAGE}.core."
    imported = package_imports(path)
    outside = sorted(m for m in imported if not m.startswith(prefix))
    assert not outside, f"core/{path.name} imports outside core: {outside}"
    actual = {m.removeprefix(prefix) for m in imported}
    expected = CORE_IMPORTS[path.stem]
    assert actual == expected, (
        f"core/{path.name}: not in the table {sorted(actual - expected)}, "
        f"in the table but not imported {sorted(expected - actual)}"
    )


def test_pitch_stays_a_leaf() -> None:
    assert package_imports(PACKAGE_DIR / "core" / "pitch.py") == set()


def test_every_table_row_names_a_core_module() -> None:
    stems = {p.stem for p in _modules("core")}
    assert set(CORE_IMPORTS) <= stems, sorted(set(CORE_IMPORTS) - stems)


@pytest.mark.parametrize("path", _modules("tools"), ids=lambda p: p.stem)
def test_tool_module_imports_core_and_the_package_root_only(path: Path) -> None:
    bad = sorted(
        m for m in package_imports(path) if m != PACKAGE and not m.startswith(f"{PACKAGE}.core")
    )
    assert not bad, f"tools/{path.name} imports {bad}"


def test_the_checker_sees_relative_imports_of_a_tool_and_a_core_module() -> None:
    probe = PACKAGE_DIR / "tools" / "analysis.py"
    found = package_imports(probe, "from . import midi\nfrom ..core import render\n")
    assert found == {f"{PACKAGE}.tools.midi", f"{PACKAGE}.core.render"}
