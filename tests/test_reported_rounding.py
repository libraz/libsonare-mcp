"""Reported numbers are rounded through ``core.response.num``, never a raw ``round(x, n)``.

``num`` keeps the wire rule (null for an infinite level, absent for NaN, no -0.0); a raw
two-argument ``round`` does not. Every remaining two-argument ``round`` call is listed here
by module and enclosing function with the reason it is not a reported value; a new one
fails until it goes through ``num`` or is listed.
"""

from __future__ import annotations

import ast
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parents[1] / "src" / "libsonare_mcp"

ALLOWED: dict[tuple[str, str], str] = {
    ("core/response.py", "num"): "the wire-rule rounding itself",
    ("core/response.py", "round_to"): "rounds a value already known to be finite",
    ("core/render.py", "_fl"): "image geometry; render imports only errors",
    ("core/leadsheet.py", "_audio_ppq"): "PPQ positions cleaned of float noise",
    ("tools/midi_edit.py", "_clean"): "PPQ positions cleaned of float noise",
    ("tools/process.py", "<module>"): "a constant table of report frequencies",
    ("tools/splitting.py", "_split_probe"): "budget probe input, not output",
    ("tools/compare.py", "_eq_curve"): "reported value; to move to num",
    ("tools/midi.py", "_bar_beat"): "reported value; to move to num",
    ("tools/midi.py", "_read"): "reported value; to move to num",
    ("tools/perception.py", "_midi_visualize"): "reported value; to move to num",
    ("tools/project.py", "_r"): "reported value; to move to num",
}


def _two_argument_rounds() -> set[tuple[str, str]]:
    found: set[tuple[str, str]] = set()

    def walk(node: ast.AST, rel: str, function: str) -> None:
        for child in ast.iter_child_nodes(node):
            name = function
            if isinstance(child, ast.FunctionDef | ast.AsyncFunctionDef):
                name = child.name
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Name)
                and child.func.id == "round"
                and len(child.args) + len(child.keywords) == 2
            ):
                found.add((rel, function))
            walk(child, rel, name)

    for path in sorted(PACKAGE_DIR.rglob("*.py")):
        rel = path.relative_to(PACKAGE_DIR).as_posix()
        walk(ast.parse(path.read_text()), rel, "<module>")
    return found


def test_every_two_argument_round_is_listed_with_its_reason() -> None:
    found = _two_argument_rounds()
    assert found - ALLOWED.keys() == set(), "round a reported value with core.response.num"
    assert ALLOWED.keys() - found == set(), "drop the entries that no longer round"
